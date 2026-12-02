"""Questions from attendees about what has been said at the meeting, answered from the transcript.

The answer has two parts, kept apart on the page:
- "Theo diễn giả": only what the speakers said, with quotes. The model names the transcript paragraphs it used (by
  number); the quotes shown to the reader are taken from the transcript itself, never written by the model.
- "Giải thích chung": a short definition from general medical knowledge, only when the transcript does not explain
  a term the reader asks about. Always labelled as not coming from the speaker.

The transcript is read from the session files the pipeline writes (flushed after every phrase), so a question asked
during a talk sees everything translated up to a few seconds before.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .brief import DATE_RE, LLM, Seg, _blocks, _load_all

log = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 500
CONTEXT_CHARS = 300_000   # most recent speech sent with a question (~75k tokens); a full day was ~250k
MAX_CITES = 4
QUOTE_CHARS = 420         # longest quote shown under an answer
AT_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
LANGS = {"vi": "tiếng Việt", "en": "English"}

SYSTEM = """Bạn là trợ lý hỏi đáp cho người tham dự một hội nghị y khoa đang diễn ra. Người hỏi là bác sĩ, \
thường hỏi lại điều diễn giả vừa nói, định nghĩa một thuật ngữ, hay một phương pháp được nhắc tới.

Bạn nhận BẢN GHI lời diễn giả (nhận dạng giọng nói tự động, có thể nghe nhầm), chia thành các đoạn đánh số \
"#số [giờ] (EN|VI)", theo thứ tự thời gian; đoạn cuối là điều vừa được nói. Sau đó là CÂU HỎI.

Quy tắc:
1. "answer" chỉ dùng thông tin có trong bản ghi. Không thêm số liệu, tên nghiên cứu, liều thuốc từ nguồn ngoài.
2. Mỗi ý trong "answer" phải có đoạn nguồn: ghi số đoạn vào "cites" (tối đa 4, đoạn quan trọng nhất trước).
3. Giữ chính xác con số, đơn vị, liều, tên thuốc, tên kỹ thuật như trong bản ghi.
4. "Vừa nói", "lúc nãy", "bài này" chỉ phần cuối bản ghi (bài đang trình bày).
5. Nếu bản ghi không có thông tin để trả lời: "status": "not_found", "answer" nói ngắn gọn là diễn giả chưa \
nhắc tới, "cites": [].
6. "general": chỉ khi người hỏi muốn biết một thuật ngữ/khái niệm là gì mà bản ghi không giải thích đủ. \
1–3 câu kiến thức y khoa phổ thông, không số liệu nghiên cứu, không khuyến cáo điều trị. Không cần thì để rỗng.
7. Câu hỏi xin tư vấn cho một bệnh nhân cụ thể, hoặc không liên quan tới hội nghị: "status": "refused", \
"answer" là một câu lịch sự giải thích bạn chỉ trả lời về nội dung hội nghị.
8. Nếu một từ trong đoạn được trích rõ ràng là nghe nhầm (ví dụ "SEG" thay cho "SEEG"), ghi vào "asr_note" \
một câu ngắn; không có thì để rỗng.
9. Viết bằng {lang}, ngắn gọn (tối đa khoảng 80 từ cho "answer"), dùng thuật ngữ y khoa chuẩn, không chèn \
từ tiếng nước ngoài trong ngoặc.

Chỉ trả về JSON đúng dạng:
{{"status": "answered" | "not_found" | "refused", "answer": "...", "cites": [12, 15], "asr_note": "", "general": ""}}"""


@dataclass
class Block:
    """A paragraph of the transcript: consecutive phrases of one speaker language (same split as the meeting record,
    so its anchor links to the record page)."""
    id: int
    t: datetime
    end: datetime
    mode: str
    segs: list[Seg]

    @property
    def source(self) -> str:
        return " ".join(s.source for s in self.segs)

    @property
    def vi(self) -> str:
        return " ".join(s.vi for s in self.segs if s.vi)

    @property
    def en(self) -> str:
        return " ".join(s.en for s in self.segs if s.en)

    @property
    def anchor(self) -> str:
        return f"t{self.t:%H%M%S}"


@dataclass
class Answer:
    status: str                       # answered | not_found | refused | error
    answer: str = ""
    cites: list[dict] = field(default_factory=list)
    general: str = ""
    asr_note: str = ""
    warnings: list[str] = field(default_factory=list)
    upto: str = ""                    # time of the last phrase the answer could see
    talk: str = ""                    # talk being given at that time, when the programme is known
    date: str = ""
    latency_ms: int = 0
    cost_usd: float = 0.0
    model: str = ""

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def make_blocks(segs: list[Seg]) -> list[Block]:
    return [Block(i + 1, b[0].t, b[-1].t, b[0].mode, b) for i, b in enumerate(_blocks(segs))]


def talks_for(transcripts_dir: Path, date: str) -> list[dict]:
    """Talk titles and times from the meeting record of that day, if one was made ([] otherwise)."""
    path = transcripts_dir / f"brief_{date}.json"
    if not path.exists():
        return []
    try:
        sections = json.loads(path.read_text(encoding="utf-8")).get("sections") or []
    except (ValueError, OSError):
        return []
    return [s for s in sections if isinstance(s, dict) and s.get("start") and s.get("title")]


def talk_at(talks: list[dict], hhmm: str) -> str:
    title = ""
    for s in talks:
        if s["start"] <= hhmm:
            title = str(s["title"])
    return title


TIME_OF_DAY_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


def numbers(text: str) -> set[str]:
    """Numbers in a text (times of day such as 14:38 left out: answers may say when something was said)."""
    return {n.replace(",", ".") for n in NUMBER_RE.findall(TIME_OF_DAY_RE.sub(" ", text))}


def _number_words() -> dict[str, int]:
    """Spoken forms of 0–100 in English and Vietnamese ('fifty', 'năm mươi', 'mười lăm'): speakers often say
    numbers that the transcript then spells out."""
    ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
           "seventeen eighteen nineteen".split()
    tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
    words = {w: n for n, w in enumerate(ones)}
    for i, t in enumerate(tens):
        words[t] = (i + 2) * 10
        for u in range(1, 10):
            words[f"{t}-{ones[u]}"] = words[f"{t} {ones[u]}"] = (i + 2) * 10 + u
    words["hundred"] = words["one hundred"] = 100
    vi = "không một hai ba bốn năm sáu bảy tám chín".split()
    after_ten = {1: ["mốt", "một"], 4: ["tư", "bốn"], 5: ["lăm", "năm"]}
    for n, w in enumerate(vi):
        words[w] = n
    words["mười"] = 10
    for u in range(1, 10):
        for w in (["lăm"] if u == 5 else [vi[u]]):
            words[f"mười {w}"] = 10 + u
    for t in range(2, 10):
        words[f"{vi[t]} mươi"] = t * 10
        for u in range(1, 10):
            for w in after_ten.get(u, [vi[u]]):
                words[f"{vi[t]} mươi {w}"] = t * 10 + u
    words["một trăm"] = words["trăm"] = 100
    return words


NUMBER_WORDS = _number_words()
NUMBER_WORDS_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, NUMBER_WORDS), key=len, reverse=True)) + r")\b")


def spelled_numbers(text: str) -> set[str]:
    return {str(NUMBER_WORDS[m]) for m in NUMBER_WORDS_RE.findall(text.lower())}


def _shorten(text: str, limit: int = QUOTE_CHARS) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


class TranscriptCache:
    """The day's paragraphs, re-read only when a session file has grown."""

    def __init__(self, transcripts_dir: Path) -> None:
        self.dir = transcripts_dir
        self._key: dict[str, tuple] = {}
        self._blocks: dict[str, list[Block]] = {}

    def blocks(self, date: str) -> list[Block]:
        files = sorted(self.dir.glob(f"session_{date}_*.jsonl"))
        key = tuple((f.name, f.stat().st_size) for f in files)
        if self._key.get(date) != key:
            self._blocks[date] = make_blocks(_load_all(self.dir, date))
            self._key[date] = key
        return self._blocks[date]


def build_prompt(blocks: list[Block], talk: str = "") -> str:
    """The transcript part of the prompt. It only grows at the end during a meeting, so its start stays the same
    between questions and the provider can serve it from its prompt cache."""
    lines: list[str] = []
    size = 0
    for b in reversed(blocks):
        line = f"#{b.id} [{b.t:%H:%M:%S}] ({'EN' if b.mode == 'en-vi' else 'VI'}) {b.source}"
        size += len(line) + 1
        if size > CONTEXT_CHARS and lines:
            break
        lines.append(line)
    lines.reverse()
    head = "BẢN GHI (phần đầu ngày đã bị lược vì quá dài)\n" if len(lines) < len(blocks) else "BẢN GHI\n"
    return head + "\n".join(lines) + "\n\n"


class QA:
    def __init__(self, settings, model: str = "", timeout_s: float = 30.0) -> None:
        self.settings = settings
        self.model = model
        self.timeout_s = timeout_s
        self.cache = TranscriptCache(settings.transcripts_dir)
        self.asked = 0
        self.cost_usd = 0.0

    async def ask(self, question: str, lang: str = "vi", date: str = "", at: str = "") -> Answer:
        """date (YYYY-MM-DD, default today) and at (HH:MM[:SS]): answer as if it were that moment of that day,
        e.g. to try the assistant on a past meeting. ValueError for bad input."""
        question = " ".join((question or "").split())
        if not question:
            raise ValueError("Câu hỏi trống")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Câu hỏi dài quá {MAX_QUESTION_CHARS} ký tự")
        if lang not in LANGS:
            raise ValueError("lang phải là vi hoặc en")
        date = date or datetime.now().strftime("%Y-%m-%d")
        if not DATE_RE.match(date):
            raise ValueError("Ngày phải có dạng 2026-11-23")
        if at and not AT_RE.match(at):
            raise ValueError("Giờ phải có dạng 15:27 hoặc 15:27:30")

        blocks = self.cache.blocks(date)
        if at:
            cut = at if len(at) == 8 else at + ":59"
            blocks = [b for b in blocks if f"{b.t:%H:%M:%S}" <= cut]
            # the last paragraph may run past the moment asked about: keep only the phrases said by then
            if blocks and f"{blocks[-1].end:%H:%M:%S}" > cut:
                last = blocks[-1]
                blocks[-1] = Block(last.id, last.t, last.t, last.mode,
                                   [s for s in last.segs if f"{s.t:%H:%M:%S}" <= cut])
        talks = talks_for(self.settings.transcripts_dir, date)
        upto = f"{blocks[-1].end:%H:%M:%S}" if blocks else ""
        talk = talk_at(talks, upto[:5]) if upto else ""
        result = Answer(status="not_found", upto=upto, talk=talk, date=date)
        if not blocks:
            result.answer = ("Chưa có nội dung nào được ghi lại hôm nay." if lang == "vi"
                             else "Nothing has been recorded yet today.")
            return result

        llm = LLM(self.settings, model=self.model, timeout_s=self.timeout_s, attempts=1)
        result.model = llm.model
        started = time.monotonic()
        user = (f"BÀI ĐANG TRÌNH BÀY: {talk}\n" if talk else "") + f"CÂU HỎI: {question}"
        try:
            data = await llm.json(SYSTEM.format(lang=LANGS[lang]), user, max_tokens=900,
                                  prefix=build_prompt(blocks))
        except RuntimeError as e:
            log.warning("Question failed: %s", e)
            result.status = "error"
            result.answer = ("Trợ lý đang bận, bạn thử hỏi lại sau ít giây." if lang == "vi"
                             else "The assistant is busy, please try again in a few seconds.")
            return result
        finally:
            result.latency_ms = int((time.monotonic() - started) * 1000)
            result.cost_usd = round(llm.cost_usd, 6)
            self.asked += 1
            self.cost_usd += llm.cost_usd
        return self._check(data, blocks, talks, result, lang)

    def _check(self, data: dict, blocks: list[Block], talks: list[dict], result: Answer, lang: str) -> Answer:
        """Keep only what can be checked against the transcript."""
        by_id = {b.id: b for b in blocks}
        status = str(data.get("status", "")).strip()
        result.answer = str(data.get("answer", "")).strip()
        result.general = str(data.get("general", "")).strip()
        result.asr_note = str(data.get("asr_note", "")).strip()
        ids: list[int] = []
        cites = data.get("cites") if isinstance(data.get("cites"), list) else []
        for c in cites:
            text = str(c).strip().lstrip("#")
            if not text.isdigit():
                continue
            n = int(text)
            if n in by_id and n not in ids:
                ids.append(n)
        ids = ids[:MAX_CITES]

        if status == "refused":
            result.status, result.general, result.asr_note = "refused", "", ""
            return result
        if status == "answered" and ids:
            result.status = "answered"
            result.cites = [{"id": n, "time": f"{by_id[n].t:%H:%M:%S}", "talk": talk_at(talks, f"{by_id[n].t:%H:%M}"),
                             "mode": by_id[n].mode, "vi": _shorten(by_id[n].vi), "en": _shorten(by_id[n].en),
                             "anchor": by_id[n].anchor} for n in ids]
            cited = " ".join(by_id[n].source + " " + by_id[n].vi + " " + by_id[n].en for n in ids)
            quoted = numbers(cited) | spelled_numbers(cited)
            missing = sorted(numbers(result.answer) - quoted)
            if missing:
                result.warnings.append(
                    ("Không thấy con số " if lang == "vi" else "Not found in the quotes: ") + ", ".join(missing)
                    + (" trong các trích dẫn: hãy đối chiếu lời gốc." if lang == "vi" else ". Check the original."))
            return result
        # Not found, or an answer the model could not tie to the transcript: never show it as the speaker's words.
        result.status, result.asr_note = "not_found", ""
        if status == "answered" or not result.answer:
            result.answer = (f"Tính đến {result.upto[:5]}, chưa thấy diễn giả nhắc tới điều này." if lang == "vi"
                             else f"As of {result.upto[:5]}, the speakers have not mentioned this.")
        return result
