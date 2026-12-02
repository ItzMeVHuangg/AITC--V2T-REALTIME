"""Questions from attendees (Hỏi AI): answers checked against the transcript, limits, reader code."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from v2t import qa as qa_mod
from v2t.config import Settings
from v2t.server import create_app

PIN = "135790"
DATE = "2026-11-23"


def _write_meeting(d: Path) -> None:
    rows = [
        ("14:38:23", "So we thermocoagulate those regions,", "Vậy chúng tôi đốt nhiệt sóng cao tần những vùng đó,"),
        ("14:38:41", "the patient continue to have seizures that originate", "bệnh nhân vẫn tiếp tục có các cơn động kinh khởi phát từ"),
        ("14:38:43", "in the operculum exactly there where we cannot operate.", "nắp thùy đảo, ngay tại vùng mà chúng tôi không thể phẫu thuật."),
        ("15:26:27", "Today, I will talk about SEEG-guided radiofrequency thermocoagulation", "Hôm nay, tôi sẽ nói về đốt nhiệt sóng cao tần dưới hướng dẫn của SEEG"),
        ("15:35:25", "the highest seizure freedom rate, nearly 40%, and fifty percent at one year", "tỷ lệ hết cơn cao nhất, gần 40%, và năm mươi phần trăm sau một năm"),
    ]
    rows += [(f"15:4{i}:00", f"Filler sentence {i}.", f"Câu đệm {i}.") for i in range(8)]  # a real session (10+ phrases)
    with (d / f"session_{DATE}_143000.jsonl").open("w", encoding="utf-8") as f:
        for i, (t, en, vi) in enumerate(rows, 1):
            f.write(json.dumps({"id": i, "time": f"{DATE}T{t}", "mode": "en-vi", "en": en, "vi": vi,
                                "model": "gpt-6-luna"}, ensure_ascii=False) + "\n")
    (d / f"brief_{DATE}.json").write_text(json.dumps({"sections": [
        {"start": "13:41", "end": "14:40", "title": "Lập kế hoạch SEEG", "points": ["x"]},
        {"start": "15:26", "end": "15:56", "title": "Đốt nhiệt qua SEEG", "points": ["y"]}]}, ensure_ascii=False),
        encoding="utf-8")


class FakeLLM:
    """Returns the next prepared answer and remembers the prompt."""
    answers: list[dict] = []
    prompts: list[tuple[str, str, str]] = []

    def __init__(self, settings, model="", timeout_s=0, attempts=1):
        self.model, self.cost_usd = model or "fake-model", 0.001

    async def json(self, system, user, max_tokens=0, images=None, prefix=""):
        FakeLLM.prompts.append((system, prefix, user))
        answer = FakeLLM.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def qa(tmp_path, monkeypatch):
    _write_meeting(tmp_path)
    monkeypatch.setattr(qa_mod, "LLM", FakeLLM)
    FakeLLM.answers, FakeLLM.prompts = [], []
    settings = Settings.from_env()
    settings.transcripts_dir = tmp_path
    return qa_mod.QA(settings)


def _ask(qa, question="Hỏi?", at="", lang="vi"):
    return asyncio.run(qa.ask(question, lang, DATE, at))


def _ids(qa):
    return {b.t.strftime("%H:%M:%S"): b.id for b in qa.cache.blocks(DATE)}


def test_answer_quotes_come_from_the_transcript_not_the_model(qa):
    ids = _ids(qa)
    FakeLLM.answers = [{"status": "answered", "answer": "Bệnh nhân vẫn còn cơn từ nắp thùy đảo.",
                        "cites": [ids["14:38:23"], 999, "#" + str(ids["14:38:23"])], "general": "", "asr_note": ""}]
    a = _ask(qa)
    assert a.status == "answered" and len(a.cites) == 1  # the unknown id and the repeat are dropped
    c = a.cites[0]
    assert c["time"] == "14:38:23" and "nắp thùy đảo" in c["vi"] and "operculum" in c["en"]
    assert c["talk"] == "Lập kế hoạch SEEG" and c["anchor"] == "t143823"
    assert a.warnings == []


def test_an_answer_without_valid_quotes_is_never_shown_as_the_speakers_words(qa):
    FakeLLM.answers = [{"status": "answered", "answer": "Tỉ lệ hết cơn là 90%.", "cites": [999],
                        "general": "RFTC là đốt nhiệt qua điện cực."}]
    a = _ask(qa, at="15:30")
    assert a.status == "not_found" and a.cites == [] and "90" not in a.answer
    assert a.general  # a general explanation may still be shown, labelled as such


def test_numbers_missing_from_the_quotes_are_flagged(qa):
    ids = _ids(qa)
    block = next(b for b in qa.cache.blocks(DATE) if b.segs[0].t.strftime("%H:%M:%S") == "15:35:25")
    FakeLLM.answers = [{"status": "answered", "answer": "Gần 40%, 50% sau một năm, và 46% ở lần cuối (lúc 15:35).",
                        "cites": [block.id]}]
    a = _ask(qa)
    assert a.status == "answered"
    assert len(a.warnings) == 1 and "46" in a.warnings[0]  # 40 is written, 50 is spoken, 15:35 is a time
    assert ids  # sanity


def test_refusal_drops_everything_else(qa):
    FakeLLM.answers = [{"status": "refused", "answer": "Tôi chỉ trả lời về nội dung hội nghị.",
                        "cites": [1], "general": "x", "asr_note": "y"}]
    a = _ask(qa, "Bệnh nhân của tôi có nên mổ không?")
    assert a.status == "refused" and a.cites == [] and a.general == "" and a.asr_note == ""


def test_asking_as_of_a_moment_only_sends_what_was_said_by_then(qa):
    FakeLLM.answers = [{"status": "not_found", "answer": "", "cites": []}]
    a = _ask(qa, at="15:27")
    _, prefix, user = FakeLLM.prompts[-1]
    assert "Today, I will talk" in prefix and "40%" not in prefix
    assert a.upto == "15:26:27" and a.talk == "Đốt nhiệt qua SEEG" and "BÀI ĐANG TRÌNH BÀY: Đốt nhiệt qua SEEG" in user
    assert a.answer.startswith("Tính đến 15:26")
    system = FakeLLM.prompts[-1][0]
    assert "tiếng Việt" in system and "{lang}" not in system


def test_bad_input_and_provider_errors(qa):
    for kwargs in ({"question": " "}, {"question": "x" * 501}, {"at": "25:00"}, {"lang": "fr"}):
        with pytest.raises(ValueError):
            asyncio.run(qa.ask(kwargs.get("question", "Hỏi?"), kwargs.get("lang", "vi"), DATE, kwargs.get("at", "")))
    with pytest.raises(ValueError):
        asyncio.run(qa.ask("Hỏi?", "vi", "../etc", ""))
    FakeLLM.answers = [RuntimeError("AI request failed: 503")]
    a = _ask(qa)
    assert a.status == "error" and "thử hỏi lại" in a.answer
    empty = asyncio.run(qa.ask("Hỏi?", "en", "2026-01-01", ""))
    assert empty.status == "not_found" and "Nothing" in empty.answer


def test_transcript_is_reread_when_a_session_grows(qa, tmp_path):
    n = len(qa.cache.blocks(DATE))
    with (tmp_path / f"session_{DATE}_143000.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": 99, "time": f"{DATE}T16:30:00", "mode": "vi-en", "en": "Câu mới.",
                            "vi": "New line.", "model": "m"}, ensure_ascii=False) + "\n")
    assert len(qa.cache.blocks(DATE)) == n + 1


def test_long_days_keep_the_most_recent_speech(qa, monkeypatch):
    monkeypatch.setattr(qa_mod, "CONTEXT_CHARS", 200)
    text = qa_mod.build_prompt(qa.cache.blocks(DATE))
    assert text.startswith("BẢN GHI (phần đầu ngày đã bị lược") and "Filler sentence 7" in text
    assert "thermocoagulate those regions" not in text


def test_spelled_numbers():
    assert qa_mod.spelled_numbers("năm mươi phần trăm, mười lăm năm, hai mươi tư giờ") >= {"50", "15", "24"}
    assert qa_mod.spelled_numbers("Fifty percent and twenty-one cases") == {"50", "21"}
    assert qa_mod.numbers("lúc 14:38 có 46% và 1,5 mg") == {"46", "1.5"}


# ---------- the web endpoint ----------

class FakePipeline:
    def __init__(self, hub, tmp):
        self.hub = hub
        self.settings = Settings.from_env()
        self.settings.transcripts_dir = tmp

    async def start(self):
        pass

    async def stop(self):
        pass

    def status(self):
        return {}


def _client(tmp, reader_code=""):
    return TestClient(create_app(lambda hub: FakePipeline(hub, tmp), 8000, control_pin=PIN, allowed_origins=[],
                                 public_url="", reader_code=reader_code))


def test_ask_endpoint_answers_and_limits_each_person(tmp_path, monkeypatch):
    _write_meeting(tmp_path)
    monkeypatch.setattr(qa_mod, "LLM", FakeLLM)
    FakeLLM.answers = [{"status": "not_found", "answer": "", "cites": []} for _ in range(20)]
    with _client(tmp_path) as c:
        r = c.post("/api/ask", json={"question": "SEEG là gì?", "date": DATE, "at": "15:27"})
        assert r.status_code == 200 and r.json()["status"] == "not_found" and r.json()["upto"] == "15:26:27"
        assert c.post("/api/ask", json={"question": "", "date": DATE}).status_code == 422
        assert c.post("/api/ask", json={"question": "Hỏi?", "date": DATE, "at": "99:99"}).status_code == 400
        codes = [c.post("/api/ask", json={"question": "Hỏi?", "date": DATE}).status_code for _ in range(10)]
        assert 429 in codes  # 8 per minute per person
        assert c.get("/api/ask/stats").status_code == 401
        stats = c.get("/api/ask/stats", headers={"X-Control-Pin": PIN}).json()
        assert stats["asked"] >= 7


def test_ask_needs_the_reader_code_when_records_are_protected(tmp_path, monkeypatch):
    _write_meeting(tmp_path)
    monkeypatch.setattr(qa_mod, "LLM", FakeLLM)
    FakeLLM.answers = [{"status": "not_found", "answer": "", "cites": []}]
    with _client(tmp_path, reader_code="hoinghi") as c:
        assert c.post("/api/ask", json={"question": "Hỏi?", "date": DATE}).status_code == 401
        assert c.post("/api/ask", json={"question": "Hỏi?", "date": DATE},
                      headers={"X-Reader-Code": "sai"}).status_code == 401
        r = c.post("/api/ask", json={"question": "Hỏi?", "date": DATE}, headers={"X-Reader-Code": "hoinghi"})
        assert r.status_code == 200


def test_ask_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("QA_ENABLED", "0")
    with _client(tmp_path) as c:
        assert c.post("/api/ask", json={"question": "Hỏi?"}).status_code == 503


def test_summary_for_the_attendee_page(tmp_path):
    _write_meeting(tmp_path)
    with _client(tmp_path) as c:
        d = c.get(f"/api/summary?date={DATE}").json()
        assert d["ready"] and [s["title"] for s in d["sections"]] == ["Lập kế hoạch SEEG", "Đốt nhiệt qua SEEG"]
        assert c.get("/api/summary?date=2026-01-01").json()["ready"] is False
        assert c.get("/api/summary?date=../x").status_code == 400
    with _client(tmp_path, reader_code="hoinghi") as c:
        assert c.get(f"/api/summary?date={DATE}").status_code == 401
        assert c.get(f"/api/summary?date={DATE}", headers={"X-Reader-Code": "hoinghi"}).json()["ready"]
