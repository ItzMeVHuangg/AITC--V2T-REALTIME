"""Groups speech-recognition results into phrases ready for translation.

Deepgram sends:
  - interim results (is_final=False): may still change, shown in grey;
  - final results (is_final=True): fixed text for a piece of audio, with punctuation;
  - speech_final=True when the speaker pauses briefly (ENDPOINTING_MS);
  - UtteranceEnd when no words have been heard for a while.

A short pause alone does NOT end a phrase: speakers often pause mid-sentence ("Neurosurgery
is a medical … specialty"). The rules, in order:

  1. Every complete sentence in the buffer (ending in . ? !) is sent for translation right away,
     even if the speaker keeps talking. The unfinished rest stays in the buffer.
  2. At a pause, the buffer is sent if it ends a sentence, or ends a clause (, ; :).
     A "sentence" that ends in a function word ("…and the.") counts as unfinished.
  3. Unfinished text waits for the speaker to continue. If nothing new arrives for
     HOLD_INCOMPLETE seconds, it is sent anyway (or dropped if it is only 1–3 words of noise).
  4. If the buffer gets too long without a sentence end, it is split at the last comma.
  5. Delay cap: once the oldest waiting word is MAX_SEGMENT_AGE seconds old and the speaker is
     still going, the finished part is sent anyway: up to the last comma if there is one,
     otherwise everything except the last word and any trailing "the / and / of …".
     This keeps the screen within a few seconds of a speaker who talks without stopping.
"""

from __future__ import annotations

import logging
import re
import time

log = logging.getLogger(__name__)

_CLOSERS = r"[\"'”’)\]]*"
SENTENCE_END = re.compile(rf"[.?!…]{_CLOSERS}$")
CLAUSE_END = re.compile(rf"[,;:—–]{_CLOSERS}$")
SENTENCE_SPLIT = re.compile(r"(?<=[.?!…])\s+")
MIN_CLAUSE_WORDS = 4  # a clause ending in a comma is sent at a pause only if it is this long
CLAUSE_STREAM_WORDS = 6  # ...or without a pause once the text so far is this long
MIN_SPLIT_WORDS = 5  # when forced to split a long buffer, keep at least this many words before the cut
NOISE_MAX_WORDS = 3  # stale fragments this short, without punctuation, are treated as noise
AGE_MIN_WORDS = 4  # rule 5 sends a piece only if it has at least this many words

# Words that almost never end a sentence. If the text ends with one, the speaker isn't done.
DANGLING_EN = {
    "a", "an", "the", "and", "or", "but", "nor", "so", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "into", "onto", "about", "between", "through", "over", "under", "after", "before", "during",
    "without", "within", "via", "per", "as", "than", "that", "which", "who", "whom", "whose", "where",
    "when", "while", "because", "if", "is", "are", "was", "were", "be", "been", "being", "has", "have",
    "had", "do", "does", "did", "can", "could", "will", "would", "should", "may", "might", "must",
    "this", "these", "those", "its", "their", "our", "your", "my", "his", "her", "very", "more", "most",
    "such", "like", "including", "especially", "particularly", "specifically", "um", "uh",
}
# Vietnamese: conjunctions, prepositions, classifiers and auxiliaries that need a following word.
DANGLING_VI = {
    "và", "hoặc", "hay", "nhưng", "mà", "thì", "là", "của", "cho", "với", "để", "khi", "nếu", "vì",
    "do", "bởi", "từ", "đến", "tới", "ở", "tại", "các", "những", "một", "rằng", "như", "được", "bị",
    "sẽ", "đã", "đang", "cũng", "rất", "về", "theo", "giữa", "cái", "con", "người", "việc", "sự",
    "nên", "hơn", "nhất", "vào", "ra", "lên", "xuống", "à", "ừ", "ờ", "thưa",
}
DANGLING_BY_LANG = {"en": DANGLING_EN, "vi": DANGLING_VI}
DANGLING = DANGLING_EN  # backwards-compatible name


def _words(text: str) -> int:
    return len(text.split())


def _last_word(text: str) -> str:
    words = text.split()
    return re.sub(r"[^\w'-]", "", words[-1]).lower() if words else ""


def is_complete_sentence(text: str, dangling: set[str] = DANGLING_EN) -> bool:
    text = text.strip()
    return bool(SENTENCE_END.search(text)) and _last_word(text) not in dangling


def is_clause_end(text: str, dangling: set[str] = DANGLING_EN) -> bool:
    text = text.strip()
    return bool(CLAUSE_END.search(text)) and _last_word(text) not in dangling


class Segmenter:
    def __init__(self, max_words: int = 28, hold_incomplete_s: float = 2.0, max_age_s: float = 0.0,
                 lang: str = "en") -> None:
        self.max_words = max_words
        self.hold_incomplete_s = hold_incomplete_s
        self.max_age_s = max_age_s  # rule 5; 0 turns it off
        self.dangling = DANGLING_BY_LANG.get(lang, DANGLING_EN)
        self._text = ""
        self._interim = ""
        self._last_final_at = 0.0
        self._last_activity = 0.0  # last time any new word was heard (interim or final)
        self._pending_since = 0.0  # when the oldest not-yet-sent word was heard
        self.dropped: list[str] = []  # noise fragments that were not translated (for logs/tests)

    def set_language(self, lang: str) -> None:
        self.dangling = DANGLING_BY_LANG.get(lang, DANGLING_EN)

    # ---------- inputs ----------

    def preview(self) -> str:
        """Current not-yet-translated text (finals + latest interim)."""
        return " ".join(p for p in (self._text, self._interim) if p).strip()

    def pending_age(self, now: float | None = None) -> float:
        """Seconds since the oldest word still waiting (finished or interim) was heard."""
        if not self._pending_since or not self.preview():
            return 0.0
        return (time.monotonic() if now is None else now) - self._pending_since

    def on_result(self, transcript: str, is_final: bool, speech_final: bool) -> list[str]:
        transcript = transcript.strip()
        now = time.monotonic()
        if not self.preview() and transcript:
            self._pending_since = now
        if not is_final:
            if transcript and transcript != self._interim:
                self._last_activity = now  # the speaker is still talking
            self._interim = transcript
            return []

        self._interim = ""
        if transcript:
            self._text = f"{self._text} {transcript}".strip()
            self._last_final_at = self._last_activity = now

        out = self._take_complete_sentences()
        if speech_final:
            out += self._at_pause()
        elif _words(self._text) >= self.max_words:
            out += self._split_long()
        elif _words(self._text) >= CLAUSE_STREAM_WORDS and is_clause_end(self._text, self.dangling):
            # Long sentence still going on: translate the finished clause now (lower delay).
            out += self._flush()
        if not out:
            out = self._cut_if_old(now)
        return out

    def on_utterance_end(self) -> list[str]:
        self._interim = ""
        return self._at_pause()

    def flush_if_stale(self, now: float | None = None) -> list[str]:
        """Called a few times a second.

        Sends unfinished text once the speaker has been silent for hold_incomplete_s ("silent"
        means no new words at all, finished or still being recognised; text ending in a word like
        "the", "as", "that" clearly continues, so it waits a little longer). Otherwise applies the
        delay cap (rule 5) for a speaker who keeps talking.
        """
        now = time.monotonic() if now is None else now
        if not self._text:
            return []
        hold = self.hold_incomplete_s * (1.75 if _last_word(self._text) in self.dangling else 1.0)
        if now - max(self._last_final_at, self._last_activity) < hold:
            return self._cut_if_old(now)
        text = self._text
        # A short fragment is noise only if nothing else was heard after it. With words still being
        # recognised ("you can form" + interim "a hematoma."), it is real speech: send it.
        if _words(text) <= NOISE_MAX_WORDS and not self._interim and not re.search(r"[.?!,;:]", text):
            log.info("Dropped short fragment (likely a false start or noise): %r", text)
            self.dropped.append(text)
            self._text = ""
            self._restart_age(now)
            return []
        return self._flush()

    def reset(self) -> list[str]:
        """Send whatever is buffered (e.g. before pausing or at the end of a file)."""
        self._interim = ""
        return self._flush()

    # ---------- rules ----------

    def _take_complete_sentences(self) -> list[str]:
        """Rule 1: send every complete sentence now; keep the unfinished tail."""
        pieces = SENTENCE_SPLIT.split(self._text)
        if len(pieces) < 2:
            return []
        # Find the last piece boundary that ends a real sentence.
        cut = 0
        for i, piece in enumerate(pieces[:-1], 1):
            if is_complete_sentence(piece, self.dangling):
                cut = i
        if cut == 0:
            return []
        done = " ".join(pieces[:cut]).strip()
        self._text = " ".join(pieces[cut:]).strip()
        self._restart_age()
        return [done] if done else []

    def _at_pause(self) -> list[str]:
        """Rule 2: at a pause, send only if the text is a finished sentence or a clause."""
        text = self._text
        if not text:
            return []
        if is_complete_sentence(text, self.dangling):
            return self._flush()
        if is_clause_end(text, self.dangling) and _words(text) >= MIN_CLAUSE_WORDS:
            return self._flush()
        return []  # unfinished: wait for more (rule 3 handles a speaker who stops here)

    def _split_long(self) -> list[str]:
        """Rule 4: too long without a sentence end, so cut at the last comma, or everything."""
        words = self._text.split()
        for i in range(len(words) - 2, MIN_SPLIT_WORDS - 2, -1):
            if CLAUSE_END.search(words[i]) and _last_word(words[i]) not in self.dangling:
                return self._cut(words, i + 1)
        return self._flush()

    def _cut_if_old(self, now: float) -> list[str]:
        """Rule 5: the waiting text is too old while the speaker keeps talking: send what is safe."""
        if not self.max_age_s or not self._text or self.pending_age(now) < self.max_age_s:
            return []
        words = self._text.split()
        if len(words) < AGE_MIN_WORDS:
            return []
        # Prefer the last clause or sentence boundary.
        for i in range(len(words) - 1, AGE_MIN_WORDS - 2, -1):
            w = words[i]
            if (CLAUSE_END.search(w) or SENTENCE_END.search(w)) and _last_word(w) not in self.dangling:
                return self._cut(words, i + 1)
        # No punctuation: keep back the last word (it may be half of a term, "dura | mater") and
        # any trailing function words, so the next piece starts naturally.
        j = len(words) - 1
        while j > 0 and _last_word(words[j - 1]) in self.dangling:
            j -= 1
        if j < AGE_MIN_WORDS:
            return []
        return self._cut(words, j)

    def _cut(self, words: list[str], n: int) -> list[str]:
        done = " ".join(words[:n])
        self._text = " ".join(words[n:])
        self._restart_age()
        return [done] if done else []

    def _flush(self) -> list[str]:
        text = self._text.strip()
        self._text = ""
        self._restart_age()
        return [text] if text else []

    def _restart_age(self, now: float | None = None) -> None:
        # Whatever is left was heard after the part just sent; count its age from now.
        self._pending_since = (time.monotonic() if now is None else now) if self.preview() else 0.0
