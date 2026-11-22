"""Feedback from the live test (2026-11-21):
1. lower the delay when a speaker talks without stopping (target under 5 s);
2. no English term in brackets after the Vietnamese ("phẫu thuật thần kinh (neurosurgery)");
3. a Vietnamese → English mode, switchable from the control page.
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import v2t.pipeline as pipeline_mod
import v2t.segmenter as segmenter_mod
from v2t.config import Settings
from v2t.glossary import Term, glossary_prompt_block, load_glossary, load_keyterms, missing_terms
from v2t.hub import Hub
from v2t.segmenter import Segmenter
from v2t.translator import DemoTranslator, ParenFilter, TranslationResult, Usage, strip_source_terms

ROOT = Path(__file__).resolve().parent.parent

# Real case (2026-11-19 15:46, segment 8): 38 words with no pause, sent as one block ~15 s late.
RUN_ON = ("Immediately below the dura mater is the arachnoid mater now arachnoid is the high class term "
          "for spider and they call this layer the arachnoid mater because it kinda looks like little "
          "spider webs it is all these little fibers").split()


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _simulate(seg: Segmenter, words: list[str], monkeypatch, words_per_final: int = 4,
              s_per_word: float = 0.4) -> list[tuple[str, float]]:
    """A speaker who never pauses (2.5 words/s); Deepgram finalizes every few words.

    Returns (segment, seconds between its first word being spoken and the segment being sent).
    """
    clock = FakeClock()
    monkeypatch.setattr(segmenter_mod.time, "monotonic", clock)
    spoken_at: list[float] = []
    sent: list[tuple[str, float]] = []
    next_word = 0  # index of the first word not yet sent

    def record(segments):
        nonlocal next_word
        for s in segments:
            sent.append((s, clock.t - spoken_at[next_word]))
            next_word += len(s.split())

    final_from = 0
    for i, w in enumerate(words):
        clock.t += s_per_word
        spoken_at.append(clock.t)
        if (i + 1 - final_from) == words_per_final:
            record(seg.on_result(" ".join(words[final_from:i + 1]), True, False))
            final_from = i + 1
        else:
            record(seg.on_result(" ".join(words[final_from:i + 1]), False, False))
        record(seg.flush_if_stale())
    record(seg.reset())
    return sent


# ---------- 1. delay ----------

def test_run_on_speech_is_sent_within_the_delay_cap(monkeypatch):
    old = _simulate(Segmenter(max_words=20, hold_incomplete_s=2.0), RUN_ON, monkeypatch)
    new = _simulate(Segmenter(max_words=12, hold_incomplete_s=1.2, max_age_s=3.0), RUN_ON, monkeypatch)
    assert " ".join(s for s, _ in new) == " ".join(RUN_ON)  # nothing lost or repeated
    old_wait = max(w for _, w in old[:-1])
    new_wait = max(w for _, w in new[:-1])  # the last one is the end-of-talk flush
    assert old_wait > 7.0  # what the doctors saw: the screen far behind the speaker
    assert new_wait <= 4.5, new
    assert all(len(s.split()) >= 4 for s, _ in new[:-1])


def test_delay_cap_cuts_at_a_comma_and_never_after_a_function_word(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(segmenter_mod.time, "monotonic", clock)
    s = Segmenter(max_words=30, hold_incomplete_s=1.2, max_age_s=3.0)
    assert s.on_result("in the posterior fossa, we usually see the", True, False) == []
    clock.t += 3.1
    s._last_activity = clock.t  # still talking
    assert s.flush_if_stale() == ["in the posterior fossa,"]
    assert s.preview() == "we usually see the"

    s2 = Segmenter(max_words=30, hold_incomplete_s=1.2, max_age_s=3.0)
    s2.on_result("we open the dura mater and the", True, False)
    clock.t += 3.1
    s2._last_activity = clock.t
    # No comma: hold back the last word plus any function words before it ("and the").
    assert s2.flush_if_stale() == ["we open the dura mater"]
    assert s2.preview() == "and the"
    s3 = Segmenter(max_words=30, hold_incomplete_s=1.2, max_age_s=3.0)
    s3.on_result("then we open the dura mater carefully", True, False)
    clock.t += 3.1
    s3._last_activity = clock.t
    assert s3.flush_if_stale() == ["then we open the dura mater"]  # "carefully" may still continue


def test_speaker_who_stops_mid_sentence_is_still_sent_whole():
    s = Segmenter(hold_incomplete_s=1.2, max_age_s=3.0)
    s.on_result("And together, these three layers are known as", True, speech_final=True)
    t = s._last_final_at
    assert s.flush_if_stale(now=t + 1.0) == []
    assert s.flush_if_stale(now=t + 2.2) == ["And together, these three layers are known as"]


def test_short_phrase_followed_by_more_speech_is_not_dropped_as_noise():
    # Found while testing the shorter hold: "you can form" | (interim) "a hematoma." was lost.
    s = Segmenter(hold_incomplete_s=1.2)
    s.on_result("you can form", True, speech_final=False)
    s.on_result("a hematoma.", False, speech_final=False)
    s._last_activity = s._last_final_at
    assert s.flush_if_stale(now=s._last_final_at + 1.3) == ["you can form"]
    assert s.dropped == []


def test_env_defaults_are_the_faster_ones():
    st = Settings.from_env()
    assert st.max_segment_age_ms <= 3500 and st.max_segment_words <= 15 and st.hold_incomplete_ms <= 1500


# ---------- 2. no English term in brackets ----------

def test_english_terms_in_brackets_are_removed():
    assert strip_source_terms("Đây là phẫu thuật thần kinh (neurosurgery).", "en-vi") == \
        "Đây là phẫu thuật thần kinh."
    assert strip_source_terms("màng cứng (dura mater) và màng nhện (arachnoid mater), rồi", "en-vi") == \
        "màng cứng và màng nhện, rồi"
    assert strip_source_terms("chụp cộng hưởng từ (MRI) trước mổ", "en-vi") == "chụp cộng hưởng từ trước mổ"
    # Not a term: kept.
    assert strip_source_terms("khối u (5 mm) ở thùy trán", "en-vi") == "khối u (5 mm) ở thùy trán"
    assert strip_source_terms("bệnh nhân (đã mổ lần hai) hồi phục", "en-vi") == "bệnh nhân (đã mổ lần hai) hồi phục"
    # Vietnamese → English: Vietnamese in brackets goes, English in brackets stays.
    assert strip_source_terms("the dura mater (màng cứng) is tough", "vi-en") == "the dura mater is tough"
    assert strip_source_terms("a scan (MRI) first", "vi-en") == "a scan (MRI) first"


def test_streaming_filter_hides_the_bracket_while_it_arrives():
    f = ParenFilter("en-vi")
    chunks = ["Phẫu thuật thần kinh ", "(neuro", "surgery) là ", "một chuyên ngành (5 năm", ") học."]
    shown = "".join(f.feed(c) for c in chunks) + f.flush()
    assert shown == "Phẫu thuật thần kinh là một chuyên ngành (5 năm) học."
    f2 = ParenFilter("en-vi")
    assert f2.feed("không đóng (ngoặc") == "không đóng"
    assert f2.flush() == " (ngoặc"  # never lose text


def test_translator_history_does_not_teach_the_model_brackets():
    tr = DemoTranslator([Term(("aneurysm",), ("túi phình",))])

    async def go():
        async def on_delta(_):
            pass
        return await tr.translate("We repair the aneurysm.", on_delta)

    result = asyncio.run(go())
    assert "(" not in result.vietnamese
    assert "(" not in tr._histories["en-vi"][-1][1]


# ---------- 3. Vietnamese → English ----------

def test_glossary_works_in_both_directions():
    terms = [Term(("aneurysm", "aneurysms"), ("phình mạch", "túi phình")), Term(("dura mater",), ("màng cứng",))]
    block = glossary_prompt_block(terms, "vi-en")
    assert "- phình mạch / túi phình → aneurysm (also acceptable: aneurysms)" in block
    vi = "Chúng tôi xử lý túi phình dưới màng cứng."
    assert missing_terms(vi, "We treat the aneurysm under the dura mater.", terms, "vi-en") == []
    assert [t.main_en for t in missing_terms(vi, "We treat the bulge under the dura.", terms, "vi-en")] == \
        ["aneurysm", "dura mater"]


def test_vietnamese_key_terms_come_from_the_glossary():
    terms = load_glossary(ROOT / "config" / "glossary.csv")
    vi = load_keyterms(ROOT / "config" / "keyterms.txt", terms, "vi")
    assert "vùng sinh động kinh" in vi
    en = load_keyterms(ROOT / "config" / "keyterms.txt", terms, "en")
    assert "vùng sinh động kinh" not in en and "stereoelectroencephalography" in en


def test_vietnamese_segmenter_waits_after_a_vietnamese_function_word():
    s = Segmenter(lang="vi")
    assert s.on_result("Bệnh nhân được chẩn đoán u màng não và", True, speech_final=True) == []
    assert s.on_result("được mổ ngay trong ngày.", True, speech_final=True) == [
        "Bệnh nhân được chẩn đoán u màng não và được mổ ngay trong ngày."]


def test_prompt_and_context_follow_the_direction():
    tr = DemoTranslator([Term(("aneurysm",), ("túi phình",))])
    tr._histories["en-vi"].append(("Hello.", "Xin chào."))
    msg = tr._user_message("Xin chào các bạn.", "vi-en")
    assert "into English" in msg and "Xin chào." not in msg  # the English-speaker context is not mixed in
    tr._histories["vi-en"].append(("Cảm ơn.", "Thank you."))
    assert "VI: Cảm ơn.\nEN: Thank you." in tr._user_message("Tiếp theo.", "vi-en")
    assert "into Vietnamese" in tr._user_message("Next.", "en-vi")


class _StubTranslator:
    model, effort, mode = "stub", "-", "en-vi"

    def __init__(self, calls):
        self.calls = calls
        self.usage = Usage()

    async def translate(self, segment, on_delta, draft=False, mode=None):
        self.calls.append((segment, mode))
        await on_delta(segment.upper())
        return TranslationResult(segment.upper(), model="stub", latency_ms=1)

    def set_glossary(self, terms):
        pass


def test_mode_switch_with_deepgram_for_both_languages(tmp_path, monkeypatch):
    """VI_ASR=deepgram: one Deepgram stream that reconnects in Vietnamese."""
    calls = []
    monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: _StubTranslator(calls))

    async def scenario():
        settings = Settings.from_env()
        settings.deepgram_api_key = "k"
        settings.transcripts_dir = tmp_path / "t"
        settings.live_draft = False
        settings.mode = "en-vi"
        settings.vi_asr = "deepgram"
        hub = Hub()
        p = pipeline_mod.Pipeline(settings, hub, source=SimpleNamespace(sample_rate=16000, channels=1))
        assert p.asr.model == settings.deepgram_model and p.asr.language == "en"
        worker = asyncio.create_task(p._translate_worker())
        await p._on_asr_message({"type": "Results", "is_final": True, "speech_final": False,
                                 "channel": {"alternatives": [{"transcript": "and the last point is"}]}})
        await p.set_mode("vi-en")
        await p._on_asr_message({"type": "Results", "is_final": True, "speech_final": True,
                                 "channel": {"alternatives": [{"transcript": "Xin cảm ơn các bạn."}]}})
        for _ in range(50):
            if len(calls) == 2 and not p._busy:
                break
            await asyncio.sleep(0.02)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        p.writer.close()
        return p, hub

    p, hub = asyncio.run(scenario())
    assert calls == [("and the last point is", "en-vi"), ("Xin cảm ơn các bạn.", "vi-en")]
    assert p.asr.model == "nova-3" and p.asr.language == "vi"
    assert p.asr.keyterms == []  # key terms make Nova-3 Vietnamese drop most speech
    assert [s["mode"] for s in hub._segments.values()] == ["en-vi", "vi-en"]
    assert p.status()["mode"] == "vi-en"


def test_mode_switch_to_gpt_transcribe_for_vietnamese(tmp_path, monkeypatch):
    """Default VI_ASR=openai: English stays on Deepgram, Vietnamese goes to gpt-transcribe pieces,
    and each piece is translated at once (no waiting for more words)."""
    calls = []
    monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: _StubTranslator(calls))

    async def scenario():
        settings = Settings.from_env()
        settings.deepgram_api_key = "k"
        settings.openai_api_key = "o"
        settings.vi_asr = "openai"
        settings.transcripts_dir = tmp_path / "t"
        settings.live_draft = False
        settings.mode = "en-vi"
        hub = Hub()
        p = pipeline_mod.Pipeline(settings, hub, source=SimpleNamespace(sample_rate=44100, channels=1))
        deepgram, chunked = p._asrs["en"], p._asrs["vi"]
        assert p.asr is deepgram and chunked.model == "gpt-transcribe"
        assert "vùng sinh động kinh" in chunked.keyterms  # Vietnamese glossary terms go into its prompt
        worker = asyncio.create_task(p._translate_worker())
        await p.set_mode("vi-en")
        assert p.asr is chunked and not deepgram._active.is_set()  # Deepgram paused: no audio billed
        # Unfinished Vietnamese text from a piece: translated right away, not held back.
        await chunked._on_message({"type": "Results", "is_final": True, "speech_final": True,
                                   "chunk_final": True,
                                   "channel": {"alternatives": [{"transcript": "chẩn đoán nhồi máu não ác tính do"}]}})
        # A late Deepgram result after the switch is ignored.
        await deepgram._on_message({"type": "Results", "is_final": True, "speech_final": True,
                                    "channel": {"alternatives": [{"transcript": "stray English words"}]}})
        for _ in range(50):
            if calls and not p._busy:
                break
            await asyncio.sleep(0.02)
        await p.set_mode("en-vi")
        assert p.asr is deepgram and deepgram._active.is_set() and not chunked._active
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        p.writer.close()
        return p

    p = asyncio.run(scenario())
    assert calls == [("chẩn đoán nhồi máu não ác tính do", "vi-en")]


def test_stray_cjk_characters_are_removed_and_stuck_requests_time_out(monkeypatch):
    import v2t.translator as tr_mod

    class Junk(DemoTranslator):
        async def _translate_raw(self, segment, on_delta, draft, mode):
            await on_delta("It was found that this patient had a 马会")
            return TranslationResult("It was found that this patient had a 马会", model="x")

    class Stuck(DemoTranslator):
        async def _translate_raw(self, segment, on_delta, draft, mode):
            await asyncio.sleep(60)

    shown = []

    async def on_delta(t):
        shown.append(t)

    r = asyncio.run(Junk([]).translate("x", on_delta, mode="vi-en"))
    assert r.vietnamese == "It was found that this patient had a" and "马" not in "".join(shown)

    monkeypatch.setattr(tr_mod, "TRANSLATE_TIMEOUT_S", 0.2)
    r = asyncio.run(Stuck([]).translate("x", on_delta, mode="vi-en"))
    assert r.error and "timed out" in r.error and not r.vietnamese


def test_live_delay_is_measured_from_when_the_piece_was_spoken(tmp_path, monkeypatch):
    import json
    import time as _time

    calls = []
    monkeypatch.setattr(pipeline_mod, "make_translator", lambda settings, terms: _StubTranslator(calls))

    async def scenario():
        settings = Settings.from_env()
        settings.deepgram_api_key, settings.openai_api_key, settings.vi_asr = "k", "o", "openai"
        settings.transcripts_dir = tmp_path / "t"
        settings.live_draft = False
        settings.mode = "vi-en"
        p = pipeline_mod.Pipeline(settings, Hub(), source=SimpleNamespace(sample_rate=16000, channels=1))
        worker = asyncio.create_task(p._translate_worker())
        await p._on_asr_message({"type": "Results", "is_final": True, "speech_final": True, "chunk_final": True,
                                 "spoken_at": _time.monotonic() - 3.0,
                                 "channel": {"alternatives": [{"transcript": "Bệnh nhân nam 73 tuổi."}]}})
        for _ in range(50):
            if calls and not p._busy:
                break
            await asyncio.sleep(0.02)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        p.writer.close()
        return p

    p = asyncio.run(scenario())
    assert 3000 <= p.status()["avg_delay_ms"] < 4000
    record = json.loads(p.writer.jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    assert 3000 <= record["delay_ms"] < 4000


def test_only_latin_and_greek_letters_survive():
    import unicodedata

    from v2t.translator import remove_foreign_script

    vi = "Bệnh nhân nhồi máu não ác tính, đồng tử 4 mm, nhiệt độ 37,5°C, liều 5 µg."
    assert remove_foreign_script(vi) == vi
    assert remove_foreign_script(unicodedata.normalize("NFD", vi)) == unicodedata.normalize("NFD", vi)
    assert remove_foreign_script("TNF-α and β-blockers") == "TNF-α and β-blockers"
    assert remove_foreign_script("So that we know when it begins, કમ") == "So that we know when it begins, "
    assert remove_foreign_script("had a 马会 lesion") == "had a  lesion"


def test_remove_foreign_script_drops_unassigned_code_points():
    from v2t.translator import remove_foreign_script

    # Seen live: garbage code points rendered as boxes at the end of a line.
    assert remove_foreign_script("kéo da ra khỏi \U0005ffff") == "kéo da ra khỏi "
    assert remove_foreign_script("Vì vậy, não\U0004e7ff") == "Vì vậy, não"
    assert remove_foreign_script("private\ue000use") == "privateuse"


def test_transcript_txt_is_in_phrase_order(tmp_path):
    from v2t.hub import TXT_REORDER_WINDOW, TranscriptWriter

    w = TranscriptWriter(tmp_path)
    w.write(1, "one", "một", [], "m", 1, mode="en-vi")
    w.write(3, "three", "ba", [], "m", 1, mode="en-vi")  # finished before phrase 2
    assert "three" not in w.txt_path.read_text(encoding="utf-8")
    w.write(2, "two", "hai", [], "m", 1, mode="en-vi")
    text = w.txt_path.read_text(encoding="utf-8")
    assert text.index("one") < text.index("two") < text.index("three")

    # A phrase that never comes back does not hold up the file for long.
    for i in range(5, 5 + TXT_REORDER_WINDOW):
        w.write(i, f"p{i}", "x", [], "m", 1, mode="en-vi")
    assert "p5" in w.txt_path.read_text(encoding="utf-8")
    w.write(4, "late", "trễ", [], "m", 1, mode="en-vi")  # very late: still written
    w.write(100, "last", "cuối", [], "m", 1, mode="en-vi")
    w.close()
    text = w.txt_path.read_text(encoding="utf-8")
    assert "late" in text and "last" in text
    lines = [l for l in w.jsonl_path.read_text(encoding="utf-8").splitlines() if l]
    assert len(lines) == 4 + TXT_REORDER_WINDOW + 1
