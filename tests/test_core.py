import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from v2t.asr_deepgram import DeepgramStreamer
from v2t.glossary import Term, load_glossary, load_keyterms, missing_terms, terms_in
from v2t.segmenter import Segmenter
from v2t.translator import Usage, build_request_options, final_text

ROOT = Path(__file__).resolve().parent.parent


# ---------- segmenter ----------

def test_complete_sentence_is_sent_at_pause():
    s = Segmenter(max_words=28)
    assert s.on_result("Neurosurgery is", is_final=False, speech_final=False) == []
    assert s.preview() == "Neurosurgery is"
    assert s.on_result("Neurosurgery is the specialty", is_final=True, speech_final=False) == []
    out = s.on_result("of the nervous system.", is_final=True, speech_final=True)
    assert out == ["Neurosurgery is the specialty of the nervous system."]
    assert s.preview() == ""


# The next tests replay real cuts from a live session with AirPods (2026-11-19).

def test_pause_mid_sentence_does_not_cut():
    s = Segmenter()
    assert s.on_result("Neurosurgery is a medical", True, speech_final=True) == []
    assert s.on_result("specialty focused on diagnosing and surgically treating problems in the nervous system.",
                       True, speech_final=True) == [
        "Neurosurgery is a medical specialty focused on diagnosing and surgically treating problems "
        "in the nervous system."
    ]


def test_dangling_word_is_not_an_end_even_with_a_period():
    s = Segmenter()
    assert s.on_result("Specifically, the brain, spinal cord, and the", True, speech_final=True) == []
    assert s.on_result("Neurosurgery is a medical.", True, speech_final=False) == []  # still unfinished
    s2 = Segmenter()
    assert s2.on_result("the brain, spinal cord, and the.", True, speech_final=True) == []


def test_sentences_are_sent_without_waiting_for_a_pause():
    s = Segmenter(max_words=60)
    out = s.on_result("focuses on the nervous system, specifically the brain, spinal cord and peripheral nerves. "
                      "The network of wiring carries", True, speech_final=False)
    assert out == ["focuses on the nervous system, specifically the brain, spinal cord and peripheral nerves."]
    assert s.preview() == "The network of wiring carries"


def test_short_noise_is_dropped_but_real_unfinished_text_is_sent_after_hold():
    s = Segmenter(hold_incomplete_s=2.0)
    s.on_result("For m w", True, speech_final=True)
    assert s.flush_if_stale(now=s._last_final_at + 1.0) == []
    assert s.flush_if_stale(now=s._last_final_at + 2.1) == []
    assert s.dropped == ["For m w"]
    s.on_result("While many people think that neurosurgeons only operate on the brain", True, speech_final=True)
    assert s.flush_if_stale(now=s._last_final_at + 2.1) == [
        "While many people think that neurosurgeons only operate on the brain"
    ]


def test_long_run_on_is_split_at_last_comma():
    s = Segmenter(max_words=20)
    out = s.on_result("While many people think neurosurgeons only operate on the brain, a huge part of the "
                      "daily work actually involves the spine such as", True, speech_final=False)
    assert out == ["While many people think neurosurgeons only operate on the brain,"]
    assert s.preview().startswith("a huge part")


def test_long_clause_is_sent_at_pause_short_one_waits():
    s = Segmenter()
    assert s.on_result("When it ruptures,", True, speech_final=True) == []
    s2 = Segmenter()
    assert s2.on_result("of the daily work actually involves the spine such as fixing a herniated disc,",
                        True, speech_final=True) == [
        "of the daily work actually involves the spine such as fixing a herniated disc,"]


def test_word_limit_without_commas_flushes_everything():
    s = Segmenter(max_words=5)
    assert s.on_result("one two three", True, False) == []
    assert s.on_result("four five six", True, False) == ["one two three four five six"]


def test_utterance_end_and_reset():
    s = Segmenter()
    s.on_result("Repair aneurysms.", True, False)
    assert s.on_utterance_end() == ["Repair aneurysms."]
    s.on_result("repair the", True, False)
    assert s.on_utterance_end() == []  # unfinished: keep waiting
    assert s.reset() == ["repair the"]  # pause button / end of file sends everything


# ---------- glossary ----------

def test_load_glossary_and_keyterms():
    terms = load_glossary(ROOT / "config" / "glossary.csv")
    assert any(t.main_en == "herniated disc" and t.main_vi == "thoát vị đĩa đệm" for t in terms)
    keyterms = load_keyterms(ROOT / "config" / "keyterms.txt", terms)
    assert "stereoelectroencephalography" in keyterms and "Olivier Aron" in keyterms
    assert len({k.casefold() for k in keyterms}) == len(keyterms)


def test_keyterms_take_every_main_form_before_spelling_variants(tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("Dr Name\n", encoding="utf-8")
    terms = [Term(("localisation", "localization", "localising"), ("định khu",)),
             Term(("semiology",), ("triệu chứng học",))]
    assert load_keyterms(extra, terms) == ["Dr Name", "localisation", "semiology", "localization", "localising"]
    assert load_keyterms(extra, terms, "vi") == ["định khu", "triệu chứng học", "Dr Name"]


def test_glossary_check():
    terms = [Term(("aneurysm", "aneurysms"), ("phình mạch", "túi phình")), Term(("spine",), ("cột sống",))]
    en = "We repair aneurysms in the spinal cord."
    assert [t.main_en for t in terms_in(en, terms)] == ["aneurysm"]  # "spinal" is not "spine"
    assert missing_terms(en, "Chúng tôi sửa các túi phình.", terms) == []
    assert [t.main_en for t in missing_terms(en, "Chúng tôi sửa mạch máu.", terms)] == ["aneurysm"]


# ---------- translator options ----------

def test_request_options_per_model():
    sonnet = build_request_options("claude-sonnet-5-5", "low")
    assert sonnet["thinking"] == {"type": "between_tools"}
    assert sonnet["fallbacks"] == "default" and sonnet["betas"]
    haiku = build_request_options("claude-haiku-5-5", "low")
    assert haiku["thinking"] == {"type": "disabled"} and "fallbacks" not in haiku
    assert haiku["output_config"] == {"effort": "low"}


def test_final_text_keeps_only_fallback_model_part():
    msg = SimpleNamespace(content=[
        SimpleNamespace(type="text", text="partial from first model"),
        SimpleNamespace(type="fallback"),
        SimpleNamespace(type="text", text="Bản dịch"),
    ])
    assert final_text(msg) == "Bản dịch"


def test_usage_cost():
    u = Usage()
    u.add("claude-sonnet-5-5", SimpleNamespace(input_tokens=1_000_000, output_tokens=0,
                                               cache_read_input_tokens=0, cache_creation_input_tokens=0))
    assert round(u.cost_usd, 2) == 2.00


# ---------- deepgram URL ----------

def test_deepgram_url_repeats_keyterms():
    async def noop(*_):
        pass

    dg = DeepgramStreamer("k", model="nova-3-medical", language="en", sample_rate=48000, channels=1,
                          keyterms=["herniated disc", "craniotomy"], endpointing_ms=400,
                          utterance_end_ms=1000, on_message=noop, on_state=noop)
    url = dg.url()
    assert "model=nova-3-medical" in url and "sample_rate=48000" in url
    assert "keyterm=herniated+disc" in url and "keyterm=craniotomy" in url


# ---------- 5-minute demo script ----------

def test_demo_script_passes_glossary_check_and_lasts_about_5_minutes():
    from v2t.demo import demo_duration_s
    from v2t.demo_script import DEMO_SCRIPT

    terms = load_glossary(ROOT / "config" / "glossary.csv")
    flagged = {en: [t.main_en for t in missing_terms(en, vi, terms)] for en, vi in DEMO_SCRIPT}
    assert {en: f for en, f in flagged.items() if f} == {}
    assert 270 <= demo_duration_s() <= 330


def test_still_talking_is_not_cut_and_dangling_waits_longer():
    # From the AudioDich comparison run (2026-11-19): "...we're gonna pass" | "through several layers."
    s = Segmenter(hold_incomplete_s=2.0)
    s.on_result("As we enter the skull and go towards the brain, we're gonna pass", True, speech_final=True)
    t0 = s._last_final_at
    s._last_activity = t0 + 1.5  # interim "through several" arrived: the speaker is still talking
    s._interim = "through several"
    assert s.flush_if_stale(now=t0 + 2.5) == []
    assert s.on_result("through several layers.", True, speech_final=True) == [
        "As we enter the skull and go towards the brain, we're gonna pass through several layers."]

    s2 = Segmenter(hold_incomplete_s=2.0)
    s2.on_result("And together, these three layers are known as", True, speech_final=True)
    t = s2._last_final_at
    assert s2.flush_if_stale(now=t + 2.5) == []  # ends with "as": wait longer
    assert s2.flush_if_stale(now=t + 3.6) == ["And together, these three layers are known as"]


def test_long_sentence_streams_by_clause_without_a_pause():
    # Real case (2026-11-19 15:46, segment 8): a 38-word sentence arrived as one block.
    s = Segmenter(max_words=20)
    assert s.on_result("Now arachnoid is the high class term for a spider,", True, speech_final=False) == [
        "Now arachnoid is the high class term for a spider,"]
    assert s.on_result("and they call this layer", True, speech_final=False) == []  # short: wait


def test_term_inside_a_longer_term_is_not_flagged_on_its_own():
    terms = [Term(("seizure", "seizures"), ("cơn động kinh", "co giật")),
             Term(("seizure onset zone",), ("vùng khởi phát cơn",)),
             Term(("epilepsy",), ("động kinh",)),
             Term(("epileptogenic zone",), ("vùng sinh động kinh",))]
    assert missing_terms("Thermocoagulation of the seizure onset zone.", "Đốt nhiệt vùng khởi phát cơn.", terms) == []
    # Said on its own as well: still checked.
    assert [t.main_en for t in missing_terms("Seizures came from the seizure onset zone.",
                                             "Các cơn xuất phát từ vùng khởi phát cơn.", terms)] == ["seizure"]
    assert missing_terms("xác định vùng sinh động kinh", "to identify the epileptogenic zone", terms, "vi-en") == []
