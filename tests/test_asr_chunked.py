"""Vietnamese speech recognition by pieces cut at pauses (gpt-transcribe)."""

import array
import asyncio
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx2 as httpx  # noqa: E402

from v2t.asr_chunked import (RATE, ChunkedTranscriber, Splitter, is_hallucination,  # noqa: E402
                             to_mono_16k)


def tone(seconds, amp=8000, freq=220):
    return array.array("h", (int(amp * math.sin(2 * math.pi * freq * i / RATE)) for i in range(int(seconds * RATE))))


def quiet(seconds, amp=60):
    return array.array("h", ((amp if i % 2 else -amp) for i in range(int(seconds * RATE))))


def feed_all(sp, parts):
    pieces = []
    for part in parts:
        for i in range(0, len(part), 1600):  # 100 ms chunks, like the audio source
            pieces += sp.feed(part[i:i + 1600])
    return pieces


def test_pieces_are_cut_at_pauses_not_mid_word():
    sp = Splitter(max_piece_s=6.0)
    pieces = feed_all(sp, [quiet(1.0), tone(1.8), quiet(0.45), tone(1.0), quiet(1.0)])
    assert len(pieces) == 2
    (a, a_start, a_end), (b, b_start, b_end) = pieces
    assert a_start < 1.0 < a_end <= 3.3  # starts just before the speech, ends in the pause
    assert 2.8 <= b_start < 3.3 and b_end <= 5.3
    assert len(a) / RATE == a_end - a_start or abs(len(a) / RATE - (a_end - a_start)) < 0.05


def test_short_pause_does_not_cut_a_short_piece():
    # A 0.4 s breath after 1 s of speech: keep going (more context = better words).
    sp = Splitter(max_piece_s=6.0)
    pieces = feed_all(sp, [quiet(0.5), tone(1.0), quiet(0.4), tone(1.0), quiet(1.0)])
    assert len(pieces) == 1


def test_long_speech_is_cut_at_its_quietest_moment():
    sp = Splitter(max_piece_s=4.0)
    speech = tone(2.6)
    speech.extend(tone(0.12, amp=900))  # a short dip between words, too short to count as a pause
    speech.extend(tone(3.0))
    pieces = feed_all(sp, [quiet(0.5), speech])
    assert pieces, "a piece must be sent at the 4 s limit"
    _, start, end = pieces[0]
    assert 2.9 <= end <= 3.3, (start, end)  # cut inside the dip, not at exactly 4 s


def test_long_unbroken_speech_is_never_lost():
    # 20 s without a single pause: every second of it must be sent.
    sp = Splitter(max_piece_s=6.0)
    pieces = feed_all(sp, [quiet(0.5), tone(20.0)]) + sp.flush()
    sent = sum(len(p) for p, _, _ in pieces) / RATE
    assert sent >= 19.5 and all(e - s <= 6.01 for _, s, e in pieces)


def test_silence_and_noise_are_never_sent():
    sp = Splitter()
    assert feed_all(sp, [quiet(5.0)]) == []
    assert feed_all(sp, [tone(0.1), quiet(2.0)]) == []  # a click is not speech
    assert sp.flush() == []


def test_audio_is_converted_to_16k_mono():
    stereo_44k = array.array("h", [1000, 3000] * 44100)
    out = to_mono_16k(stereo_44k.tobytes(), 44100, 2)
    assert len(out) == 16000 and out[0] == 2000


def test_invented_text_is_recognised():
    assert is_hallucination("Hãy subscribe cho kênh Ghiền Mì Gõ để không bỏ lỡ")
    assert not is_hallucination("Bệnh nhân nam 73 tuổi vào viện vì hôn mê")


def test_transcriber_sends_pieces_in_order_with_context():
    seen = []

    def handler(request):
        body = request.content.decode("latin-1")
        seen.append(body)
        n = len(seen)
        return httpx.Response(200, json={"text": f"đoạn {n}" if n != 2 else "Hãy subscribe cho kênh"})

    messages = []

    async def on_message(m):
        messages.append(m)

    async def on_state(*_):
        pass

    async def scenario():
        t = ChunkedTranscriber("k", model="gpt-transcribe", language="vi", sample_rate=16000, channels=1,
                               keyterms=["nhồi máu não"], topic="Bài giảng.", max_piece_s=6.0,
                               on_message=on_message, on_state=on_state)
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        worker = asyncio.create_task(t._worker(client))
        for part in (quiet(0.5), tone(2.2), quiet(1.0), tone(2.2), quiet(1.0), tone(2.2), quiet(1.0)):
            t.send_audio(part.tobytes())
            await asyncio.sleep(0.05)
        for _ in range(50):
            if len(seen) == 3 and t._queue.empty():
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.05)
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        await client.aclose()
        return t

    t = asyncio.run(scenario())
    texts = [m["channel"]["alternatives"][0]["transcript"] for m in messages]
    assert texts == ["đoạn 1", "đoạn 3"]  # the invented "subscribe" line is dropped
    assert all(m["chunk_final"] and m["is_final"] for m in messages)
    assert "gpt-transcribe" in seen[0] and "nhồi máu não" in seen[0].encode("latin-1").decode("utf-8", "replace")
    assert "đoạn 1" in seen[1].encode("latin-1").decode("utf-8", "replace")  # previous text as context
    assert t.audio_seconds > 6 and t.skipped == 1
    assert json.dumps(messages[0])  # serialisable like a Deepgram message
