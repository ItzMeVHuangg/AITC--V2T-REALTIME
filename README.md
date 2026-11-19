# V2T-REALTIME

Real-time **English speech → Vietnamese text** for medical meetings. Doctors read the Vietnamese translation live on a projector or on their phones, with the English original under each line.

```
Audio input ──► Deepgram Nova-3 Medical ──► phrase segmenter ──► Claude (glossary + context) ──► display page
 (device/WAV)    streaming, ~100 key terms    pause / sentence      streamed word by word            (WebSocket)
                                                                                                    + transcript files
```

**Services chosen (balance of accuracy, speed and cost):**

| Step | Service | Why |
|---|---|---|
| Speech recognition | **Deepgram Nova-3 Medical** | Medical model, very low delay, key-term boosting, ~$0.46/hour |
| Translation | **Claude Sonnet 5.5** (switchable to Haiku 5.5) | Natural Vietnamese, follows the glossary, fixes misheard terms. Thinking is off and effort is low for speed |

Expected delay is about 1.5–3 s after each phrase. Expected cost is about **$1–1.50 (~26,000–40,000 VND) per meeting hour** with Sonnet 5.5, or less with Haiku 5.5.

---

## 1. Setup (one time)

Requires Python 3.10+ on Windows, macOS or Linux. No GPU is needed.

```powershell
cd V2T-REALTIME
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Open `.env` and fill in:

- `DEEPGRAM_API_KEY`: create one at console.deepgram.com. New accounts usually get free trial credit.
- A translator, either one:
  - **Free testing with Google Gemini:** set `TRANSLATOR=gemini` and `GEMINI_API_KEY` (from aistudio.google.com → Get API key). The default model is `gemini-3.5-flash-lite`. Free-tier limits apply; see the rate-limit page in AI Studio.
  - **Claude (recommended for the meeting):** set `TRANSLATOR=claude` and `ANTHROPIC_API_KEY` (console.anthropic.com, then add a small prepaid credit).

**Set spending limits** in the dashboards so a bug can't use up the budget.

To compare the two translators, run the same `talk.wav --measure` once with each `TRANSLATOR` value and compare the two reports.

## 2. Try it without API keys

```powershell
python run.py --demo
```

Open http://localhost:8000 for the display page and http://localhost:8000/control for the control page.

Demo mode replays a **scripted 5-minute neurosurgery talk** ([v2t/demo_script.py](v2t/demo_script.py)) at lecture pace, with **Vietnamese translations prepared in advance**. It needs no keys, no internet and no audio, and the display shows a **DEMO** badge.

**Showing it to doctors:**
1. Run `python run.py --demo` and open the display page full-screen (F11) on the projector. Doctors can also scan the QR code from the control page.
2. Say clearly that this is a **demo of the interface with prepared translations**. The real system translates live with Claude.
3. Use **Pause / Resume** on the control page to stop and explain. The talk restarts by itself 10 seconds after it ends.
4. Ask them about readability (font size, English under Vietnamese, speed) and the wording of the medical terms. Use their feedback to improve the glossary.

Have a Vietnamese doctor check the prepared translations before the demo. Edit them in `demo_script.py`.

## 3. Test the translation

```powershell
python run.py --translate "This allows surgeons to repair aneurysms with neuronavigation."
```

This prints the Vietnamese output, the delay (first word and total), token usage and the glossary check.

## 3b. Measure the real result in 5 minutes (real APIs)

This needs both API keys and costs about **$0.10–0.15 (~3,000–4,000 VND)** for 5 minutes: Deepgram ≈ $0.04, which is usually covered by the free trial credit, plus Claude Sonnet 5.5 ≈ $0.08.

```powershell
python run.py --print-script > reading_script.txt   # 1. the 5-minute talk to read aloud
python run.py --list-devices                          #    find the microphone number
python run.py --record talk.wav --device 1            # 2. someone reads it aloud; Ctrl+C to stop
python run.py --wav talk.wav --measure                # 3. real Deepgram + Claude, then a report
```

While step 3 runs, open http://localhost:8000 to watch the live display. When the recording ends, the app collects the last results, stops by itself and prints a summary:

```
Speech recognition:        96.8% word accuracy (WER 3.2%)
Medical terms recognised:  27 / 28   missed: ...
Vietnamese appears after:  0.9 s median, 1.4 s p90 (after the phrase is recognised)
Glossary warnings:         1    errors: 0
Cost of this run:          $0.118 ≈ 3,068 VND   (≈ $1.42/hour)
```

*(These numbers are only an example of the format. Your run gives the real values.)*

The full report is saved as `transcripts/session_<time>_report.md` and contains:

- **Accuracy:** word error rate of speech recognition against the script, with the script's numbers ("forty-five") matched to digits ("45").
- **Medical terms:** which glossary and key terms were recognised or missed. Add missed ones to `keyterms.txt` and measure again.
- **Delay:** median and p90 time until the Vietnamese starts appearing, total translation time and the longest queue wait.
- **Cost:** this run, projected per hour and for a 7-hour meeting, plus the prompt-cache hit rate.
- **Review table for doctors:** each live segment (English as recognised, Vietnamese) with a 1–5 rating column, followed by the script's prepared translations for comparison.

To compare **Claude Sonnet 5.5 and Claude Haiku 5.5**, run step 3 twice with `CLAUDE_MODEL` changed in `.env`. Use the same `talk.wav` both times, so the only difference is the model.

To measure a **real recorded talk** instead of the script (no accuracy score, everything else included), convert it to WAV and run `python run.py --wav talk.wav --measure --no-reference`. If you have a correct transcript of it, use `--reference transcript.txt` instead.

To rebuild a report later: `python run.py --report transcripts/session_<time>.jsonl --reference demo`.

## 4. Run it

```powershell
python run.py --list-devices      # find your audio input number
python run.py --device 3          # live, from input device #3
python run.py                     # live, from the default input device
python run.py --wav talk.wav      # rehearsal: play a WAV file as if it were live
```

When it starts, the console prints:

- **Display page for doctors:** `http://<this-computer-ip>:8000/`. Open it on the projector, or scan the QR code on the control page with a phone on the same Wi-Fi.
- **Control page:** `http://localhost:8000/control`. It only works on this computer.

### Choosing the audio input (software only)

| Meeting type | Input to choose |
|---|---|
| Online (Zoom/Teams/Meet) | The computer's own sound: **Stereo Mix** (enable it in Windows Sound settings → Recording), or a virtual audio cable such as **VB-CABLE** (set the meeting app's speaker output to it and choose "CABLE Output" here) |
| In person | Whatever audio feed the organizers provide to this computer (ask them for the cleanest feed) |

Check the **level meter** on the control page. It should move when the speaker talks.

### Rehearsal with a recorded talk

Only 16-bit PCM WAV files are accepted. Convert other formats with ffmpeg:

```powershell
ffmpeg -i talk.mp4 -ac 1 -ar 16000 -sample_fmt s16 talk.wav
python run.py --wav talk.wav
```

## 5. Glossary and key terms

| File | What it does |
|---|---|
| [config/glossary.csv](config/glossary.csv) | English → Vietnamese terms the translator must use. Use `|` for alternatives. **Have a Vietnamese doctor review it.** |
| [config/keyterms.txt](config/keyterms.txt) | Extra English words to boost in speech recognition, such as names, drugs, devices and rare procedures. Glossary terms are boosted automatically |

Between sessions, update the files from the next speaker's slides and press **Reload glossary & key terms** on the control page. No restart is needed. Deepgram allows about 500 tokens of key terms, so the app keeps the first ones that fit and logs a warning for the rest.

After each translation the app checks that every glossary term spoken in English appears in Vietnamese. If one is missing, the line shows **⚠ Kiểm tra thuật ngữ** and the control page counts it.

## 6. Meeting-day checklist (6+ hours)

- [ ] Computer: set sleep to "Never", pause Windows Update for the day, close other apps.
- [ ] Start `python run.py --device N` about 15 minutes early and check that the level meter moves.
- [ ] Open the display page on the projector and test the QR code with a phone.
- [ ] Press **Pause** during breaks and lunch, since speech recognition is billed per audio minute. Press **Resume** when the next session starts.
- [ ] Reload key terms between sessions if the speaker changes.
- [ ] Check the cost on the control page at lunch.
- [ ] Keep the Microsoft Translator app ready as a fallback.

### What happens if something fails

| Problem | What the app does |
|---|---|
| Internet blip or Deepgram disconnect | Buffers up to ~60 s of audio and reconnects automatically. The display shows "Đang kết nối lại…" |
| Long silence | Sends keep-alive messages so the stream stays open |
| Translation falls behind | Merges waiting phrases into one request to catch up |
| Claude API error | Retries automatically. If it still fails, the line keeps the English and shows the error |
| Display page loses connection | Reconnects by itself and reloads the last 40 segments |
| App crash | Transcripts are already saved. Run the same command again |

## 7. Transcripts

Every segment is saved immediately to `transcripts/session_<date>_<time>.txt` (readable) and `.jsonl` (with timing and checks). Keep them for review and to improve the glossary, and follow your organization's rules for patient information.

## 8. Tuning (in `.env`)

| Setting | Default | Effect |
|---|---|---|
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | `claude-haiku-5-5` is faster and about 10× cheaper, with slightly less natural Vietnamese. Compare both in rehearsal |
| `ENDPOINTING_MS` | `400` | Silence that ends a phrase. Lower is faster with shorter phrases; higher gives more complete phrases and better translation |
| `MAX_SEGMENT_WORDS` | `28` | Forces a translation when a speaker talks without pausing |
| `CONTEXT_SEGMENTS` | `3` | Previous segments sent as context. Keeps request size, and so cost and speed, constant all day |
| `DEEPGRAM_MODEL` | `nova-3-medical` | Change to `nova-3` if the medical model is unavailable on your account |
| `SHOW_ENGLISH` | `true` | `false` shows Vietnamese only. Can also be switched live with the **English: on/off** button on the control page, for every open display |
| `LIVE_DRAFT` / `DRAFT_INTERVAL_MS` | `true` / `1200` | Provisional translation while the speaker is still talking; see `.env.example` |
| `HOLD_INCOMPLETE_MS` | `2000` | How long to wait for an unfinished sentence before translating it anyway |

Costs on the control page are **estimates** based on list prices in [v2t/translator.py](v2t/translator.py) and [v2t/pipeline.py](v2t/pipeline.py). Check the real usage in the Deepgram and Anthropic dashboards.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Control page shows `error` with HTTP 401/403 | `DEEPGRAM_API_KEY` is wrong |
| Control page shows `error` with HTTP 400 | Model name or key terms rejected. Try `DEEPGRAM_MODEL=nova-3`, or shorten `keyterms.txt` |
| Lines show "Anthropic API key is invalid or missing" | Check `ANTHROPIC_API_KEY` and account credit |
| Level meter doesn't move | Wrong input device. Run `--list-devices` and pick another |
| Phones can't open the display page | Same Wi-Fi network? Allow Python through Windows Firewall when prompted |
| Vietnamese shows as `???` in the console | Use Windows Terminal. The app already switches the console to UTF-8 |

## 10. Project layout

```
run.py                 command-line entry point
v2t/config.py          settings from .env
v2t/audio.py           input device / WAV file capture, level meter
v2t/asr_deepgram.py    Deepgram streaming client (reconnect, keep-alive, pause)
v2t/segmenter.py       groups recognized words into phrases
v2t/translator.py      Claude translation (streaming, cached glossary prompt, fallback)
v2t/glossary.py        glossary/key-term loading and the glossary check
v2t/pipeline.py        wires everything together, status and cost estimate
v2t/hub.py             pushes updates to pages, writes transcripts
v2t/server.py          web server (display, control, QR code, WebSocket)
v2t/demo.py            offline demo speech source
v2t/static/            display page (index.html) and control page (control.html)
v2t/report.py          measurement report (accuracy, terms, delay, cost, review table)
v2t/demo_script.py     5-minute talk script with prepared Vietnamese (demo + measurement reference)
tests/                 unit + end-to-end tests:  python -m pytest -q
```
