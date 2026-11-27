# V2T-REALTIME

Real-time speech translation for medical meetings, in both directions:

- **EN → VI** (foreign speaker): Vietnamese doctors read the Vietnamese translation live on a projector or on their phones, with the English original under each line.
- **VI → EN** (Vietnamese speaker): foreign guests read the English translation, with the Vietnamese original under each line. The display page switches its own labels to English.

The operator switches direction with the **EN → VI / VI → EN** buttons on the control page whenever the speaker changes, or presses **Space** while the control page is the active window. Speech recognition reconnects in the new language in about a second. Medical terms appear in the target language only, with no source-language term in brackets.

```
Audio input ──► Deepgram Nova-3 Medical ──► phrase segmenter ──► Claude (glossary + context) ──► display page
 (device/WAV)    streaming, ~100 key terms    pause / sentence      streamed word by word            (WebSocket)
                                                                                                    + transcript files
```

**Services chosen (balance of accuracy, speed and cost):**

| Step | Service | Why |
|---|---|---|
| Speech recognition (English) | **Deepgram Nova-3 Medical** | Medical model, very low delay, key-term boosting, ~$0.46/hour |
| Speech recognition (Vietnamese) | **OpenAI gpt-transcribe**, on pieces cut at the speaker's pauses | On a real Vietnamese neurosurgery lecture it got the medical terms right ("nhồi máu não ác tính", "Glasgow 11 điểm") where Deepgram Vietnamese got most of them wrong. ~$0.27/hour |
| Translation | **Claude Sonnet 5.5** (switchable to Haiku 5.5) | Natural Vietnamese, follows the glossary, fixes misheard terms. Thinking is off and effort is low for speed |

Measured delay from a word being spoken to its translation on screen: about 4.5 s median and 5.3 s for 90% of phrases, even when the speaker never pauses (see section 8). Expected cost is about **$1–1.50 (~26,000–40,000 VND) per meeting hour** with Sonnet 5.5, or less with Haiku 5.5.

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

## 3c. Measure accuracy and real delay on any recording

```powershell
python measure_delay.py "lecture.mp4" --mode vi-en          # Vietnamese speaker
python measure_delay.py "talk.wav" --mode en-vi --seconds 180   # English speaker, first 3 minutes
```

Plays the file in real time through the real APIs, exactly like live use (watch it at http://localhost:8001). At the end it prints the delay from a word being spoken until its translation is complete on screen, and saves `transcripts/delay_<time>.md`: every phrase with when it was said, its delay, what was recognised, the translation, and an empty **Error?** column for a doctor to mark mistakes. Reads video and audio files if `imageio-ffmpeg` is installed (`pip install imageio-ffmpeg`).

During live use, the control page shows the same figure as **Delay: speech → screen** (average of the last 20 phrases, green up to 5 s), and every line of `transcripts/session_*.jsonl` records its `delay_ms`. Checked against `measure_delay.py` on the same recording: 6.2 s vs 6.1 s.

Measured on 2026-11-22 (OpenAI gpt-transcribe / Deepgram + gpt-6-luna):

| Mode | Oldest word of a phrase → translation complete (median / 90%) | Last word → complete (median) | Cost of 2 min |
|---|---|---|---|
| VI → EN (real Vietnamese lecture, `VI_PIECE_MAX_MS=3500`) | 5.2 s / 5.7 s | 2.7 s | ~180 VND |
| EN → VI (English lecture) | 4.8 s / 5.4 s | 2.4 s | ~750 VND (incl. live drafts) |

## 4. Run it

```powershell
python run.py --list-devices      # find your audio input number
python run.py --device 3          # live, from input device #3
python run.py                     # live, from the default input device
python run.py --wav talk.wav      # rehearsal: play a WAV file as if it were live
python run.py --device 3 --mode vi-en   # start with a Vietnamese speaker (VI → EN)
python run.py --mode vi-en --translate "Hôm nay tôi trình bày về thoát vị đĩa đệm."   # test one sentence
```

### Switching speaker language

On the control page, press **EN → VI** when a foreign speaker takes the microphone and **VI → EN** when a Vietnamese speaker does. What was already said is still translated in the old direction. Display pages start a new paragraph and switch their labels (Vietnamese labels for EN → VI, English labels for VI → EN). In VI → EN mode, the glossary is used in reverse (Vietnamese → English), and its Vietnamese terms are given to gpt-transcribe as spelling hints, together with the last thing the speaker said. **Add the session's key Vietnamese terms to `config/glossary.csv` from the speaker's slides**: this made the biggest difference to accuracy in testing. There is no grey "being spoken" line in this mode; each piece appears when the speaker pauses (every 1.5–3.5 s).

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
| `MODE` | `en-vi` | Direction at start: `en-vi` for a foreign speaker, `vi-en` for a Vietnamese speaker. Switch live with the **EN → VI / VI → EN** buttons on the control page |
| `MAX_SEGMENT_AGE_MS` | `2500` | **Delay cap.** When a speaker talks without stopping, what they said is sent for translation after at most this long, even mid-sentence (cut at a comma if possible, never right after "the / and / of …"). Lower means less delay but choppier translation. 2500–4000 is sensible |
| `ENDPOINTING_MS` | `300` | Silence that counts as a pause. Lower is faster with shorter phrases; higher gives more complete phrases and better translation |
| `MAX_SEGMENT_WORDS` | `12` | Splits a phrase at the last comma once it is this long |
| `CONTEXT_SEGMENTS` | `4` | Previous segments sent as context (kept separately for each direction). Keeps request size, and so cost and speed, constant all day |
| `VI_ASR` | `openai` | Speech recognition for Vietnamese speakers: `openai` (gpt-transcribe, accurate, needs `OPENAI_API_KEY`) or `deepgram` (Nova-3, gets most Vietnamese medical terms wrong) |
| `VI_PIECE_MAX_MS` | `3500` | Longest piece sent to gpt-transcribe. Measured on a real lecture (oldest word → translation done, median): `3500` → 5.2 s; `4500` → 6.2 s, a few more terms right; `6000` → 7.6 s, almost every term right |
| `DEEPGRAM_MODEL_VI` | `nova-3` | Only with `VI_ASR=deepgram`. `nova-3-medical` is English only |
| `DEEPGRAM_MODEL` | `nova-3-medical` | Change to `nova-3` if the medical model is unavailable on your account |
| `SHOW_ENGLISH` | `true` | `false` shows the translation only, without the speaker's original words. Can also be switched live with the **Original: on/off** button on the control page, for every open display |
| `LIVE_DRAFT` / `DRAFT_INTERVAL_MS` | `true` / `1200` | Provisional translation while the speaker is still talking; see `.env.example` |
| `HOLD_INCOMPLETE_MS` | `1200` | After the speaker goes silent, how long to wait for an unfinished sentence before translating it anyway |

**Measured delay** (2 minutes of the 2026-11-19 test lecture, Deepgram + gpt-6-luna, from a word being spoken to its translation being complete on screen; for each phrase, measured from its oldest word):

| | Before (2026-11-19 settings) | Now |
|---|---|---|
| Median | 6.7 s | 4.5 s |
| 90% of phrases within | 11.4 s | 5.3 s |
| Worst | 14.0 s | 6.3 s |

The translator itself takes under 1 s. The rest is speech recognition finishing the words, plus waiting for a phrase.

**API credit left** (control page): one box per API key in use, with what this session spent, the spending rate and about how many hours are left. Deepgram's balance is read live when `DEEPGRAM_API_KEY` is a Member/Admin key. Anthropic, OpenAI and Google do not report balances to API keys: type the balance from their billing page into the box (or set `ANTHROPIC_CREDIT_USD` etc. in `.env`) and the app subtracts its spending from then on.

**If the OpenAI key runs out** while a Vietnamese speaker talks, Vietnamese speech switches to Deepgram by itself within a second (less accurate on medical terms) and the control page shows an orange warning. Top up OpenAI and restart the app to switch back.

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

## 9b. Run it on the web (Render + Vercel)

Vercel only hosts static pages and short functions: it cannot keep the realtime pipeline and its WebSockets running. So the **realtime server runs on Render** and **Vercel serves the pages** (display at `/`, control at `/control`), which connect to Render. The operator's browser sends the microphone; no software is installed at the venue.

```
operator's browser (/control, PIN) ──mic 16 kHz──► Render: python run.py --browser ──► doctors' phones / projector (/)
```

1. **Render** → New → Blueprint → this repository. Fill in `CONTROL_PIN` (6+ digits), `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`; leave `ALLOWED_ORIGINS` and `PUBLIC_URL` for step 3. Note the address, e.g. `https://v2t-realtime.onrender.com`. Check `https://…onrender.com/health`.
2. **Vercel** → Add New → Project → this repository. Framework preset: Other. Environment variable `V2T_API_URL` = the Render address. Deploy. Note the address, e.g. `https://v2t-realtime.vercel.app`.
3. Back on Render, set `ALLOWED_ORIGINS=https://v2t-realtime.vercel.app` and `PUBLIC_URL=https://v2t-realtime.vercel.app/` (the QR code then points there), and redeploy.
4. Open `https://…vercel.app/control`, type the PIN, press **Bật micro** and allow the microphone. Doctors scan the QR code from any network (4G or hospital Wi-Fi).

Notes: the free Render plan sleeps after 15 minutes without visitors, and the first visit then takes about a minute. Open the control page early, or use the Starter plan ($7/month) for a real meeting. Render's disk is wiped at each deploy: press **Tải CSV** and **Tải transcript** after every session. Ratings are also written to the Render log (`FEEDBACK …` lines). Never show the PIN on screen in a recording.

## 9b2. Meeting record, clearing screens, switching AI while running

- **Meeting record for doctors:** control page → **Biên bản cuộc họp** → pick the day (and the meeting's start time, to leave out rehearsals) → **Tạo biên bản**. About 1–2 minutes and 500–1,500 VND for a 7-hour day. Doctors open it from **Biên bản các buổi họp** at the bottom of the display page (`/brief`): AI summary (overview, key points, one part per talk with a link into the full text), then the full text in Vietnamese with search, bilingual/English switches and print to PDF. **Tải file** gives one self-contained HTML file to send by Zalo or email. From the command line: `python run.py --brief 2026-11-23 --from 08:30`. Set `READER_CODE` to make readers type a code first.
- **Xóa màn hình** clears every display (e.g. before the next session). The transcript files are not touched.
- **1 · Ghi âm** (speech recognition) and **2 · Dịch thuật** (translation) are set separately on the control page, while the meeting runs, each with its own API keys:
  - Ghi âm: English speakers → Deepgram (model); Vietnamese speakers → OpenAI transcribe (model, its own OpenAI key `VI_ASR_OPENAI_API_KEY`) or Deepgram. Keys are checked before switching.
  - Dịch thuật: provider + model for **EN → VI** and for **VI → EN** separately (by default VI → EN uses OpenAI GPT: `TRANSLATOR_VI_EN`, `MODEL_VI_EN`), keys for OpenAI, Claude, Gemini. Each new translator translates a test sentence first; if it fails, nothing changes. The context of the last sentences and the session's cost carry over.
  - Tick **Lưu vào .env** to keep a change for the next start (only on your own computer; on Render, edit the Environment page).

## 9c. Evidence for reviewers

| Script | What it produces |
|---|---|
| `python benchmark/meeting_stats.py 2026-11-23` | Hours translated, phrases, delay, error rate of a real meeting day, from its transcripts |
| `python benchmark/compare_generic.py` | The same sentences through V2T, the same AI model without the medical layer, and Google Translate: term accuracy, side-by-side table, and a blind rating sheet for doctors (`blind_*.csv`, key in `blind_key_*.csv`) |
| Control page → **Đánh giá của bác sĩ** | Ratings that doctors send from the display page (★ button): overall quality, terms, comparison with tools used before, would use again |

Results go to `benchmark/results/` (not committed: they contain lecture text).

## 10. Project layout

```
run.py                 command-line entry point
v2t/config.py          settings from .env
v2t/audio.py           input device / WAV file capture, level meter
v2t/asr_deepgram.py    Deepgram streaming client (reconnect, keep-alive, pause), English speakers
v2t/asr_chunked.py     Vietnamese speakers: cuts audio at pauses, gpt-transcribe with glossary + context
v2t/segmenter.py       groups recognized words into phrases
v2t/translator.py      EN↔VI translation: Claude / Gemini / OpenAI (streaming, glossary prompt per direction, bracket filter)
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
