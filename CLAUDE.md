# Radio Oracle

Offline voice assistant running on Jetson Orin Nano Super 8GB inside a vintage radio enclosure.

## Quick Start

```bash
make install    # create venv, install deps
make run        # python -m oracle
make lint       # ruff check + format
make test       # pytest
```

## Architecture

- `oracle/__main__.py` — CLI entry point, mode dispatch
- `oracle/app.py` — hardware-driven state machine (Standby/Radio/Librarian)
- `oracle/core.py` — text REPL + per-turn voice helper (`voice_init`/`voice_turn`/`voice_close`)
- `oracle/llm.py` — async Ollama streaming client
- `oracle/stt.py` — STT factory + `listen()` (the one record→transcribe path); backends: `stt_parakeet.py` (default on the Jetson), `stt_streaming.py` (Nemotron, opt-in), Whisper
- `oracle/tts.py` — Kokoro TTS client (in-process CPU, or the GPU sidecar `oracle/tts_server.py` when `ORACLE_TTS_BACKEND=server`)
- `oracle/audio.py` — mic capture, speaker playback (serialized), AM-radio filter
- `oracle/endpoint.py` — end-of-utterance: energy (default) / Silero VAD / Silero + Smart Turn v3 (`ORACLE_VAD_BACKEND`)
- `oracle/timing.py` — per-turn stage timer (`TURN …` log line + `timing` activity event; `ttfa` = end of speech → first audio)
- `oracle/rag/` — FAISS IVF-PQ retrieval (nomic-v1.5), pluggable backends, tiered modes, cross-encoder rerank, query router
- `oracle/memory/` — conversation persistence (SQLite + summarization), `journal.py` (durable activity events → the "What you remember doing" prompt block), `users.py` (users + voiceprints); profiles, sessions, events and bookmarks are all per user
- `oracle/memory/threads.py` — conversation threads: every answered question is filed into a topic that spans sessions (follow-ups stay on the current thread; otherwise it joins a thread only on evidence in its wording — a shared topic word, or "the …" pointing back at the thread just talked about, or cosine ≥ 0.80 to it — and never when it is an earlier question re-asked about something else, `is_sibling`: similarity alone merged "Who was Julius Caesar?" into a Napoleon thread; uses the retriever's already-loaded embedder, after the answer was spoken). Titles/summaries come from the summarizer at session close or the next-boot catch-up. Voice: "where did we leave off", "go back to our conversation about …", "what have we talked about", "we're done with that"; the spoken recap is built from stored turns, never by the model. `scripts/probe_threads.py` is the on-device check (scratch DB)
- `oracle/rag/shelves.py` — the seven subject shelves (health and first aid, survival and outdoors, food and growing, fixing and building, science and learning, history and the world, stories and literature; music and read-aloud books are not shelves). Each question is put on a shelf before retrieval (`core._turn_shelf`: nearest example question by embedding when clearly nearest, else keywords; ~0.1 s) and the shelf picks the per-source distance bias in `Retriever.query(shelf=)` — the router's question type is the fallback. Threads carry their shelf. A question that points back ("the starter", "the tank") and carries the current thread on gets the thread's opening question appended to the search text (`hint`): similarity alone cannot tell a continuation from a new question of the same shape, so the hint needs the definite noun. Voice: "what shelves do you have", "what's on the health shelf", "what have we talked about on the health shelf", "where did that come from" (names the last answer's shelf and sources from `core.last_lookup`, never the model). `scripts/probe_shelves.py` is the on-device check (retrieval only)
- Practical guides (`scripts/ingest_sources.py`, source list in `config/knowledge_sources.json`): Stack Exchange sites, the NHS medicines guide, MedlinePlus, CDC travel health, Ready.gov, Appropedia and other wikis, and recipe sites go ZIM → cleaned text → vectors → FAISS with no ChromaDB step, into one collection per shelf (`guides_health`, `guides_outdoors`, `guides_food`, `guides_workshop`) because `tier1_top_k` is per collection. A Stack Exchange question is kept only when it and its best answer were voted up; comments, code and user cards are dropped; every chunk starts with the page title. Document vectors are L2-normalised nomic-v1.5 with `search_document: ` (as in the old indices); the embed stage is ONNX and resumable (1.5–5 chunks/s on the 4-core dev box, measured 2026-11-26). A collection only exists for the radio once it is in the Jetson's `ORACLE_COLLECTION_BACKENDS`. Spoken provenance names the chunk's own source by its `label`, read from the manifest on the device — deploy `config/knowledge_sources.json` with the indices. Web pages and wiki articles (`webpage`, `mediawiki`, `medlineplus` cleaners) are cut at their headings, sections under 90 words are joined to their neighbours, and non-English pages are dropped. Built on the GPU PC (`docs/guides-ingest-gpu-runbook.md`; RTX 4070 SUPER, `--batch 16`, 140–210 chunks/s): 30 sources, 442,701 chunks as of 2026-11-26.
- `oracle/welcome.py` — power-on routine: chime + listen (7 s) → "This is the Librarian…" (5 s) → the four options (5 s) → music; anything heard goes through the dispatcher (`about_device` = who built it + live counts)
- `oracle/speaker.py` — speaker identification (TitaNet via sherpa-onnx); asks "Is this Erik?" once per session when unsure and enrols the answer
- `oracle/persona.py` — system prompt builder from persona config
- `oracle/hardware/` — ADS1115 button / power switch / pot, RGB status LED (`leds.py`; scheme in `docs/led-behaviour.md`), audio routing
- `oracle/music/` — music library + player (`mpg123` subprocess → PulseAudio speaker sink)
- `oracle/books/` — book library + reader (FTS5 search, per-user bookmarks, chapter navigation by voice; fresh books start past the Gutenberg preamble; paragraphs spoken as ≤30-word pipelined units)
- `oracle/diag/` — phosphor-CRT styled diagnostic web GUI (FastAPI, port 8000; page + favicon + fonts in `oracle/diag/static/`)
- `config/settings.py` — Pydantic BaseSettings, all `ORACLE_` prefixed env vars

## Key Design Decisions

- LLM: Qwen3.5-4B Q4_K_M (unsloth GGUF, text-only — the vision mmproj is not loaded) via the native llama.cpp `llama-server` build (`ORACLE_LLM_BACKEND=llama-server`, `systemd/llama-server-native.service` installed as `llama-server.service`, `scripts/build_llama_cpp.sh`). Thinking is disabled server-side with `--reasoning off`; the model is a hybrid Gated-DeltaNet, so the prefix cache relies on context checkpoints (see the unit's comments) and `--cache-reuse` is off. Rollback: `models/qwen3-4b-instruct-2507-q4_K_M.gguf` with `--alias qwen3-4b` (Ollama is disabled on the Jetson; the Ollama client path in `oracle/llm.py` still works for development)
- STT and LLM are sequential (never concurrent) to fit in 8GB unified memory
- LLM calls always set num_ctx (8192) — Ollama's 2048 default silently truncates
- Memory: sessions are summarized at close (or caught up at next boot) and folded
  into a rolling profile row; both are injected into every turn's context
- TTS: Kokoro on the Orin CPU is RTF ~0.8 (measured 2026-09-27) — too slow for a snappy first word — so on the Jetson it runs on the GPU in a cp310 sidecar venv (`.venv-tts`, onnxruntime-gpu from pypi.jetson-ai-lab.io; the app venv is cp311 and has no CUDA onnxruntime). Replies are cut into short units (`oracle.core.SpeechSplitter`) and synthesized/played in a 3-stage pipeline.
- Speech playback (`oracle/audio.py::_stream_play`) uses PortAudio **blocking writes** into a 250 ms buffer, never a Python callback: the USB DAC's own buffer is 32 ms and any interpreter stall (wake-word inference, a fork, a page fault) underran a callback stream (1,018 underflows in one 9 s clip, 2026-09-30). The volume bridge smooths the pot and only calls `pactl` on ≥2 % moves. To test speech end to end without a person: `POST /api/speak` "Librarian." then the question through the diag server; the radio hears its own speaker.
- Prompt layout is prefix-cache friendly: persona, memory, summary, history, *then* the RAG block, then the question once (`oracle/memory/context.py`). Keep anything that changes per turn at the end.
- Latency regression harness: `sudo /opt/radio-oracle/scripts/sim_turn.sh` on the Jetson (stops/starts the service; `docs/golden_questions.txt`); results in `docs/deploy-2026-09-latency.md`.
- RAG: FAISS IVF-PQ (PQ-64, METRIC_INNER_PRODUCT, score_scale=20.0) per collection, queried with `nomic-embed-text-v1.5` (768-d). Backend is pluggable per collection via `collection_backends` so old ChromaDB collections still work if needed.
- Tiered retrieval: snappy first-pass (`tier1_top_k`) returns immediately; deep mode adds a cross-encoder rerank on a larger candidate pool (workstation/CPU). See `oracle/rag/modes.py`.
- Workstation builds FAISS indices from ChromaDB-staged chunks; only `data/faiss/` rsyncs to the Jetson. ChromaDB is workstation-only after the FAISS cutover (2026-05-19).
- Query embedder on the Jetson is nomic-v1.5 fp32 ONNX via onnxruntime (`ORACLE_EMBEDDING_RUNTIME=onnx`, ~64 ms/query, no torch in the process); sentence-transformers stays the workstation/ingest path. The vectors are **un-normalized** mean-pooled outputs — the FAISS `score_scale`/distance gate are calibrated on that; never L2-normalize query vectors.
- **Speaker hardware changed 2026-11-22:** the USB DAC (UACDemoV1.0) is gone; a 4 Ω speaker is wired to the ReSpeaker Lite's own amplifier. The speaker sink is now `alsa_output.usb-Seeed_Studio_ReSpeaker_Lite_0000000001-00.*` (16 kHz — Pulse resamples music, speech is resampled in-app via `audio_playback_sample_rate=16000`), set by `scripts/ensure_aec.sh` (`ORACLE_SPEAKER_SINK_BASE` overrides). Mic and speaker are one USB device, so if the board resets or is unplugged *both* vanish. `speaker_max_volume_pct` (default 80) caps the sink volume at full knob because the amp is USB-powered and the load is 4 Ω. Notes below that mention the "USB DAC", 48 kHz, or "separate USB devices / no AEC reference" describe the pre-November hardware; the on-chip AEC now has a reference, **but measured 2026-11-23 it does not remove the speaker in any useful way**: on the raw mic the radio's own speech sits 15–21 dB above room noise (peaks 0.8 at 30 % sink volume, clipping at 60 %), and the radio's own "Librarian." still scores up to 0.97 on the wake model. Routing playback through `aec_sink` (`ORACLE_AUDIO_TOPOLOGY=aec`) bought only 4–7 dB on `aec_source` and nothing once the mic clips. So: no open-mic "talk over it"; anything that listens while the speaker plays must assume it hears itself.
- **Mic board firmware is the unofficial v2.0.8 test build since 2026-11-23** (`firmware/ffva_ua_v2.0.8_test.bin`, numbers in `firmware/README.md`). It supersedes every statement below that the on-chip AEC "does not help": on v2.0.8 the radio's own voice drops from about −21 to −48 dBFS on the mic after 15–20 s of playback and stays cancelled across pauses; it holds to ~55 % sink volume. A sudden upward level jump unlocks it, so `volume_bridge._Slew` ramps the knob up 5 knob-points per 0.25 s (drops are immediate) — do not add any code path that raises sink volume in one step. Still unverified on a real voice: talking over playback, wake-word and STT quality. The wake model still scores the *residual* of the radio's own "Librarian." at 0.97, so the `speaker_said` guard stays.
- **Speaker replaced 2026-11-27** with a better driver on the same ReSpeaker Lite amp connector (routing unchanged). It is louder at the mic, so the echo canceller gives out earlier: locked residual −40 dBFS at 30 % sink volume (was −48), still −32 at 65 %, gone at 70 % (−15 dBFS, mic peaks 0.9). `speaker_max_volume_pct` was set to 60 for that reason, but Erik found full knob too quiet (2026-11-28), so it is **80** again: the wake word cannot be heard over playback in the top fifth of the knob's travel (above 65 % sink volume), by his choice. 100 % for 5 s did not reset the board. Table in `firmware/README.md`. Not yet checked on a real voice with this speaker: wake word over an answer or music.
- One-breath requests (2026-11-23, `wake_preroll`): the wake detector keeps an 8 s ring of mic audio (`WakeWordDetector.audio_since_wake`). On a wake from quiet, `OracleApp._user_kept_talking` waits 0.5 s and runs Silero on what followed; if the person is still speaking the chime is skipped and that audio is injected as the start of the recording (`record_until_silence(preroll_fn=)`), with the wake-word tail stripped from the transcript. If they paused, the chime plays as before. Not used while music or narration is playing (the mic hears the speaker) or with `vad_backend=energy`. Why: in Erik's first real session on the new speaker the first words of two of three requests were lost to the chime. Also: recordings under 1.5 s with peak < 0.08 are dropped as room noise (a blip transcribed as "Brand" triggered the 37 s device tour). The ReSpeaker Lite's AGC makes level measurements at the mic meaningless: the echo sits at −15…−20 dBFS whatever the volume, ~45 dB above a quiet room, and does not fall over 50 s of continuous speech — its AEC does not converge.
- Turn recovery (2026-11-23): a voice turn never ends in unexplained silence. After the wake word the mic waits `wake_onset_timeout_s` (8 s) for speech, then closes with a soft falling tone (`chime.play_close_cue`); speech that transcribes to nothing, or classifies as `none`, gets one spoken "Sorry, I didn't catch that. Say it again?" and a second listen; a turn that raises says "Something went wrong." The follow-up window is 8 s and opens with a rising blip (`play_listen_cue`). The wake listener reopens the mic every 3 s after a stream failure (the board is one USB device), and a fatal app error exits non-zero so systemd restarts it. Deployed `.env` has `ORACLE_VAD_BACKEND=silero+smartturn` since 2026-11-23 (code default stays `energy`; backup `.env.bak-2026-11-23`); it loaded and ran the welcome routine without the false onsets the energy VAD produced, but has NOT been confirmed on a real voice.
- Voice barge-in (`voice_barge_in`, 2026-11-23): during a voice turn the wake detector stays running and `OracleApp.on_wake` treats a detection as "stop talking, chime, listen again" — only while a clip is playing (`audio.speech_playing()`), never while recording, never while music is also playing (`_barge_allowed`: "Playing …" spoken over the album's AM tuning sound scored 0.76 with nobody talking, 2026-11-23), and never when the clip playing (or one that ended <1.5 s ago) contains the wake word (`audio.speaker_said`; `play_audio(..., text=)` carries the sentence). The diag server's `/api/speak` is a separate process, so the app does not know that text: it is the stand-in for "another voice" in tests. In that test a second "Librarian." mixed into the same speaker at equal level was NOT detected over the answer (0/5); whether a person near the radio is detected over it is unverified.
- Audio architecture (see `docs/SETUP.md` §1.6): **asymmetric routing.** Mic capture goes through PulseAudio's `module-echo-cancel` (`aec_source`) for NS/AGC; music + TTS go *direct* to the real USB speaker sink at 48 kHz, bypassing AEC. Music is decoded by an `mpg123` subprocess at ~1 % CPU (the prior in-process miniaudio+scipy+sounddevice pipeline pegged 100 %+ and underran constantly). Trade-off: wake-word reliability degrades during music since AEC has no music reference; the action button is the reliable wake during playback. On-chip AEC on the XU316 doesn't apply either — separate USB devices, no shared reference. IC/NS/AGC/VNR on the XU316 still help (mic-input-only DSP). Pulse config tracked at `systemd/pulse-default.pa`; firmware bin + DFU procedure in `firmware/`.
- The GPU TTS sidecar's CUDA arena must shrink after every run (`ORACLE_TTS_ARENA_SHRINK=1`, kSameAsRequested) and stays capped at 512 MB: variable-length units fragment the BFC arena and, without shrinkage, after a few long units every request fails and the radio goes mute until a restart. Units are sized by *spoken* words (`oracle.tts.spoken_words`: digits count) — a number-heavy 24-word sentence is 13 s of speech and needs more arena than a paragraph. `/health` shows `fails=`/`rebuilds=`; `scripts/probe_say.py` is the regression check.
- Speech playback (`oracle/audio.py::_stream_play`) writes a buffer's worth of silence behind every clip: `stream.stop()` on the pulse path drops the ring buffer instead of draining it, which clipped the last ~270 ms of every unit. Check with `scripts/probe_tail.py` (records the sink monitor; stop the radio first).
- Memory budget on the Jetson is the hard constraint (llama-server ~3.2 GB + TTS sidecar ~1 GB pinned; app ~2 GB). zram swap (`nvzramconfig`) is **disabled** — it held swapped pages compressed in RAM and starved the box; the 8 GB NVMe swapfile takes the overflow. Never add a resident model without measuring `free -m`.
- The ADS1115 (pot, button, power switch) has ONE reader: the app's SharedAdcPoller. A second reader interleaves on the mux and yields another channel's voltage (phantom button presses that cut speech off, pot jumps). The dashboard never touches the chip unless its "DIRECT ADS1115 READS" box is ticked (off after every restart, and only honoured while no `oracle --mode hardware` process exists); its readers are one-shot `DigitalSwitch` objects, never the `make_*_switch()` factories, which auto-start a poller thread. ADC probes: stop `radio-oracle-diag` too.
- The button (Erik's table, 2026-11-23; `OracleApp._handle_buttons`, `_make_turn_abort`, the reader loop):

  | doing | short | two short | long |
  |---|---|---|---|
  | waiting (nothing playing) | same as the wake word | — | "about this device" passage, then listens |
  | talking in a turn | pause — says "Paused", blue 2 s blink; again = carry on from that sentence | — | stop talking |
  | music | next song | replay the song | next album |
  | book | pause / resume | — | leave the book for the waiting state |

  A press while the mic is open or the radio is thinking cancels the turn. The speech pause lives in `oracle/audio.py` (`pause_speech`/`resume_speech`, honoured by `play_audio` only for clips that have a `should_abort` — that check is what reads the button). In music the single press acts after the 0.4 s double-press window (`ActionButton.pressed` keeps the window open while the second press is still held).
- Status LED (`oracle/hardware/leds.py`, full table in `docs/led-behaviour.md`): colour = context, pattern = activity.

  | | listen (mic open) | think | speak / output | idle |
  |---|---|---|---|---|
  | questions — **blue** | 1 s blink | 0.3 s blink | solid | — |
  | music — **green** | 1 s blink | 0.3 s blink | solid (playing or announcing) | — |
  | books — **purple** | 1 s blink | 0.3 s blink | solid (reading or announcing) | paused: 2 s blink |
  | standby **off** · boot **amber** 2 s · waiting **white** 2 s · error **red** 0.5 s | | | | |

  Modes are `q_/music_/book_` + `listen/think/speak`, plus `music_play`, `book_read`, `book_paused`, `q_paused`, `boot`, `waiting`, `error`, `off`. The base colour is picked from the command's context (`commands.py`: reader → book, music playing → music, else q). Keep `Color` a dataclass — the table is built from it at import.
- On-device probes must not leave state behind: use a scratch `ORACLE_DB_PATH`, and restore bookmarks (see `scripts/probe_reader.py`). A stray bookmark once made the radio resume a book nobody asked for.
- Config via env vars with `ORACLE_` prefix (direnv-compatible). The Jetson's `/opt/radio-oracle/.env` sets `ORACLE_COLLECTION_BACKENDS` to route every collection to FAISS.

## Workstreams

Project is split into **8 independent workstreams**. Each can be worked on in
isolation — see `docs/workstreams/README.md` for the index, dependency graph,
and per-workstream "standalone exercise" steps.

1. **Electronics & Wiring** — `oracle/hardware/`, `docs/wiring/`
2. **Large-data ingest / RAG** — `oracle/rag/`, `scripts/ingest_*.py`
3. **Music player** — `oracle/music/`
4. **Books & book reader** — `oracle/books/`
5. **Text-to-voice (TTS + audio I/O)** — `oracle/tts.py`, `oracle/audio.py`
6. **LLM behavior (chat, persona, memory)** — `oracle/llm.py`, `oracle/persona.py`, `oracle/memory/`
7. **Intro & working-flow (state machine, STT, deploy)** — `oracle/app.py`, `oracle/core.py`, `oracle/stt.py`, `systemd/`
8. **Diagnostic web page** — `oracle/diag/`

When changing code, prefer to stay inside the workstream that owns the file.
Cross-workstream calls go through the *Interface contract* documented in each
workstream's doc, and use lazy imports so missing deps degrade gracefully.

## Deploying to the Jetson

The Jetson is at `erik@radio-oracle.local`, project installed at `/opt/radio-oracle` (owned by `oracle` user).

```bash
# Push code changes (files owned by oracle, need sudo on remote)
rsync -avz -e ssh --rsync-path="sudo rsync" <files> erik@radio-oracle.local:/opt/radio-oracle/...

# Restart after deploy
ssh erik@radio-oracle.local "sudo systemctl restart radio-oracle"

# Check logs
ssh erik@radio-oracle.local "sudo journalctl -u radio-oracle -f"

# Push FAISS indices
rsync -av data/faiss/ erik@radio-oracle.local:/opt/radio-oracle/data/faiss/
```

Always commit and push after code changes. Always deploy and restart the service to verify on hardware.

## Conventions

- All Python: snake_case, type hints required
- Logging via loguru (never print())
- Error handling: explicit, never silent
- Config: Pydantic BaseSettings, env-driven
