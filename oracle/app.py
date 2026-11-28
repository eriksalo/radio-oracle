"""Hardware-driven application: two channels plus a conversation overlay.

The radio is always tuned to one CHANNEL — music (RADIO state) or a book
(READER state). The oracle is not a mode: any wake-word turn can be a
channel command ("next song", "next chapter"), a channel switch ("read my
book", "play music"), or a question — questions interrupt the channel,
answer with a follow-up window, and the channel resumes by itself.

States:
  STANDBY — power switch open. LED off, no audio, button ignored.
  RADIO   — music channel (default). Wake word → chime → say anything.
  READER  — book channel. Same wake-word surface; narration pauses at the
            sentence for the turn and resumes after. Bookmarks persist.
  (LIBRARIAN remains in the State literal for the legacy --mode voice
  path; the hardware flow no longer enters it — "I have a question" is
  just a question turn with a longer follow-up window.)

Transitions:
  power-on               : STANDBY -> RADIO (welcome, then waiting or music)
  power-off              : *       -> STANDBY (music stops, all I/O halted)
  wake word              : chime, then one utterance — command, switch, or question
  wake word over speech  : during a voice turn -> stop talking, chime, listen again

The button (Erik's table, 2026-11-23) — what a press means depends on what
the radio is doing:

  | doing             | short press          | two short     | long press        |
  |-------------------|----------------------|---------------|-------------------|
  | nothing (waiting) | same as the wake word| —             | "about me" passage|
  | talking (a turn)  | pause, says "Paused";| —             | stop talking      |
  |                   | again = carry on     |               |                   |
  | music             | next song            | replay song   | next album        |
  | book              | pause / resume       | —             | back to waiting   |

  A press while the mic is open (or the radio is thinking) cancels the turn.
"""

from __future__ import annotations

import asyncio
import threading
import time
from queue import Empty
from typing import Literal

from loguru import logger

from config.settings import settings
from oracle.hardware import ActionButton, ButtonEvent, PowerSwitch, StatusLEDs
from oracle.state import StateWriter

State = Literal["standby", "radio", "librarian", "reader"]

# What a long press in the waiting state "says" (keyword-matched to the
# about_device passage in oracle/commands.py).
_ABOUT_REQUEST = "Tell me about this device."
# A press between two sentences of an answer is still a press "while it is
# talking": the speaker counts as busy this long after a clip ends.
_SENTENCE_GAP_S = 0.4


class OracleApp:
    """Top-level hardware-driven event loop."""

    def __init__(self) -> None:
        self.leds = StatusLEDs()
        self.button = ActionButton()
        self.power = PowerSwitch()
        self._state: State = "standby"
        self._state_writer = StateWriter()
        self._state_writer.set_mode(self._state)
        self._state_writer.set_power(self.power.is_on)
        self.power.add_listener(self._state_writer.set_power)
        self.power.add_listener(self._on_power_change)
        self._player = None  # lazy init
        self._wakeword = None  # lazy init
        self._wake_event: asyncio.Event | None = None
        # Voice barge-in (see _begin_turn): set by the detector thread when
        # the wake word is heard over the radio's own speech in a turn.
        self._in_turn = False
        self._barge_armed = False
        self._barge = threading.Event()
        self._preroll_vad = None  # lazy Silero instance for _user_kept_talking
        self._reader_session = None  # lazy init
        self._voice_ctx = None  # set in run() after voice_init
        # Book title/author requested via "read me <title>"; consumed by
        # the reader loop on entry.
        self._pending_book_query: str | None = None
        self._pending_book_chapter: str | None = None
        self._welcome_pending = False
        self._music_held = False  # "quiet" at power-on: don't auto-start music
        # Double-press detection (music): the first short press is held for
        # _double_press_window to see whether a second one follows — one
        # press is "next song", two are "replay this song", and the song
        # must not skip before it is known which.
        self._pending_short_press: float | None = None
        self._double_press_window = 0.4  # seconds, release -> next press
        self._about_pending = False  # long press while waiting
        self._led_before_pause: str | None = None

    def _get_player(self):
        """Lazily create the music player (only if catalog has tracks)."""
        if self._player is not None:
            return self._player
        try:
            from oracle.music.player import Player

            self._player = Player()
            count = self._player._catalog.count()
            if count > 0:
                logger.info(f"Music player ready ({count} tracks)")
            else:
                logger.info("Music catalog empty — player disabled")
                self._player = None
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Music player unavailable: {e}")
            self._player = None
        return self._player

    def _start_wakeword(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start the always-on wake word detector."""
        from oracle.wakeword import WakeWordDetector

        self._wake_event = asyncio.Event()

        def on_wake() -> None:
            if self._in_turn:
                # Inside a voice turn the wake word means "stop talking and
                # listen" — but only while the radio is actually speaking
                # (never while it records), and never when the speaker
                # itself just said the word.
                if self._barge_allowed():
                    logger.info("Wake word over speech — barge-in")
                    self._barge.set()
                return
            # Flip LED from the detector thread for zero perceived delay.
            # StatusLEDs.set_mode is lock-guarded; GPIO writes are sub-ms.
            # Doing this in the asyncio path queues behind the chime + pause.
            if self._state == "reader":
                self.leds.set_mode("book_listen")
            elif self._state == "radio":
                self.leds.set_mode("q_listen" if self._music_held else "music_listen")
            from oracle.activity import emit

            emit("wake")
            loop.call_soon_threadsafe(self._wake_event.set)

        self._wakeword = WakeWordDetector(on_wake=on_wake)
        self._wakeword.start()
        from oracle import audio

        audio.set_preroll_source(self._wakeword.audio_since_time)

    def _barge_allowed(self) -> bool:
        """Does a wake-word detection inside a voice turn count as "stop
        talking and listen"? Only while the radio is speaking, never on its
        own voice saying the word — and never while music is also coming
        out of the speaker. 2026-11-23: "Playing Nah Neh Nah, Vaya Con
        Dios." spoken over the AM tuning sound of the album it had just
        started scored 0.76 with nobody talking; the radio chimed and
        listened to its own music. Answers are spoken with the music
        paused, so barge-in still works where it is useful."""
        from oracle import audio

        if not (self._barge_armed and audio.speech_playing()):
            return False
        if audio.speaker_said(settings.wake_word):
            return False
        player = self._player
        if player is not None and player.is_playing and not player.is_paused:
            logger.info("Wake word heard over speech and music — not a barge-in")
            return False
        return True

    def _begin_turn(self) -> None:
        """Enter a voice turn. With voice barge-in the detector keeps
        running (its feature buffers stay warm) and on_wake decides what a
        detection means; otherwise it is muted for the whole turn."""
        self._barge.clear()
        self._barge_armed = False
        self._in_turn = True
        self._clear_speech_pause()
        if self._wakeword and not settings.voice_barge_in:
            self._wakeword.mute()

    def _end_turn(self) -> None:
        self._in_turn = False
        self._barge_armed = False
        self._barge.clear()
        self._clear_speech_pause()
        if self._wakeword and not settings.voice_barge_in:
            self._wakeword.unmute()

    def _clear_speech_pause(self) -> None:
        from oracle import audio

        audio.resume_speech()
        self._led_before_pause = None

    def _user_kept_talking(self) -> bool:
        """Half a second after the wake word: is the person still speaking?
        Blocking (run in a thread). False whenever it cannot tell."""
        if not settings.wake_preroll or self._wakeword is None or settings.vad_backend == "energy":
            return False
        import numpy as np

        try:
            time.sleep(settings.wake_preroll_decide_s)
            audio = self._wakeword.audio_since_wake()
            if len(audio) < 0.3 * 16000:
                return False
            if self._preroll_vad is None:
                from oracle.endpoint import SileroVad

                self._preroll_vad = SileroVad()
            vad = self._preroll_vad
            vad.reset()
            gained = np.clip(audio * settings.vad_input_gain, -1.0, 1.0)
            speech = False
            for i in range(0, len(gained) - 511, 512):
                speech = vad.is_speech(gained[i : i + 512])
            return bool(speech)  # speaking at the end of the window
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Pre-roll check failed: {e}")
            return False

    async def _apologise(self, voice_ctx) -> None:
        """A turn blew up (LLM, TTS, mic): say so instead of dropping back
        to the channel in silence. Best effort — the fault may be the
        speaker path itself."""
        from oracle.core import speak_text

        try:
            await asyncio.wait_for(
                speak_text(voice_ctx, "Something went wrong. Please ask me again."), timeout=15
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"Could not speak the apology: {e}")

    @staticmethod
    def _keep_earlier(earlier, result, here: str):
        """A barge-in re-listen that heard nothing must not undo what the
        turn already did. 2026-11-23: "Playing Vaya Con Dios" set off the
        wake word, the re-listen got silence, and its empty result replaced
        the one that said music had started — the radio sat in "waiting"
        with a song playing, so the button meant "open the mic"."""
        from oracle.commands import DispatchResult

        if earlier is not None and result == DispatchResult(here):
            return earlier
        return result

    def _barged_in(self) -> bool:
        """The turn that just returned was cut off by the wake word."""
        return self._barge.is_set() and self.power.is_on

    def _stop_wakeword(self) -> None:
        if self._wakeword is not None:
            from oracle import audio

            audio.set_preroll_source(None)
            self._wakeword.stop()
            self._wakeword = None

    async def run(self) -> None:
        from oracle.core import VoiceContext, voice_init

        loop = asyncio.get_event_loop()

        self.button.start()
        self.power.start()
        # Publish hardware telemetry from process start: the ADC poller owns
        # the ADS1115 for this process's whole lifetime, so the dashboard
        # must have app-provided readings the whole time too. A plain
        # thread, not an asyncio task — voice turns block the event loop
        # for seconds and telemetry must keep flowing through them.
        import threading

        self._hw_stop = threading.Event()
        threading.Thread(target=self._publish_hardware, name="hw-telemetry", daemon=True).start()
        self.leds.set_mode("off")

        voice_ctx: VoiceContext | None = None

        fatal = False
        try:
            # Wait for power-on before doing anything expensive.
            logger.info("Waiting for power switch (close to start)...")
            while not self.power.is_on:
                self._drain_events()
                await asyncio.sleep(0.1)

            self.leds.set_mode("boot")  # amber slow blink while the models load
            voice_ctx = await voice_init()
            self._voice_ctx = voice_ctx
            from oracle import volume_bridge

            volume_bridge.start()  # knob works for speech even without music
            await self._warm_pause_cue(voice_ctx)
            self._start_wakeword(loop)
            # Presses queued while the models loaded (~10 s) are stale.
            self._drain_events()
            self._enter("radio")
            self._welcome_pending = settings.welcome_enabled

            while True:
                if not self.power.is_on:
                    self._enter("standby")
                    if self._wakeword:
                        self._wakeword.mute()
                    while not self.power.is_on:
                        self._drain_events()
                        await asyncio.sleep(0.1)
                    if self._wakeword:
                        self._wakeword.unmute()
                    self._enter("radio")
                    self._welcome_pending = settings.welcome_enabled
                    continue

                self._handle_buttons()

                if self._state == "reader":
                    await self._run_reader(voice_ctx)
                elif self._state == "radio":
                    if self._welcome_pending:
                        self._welcome_pending = False
                        await self._welcome(voice_ctx)
                        if self._state != "radio" or not self.power.is_on:
                            continue
                    self._ensure_music()
                    await self._radio_wait(voice_ctx)

        except KeyboardInterrupt:
            logger.info("Oracle interrupted")
        except Exception as e:  # noqa: BLE001
            logger.exception(f"Oracle error: {e}")
            self.leds.set_mode("error")
            await asyncio.sleep(2)
            fatal = True
        finally:
            await self._shutdown(voice_ctx)
        if fatal:
            # Exit non-zero so systemd (Restart=on-failure) brings the radio
            # back: a missing mic at boot used to end the process with
            # status 0 and the radio stayed off until someone restarted it.
            raise SystemExit(1)

    async def _warm_pause_cue(self, voice_ctx) -> None:
        """Synthesize the spoken "Paused." once, so a button pause answers
        at once instead of after a synthesis."""
        from oracle import audio

        try:
            clip = await asyncio.to_thread(voice_ctx.tts.synthesize, "Paused.")
            audio.set_pause_cue(clip, voice_ctx.tts.sample_rate)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"No spoken pause cue: {e}")

    async def _welcome(self, voice_ctx) -> None:
        """Power-on routine (oracle/welcome.py) before any music plays."""
        from oracle.commands import DispatchResult, dispatch_radio_command
        from oracle.core import speak_text
        from oracle.stt import listen
        from oracle.welcome import run_welcome

        if self._wakeword:
            self._wakeword.mute()
        self.leds.set_mode("q_listen")

        def abort() -> bool:
            return not self.power.is_on

        async def speak(text: str) -> None:
            self.leds.set_mode("q_speak")
            await speak_text(voice_ctx, text)
            self.leds.set_mode("q_listen")

        async def chime() -> None:
            if settings.wake_chime:
                from oracle.chime import play_wake_chime

                await asyncio.to_thread(play_wake_chime)

        async def hear(wait: float):
            return await asyncio.to_thread(
                listen,
                voice_ctx.stt_fast,
                silence_duration=settings.vad_silence_duration_radio,
                onset_timeout=wait,
                should_abort=abort,
            )

        async def dispatch(text: str, audio):
            player = self._get_player()
            try:
                return await dispatch_radio_command(
                    player=player,
                    catalog=player._catalog if player is not None else None,
                    vc=voice_ctx,
                    leds=self.leds,
                    should_abort=self._make_turn_abort(),
                    pre_text=text,
                    pre_audio=audio,
                )
            except Exception:  # noqa: BLE001
                logger.exception("welcome dispatch failed")
                return DispatchResult("radio")

        try:
            outcome = await run_welcome(speak, chime, hear, dispatch, should_abort=abort)
        finally:
            if self._wakeword:
                self._wakeword.unmute()
            self._drain_events()
            self._about_pending = False
        result = outcome.dispatched
        if result is not None and result.next_mode != "radio":
            self._pending_book_query = result.reader_query
            self._pending_book_chapter = result.reader_chapter
            self._enter(result.next_mode)
            return
        # Music only when asked for: otherwise blink blue and wait for the
        # wake word or the button.
        self._music_held = not (result is not None and result.starts_music)
        self.leds.set_mode("waiting" if self._music_held else "music_play")

    async def _radio_wait(self, voice_ctx) -> None:
        """Wait for wake word, button, or power-off in radio mode."""
        from oracle.commands import DispatchResult, dispatch_radio_command

        if self._wake_event is None:
            await asyncio.sleep(0.1)
            return

        # Clear any stale wake event
        self._wake_event.clear()

        # Poll: check wake event, buttons, and power switch
        while self._state == "radio" and self.power.is_on:
            self._handle_buttons()
            if self._state != "radio":
                return

            about = self._about_pending
            self._about_pending = False
            if about or self._wake_event.is_set():
                self._wake_event.clear()
                if about:
                    logger.info("Long press while waiting — about this device")
                else:
                    logger.info("Wake word triggered — radio command turn")

                # LED was already flipped to blue in the on_wake callback.

                self._begin_turn()
                # Did the request follow the wake word in one breath? Then
                # no chime: the detector's buffer is the start of the
                # recording. Only from quiet — over music the mic hears
                # the speaker.
                music_on = bool(self._player and self._player.is_playing)
                preroll_fn = None
                if not about and not music_on and await asyncio.to_thread(self._user_kept_talking):
                    logger.info("Request follows the wake word — no chime, using pre-roll")
                    preroll_fn = self._wakeword.audio_since_wake
                self._pause_music()
                player = self._get_player()
                catalog = player._catalog if player is not None else None
                # If dispatch raises (mic, STT, LLM, TTS), we still must
                # end the turn — otherwise the next wake never fires. Catch
                # locally so a transient failure doesn't tear the whole
                # event loop down.
                result = None
                try:
                    while True:
                        # "Ready to listen" chirp — synthesized in memory
                        # and played synchronously, so it neither pays the
                        # ~3.4s subprocess cost of the old MP3 chime nor
                        # leaks its tail into the recording (see
                        # oracle/chime.py).
                        if settings.wake_chime and preroll_fn is None and not about:
                            from oracle.chime import play_wake_chime

                            await asyncio.to_thread(play_wake_chime)
                        self._barge.clear()
                        abort = self._make_turn_abort()
                        earlier = result
                        result = await dispatch_radio_command(
                            player=player,
                            catalog=catalog,
                            vc=voice_ctx,
                            leds=self.leds,
                            should_abort=abort,
                            preroll_fn=preroll_fn,
                            # The long press asks the question for you.
                            **({"pre_text": _ABOUT_REQUEST} if about else {}),
                        )
                        result = self._keep_earlier(earlier, result, "radio")
                        if about:
                            # The passage ends "I'm listening" — so listen,
                            # unless it was stopped with the button.
                            about = False
                            if not abort() or self._barged_in():
                                if self._barged_in():
                                    self.leds.set_mode("q_listen")
                                continue
                            break
                        # "Librarian" over the answer: listen again — with
                        # the chime if they paused, without it (and keeping
                        # their first words) if they carried straight on.
                        if not self._barged_in():
                            break
                        self.leds.set_mode("q_listen")
                        preroll_fn = None
                        if await asyncio.to_thread(self._user_kept_talking):
                            logger.info("Request follows the barge-in — no chime, using pre-roll")
                            preroll_fn = self._wakeword.audio_since_wake
                except Exception:  # noqa: BLE001
                    logger.exception("dispatch_radio_command failed; recovering to radio")
                    await self._apologise(voice_ctx)
                    result = DispatchResult(next_mode="radio")
                finally:
                    self._end_turn()

                if result.next_mode == "radio":
                    if result.starts_music:
                        self._music_held = False
                    self.leds.set_mode("waiting" if self._music_held else "music_play")
                    if result.resume_channel and not self._music_held:
                        self._resume_music()
                else:
                    self._pending_book_query = result.reader_query
                    self._pending_book_chapter = result.reader_chapter
                    self._enter(result.next_mode)
                return

            await asyncio.sleep(0.05)

    # ---------------------------------------------------------------- reader

    def _get_reader(self, voice_ctx):
        """Lazily create the reading session (shares the voice TTS)."""
        if self._reader_session is not None:
            return self._reader_session
        try:
            from oracle.books.session import ReaderSession

            session = ReaderSession(tts=voice_ctx.tts)
            session.set_user(voice_ctx.user)
            if session.book_count() == 0:
                logger.info("Book library empty — reader disabled")
                session.close()
                return None
            self._reader_session = session
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Book reader unavailable: {e}")
            self._reader_session = None
        return self._reader_session

    async def _run_reader(self, voice_ctx) -> None:
        """Book channel: pick a book, read it aloud, service buttons + wake.

        Controls while reading: short press = pause/resume, long press =
        leave the book for the quiet waiting state. The wake word stays
        active (same reliability caveat as during music): "librarian" →
        reading pauses mid-sentence → chime → any command or question →
        reading resumes from that paragraph. Book choice by voice on entry
        ("read me Moby Dick" carries the title in; otherwise resume the
        current book, else ask).
        """
        from oracle.commands import DispatchResult
        from oracle.core import speak_text

        session = self._get_reader(voice_ctx)
        if session is None:
            await speak_text(voice_ctx, "The book archive isn't available.")
            self._enter("radio")
            return

        # Presses queued while something else was happening (e.g. button
        # mashing during a slow turn) are stale intents — acting on them
        # here caused rapid radio<->reader flapping. Start clean.
        self._drain_events()

        play_query: str | None = None
        while self._state == "reader" and self.power.is_on:
            query = self._pending_book_query
            self._pending_book_query = None

            # --- book selection (wake muted: we're prompting/announcing) ---
            if self._wakeword:
                self._wakeword.mute()
            try:
                book = None
                if query:
                    book = session.find_book(query)
                    if book is None:
                        await speak_text(
                            voice_ctx,
                            f"I couldn't find {query} in the archive. It holds public-domain "
                            "books, mostly from Project Gutenberg.",
                        )
                    elif not session.is_confident_match(query, book):
                        # A loose FTS hit must not start reading unasked.
                        book = await self._confirm_book(voice_ctx, session, query)
                if book is None and not query:
                    book = session.current_book()
                    if book is not None:
                        logger.info(f"Reader: resuming current book {book.title!r}")
                if book is None:
                    logger.info("Reader: no current book — asking")
                    book = await self._ask_which_book(voice_ctx, session)
                if book is None:
                    logger.info("Reader: no book chosen — back to music")
                    break

                if not session.start(book):
                    await speak_text(voice_ctx, "I couldn't open that book.")
                    break
                chapter_spec = self._pending_book_chapter
                self._pending_book_chapter = None
                await speak_text(voice_ctx, self._book_announcement(session, book, chapter_spec))
            finally:
                if self._wakeword:
                    self._wakeword.unmute()

            # --- reading loop: buttons + wake-word interrupts ---
            exit_requested = False
            switch: DispatchResult | None = None

            def should_stop() -> bool:
                return exit_requested or not self.power.is_on

            if self._wake_event is not None:
                self._wake_event.clear()
            read_task = asyncio.create_task(asyncio.to_thread(session.read_continuous, should_stop))
            to_waiting = False
            try:
                while not read_task.done():
                    for evt in self._drain_events():
                        self._state_writer.record_button(evt.kind, evt.duration)
                        if evt.kind == "long":
                            # Back to the "main menu": quiet, waiting.
                            logger.info("Long press in a book — back to waiting")
                            to_waiting = True
                            exit_requested = True
                        elif evt.kind == "short":
                            # Acts at once — no double press to wait for.
                            paused = session.toggle_pause()
                            self.leds.set_mode("book_paused" if paused else "book_read")
                    if self._wake_event is not None and self._wake_event.is_set():
                        self._wake_event.clear()
                        result = await self._reader_wake_turn(voice_ctx, session)
                        if result is not None:
                            switch = result
                            exit_requested = True
                    if not self.power.is_on:
                        exit_requested = True
                    await asyncio.sleep(0.05)
            finally:
                exit_requested = True
                await read_task
                session.stop()  # persists the bookmark

            if switch is None:
                if to_waiting:
                    self._stop_music()
                    self._music_held = True
                break  # finished or power-off → music; long press → waiting
            if switch.next_mode == "reader" and switch.reader_query:
                self._pending_book_query = switch.reader_query
                self._pending_book_chapter = switch.reader_chapter
                continue  # reselect and keep reading
            play_query = switch.play_query
            break

        self._drain_events()  # discard presses accumulated during reading
        if play_query:
            self._start_specific_music(play_query)
        if self._state == "reader":
            self._enter("radio")

    async def _reader_wake_turn(self, voice_ctx, session):
        """One wake-word turn during reading. Returns a DispatchResult when
        the reader loop must exit (channel switch / different book), else
        None (reading continues or stays paused)."""
        from oracle.commands import DispatchResult, dispatch_radio_command

        logger.info("Wake word triggered — book command turn")
        self._begin_turn()
        session.pause()  # aborts narration mid-sentence; bookmark saved
        player = self._get_player()
        result = None
        try:
            while True:
                if settings.wake_chime:
                    from oracle.chime import play_wake_chime

                    await asyncio.to_thread(play_wake_chime)
                self._barge.clear()
                earlier = result
                result = await dispatch_radio_command(
                    player=player,
                    catalog=player._catalog if player is not None else None,
                    vc=voice_ctx,
                    leds=self.leds,
                    should_abort=self._make_turn_abort(),
                    context="book",
                    reader=session,
                )
                result = self._keep_earlier(earlier, result, "reader")
                if not self._barged_in():
                    break
                self.leds.set_mode("book_listen")
        except Exception:  # noqa: BLE001
            logger.exception("book dispatch failed; resuming reading")
            await self._apologise(voice_ctx)
            result = DispatchResult("reader")
        finally:
            self._end_turn()

        if result.next_mode == "reader" and not result.reader_query:
            if result.resume_channel:
                session.resume()
                self.leds.set_mode("book_read")
            else:
                self.leds.set_mode("book_paused")  # awaiting button/wake
            return None
        return result

    def _start_specific_music(self, query: str) -> None:
        """Start playback of a searched-for track/artist (channel switch)."""
        self._music_held = False
        player = self._get_player()
        if player is None:
            return
        from oracle.commands import _play_query

        label = _play_query(player, player._catalog, query)
        logger.info(f"Channel switch to music: {query!r} -> {label!r}")

    async def _ask_which_book(self, voice_ctx, session):
        """Prompt for a title/author by voice and search the library."""
        from oracle.core import speak_text
        from oracle.stt import listen

        await speak_text(voice_ctx, "Which book? Say a title or an author.")
        try:
            _audio, text = listen(voice_ctx.stt, should_abort=lambda: not self.power.is_on)
        except (ValueError, OSError) as e:
            logger.warning(f"Mic unavailable for book choice: {e}")
            return None
        finally:
            voice_ctx.stt.unload()
        if not self.power.is_on:
            return None

        self.leds.set_mode("book_think")
        if not text.strip():
            await speak_text(voice_ctx, "I didn't catch that.")
            return None

        logger.info(f"Book request: {text!r}")
        book = session.find_book(text)
        if book is None:
            await speak_text(
                voice_ctx,
                f"I couldn't find {text.strip()} in the archive. It holds public-domain "
                "books, mostly from Project Gutenberg.",
            )
            return None
        if not session.is_confident_match(text, book):
            return await self._confirm_book(voice_ctx, session, text)
        return book

    async def _confirm_book(self, voice_ctx, session, query: str, max_asks: int = 3):
        """Offer the best candidates one at a time — "Did you mean X, by Y?"
        — and return the book the user accepts, or None.

        "No" moves to the next candidate; "no, the one by Thoreau" searches
        again with the correction added and offers that first; silence or
        anything unclear gives up. Before 2026-09-30 one "no" ended the
        request even when the right book was second in the list.
        """
        from oracle.books.session import parse_confirmation
        from oracle.core import speak_text
        from oracle.stt import listen

        candidates = session.find_books(query, n=max_asks)
        asked = 0
        while candidates and asked < max_asks:
            book = candidates.pop(0)
            asked += 1
            by = f", by {book.author}" if book.author else ""
            await speak_text(voice_ctx, f"Did you mean {book.title}{by}?")
            try:
                _audio, text = listen(
                    voice_ctx.stt, onset_timeout=6.0, should_abort=lambda: not self.power.is_on
                )
            except (ValueError, OSError) as e:
                logger.warning(f"Mic unavailable for confirmation: {e}")
                return None
            finally:
                voice_ctx.stt.unload()
            verdict, rest = parse_confirmation(text)
            logger.info(f"Book confirmation: {text!r} -> {verdict} {rest!r}")
            if verdict == "yes":
                return book
            if verdict == "correction":
                query = f"{query} {rest}"
                fresh = session.find_books(query, n=max_asks)
                if fresh and session.is_confident_match(query, fresh[0]):
                    return fresh[0]
                candidates = [c for c in fresh if c.id != book.id]
                continue
            if verdict == "unclear":
                break
        await speak_text(voice_ctx, "Okay. Say read me, and the title, when you know which one.")
        return None

    @staticmethod
    def _book_announcement(session, book, chapter_spec: str | None) -> str:
        """What to say once the book is open: resume point, fresh start
        (past the front matter), or the requested chapter."""
        title = f"{book.title}, by {book.author}" if book.author else book.title
        if chapter_spec:
            if chapter_spec == "next":
                ok = session.next_chapter()
                where = session.status_text() if ok else None
            elif chapter_spec == "previous":
                where = session.status_text() if session.prev_chapter() else None
            elif chapter_spec == "beginning":
                where = session.status_text() if session.restart() else None
            else:
                where = session.status_text() if session.goto_chapter(chapter_spec) else None
            if where:
                return f"{where}"
            return f"Resuming {book.title}. I couldn't find chapter {chapter_spec}."
        if session.started_fresh:
            status = session.status_text() or ""
            ch = status.split(", ", 1)[1] if ", " in status else ""
            return f"Reading {title}. Starting at {ch}" if ch else f"Reading {title}."
        return f"Resuming {session.status_text() or book.title}"

    # ---------------------------------------------------------------- music

    def _ensure_music(self) -> None:
        """Start music if not already playing (unless held by a "quiet")."""
        if self._music_held:
            return
        player = self._get_player()
        if player and not player.is_playing:
            player.play()

    def _pause_music(self) -> None:
        if self._player and self._player.is_playing:
            self._player.pause()

    def _resume_music(self) -> None:
        if self._player and self._player.is_playing:
            self._player.resume()

    def _stop_music(self) -> None:
        if self._player:
            self._player.stop()

    def _next_track(self) -> None:
        player = self._get_player()
        if player:
            player.next()

    def _next_album(self) -> None:
        player = self._get_player()
        if player:
            player.next_album()

    def _replay_track(self) -> None:
        player = self._get_player()
        if player:
            player.replay()

    def _idle(self) -> bool:
        """Nothing is happening: no music coming out of the speaker."""
        player = self._player
        return self._music_held or player is None or not player.is_playing or player.is_paused

    # ---------------------------------------------------------------- state

    def _enter(self, state: State) -> None:
        if state == self._state:
            return
        old = self._state
        logger.info(f"Mode: {old} -> {state}")
        self._state = state
        self._state_writer.set_mode(state)

        if state == "standby":
            self._stop_music()
            self.leds.set_mode("off")
        elif state == "radio":
            self.leds.set_mode("waiting" if self._music_held else "music_play")
            if old == "reader" and not self._music_held:
                self._resume_music()
        elif state == "reader":
            self._pause_music()
            self.leds.set_mode("book_read")

    def _on_power_change(self, is_on: bool) -> None:
        """Called from power switch thread — immediately update LED."""
        if not is_on:
            self.leds.set_mode("off")
            logger.info("Power off — LED off (immediate)")

    def _drain_events(self) -> list[ButtonEvent]:
        out: list[ButtonEvent] = []
        while True:
            try:
                out.append(self.button.events.get_nowait())
            except Empty:
                return out

    def _handle_buttons(self) -> None:
        """Button presses on the music channel and in the waiting state.
        (A book and a voice turn read the button themselves.)"""
        now = time.monotonic()
        for evt in self._drain_events():
            self._state_writer.record_button(evt.kind, evt.duration)
            if self._state != "radio":
                continue
            if self._idle():
                # Waiting quietly: a press is the wake word — never "put
                # the music on" (2026-09-28: Erik pressed to ask a question
                # and got a random album). A long press is "about me".
                self._pending_short_press = None
                if evt.kind == "long":
                    self._about_pending = True
                    self.leds.set_mode("q_think")
                elif self._wake_event is not None:
                    logger.info("Button press while waiting — opening the mic")
                    self.leds.set_mode("q_listen")
                    self._wake_event.set()
            elif evt.kind == "long":
                self._pending_short_press = None
                logger.info("Long press → next album")
                self._next_album()
            elif (
                self._pending_short_press is not None
                and now - self._pending_short_press < self._double_press_window
            ):
                self._pending_short_press = None
                logger.info("Double press → replay song")
                self._replay_track()
            else:
                self._pending_short_press = now

        # One press and no second: next song. A button that is down again
        # is the second press on its way (events arrive on release), so the
        # window stays open until the finger lifts.
        if self._pending_short_press is not None:
            if getattr(self.button, "pressed", False):
                self._pending_short_press = now
            elif now - self._pending_short_press >= self._double_press_window:
                self._pending_short_press = None
                if self._state == "radio" and not self._idle():
                    logger.info("Short press → next song")
                    self._next_track()

    def _publish_hardware(self) -> None:
        """Publish pot/power readings into the state file so the dashboard
        never touches the ADS1115 while this process owns it — two processes
        interleaving on the chip's single mux corrupt each other's reads.
        Runs in its own thread: the asyncio loop blocks during voice turns
        and telemetry must not gap (the dashboard would fall back to direct
        chip reads)."""
        from oracle.hardware.volume import get_volume_control

        try:
            ctl = get_volume_control()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"hw telemetry unavailable: {e}")
            return
        while not self._hw_stop.is_set():
            hw: dict = {"power_on": self.power.is_on, "button": self.button.level()}
            r = ctl.reading()
            if r is not None:
                hw["pot"] = {
                    "raw": r.raw,
                    "voltage": round(r.voltage, 3),
                    "pct": round(r.pct, 1),
                }
            self._state_writer.update(hw=hw)
            self._hw_stop.wait(0.5)

    def _make_turn_abort(self):
        """Abort check for one radio voice turn, and the turn's button
        reader. A short press while the radio talks pauses it (it says
        "Paused"; the next press carries on from that sentence) and is not
        an abort. A long press, or any press while the mic is open or the
        radio is thinking, ends the turn — as do power-off and a wake-word
        barge-in. Presses are consumed here so they don't later fire
        next-track; the latch keeps the whole turn (recording, LLM stream,
        TTS queue) aborted once tripped. Called from worker threads —
        Queue.get_nowait is thread-safe."""
        latch = {"hit": False}
        # From here on the radio may speak: the wake word can cut it off.
        self._barge_armed = self._in_turn

        def check() -> bool:
            if not self.power.is_on:
                return True
            if latch["hit"]:
                return True
            if self._barge.is_set():
                latch["hit"] = True
                return True
            try:
                evt = self.button.events.get_nowait()
            except Empty:
                return False
            self._state_writer.record_button(evt.kind, evt.duration)
            from oracle import audio

            if evt.kind == "short":
                if audio.speech_paused():
                    logger.info("Button press while paused — carrying on")
                    audio.resume_speech()
                    if self._led_before_pause:
                        self.leds.set_mode(self._led_before_pause)
                    self._led_before_pause = None
                    return False
                if audio.speech_pausable(grace=_SENTENCE_GAP_S):
                    logger.info("Button press while talking — paused")
                    self._led_before_pause = self.leds.mode
                    audio.pause_speech()
                    self.leds.set_mode("q_paused")
                    return False
            logger.info(f"Button {evt.kind}-press during voice turn — interrupting")
            latch["hit"] = True
            return True

        return check

    async def _shutdown(self, voice_ctx) -> None:
        from oracle import volume_bridge
        from oracle.hardware.volume import get_volume_control

        volume_bridge.stop()
        self._stop_music()
        if self._player:
            self._player.close()
        if self._reader_session:
            try:
                self._reader_session.close()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Reader close error: {e}")
        self._stop_wakeword()

        cleanup_ops = (
            self.button.cleanup,
            self.power.cleanup,
            self.leds.cleanup,
            get_volume_control().cleanup,
        )
        for op in cleanup_ops:
            try:
                op()
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Cleanup error in {op.__qualname__}: {e}")
        if voice_ctx is not None:
            try:
                from oracle.core import voice_close

                await voice_close(voice_ctx)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Voice close error: {e}")
        self._state_writer.clear()
