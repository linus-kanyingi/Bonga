"""Continuous listening: mic -> utterances -> translations, without stopping.

The structure exists for one reason: transcription takes seconds, and the
microphone must not stop while it happens. If recording and recognition
share a thread, every word spoken during a 3-second transcribe is lost —
and it is lost silently, which is worse.

So there are three:

    capture thread   PortAudio callback -> a queue of raw blocks
    segment loop     queue -> fixed frames -> VAD -> whole utterances
    worker thread    utterances -> pipeline -> results, one at a time

The worker is deliberately single-threaded. Two Whisper decodes in parallel
on a CPU do not go twice as fast; they contend and both get slower. What
matters instead is watching the backlog: if utterances arrive faster than
they are processed, the conversation is running away and the user needs to
know rather than wonder why the screen is behind.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from bonga.agreement import LocalAgreement
from bonga.audio.vad import UtteranceDetector, Utterance, VADConfig
from bonga.config import AudioConfig, SAMPLE_RATE
from bonga.pipeline import BongaPipeline, PipelineResult


@dataclass
class StreamStats:
    utterances: int = 0
    processed: int = 0
    dropped: int = 0
    total_audio: float = 0.0
    total_processing: float = 0.0
    max_backlog: int = 0

    @property
    def realtime_factor(self) -> float:
        if self.total_audio <= 0:
            return 0.0
        return self.total_processing / self.total_audio


@dataclass
class StreamEvent:
    """Something worth telling the user about."""
    kind: str                       # listening | speech_start | partial
                                    # | utterance | transcript | result
                                    # | error | backlog
    text: str = ""
    result: Optional[PipelineResult] = None
    utterance: Optional[Utterance] = None
    backlog: int = 0
    meta: dict = field(default_factory=dict)


class StreamingSession:
    """Listen continuously until stopped."""

    def __init__(
        self,
        pipeline: BongaPipeline,
        output_lang: str = "en",
        audio_config: Optional[AudioConfig] = None,
        vad_config: Optional[VADConfig] = None,
        on_event: Optional[Callable[[StreamEvent], None]] = None,
        max_backlog: int = 3,
        min_dispatch_seconds: float = 4.0,
        coalesce_gap: float = 1.2,
        partial_model: Optional[str] = None,
        partial_every: float = 2.5,
    ):
        self.pipeline = pipeline
        self.output_lang = output_lang
        self.audio_config = audio_config or AudioConfig()
        self.vad_config = vad_config or VADConfig()
        self.on_event = on_event or (lambda event: None)
        self.max_backlog = max_backlog

        # Coalescing. A Whisper decode costs about the same whatever you
        # feed it — measured on this machine, 0.69s of audio took 3.89s and
        # 5.25s took 3.79s, because the encoder always processes a 30-second
        # window. So the cost is per DECODE, not per second of speech.
        #
        # That makes short utterances ruinous. A session averaging 2.27s per
        # utterance ran at 1.82x realtime and fell behind; the same audio in
        # 5-second utterances would have run at roughly 0.8x. Every "um" and
        # "okay, so" sent on its own costs a full decode.
        #
        # So we hold finished utterances briefly and send them together,
        # unless enough silence has passed that the speaker has clearly
        # stopped and is waiting.
        self.min_dispatch_seconds = min_dispatch_seconds
        self.coalesce_gap = coalesce_gap
        self._pending: list = []
        self._pending_seconds = 0.0
        self._pending_deadline = 0.0

        self.detector = UtteranceDetector(self.vad_config,
                                          self.audio_config.sample_rate)
        self.stats = StreamStats()

        # PortAudio was reporting "input overflow": a callback every 30ms
        # is more round-trips into Python than the interpreter reliably
        # services while a decode is running. The VAD re-chunks to 30ms
        # frames itself, so a larger capture block costs nothing.
        self.capture_block_frames = max(self.audio_config.block_frames,
                                        int(0.1 * self.audio_config.sample_rate))

        # Live captions. The final transcript only exists after the speaker
        # pauses AND a full decode runs, which on a 20-second sentence means
        # staring at nothing for most of a minute. So a second, much smaller
        # model decodes the sentence-so-far every few seconds and we show
        # that as provisional text.
        #
        # It has to be a SMALL model. The good model costs ~3.8s per decode
        # and is busy with real turns; asking it for partials as well would
        # roughly double the load and put us back over realtime. `tiny`
        # costs about a second and is wrong often — which is fine for text
        # that is visibly provisional and gets replaced.
        self.partial_model = partial_model
        self.partial_every = partial_every
        # Each partial decode re-reads the whole sentence so far, so the
        # raw hypotheses rewrite themselves every tick. LocalAgreement
        # turns that stream into a settled prefix plus a flickering tail,
        # which is the difference between live captions you can read and
        # live captions you cannot.
        self.agreement = LocalAgreement()
        self.partial_cost = 0.0
        self._partial_asr = None
        self._partial_thread: Optional[threading.Thread] = None
        self._partial_lock = threading.Lock()
        self._partial_busy = False
        self._last_partial = 0.0

        self._blocks: "queue.Queue[np.ndarray]" = queue.Queue()
        self._work: "queue.Queue[Utterance]" = queue.Queue()
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None

    # --- control ----------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> StreamStats:
        """Block until stop() or KeyboardInterrupt."""
        from bonga.audio.devices import _sd

        sd = _sd()
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

        def callback(indata, _frames, _time, status):
            if status:
                self._emit(StreamEvent("error", text=str(status)))
            self._blocks.put(indata.copy().reshape(-1))

        frame_samples = self.detector.frame_samples
        carry = np.zeros(0, dtype=np.float32)

        with sd.InputStream(
            samplerate=self.audio_config.sample_rate,
            channels=self.audio_config.channels,
            dtype="float32",
            blocksize=self.capture_block_frames,
            device=self.audio_config.device,
            callback=callback,
        ):
            # Let the stream settle and the noise floor calibrate before
            # telling anyone to speak. Same lesson as the recorder.
            time.sleep(0.4)
            while not self._blocks.empty():
                try:
                    self._blocks.get_nowait()
                except queue.Empty:
                    break

            self._emit(StreamEvent("listening"))

            try:
                while not self._stop.is_set():
                    try:
                        block = self._blocks.get(timeout=0.1)
                    except queue.Empty:
                        # Still tick: if the microphone goes quiet entirely,
                        # anything held for coalescing must not sit there
                        # unsent waiting for audio that is not coming.
                        self._tick()
                        continue

                    carry = (np.concatenate([carry, block])
                             if carry.size else block)

                    while carry.size >= frame_samples:
                        frame = carry[:frame_samples]
                        carry = carry[frame_samples:]

                        was_speaking = self.detector.speaking
                        utterance = self.detector.feed(frame)

                        if self.detector.speaking and not was_speaking:
                            self._emit(StreamEvent("speech_start"))

                        if utterance is not None:
                            self._collect(utterance)

                    self._tick()
                    self._maybe_partial()
            except KeyboardInterrupt:
                pass

        # Whatever was mid-sentence when we stopped still deserves handling.
        tail = self.detector.flush()
        if tail is not None:
            self._collect(tail)
        self._flush_pending()

        self._work.join()
        self._stop.set()
        return self.stats

    # --- internals --------------------------------------------------------

    # --- live captions ----------------------------------------------------

    def _ensure_partial_asr(self):
        if self._partial_asr is not None or not self.partial_model:
            return self._partial_asr
        from bonga.asr.whisper_local import FasterWhisperASR
        from bonga.config import ASRConfig

        self._partial_asr = FasterWhisperASR(ASRConfig(
            model_size=self.partial_model,
            beam_size=1,             # provisional text: speed over quality
            temperature_fallback=False,
        ))
        return self._partial_asr

    def _maybe_partial(self) -> None:
        """Decode the sentence-so-far, if one is in progress and we are free."""
        if not self.partial_model or not self.detector.speaking:
            return

        now = time.perf_counter()
        if now - self._last_partial < self.partial_every:
            return
        with self._partial_lock:
            if self._partial_busy:
                return
            self._partial_busy = True
        self._last_partial = now

        audio = self.detector.current_audio()
        if audio is None or audio.size < self.audio_config.sample_rate:
            with self._partial_lock:
                self._partial_busy = False
            return

        def decode():
            try:
                asr = self._ensure_partial_asr()
                if asr is None:
                    return
                began = time.perf_counter()
                transcript = asr.transcribe(audio)
                cost = time.perf_counter() - began
                # The caption cannot refresh faster than one decode, and
                # Whisper's encoder always runs on a 30-second window, so
                # this number does not fall as the sentence gets shorter.
                # It is the real ceiling on how live the captions feel,
                # and it belongs on screen rather than in a comment.
                self.partial_cost = cost
                if transcript.text.strip():
                    added = self.agreement.feed(transcript.text)
                    self._emit(StreamEvent(
                        "partial", text=self.agreement.text,
                        meta={
                            "seconds": round(audio.size
                                             / self.audio_config.sample_rate, 1),
                            # The page draws these two differently, and a
                            # translator may act on `added` knowing it
                            # will never be withdrawn.
                            "settled": self.agreement.committed,
                            "tentative": self.agreement.tentative,
                            "added": added,
                            "raw": transcript.text,
                            "decode_ms": int(cost * 1000),
                        }))
            except Exception:
                pass       # provisional text is never worth an error
            finally:
                with self._partial_lock:
                    self._partial_busy = False

        threading.Thread(target=decode, daemon=True).start()

    def _collect(self, utterance: Utterance) -> None:
        """Hold an utterance, and send once it is worth a decode."""
        # The utterance is over, so the live caption for it is over too.
        # Without this the next sentence would be appended to the last
        # one's settled prefix and nothing would ever be committed again.
        self.agreement.reset()
        self._pending.append(utterance)
        self._pending_seconds += utterance.seconds

        # Be more patient with a scrap than with most of a sentence.
        #
        # Reading aloud produces fragments — "Four.", "Ulb." — separated by
        # pauses slightly longer than the coalescing window, so each one was
        # dispatched on its own and cost a full decode for one word. The
        # fix is to wait longer precisely when there is little to show for
        # waiting: a 0.7s scrap can afford several more seconds of patience,
        # while four seconds of speech should go now.
        patience = self.coalesce_gap
        if self._pending_seconds < 2.0:
            patience = self.coalesce_gap * 2.5
        elif self._pending_seconds < 3.5:
            patience = self.coalesce_gap * 1.5
        self._pending_deadline = time.perf_counter() + patience

        if (self._pending_seconds >= self.min_dispatch_seconds
                or utterance.truncated):
            self._flush_pending()

    def _tick(self) -> None:
        """Called from the segment loop: send anything that has waited."""
        if self._pending and time.perf_counter() >= self._pending_deadline:
            self._flush_pending()

    def _flush_pending(self) -> None:
        if not self._pending:
            return

        parts = self._pending
        self._pending = []
        self._pending_seconds = 0.0

        if len(parts) == 1:
            merged = parts[0]
        else:
            # Rejoin with a short gap so the recogniser still hears the
            # pauses as pauses and punctuates accordingly.
            gap = np.zeros(int(0.15 * self.audio_config.sample_rate),
                           dtype=np.float32)
            pieces = []
            for index, part in enumerate(parts):
                if index:
                    pieces.append(gap)
                pieces.append(part.audio)
            audio = np.concatenate(pieces).astype(np.float32, copy=False)
            merged = Utterance(
                audio=audio,
                seconds=audio.size / self.audio_config.sample_rate,
                peak=max(p.peak for p in parts),
                truncated=any(p.truncated for p in parts),
            )

        self._enqueue(merged, pieces=len(parts))

    def _enqueue(self, utterance: Utterance, pieces: int = 1) -> None:
        self.stats.utterances += 1
        self.stats.total_audio += utterance.seconds

        backlog = self._work.qsize()
        self.stats.max_backlog = max(self.stats.max_backlog, backlog)

        if backlog >= self.max_backlog:
            # Dropping is better than an ever-growing lag that the user
            # cannot see the end of. Say so out loud.
            self.stats.dropped += 1
            self._emit(StreamEvent(
                "backlog", backlog=backlog,
                text=(f"{backlog} utterances still waiting — dropped "
                      f"{utterance.seconds:.1f}s to catch up. "
                      f"The machine cannot keep this pace.")))
            return

        self._emit(StreamEvent("utterance", utterance=utterance,
                               backlog=backlog,
                               meta={"pieces": pieces}))
        self._work.put(utterance)

    def _process_loop(self) -> None:
        while not self._stop.is_set() or not self._work.empty():
            try:
                utterance = self._work.get(timeout=0.1)
            except queue.Empty:
                continue

            started = time.perf_counter()
            try:
                def heard(text, language):
                    self._emit(StreamEvent("transcript", text=text,
                                           meta={"language": language}))

                result = self.pipeline.process(
                    utterance.audio, output_lang=self.output_lang,
                    on_transcript=heard)
                elapsed = time.perf_counter() - started
                self.stats.processed += 1
                self.stats.total_processing += elapsed
                self._emit(StreamEvent(
                    "result", result=result, utterance=utterance,
                    backlog=self._work.qsize()))
            except Exception as exc:
                self.stats.total_processing += time.perf_counter() - started
                self._emit(StreamEvent(
                    "error",
                    text=f"{type(exc).__name__}: {exc}"))
            finally:
                self._work.task_done()

    def _emit(self, event: StreamEvent) -> None:
        try:
            self.on_event(event)
        except Exception:
            pass        # a broken display must never kill the session
