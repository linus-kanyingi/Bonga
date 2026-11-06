"""Whisper running locally on the CPU via faster-whisper / CTranslate2.

Notes that matter for CPU:
  * compute_type="int8" is roughly 3-4x faster than float32 with a small
    accuracy cost. On CPU it is the only sensible default.
  * beam_size=1 (greedy) roughly halves latency versus beam_size=5. We start
    greedy and measure whether beams actually buy us anything in Step 2.
  * condition_on_previous_text=False. It helps fluency on long recordings but
    causes runaway repetition loops on short conversational chunks, which is
    exactly what we feed it.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from bonga.asr.base import ASREngine, Segment, Transcript
from bonga.config import ASRConfig, SAMPLE_RATE

_MODEL_NOTES = {
    "tiny": "~75 MB, fast, poor Swahili — smoke tests only",
    "base": "~145 MB, still weak on Swahili",
    "small": "~480 MB, the CPU sweet spot",
    "medium": "~1.5 GB, better Swahili, ~3x slower than small",
    "large-v3": "~3 GB, best quality, too slow for live CPU use",
}


class FasterWhisperASR(ASREngine):
    """Local Whisper. Loads lazily so constructing this is cheap."""

    def __init__(self, config: Optional[ASRConfig] = None, cpu_threads: int = 0):
        self.config = config or ASRConfig()
        self.cpu_threads = cpu_threads          # 0 = let CTranslate2 decide
        self.name = f"faster-whisper:{self.config.model_size}"
        self._model = None
        self._load_seconds = 0.0
        self._vad_available = self.config.vad_filter

    # --- model lifecycle ---------------------------------------------------

    @property
    def model(self):
        if self._model is None:
            self._model = self._load()
        return self._model

    def _load(self):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed.\n"
                "  pip install faster-whisper"
            ) from exc

        size = self.config.model_size
        note = _MODEL_NOTES.get(size, "")
        print(f"  loading whisper '{size}' ({self.config.compute_type}) {note}")
        print("  first run downloads weights; later runs load from cache.")

        started = time.perf_counter()
        try:
            model = WhisperModel(
                size,
                device=self.config.device,
                compute_type=self.config.compute_type,
                cpu_threads=self.cpu_threads,
            )
        except ValueError as exc:
            # Most often: this CPU cannot do the requested compute type.
            if "compute type" in str(exc).lower():
                print(f"  {self.config.compute_type} unsupported here, "
                      f"falling back to float32")
                model = WhisperModel(
                    size, device=self.config.device, compute_type="float32",
                    cpu_threads=self.cpu_threads,
                )
            else:
                raise
        self._load_seconds = time.perf_counter() - started
        print(f"  loaded in {self._load_seconds:.1f}s")
        return model

    @property
    def load_seconds(self) -> float:
        return self._load_seconds

    # --- inference ---------------------------------------------------------

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
    ) -> Transcript:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        audio_seconds = audio.size / SAMPLE_RATE

        # Force the config's language unless the caller overrides it.
        forced = language if language is not None else self.config.language

        started = time.perf_counter()
        segments, info = self._run(audio, forced)
        collected = [
            Segment(start=s.start, end=s.end, text=s.text.strip(),
                    avg_logprob=(float(s.avg_logprob)
                                 if getattr(s, "avg_logprob", None) is not None
                                 else None))
            for s in segments                      # generator — consuming it does the work
        ]
        latency = time.perf_counter() - started

        text = " ".join(s.text for s in collected if s.text).strip()

        return Transcript(
            text=text,
            language=info.language,
            language_probability=float(info.language_probability or 0.0),
            segments=collected,
            audio_seconds=audio_seconds,
            latency=latency,
            backend=self.name,
        )

    def _run(self, audio: np.ndarray, language: Optional[str]):
        temperatures = (
            [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            if self.config.temperature_fallback
            else [0.0]
        )
        kwargs = dict(
            language=language,
            beam_size=self.config.beam_size,
            condition_on_previous_text=False,
            vad_filter=self._vad_available,
            temperature=temperatures,
            # Whisper loops on audio it cannot decode — we watched it emit
            # "ni mwazu ni mwazu ni mwazu" for four hundred characters.
            # With temperature retries off there is no escape hatch, so the
            # loop has to be prevented at decode time instead. This costs
            # nothing, unlike retrying the whole window six times.
            repetition_penalty=self.config.repetition_penalty,
            no_repeat_ngram_size=self.config.no_repeat_ngram_size,
        )

        if self.config.initial_prompt:
            kwargs["initial_prompt"] = self.config.initial_prompt
        if self.config.hotwords:
            # Not every faster-whisper build accepts hotwords; dropped below
            # if this one does not rather than failing the whole decode.
            kwargs["hotwords"] = self.config.hotwords
        try:
            return self.model.transcribe(audio, **kwargs)
        except TypeError as exc:
            if "hotwords" in str(exc) and "hotwords" in kwargs:
                kwargs.pop("hotwords")
                return self.model.transcribe(audio, **kwargs)
            raise
        except Exception as exc:
            # Silero VAD needs onnxruntime; if it is missing or broken,
            # transcribing without it is better than failing outright.
            if self._vad_available and (
                "onnx" in str(exc).lower() or "vad" in str(exc).lower()
            ):
                print(f"  VAD filter unavailable ({exc}); continuing without it")
                self._vad_available = False
                kwargs["vad_filter"] = False
                return self.model.transcribe(audio, **kwargs)
            raise

    def close(self) -> None:
        self._model = None


def build_asr(config: Optional[ASRConfig] = None) -> ASREngine:
    """Factory. One place to add cloud backends later."""
    config = config or ASRConfig()
    backend = config.backend.lower()

    if backend in ("faster-whisper", "whisper", "local"):
        return FasterWhisperASR(config)

    raise ValueError(
        f"Unknown ASR backend {config.backend!r}. Known: faster-whisper"
    )
