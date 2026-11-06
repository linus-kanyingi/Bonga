"""The speech-recognition interface every ASR backend implements.

Keeping this tiny is the point. Swapping faster-whisper for a cloud API,
or for a fine-tuned Swahili model later, should mean writing one new class
and changing one string in the config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Segment:
    """One timestamped chunk of speech."""
    start: float
    end: float
    text: str
    #: The decoder's own mean log-probability for this segment. Whisper
    #: computes it on every decode and we used to throw it away. It is the
    #: only signal available for "how well did this language fit the
    #: audio", which is a different question from the language detector's
    #: argmax and, measured, a better-answered one.
    avg_logprob: Optional[float] = None


@dataclass
class Transcript:
    text: str
    language: str                     # ISO-639-1, e.g. "sw"
    language_probability: float       # 0..1, how sure the detector is
    segments: List[Segment] = field(default_factory=list)
    audio_seconds: float = 0.0        # length of the input audio
    latency: float = 0.0              # wall-clock seconds to transcribe
    backend: str = ""

    @property
    def realtime_factor(self) -> float:
        """latency / audio length. Below 1.0 means faster than real time."""
        if self.audio_seconds <= 0:
            return float("inf")
        return self.latency / self.audio_seconds

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def score(self) -> Optional[float]:
        """Duration-weighted mean log-probability over the segments.

        Weighted by duration because Whisper segments the same audio
        differently depending on which language it decodes into, so an
        unweighted mean would compare two different segmentations and
        call the difference a language difference.
        """
        total_seconds, total = 0.0, 0.0
        for segment in self.segments:
            if segment.avg_logprob is None:
                continue
            span = max(segment.end - segment.start, 0.0)
            total_seconds += span
            total += segment.avg_logprob * span
        if total_seconds <= 0:
            return None
        return total / total_seconds


class ASREngine(ABC):
    """Audio in, text plus a detected language out."""

    name: str = "asr"

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
    ) -> Transcript:
        """Transcribe mono float32 audio at 16 kHz.

        `language` is an ISO-639-1 code to force, or None to auto-detect.
        """

    def warmup(self) -> float:
        """Load weights and run one tiny inference.

        Returns seconds spent. Call this before timing anything real,
        otherwise the first measurement includes model loading and lies
        to you about latency.

        Errors are deliberately NOT caught. A model that fails to load
        must fail here, loudly, and not silently defer the download into
        the middle of someone's first recording.
        """
        import time

        started = time.perf_counter()
        silence = np.zeros(16_000, dtype=np.float32)
        self.transcribe(silence, language="en")
        return time.perf_counter() - started

    def close(self) -> None:
        """Release resources. Default is a no-op."""
