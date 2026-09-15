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
