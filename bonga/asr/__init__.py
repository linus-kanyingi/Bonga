"""Speech recognition backends."""

from bonga.asr.base import ASREngine, Segment, Transcript
from bonga.asr.router import RoutingASR, build_routed_asr
from bonga.asr.whisper_local import FasterWhisperASR, build_asr

__all__ = [
    "ASREngine", "Segment", "Transcript",
    "FasterWhisperASR", "build_asr",
    "RoutingASR", "build_routed_asr",
]
