"""The translation interface every MT backend implements."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List


@dataclass
class Translation:
    text: str
    source_lang: str
    target_lang: str
    latency: float = 0.0
    backend: str = ""


class Translator(ABC):
    """Text in one language, text in another."""

    name: str = "mt"

    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str) -> Translation:
        """Translate between two ISO-639-1 codes."""

    def supports(self, source_lang: str, target_lang: str) -> bool:
        return True

    def warmup(self, source_lang: str = "en", target_lang: str = "sw") -> float:
        """Load weights and run one tiny translation.

        Errors are deliberately NOT caught — see ASREngine.warmup for why.
        """
        import time

        started = time.perf_counter()
        self.translate("Hello.", source_lang, target_lang)
        return time.perf_counter() - started

    def close(self) -> None:
        """Release resources. Default is a no-op."""


# --- shared helper ---------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def repetition_ratio(text: str, window: int = 4) -> float:
    """How much of this text is repeated n-grams. 0.0 = none, ~1.0 = a loop.

    Translation models degenerate into loops when fed noise. Detecting it
    afterwards matters because the symptom looks like a translation bug but
    is really an upstream recognition failure — and pointing at the wrong
    layer costs hours.
    """
    words = text.split()
    if len(words) < window * 2:
        return 0.0

    grams = [" ".join(words[i:i + window])
             for i in range(len(words) - window + 1)]
    if not grams:
        return 0.0
    unique = len(set(grams))
    return 1.0 - (unique / len(grams))


def looks_degenerate(text: str, threshold: float = 0.5) -> bool:
    """True when the text is mostly the same phrase over and over."""
    return repetition_ratio(text) >= threshold


def split_sentences(text: str, max_chars: int = 400) -> List[str]:
    """Break text into sentence-ish pieces.

    Sequence-to-sequence translation models are trained on single sentences
    and degrade badly on long paragraphs — they truncate, or drop clauses
    silently. Splitting first is not an optimization, it is a correctness fix.
    """
    text = text.strip()
    if not text:
        return []

    pieces = [p.strip() for p in _SENTENCE_END.split(text) if p.strip()]

    # Whisper sometimes returns one long unpunctuated run. Fall back to
    # splitting on commas, then on hard length, so nothing gets truncated.
    out: List[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            out.append(piece)
            continue
        chunks, current = [], ""
        for part in piece.split(","):
            candidate = f"{current},{part}" if current else part
            if len(candidate) > max_chars and current:
                chunks.append(current.strip())
                current = part
            else:
                current = candidate
        if current.strip():
            chunks.append(current.strip())
        for chunk in chunks:
            while len(chunk) > max_chars:
                out.append(chunk[:max_chars].strip())
                chunk = chunk[max_chars:]
            if chunk.strip():
                out.append(chunk.strip())
    return out
