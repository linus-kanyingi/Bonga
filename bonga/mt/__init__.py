"""Machine translation backends."""

from typing import Optional

from bonga.config import MTConfig
from bonga.mt.base import Translation, Translator, split_sentences
from bonga.mt.nllb_local import NLLBTranslator
from bonga.mt.opus_local import OpusMTTranslator

__all__ = [
    "Translation",
    "Translator",
    "split_sentences",
    "NLLBTranslator",
    "OpusMTTranslator",
    "build_translator",
]


def build_translator(config: Optional[MTConfig] = None) -> Translator:
    """Factory. One place to add cloud backends later."""
    config = config or MTConfig()
    backend = config.backend.lower()

    if backend in ("nllb", "default"):
        return NLLBTranslator(config)
    if backend in ("opus", "opus-mt", "fast"):
        return OpusMTTranslator(config)

    raise ValueError(
        f"Unknown MT backend {config.backend!r}. Known: nllb, opus"
    )
