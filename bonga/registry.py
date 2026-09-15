"""Which recogniser to use for which language.

The thing that took us a while to see: "Whisper is bad at this" is not a
property of Whisper, it is a property of Whisper *for a given language*.
Its training data is overwhelmingly English and major European languages,
so at `small` it transcribes Spanish and French well, Russian and Chinese
acceptably, and Swahili not at all. Same model, same machine, same speaker.

That has a design consequence. There is no single "make it better" fix,
because there is no single quality level to fix. Instead:

  * languages Whisper already handles      -> use the stock model
  * languages Whisper handles badly        -> point them at a specialised
                                              model, per language

So this module is a lookup table, not a model. Register a better model for
Swahili and Swahili improves while nothing else changes. Register one for
Hausa later and the same thing happens again. That is the shape the project
needs if it is going to serve many languages rather than two.

Nothing here is a measurement. The tiers are *expectations* — a starting
point for deciding what to test first. `scripts/compare_models.py` produces
the actual numbers, and a measured number always beats a tier.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from bonga.config import LANGUAGES

#: Where per-language model overrides live. Editable by hand; written by
#: scripts/convert_model.py when a conversion succeeds.
REGISTRY_PATH = os.path.join("models", "registry.json")


# How well stock multilingual Whisper is expected to do, by language.
#   strong  — usable at `small`, close to English quality
#   good    — usable at `small`, more errors on names and numbers
#   fair    — needs `medium`, or a specialised model
#   weak    — stock Whisper is not usable; needs a specialised model
TIERS: Dict[str, str] = {
    "en": "strong", "es": "strong", "fr": "strong", "pt": "strong",
    "de": "strong", "it": "strong", "nl": "strong",

    "pl": "good", "ru": "good", "uk": "good", "tr": "good",
    "ja": "good", "zh": "good", "id": "good", "af": "good",

    "ko": "fair", "hi": "fair", "ar": "fair", "vi": "fair",
    "th": "fair", "fa": "fair", "he": "fair", "bn": "fair",
    "ta": "fair", "ur": "fair",

    "sw": "weak", "am": "weak", "so": "weak",
    "yo": "weak", "ha": "weak", "zu": "weak",
}

TIER_NOTES = {
    "strong": "stock whisper-small is fine",
    "good": "stock whisper-small works; expect errors on names and numbers",
    "fair": "needs medium, or a specialised model",
    "weak": "stock whisper is NOT usable — register a specialised model",
}

TIER_ORDER = ["strong", "good", "fair", "weak"]


@dataclass
class ModelEntry:
    """A recogniser registered for one language."""
    language: str
    model: str                     # whisper size, HF repo, or local path
    note: str = ""
    measured_wer: Optional[float] = None

    def describe(self) -> str:
        score = (f"{self.measured_wer:.0%} WER measured"
                 if self.measured_wer is not None else "not yet measured")
        return f"{self.model}  ({score})"


def tier(language: str) -> str:
    return TIERS.get(language, "unknown")


def expectation(language: str) -> str:
    return TIER_NOTES.get(tier(language), "no expectation recorded")


# --- the registry file -----------------------------------------------------

def load_registry(path: str = REGISTRY_PATH) -> Dict[str, ModelEntry]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return {}

    entries: Dict[str, ModelEntry] = {}
    for code, value in raw.items():
        if isinstance(value, str):
            entries[code] = ModelEntry(code, value)
        elif isinstance(value, dict) and value.get("model"):
            entries[code] = ModelEntry(
                language=code,
                model=value["model"],
                note=value.get("note", ""),
                measured_wer=value.get("measured_wer"),
            )
    return entries


def save_registry(entries: Dict[str, ModelEntry],
                  path: str = REGISTRY_PATH) -> str:
    payload = {
        code: {
            "model": entry.model,
            "note": entry.note,
            "measured_wer": entry.measured_wer,
        }
        for code, entry in sorted(entries.items())
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return os.path.abspath(path)


def register(language: str, model: str, note: str = "",
             measured_wer: Optional[float] = None,
             path: str = REGISTRY_PATH) -> str:
    entries = load_registry(path)
    entries[language] = ModelEntry(language, model, note, measured_wer)
    return save_registry(entries, path)


# --- choosing a model ------------------------------------------------------

def model_for(language: Optional[str], default: str = "small",
              path: str = REGISTRY_PATH) -> str:
    """Best registered recogniser for this language, else the default."""
    if not language:
        return default
    entry = load_registry(path).get(language)
    return entry.model if entry else default


def model_for_session(expected: List[str], default: str = "small",
                      path: str = REGISTRY_PATH) -> str:
    """Pick one model for a session that may involve several languages.

    **The weakest language decides.** Only one recogniser gets to run on a
    code-switched utterance, so the right question is not "which model is
    best on average" but "which language is closest to unusable".

    Measured on this project, for a Swahili+English conversation:

        stock small      en 14%   sw 93%   <- Swahili is nothing
        swahili tuned    en 34%   sw 37%   <- both usable

    English gets worse and the session gets dramatically better, because
    93% word error is not a language you can hold a conversation in and
    34% is. An earlier version of this required EVERY expected language to
    be registered before using a specialised model, so asking for "sw,en"
    silently fell back to stock small and the Swahili model never ran.
    """
    if not expected:
        return default

    entries = load_registry(path)

    def weakness(code: str) -> int:
        level = tier(code)
        return TIER_ORDER.index(level) if level in TIER_ORDER else 0

    for code in sorted(expected, key=weakness, reverse=True):
        if code in entries:
            return entries[code].model
    return default


def needs_attention(languages: Optional[List[str]] = None) -> List[str]:
    """Languages that will not work with the stock model and have no override."""
    codes = languages or list(LANGUAGES)
    entries = load_registry()
    return [
        code for code in codes
        if tier(code) in ("weak", "fair") and code not in entries
    ]
