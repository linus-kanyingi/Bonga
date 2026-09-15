"""Choosing the recogniser per utterance instead of per session.

The failure this exists to fix, measured on a real sentence read aloud in
English while a Swahili-tuned model was loaded:

    spoken : "We are also refining the higher education funding model
              through new legislation currently before parliament..."
    heard  : "Ni ulegislashu karante liye bifopo pale ya manuti. Twanchiwa..."

100% word error, 80% character error. Not mishearing — a model fine-tuned
on Swahili writes whatever it hears using Swahili spelling and vocabulary,
because that is what it was taught to produce. English comes out as
plausible-looking Swahili nonsense.

Picking ONE model for a bilingual session cannot win. Measured here:

    stock small      en 14%   sw 93%
    swahili tuned    en 34%   sw 37%

Neither row is good. But the two failures are in different places, so
running the right one per utterance gets en 14% AND sw 37%.

The order matters. The general model goes first because it is the better
language DETECTOR — a specialised model is biased toward its own language
and will label English as Swahili, which is exactly the mistake we are
trying to undo. Its answer is also kept as-is when no specialist applies,
so a session in a language Whisper already handles costs one decode, not
two. Only an utterance that genuinely needs a specialist pays twice.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np

from bonga.asr.base import ASREngine, Transcript


class RoutingASR(ASREngine):
    """A general recogniser that hands off to a specialist when one fits."""

    #: Below this, the general model's language guess is too weak to act on
    #: — re-running a specialist on a coin flip costs a decode and can make
    #: things worse.
    MIN_ROUTE_CONFIDENCE = 0.50

    def __init__(
        self,
        primary: ASREngine,
        specialists: Optional[Dict[str, ASREngine]] = None,
        identifier=None,
        min_confidence: Optional[float] = None,
        expected: Optional[tuple] = None,
    ):
        self.primary = primary
        self.specialists = dict(specialists or {})
        self.lid = identifier
        self.min_confidence = (min_confidence if min_confidence is not None
                               else self.MIN_ROUTE_CONFIDENCE)
        self.expected = tuple(expected or ())
        self.name = (f"routed({primary.name} + "
                     f"{', '.join(sorted(self.specialists)) or 'none'})")
        self.routed = 0
        self.kept = 0

    # --- routing ----------------------------------------------------------

    def _decide(self, transcript: Transcript) -> Optional[str]:
        """Which specialist, if any, should redo this utterance."""
        if not self.specialists:
            return None

        language = transcript.language

        # The text often knows better than the audio label, especially on
        # a model that is confident about the wrong language.
        if self.lid is not None and transcript.text.strip():
            try:
                spans = self.lid.split(transcript.text, default=language)
                if spans:
                    by_lang: Dict[str, int] = {}
                    for span in spans:
                        by_lang[span.lang] = by_lang.get(span.lang, 0) + len(span.text)
                    language = max(by_lang.items(), key=lambda kv: kv[1])[0]
            except Exception:
                pass

        if language in self.specialists:
            if transcript.language_probability < self.min_confidence:
                return None
            return language

        # The general model produced a language nobody in this room speaks.
        #
        # Seen live: Swahili came back as Portuguese — "O de mim é o que eu
        # te vou ler naquele" — because stock Whisper cannot do Swahili and
        # reaches for whatever it can. Keeping that would be keeping a known
        # failure; the honest read is that the primary could not handle this
        # utterance, so hand it to the specialist rather than trust it.
        if self.expected and language not in self.expected:
            for code in self.expected:
                if code in self.specialists:
                    return code
        return None

    def transcribe(self, audio: np.ndarray,
                   language: Optional[str] = None) -> Transcript:
        # A caller who already knows the language skips the routing pass
        # entirely — no reason to ask a question we have been told.
        if language and language in self.specialists:
            return self.specialists[language].transcribe(audio, language=language)

        started = time.perf_counter()
        first = self.primary.transcribe(audio, language=language)

        target = self._decide(first)
        if target is None:
            self.kept += 1
            return first

        try:
            second = self.specialists[target].transcribe(audio, language=target)
        except Exception:
            self.kept += 1
            return first        # a broken specialist must not lose the turn

        # Keep the better transcript, but report the true total cost so the
        # realtime figure stays honest about what routing spent.
        self.routed += 1
        second.latency = time.perf_counter() - started
        second.backend = f"{self.primary.name} -> {self.specialists[target].name}"
        return second

    # --- lifecycle --------------------------------------------------------

    def warmup(self) -> float:
        started = time.perf_counter()
        self.primary.warmup()
        for engine in self.specialists.values():
            engine.warmup()
        return time.perf_counter() - started

    def close(self) -> None:
        self.primary.close()
        for engine in self.specialists.values():
            engine.close()


def build_routed_asr(expected, base_config, default_model: str = "small",
                     identifier=None, registry_path: Optional[str] = None):
    """Assemble a router from the registry, or a plain engine if pointless.

    Returns the primary engine unwrapped when no expected language has a
    specialised model — there is nothing to route between, and wrapping it
    would only add a layer to read through later.
    """
    import copy

    from bonga.asr.whisper_local import FasterWhisperASR
    from bonga.registry import REGISTRY_PATH, load_registry

    entries = load_registry(registry_path or REGISTRY_PATH)
    wanted = [code for code in (expected or []) if code in entries]

    primary_config = copy.copy(base_config)
    primary_config.model_size = default_model
    primary = FasterWhisperASR(primary_config)

    if not wanted:
        return primary

    specialists = {}
    for code in wanted:
        config = copy.copy(base_config)
        config.model_size = entries[code].model
        specialists[code] = FasterWhisperASR(config)

    return RoutingASR(primary, specialists, identifier=identifier,
                      expected=tuple(expected or ()))
