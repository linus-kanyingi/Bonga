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
from bonga.mt.base import looks_degenerate


class RoutingASR(ASREngine):
    """A general recogniser that hands off to a specialist when one fits."""

    #: How sure the general model must be before its language label alone is
    #: enough to route on.
    #:
    #: This used to VETO routing below the threshold, on the reasoning that
    #: acting on a coin-flip language guess could make things worse. It made
    #: things worse. Measured over 29 Swahili clips:
    #:
    #:     routed to the specialist   n=16   WER 46%   meaning kept 53%
    #:     kept on the general model  n=13   WER 98%   meaning kept 28%
    #:
    #: and every single clip in that second group was there because
    #: confidence fell below this number. The veto fired exactly when the
    #: general model was floundering and handed the turn to the model least
    #: able to save it. Low confidence is the CASE for asking the specialist,
    #: not against it: a model unsure what language it just heard is a model
    #: telling you it is out of its depth.
    #:
    #: So the threshold now only governs a label with no other support. When
    #: the text itself reads as a language we have a specialist for, that is
    #: evidence enough and the specialist runs whatever the confidence.
    MIN_ROUTE_CONFIDENCE = 0.50

    def __init__(
        self,
        primary: ASREngine,
        specialists: Optional[Dict[str, ASREngine]] = None,
        identifier=None,
        min_confidence: Optional[float] = None,
        expected: Optional[tuple] = None,
        verify_by_decoding: bool = True,
    ):
        self.primary = primary
        self.specialists = dict(specialists or {})
        self.lid = identifier
        self.min_confidence = (min_confidence if min_confidence is not None
                               else self.MIN_ROUTE_CONFIDENCE)
        self.expected = tuple(expected or ())
        # When the detector gives no usable answer, decode each expected
        # language and compare the model's own scores instead of guessing.
        # Switchable so the trade can be re-measured rather than believed:
        # scripts\probe_language_id.py is what measured it.
        self.verify_by_decoding = verify_by_decoding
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
        from_text = False

        # The text often knows better than the audio label, especially on
        # a model that is confident about the wrong language.
        if self.lid is not None and transcript.text.strip():
            try:
                spans = self.lid.split(transcript.text, default=language)
                if spans:
                    by_lang: Dict[str, int] = {}
                    for span in spans:
                        by_lang[span.lang] = by_lang.get(span.lang, 0) + len(span.text)
                    total = sum(by_lang.values()) or 1
                    winner, top = max(by_lang.items(), key=lambda kv: kv[1])
                    # A verdict only counts if it is decisive. This used to
                    # be `from_text = True` whenever the identifier returned
                    # anything at all, so a dead heat spoke with the same
                    # authority as a unanimous read — and since from_text
                    # BLOCKS the low-confidence fallback, a dead heat could
                    # shut down the only mechanism able to catch the error.
                    #
                    # Seen on sw-01: Swahili decoded as Portuguese, "Habear
                    # e assuboir. O mesmo card eleu." The identifier split
                    # it 18 characters English to 18 Swahili, max() broke
                    # the tie toward English, English is expected and has no
                    # specialist, so the router concluded nothing needed
                    # doing and kept the Portuguese.
                    from_text = (top / total) >= self.MIN_TEXT_SHARE
                    if from_text:
                        # Only adopt the text's verdict when it counts.
                        # Adopting it anyway and merely declining to SAY
                        # it was from the text is the worst of both: the
                        # audio's label is discarded and the fallback is
                        # told to trust a reading we just rejected.
                        language = winner
            except Exception:
                pass

        if language in self.specialists:
            # Confident, or the text agrees: either way, run the specialist.
            if from_text or transcript.language_probability >= self.min_confidence:
                return language

        # Unsure about the audio, AND the text gave no usable read. The
        # general model is floundering; the specialist is the only one with
        # a chance.
        #
        # `from_text` is the guard that keeps this from becoming its own bug.
        # A quiet English sentence can come back at 30% confidence, and
        # sending that to a Swahili model would wreck a turn the general
        # model had right. If the identifier could read the text at all, its
        # verdict stands — including its verdict that this is a language we
        # have no specialist for.
        if (not from_text
                and transcript.language_probability < self.min_confidence):
            return self.FALLBACK

        # The general model produced a language nobody in this room speaks.
        #
        # Seen live: Swahili came back as Portuguese — "O de mim é o que eu
        # te vou ler naquele" — because stock Whisper cannot do Swahili and
        # reaches for whatever it can. Keeping that would be keeping a known
        # failure; the honest read is that the primary could not handle this
        # utterance, so hand it to the specialist rather than trust it.
        if self.expected and language not in self.expected:
            return self.FALLBACK
        return None

    #: Returned by _decide() to mean "the detector was no help; find out
    #: by decoding" rather than naming a specialist outright.
    FALLBACK = "?"

    #: How much of the text the winning language must account for before
    #: the text identifier is allowed to overrule the audio. Below this,
    #: the read is treated as no read at all.
    #:
    #: Worth knowing why this can be relaxed now when it could not before:
    #: this guard was written when failing it meant "blindly hand the clip
    #: to the only specialist available", which on an English sentence was
    #: a disaster. Failing it now means "decode each expected language and
    #: compare" — a measurement. The cost of saying "I do not know" fell,
    #: so the bar for claiming to know can rise.
    MIN_TEXT_SHARE = 0.60

    def _identify(self, audio: np.ndarray, first: Transcript):
        """Decode once per expected language and keep the best-scoring one.

        This replaces a guess. The old fallback walked `expected` and took
        the first language that happened to have a specialist, which on
        this project means it could only ever answer "Swahili" — English
        is expected too, but has no specialist, so "it is probably
        English" was not an outcome the code could produce. English audio
        the detector was unsure about therefore went to a Swahili decoder
        and came back as grammatical Swahili nonsense.

        Measured on 16 single-language clips before this was written:
        Whisper's own language argmax was right 10 times, decoding each
        candidate and comparing the model's mean log-probability was right
        16. On the three English clips that fail today the detector said
        Bengali, Arabic and Persian; the comparison says English on all
        three, by margins of 0.2 to 1.1.

        The decodes are not thrown away — whichever wins IS the transcript,
        so this costs one extra decode on the fallback path rather than a
        decode plus a re-decode.

        Returns (best, attempts): `best` is None when nothing could be
        scored, and `attempts` always carries the decodes that were made
        so the caller never pays for the same decode twice.
        """
        attempts = {}
        for code in self.expected:
            engine = self.specialists.get(code, self.primary)
            try:
                attempt = engine.transcribe(audio, language=code)
            except Exception:
                continue
            if attempt.text.strip() and not looks_degenerate(attempt.text):
                attempts[code] = attempt

        scored = {c: a.score for c, a in attempts.items()
                  if a.score is not None}
        if not scored:
            # Nothing scoreable. Hand back what was decoded anyway so the
            # caller can reuse it: these decodes have already been paid
            # for, and re-running the specialist to reach the same answer
            # would spend the most expensive thing in the pipeline twice.
            return None, attempts
        best = max(scored, key=scored.get)
        return attempts[best], attempts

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

        if target == self.FALLBACK:
            if not self.verify_by_decoding:
                # The old behaviour, kept switchable so the trade stays
                # measurable rather than becoming folklore.
                target = next((c for c in self.expected
                               if c in self.specialists), None)
                if target is None:
                    self.kept += 1
                    return first
            else:
                decided, attempts = self._identify(audio, first)
                if decided is not None:
                    self.routed += 1
                    decided.latency = time.perf_counter() - started
                    decided.backend = f"{self.primary.name} -> identified"
                    return decided
                # No candidate produced a usable score — an engine that
                # reports no log-probabilities, or every decode empty.
                # Falling through to "keep the primary" would be a
                # regression: the primary is the transcript we already
                # judged unusable. Do what the old code did and give the
                # specialist its chance.
                target = next((c for c in self.expected
                               if c in self.specialists), None)
                if target is None:
                    self.kept += 1
                    return first
                already = attempts.get(target)
                if already is not None:
                    self.routed += 1
                    already.latency = time.perf_counter() - started
                    already.backend = (f"{self.primary.name} -> "
                                       f"{self.specialists[target].name}")
                    return already

        try:
            second = self.specialists[target].transcribe(audio, language=target)
        except Exception:
            self.kept += 1
            return first        # a broken specialist must not lose the turn

        # Now that routing fires on LOW confidence too, it runs on the hardest
        # audio in the session — exactly where a specialist is most likely to
        # return nothing or a repetition loop. Overwriting a usable transcript
        # with that would turn this fix into a regression.
        from bonga.mt.base import looks_degenerate

        if not second.text.strip() and first.text.strip():
            self.kept += 1
            return first
        if looks_degenerate(second.text) and not looks_degenerate(first.text):
            self.kept += 1
            return first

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
