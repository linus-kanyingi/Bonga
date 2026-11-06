"""Wiring: audio -> transcript -> one chosen output language.

The design in one sentence: **the listener picks the output language, and
everything they hear arrives in it, no matter how many languages the speaker
used.**

That is deliberately not "detect the language and translate to the other
one". Real speech is code-switched — "Lakini sasa hii microphone, inafanya
kweli?" is Swahili with an English noun in it, and a Nairobi conversation
moves between languages inside a single sentence. A pipeline built around
one language per utterance cannot represent that.

So instead:

    1. transcribe, letting Whisper produce whatever mix it heard
    2. split the transcript into language spans (bonga.lid)
    3. translate each span that is not already the output language
    4. leave spans that already match alone

Step 4 matters more than it looks. If you said something in English and want
English out, sending it through the translator anyway would paraphrase your
own words back at you. Passthrough keeps what you actually said.

The output language is free: speak English and Swahili, read French.
Ask for ORIGINAL and you get the transcript exactly as spoken, mixed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from bonga.asr.base import ASREngine, Transcript
from bonga.config import (
    ORIGINAL,
    BongaConfig,
    SAMPLE_RATE,
    get_language,
    is_known,
    can_translate,
)
from bonga.lid import Span, default_identifier, summarize
from bonga.mt.base import Translator, looks_degenerate

#: Below this, Whisper's language guess is not worth acting on.
LANGUAGE_CONFIDENCE_FLOOR = 0.60


@dataclass
class OutputPiece:
    """One span of the final text, and where it came from."""
    text: str
    source_lang: str
    translated: bool

    def __str__(self) -> str:
        mark = "~" if self.translated else "="
        return f"{mark} [{self.source_lang}] {self.text}"


@dataclass
class PipelineResult:
    transcript: Transcript          # what was heard, as spoken
    output_text: str                # what to show, in output_lang
    output_lang: str
    pieces: List[OutputPiece] = field(default_factory=list)
    spans: List[Span] = field(default_factory=list)
    audio_seconds: float = 0.0
    transcribe_latency: float = 0.0
    translate_latency: float = 0.0
    total_latency: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def realtime_factor(self) -> float:
        if self.audio_seconds <= 0:
            return float("inf")
        return self.total_latency / self.audio_seconds

    @property
    def is_code_switched(self) -> bool:
        return len({s.lang for s in self.spans}) > 1

    @property
    def languages_heard(self):
        return summarize(self.spans)


class BongaPipeline:
    """One clip in; one chosen output language out."""

    def __init__(
        self,
        asr: Optional[ASREngine] = None,
        translator: Optional[Translator] = None,
        config: Optional[BongaConfig] = None,
        identifier=None,
    ):
        from bonga.asr import build_asr
        from bonga.mt import build_translator

        self.config = config or BongaConfig()
        self.translator = translator or build_translator(self.config.mt)
        # Restricting the text identifier to the languages actually in the
        # room makes it both faster and far less imaginative about a
        # three-word phrase.
        if identifier is not None:
            self.lid = identifier
        elif self.config.expected_langs:
            from bonga.lid import LanguageIdentifier

            self.lid = LanguageIdentifier(list(self.config.expected_langs))
        else:
            self.lid = default_identifier()

        if asr is not None:
            self.asr = asr
        elif (self.config.route_by_language and self.config.expected_langs):
            from bonga.asr.router import build_routed_asr

            self.asr = build_routed_asr(
                self.config.expected_langs, self.config.asr,
                default_model="small", identifier=self.lid,
            )
        else:
            self.asr = build_asr(self.config.asr)

    # --- setup ------------------------------------------------------------

    def warmup(self, output_lang: Optional[str] = None) -> float:
        """Load both models up front.

        This must finish completely before any recording starts. If a model
        is still downloading when the user is told to speak, they wait
        mid-sentence and the first latency measurement is meaningless.
        """
        started = time.perf_counter()

        print("  [1/2] speech recognition")
        asr_seconds = self.asr.warmup()
        print(f"        ready in {asr_seconds:.1f}s")

        target = output_lang or self.config.output_lang
        if target == ORIGINAL:
            print("  [2/2] translation — skipped (output is 'original')")
        else:
            print("  [2/2] translation")
            source = "sw" if target != "sw" else "en"
            mt_seconds = self.translator.warmup(source, target)
            print(f"        ready in {mt_seconds:.1f}s")

        elapsed = time.perf_counter() - started
        print(f"\n  models ready ({elapsed:.1f}s). "
              f"Later runs load from cache in seconds.\n")
        return elapsed

    # --- the work ---------------------------------------------------------

    def process(
        self,
        audio: np.ndarray,
        output_lang: Optional[str] = None,
        source_lang: Optional[str] = None,
        on_transcript=None,
    ) -> PipelineResult:
        """Run the pipeline.

        `on_transcript(text, language)` fires the moment recognition
        finishes, before translation starts. Translation of a long turn
        costs seconds — up to 9.4s measured — and there is no reason to
        make the speaker stare at nothing while it runs when the words
        they just said are already known.
        """
        started = time.perf_counter()
        notes: List[str] = []
        audio_seconds = audio.size / SAMPLE_RATE

        target = output_lang or self.config.output_lang
        forced = source_lang if source_lang is not None else self.config.source_lang

        if target != ORIGINAL and not is_known(target):
            raise ValueError(
                f"Cannot output {target!r} — Bonga has no mapping for it. "
                f"Add it to LANGUAGES in bonga/config.py."
            )

        # 1. transcribe
        transcript = self.asr.transcribe(audio, language=forced)

        if on_transcript is not None and transcript.text.strip():
            try:
                on_transcript(transcript.text, transcript.language)
            except Exception:
                pass        # a display problem must not lose the turn

        if transcript.is_empty:
            notes.append("no speech found in the audio.")
            return PipelineResult(
                transcript=transcript, output_text="", output_lang=target,
                audio_seconds=audio_seconds,
                transcribe_latency=transcript.latency,
                total_latency=time.perf_counter() - started, notes=notes,
            )

        # 2. reject impossible language labels before they reach anything
        expected = tuple(self.config.expected_langs or ())
        detected = transcript.language

        if expected and detected not in expected and not forced:
            notes.append(
                f"Whisper labelled this '{detected}', which is not one of "
                f"the languages you said would be spoken "
                f"({', '.join(expected)}). Short or accented audio makes it "
                f"guess from all 99 it knows. Ignoring the label."
            )
            transcript.language = expected[0]
            transcript.language_probability = min(
                transcript.language_probability, 0.5)

        # 3. what languages are actually in there
        fallback = transcript.language if is_known(transcript.language) else None
        if fallback is None and is_known(target):
            fallback = target
        spans = self.lid.split(transcript.text, default=fallback or "en")

        if not self.lid.available:
            notes.append(
                "lingua is not installed, so mixed-language input is treated "
                "as one language. Install it for code-switching: "
                "pip install lingua-language-detector"
            )

        if transcript.language_probability < LANGUAGE_CONFIDENCE_FLOOR:
            if len({s.lang for s in spans}) > 1:
                notes.append(
                    f"Whisper was unsure of the language "
                    f"({transcript.language} @ "
                    f"{transcript.language_probability:.0%}) — expected, "
                    f"you switched languages mid-clip."
                )
            else:
                notes.append(
                    f"weak language detection "
                    f"({transcript.language} @ "
                    f"{transcript.language_probability:.0%}); short or noisy "
                    f"audio does this."
                )

        # 4. ORIGINAL: show it exactly as spoken, no translation
        if target == ORIGINAL:
            return PipelineResult(
                transcript=transcript,
                output_text=transcript.text,
                output_lang=ORIGINAL,
                pieces=[OutputPiece(s.text, s.lang, False) for s in spans],
                spans=spans,
                audio_seconds=audio_seconds,
                transcribe_latency=transcript.latency,
                total_latency=time.perf_counter() - started,
                notes=notes,
            )

        # 5. translate only what is not already in the output language
        translate_started = time.perf_counter()
        pieces = self._translate_spans(spans, target, notes)
        translate_latency = time.perf_counter() - translate_started
        output_text = " ".join(p.text for p in pieces if p.text).strip()

        return PipelineResult(
            transcript=transcript,
            output_text=output_text,
            output_lang=target,
            pieces=pieces,
            spans=spans,
            audio_seconds=audio_seconds,
            transcribe_latency=transcript.latency,
            translate_latency=translate_latency,
            total_latency=time.perf_counter() - started,
            notes=notes,
        )

    def _translate_spans(self, spans, target: str, notes: List[str]):
        """Turn language spans into output pieces, translating what needs it."""
        pieces: List[OutputPiece] = []

        for span in spans:
            already_right = (
                span.lang == target and self.config.passthrough_matching
            )
            if already_right:
                pieces.append(OutputPiece(span.text, span.lang, False))
                continue

            if not is_known(span.lang):
                notes.append(
                    f"skipped a span detected as '{span.lang}', which Bonga "
                    f"has no mapping for."
                )
                pieces.append(OutputPiece(span.text, span.lang, False))
                continue

            if not can_translate(span.lang):
                # Recognisable but with no translation model — Patwa is the
                # case. Showing it as spoken is the honest outcome; the
                # alternative is inventing a translation nobody can check.
                notes.append(
                    f"{get_language(span.lang).name} has no translation "
                    f"model, so that part is shown as spoken."
                )
                pieces.append(OutputPiece(span.text, span.lang, False))
                continue

            try:
                translated = self.translator.translate(
                    span.text, span.lang, target
                )
                if looks_degenerate(translated.text):
                    # The translator looped. That almost always means the
                    # transcript it was given was already noise, so say so
                    # rather than showing the loop as if it were a result.
                    notes.append(
                        f"the {span.lang} translation collapsed into a "
                        f"repetition loop, which means the transcript for "
                        f"that part was not real words. Showing it as spoken."
                    )
                    pieces.append(OutputPiece(span.text, span.lang, False))
                else:
                    pieces.append(OutputPiece(translated.text, span.lang, True))
            except Exception as exc:
                notes.append(
                    f"could not translate the {span.lang} part "
                    f"({type(exc).__name__}: {exc}); left it as spoken."
                )
                pieces.append(OutputPiece(span.text, span.lang, False))

        return pieces

    def translate_text(self, text: str, output_lang: Optional[str] = None,
                       default_lang: str = "en"):
        """Translate already-written text, skipping recognition entirely.

        This exists to measure the ceiling. Running it on a hand-written
        reference gives the output a listener would see if recognition were
        perfect — so comparing the real output against THIS separates the
        damage done by mishearing from the damage the translator was always
        going to do. Comparing against the reference itself conflates the
        two and blames the whole thing on the ASR.
        """
        target = output_lang or self.config.output_lang
        notes: List[str] = []
        if not text.strip():
            return "", notes
        if target == ORIGINAL:
            return text, notes

        spans = self.lid.split(text, default=default_lang)
        pieces = self._translate_spans(spans, target, notes)
        return " ".join(p.text for p in pieces if p.text).strip(), notes

    def close(self) -> None:
        self.asr.close()
        self.translator.close()


# --- presentation ----------------------------------------------------------

def _language_label(code: str) -> str:
    if code == ORIGINAL:
        return "as spoken"
    try:
        lang = get_language(code)
    except ValueError:
        return code
    if lang.name == lang.native_name:
        return lang.name
    return f"{lang.name} ({lang.native_name})"


def format_result(result: PipelineResult) -> str:
    """Human-readable report: what was heard, then what to show."""
    heard = ", ".join(
        f"{_language_label(code)} {chars}ch"
        for code, chars in result.languages_heard
    ) or "nothing"

    lines = [
        "",
        "=" * 66,
        f"  heard      {heard}"
        + ("   <- code-switched" if result.is_code_switched else ""),
        "-" * 66,
        f"  {result.transcript.text or '(nothing)'}",
    ]

    if result.output_lang != ORIGINAL:
        lines += [
            "",
            f"  {_language_label(result.output_lang)}",
            "-" * 66,
            f"  {result.output_text or '(nothing)'}",
        ]
        if result.is_code_switched and result.pieces:
            lines.append("")
            lines.append("  pieces   (~ translated, = kept as spoken)")
            for piece in result.pieces:
                lines.append(f"    {piece}")

    lines += [
        "=" * 66,
        "",
        "  timings",
        f"    audio           {result.audio_seconds:6.2f}s",
        f"    transcribe      {result.transcribe_latency:6.2f}s",
        f"    translate       {result.translate_latency:6.2f}s",
        f"    total           {result.total_latency:6.2f}s   "
        f"({result.realtime_factor:.2f}x realtime)",
    ]

    if result.realtime_factor > 1.0:
        lines.append(
            "    ^ slower than realtime: cannot keep up with live speech yet."
        )

    if result.notes:
        lines.append("")
        lines.append("  notes")
        for note in result.notes:
            lines.append(f"    - {note}")

    lines.append("")
    return "\n".join(lines)
