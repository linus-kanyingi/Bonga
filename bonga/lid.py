"""Finding which language each part of a sentence is in.

Whisper reports ONE language for a whole clip. Real speech is not like that:
"Lakini sasa hii microphone, inafanya kweli?" is Swahili with an English noun
in the middle, and people switch mid-sentence constantly.

That matters because the translator needs a source language per piece. Feed
NLLB a mixed sentence labelled "Swahili" and it mangles the English words;
label the same sentence "English" and it mangles the Swahili. Splitting first
is what makes code-switched input work at all.

The heavy lifting is done by `lingua`, which detects language spans inside a
single string. If it is not installed everything still runs — the whole
utterance is treated as one language, which is what Bonga did before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from bonga.config import LANGUAGES

#: Sentence boundaries, kept with their punctuation. People switch language
#: at sentence breaks far more often than mid-clause, so this is where to
#: ask the question.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？])\s+")


@dataclass
class Span:
    """A run of text in one language."""
    lang: str
    text: str

    def __str__(self) -> str:
        return f"[{self.lang}] {self.text}"


class LanguageIdentifier:
    """Splits text into language spans.

    Restricted to the languages Bonga knows, which both speeds detection up
    and stops it proposing something absurd for a three-word phrase.
    """

    def __init__(self, languages: Optional[Sequence[str]] = None):
        self.languages = list(languages or LANGUAGES.keys())
        self._detector = None
        self._available: Optional[bool] = None
        self._iso_to_code = {}
        self._unsupported: List[str] = []

    # --- backend ----------------------------------------------------------

    @property
    def available(self) -> bool:
        if self._available is None:
            self._available = self._build() is not None
        return self._available

    def _build(self):
        if self._detector is not None:
            return self._detector
        try:
            from lingua import Language, LanguageDetectorBuilder
        except ImportError:
            return None

        # lingua's Language is a plain class with .all(), not an iterable
        # enum, and it covers 75 languages — Amharic and Hausa are not
        # among them. Anything it does not know is simply left out; those
        # spans fall back to the whole-utterance language instead.
        try:
            catalogue = list(Language.all())
        except Exception:
            catalogue = []

        by_iso = {}
        for lang in catalogue:
            try:
                by_iso[lang.iso_code_639_1.name.upper()] = lang
            except Exception:
                continue

        wanted = []
        self._unsupported = []
        for code in self.languages:
            member = getattr(Language, _LINGUA_NAMES.get(code, ""), None)
            if member is None:
                member = by_iso.get(code.upper())
            if member is None:
                self._unsupported.append(code)
                continue
            wanted.append(member)
            self._iso_to_code[member.iso_code_639_1.name.lower()] = code

        # Span detection needs at least two languages to choose between.
        if len(wanted) < 2:
            return None

        self._detector = LanguageDetectorBuilder.from_languages(*wanted).build()
        return self._detector

    # --- detection --------------------------------------------------------

    def detect(self, text: str, default: Optional[str] = None) -> Optional[str]:
        """Single best language for the whole string."""
        text = (text or "").strip()
        if not text:
            return default
        detector = self._build()
        if detector is None:
            return default
        result = detector.detect_language_of(text)
        if result is None:
            return default
        return self._iso_to_code.get(result.iso_code_639_1.name.lower(), default)

    def split(self, text: str, default: Optional[str] = None,
              min_span_chars: int = 12) -> List[Span]:
        """Split into runs of one language each.

        Two signals disagree here, and which one to trust depends on the
        situation:

        * Whisper heard the audio, so its language guess is well informed —
          but it produces exactly one label for the whole clip and cannot
          represent a switch.
        * lingua only sees text, so it can locate switches — but on a few
          words it is genuinely unreliable. It calls "hello there" Spanish.

        So: lingua's job is to find WHERE the language changes; Whisper's is
        to NAME the language when there is only one. When lingua reports a
        single span we keep Whisper's label, and very short fragments are
        merged into their neighbour rather than trusted on their own.
        """
        text = (text or "").strip()
        if not text:
            return []

        detector = self._build()
        if detector is None:
            return [Span(default or "en", text)]

        spans = self._sentence_spans(detector, text, default)

        if not spans:
            return [Span(default or "en", text)]

        # No switch found. Whisper heard the audio, so its label normally
        # wins — but not when the text plainly says otherwise. A Swahili
        # fine-tune labelled "Ruto is becoming so unpopular." as Swahili,
        # and that sent clean English through a Swahili translation.
        #
        # So: keep Whisper's label unless the text identifier is confident
        # AND has enough text to be worth believing.
        if len(spans) == 1:
            only = spans[0]
            if default and only.lang != default:
                if self._confident(detector, only.text):
                    return [only]
            return [Span(default or only.lang, only.text)]

        return self._merge_short(spans, min_span_chars)

    #: Below this many characters, text identification is a coin flip and
    #: Whisper's audio evidence is worth more.
    MIN_CONFIDENT_CHARS = 20
    #: lingua's own confidence, 0..1. It reports a value for every
    #: candidate; we only overrule Whisper when the winner is clear.
    MIN_CONFIDENCE = 0.75

    def _confident(self, detector, text: str) -> bool:
        """Is the text identifier sure enough to overrule Whisper?"""
        if len(text.strip()) < self.MIN_CONFIDENT_CHARS:
            return False
        try:
            values = detector.compute_language_confidence_values(text)
        except Exception:
            return False
        if not values:
            return False
        top = values[0]
        return float(getattr(top, "value", 0.0)) >= self.MIN_CONFIDENCE

    def _sentence_spans(self, detector, text: str,
                        default: Optional[str]) -> List[Span]:
        """Identify language sentence by sentence, then merge.

        lingua's own span finder locates switches by scanning words, and on
        real transcripts it drifts: it put "Hola, como estas" inside an
        English span, so a Spanish greeting survived untranslated in
        English output.

        A sentence is both a more natural place to switch language and a
        big enough unit to identify reliably, so we ask the question once
        per sentence instead. Long sentences still get lingua's word-level
        scan, because people do switch mid-clause.
        """
        pieces = _SENTENCE_SPLIT.split(text)
        spans: List[Span] = []

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            # Long enough to hold a switch inside it — scan within.
            if len(piece) > 120:
                spans.extend(self._word_spans(detector, piece, default))
                continue

            code = None
            try:
                result = detector.detect_language_of(piece)
                if result is not None:
                    code = self._iso_to_code.get(
                        result.iso_code_639_1.name.lower())
            except Exception:
                code = None

            spans.append(Span(code or default or "en", piece))

        return spans

    def _word_spans(self, detector, text: str,
                    default: Optional[str]) -> List[Span]:
        """lingua's word-level scan, for a sentence too long to judge whole."""
        try:
            results = detector.detect_multiple_languages_of(text)
        except Exception:
            results = []

        if not results:
            return [Span(default or "en", text)]

        spans: List[Span] = []
        for item in results:
            chunk = text[item.start_index:item.end_index].strip()
            if not chunk:
                continue
            code = self._iso_to_code.get(
                item.language.iso_code_639_1.name.lower(), default or "en"
            )
            if spans and spans[-1].lang == code:
                spans[-1] = Span(code, f"{spans[-1].text} {chunk}")
            else:
                spans.append(Span(code, chunk))
        return spans or [Span(default or "en", text)]

    @staticmethod
    def _merge_short(spans: List[Span], min_chars: int) -> List[Span]:
        """Fold fragments too short to identify into their neighbour."""
        merged: List[Span] = []
        for span in spans:
            if len(span.text) < min_chars and merged:
                merged[-1] = Span(merged[-1].lang,
                                  f"{merged[-1].text} {span.text}")
            else:
                merged.append(span)

        # A short leading fragment has no previous neighbour to join.
        if len(merged) > 1 and len(merged[0].text) < min_chars:
            merged[1] = Span(merged[1].lang,
                             f"{merged[0].text} {merged[1].text}")
            merged = merged[1:]

        # Collapse any neighbours that now share a language.
        collapsed: List[Span] = []
        for span in merged:
            if collapsed and collapsed[-1].lang == span.lang:
                collapsed[-1] = Span(span.lang,
                                     f"{collapsed[-1].text} {span.text}")
            else:
                collapsed.append(span)
        return collapsed


# lingua's enum member names, for the languages Bonga ships with.
_LINGUA_NAMES = {
    "en": "ENGLISH",
    "sw": "SWAHILI",
    "fr": "FRENCH",
    "es": "SPANISH",
    "pt": "PORTUGUESE",
    "ar": "ARABIC",
    "so": "SOMALI",
    "yo": "YORUBA",
    # Amharic and Hausa are not in lingua's 75 languages. They still work
    # end to end — they just cannot be picked out inside a mixed sentence.
}


_DEFAULT: Optional[LanguageIdentifier] = None


def default_identifier() -> LanguageIdentifier:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LanguageIdentifier()
    return _DEFAULT


def summarize(spans: Sequence[Span]) -> List[Tuple[str, int]]:
    """Languages present, with character counts, most text first."""
    totals: dict = {}
    for span in spans:
        totals[span.lang] = totals.get(span.lang, 0) + len(span.text)
    return sorted(totals.items(), key=lambda kv: kv[1], reverse=True)
