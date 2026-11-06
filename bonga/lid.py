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
                if self._overrules(detector, only.text, only.lang, default):
                    return [only]
            return [Span(default or only.lang, only.text)]

        return self._merge_short(spans, min_span_chars)

    #: Below this many characters, whole-string identification is close to
    #: a coin flip and Whisper's audio evidence is worth more.
    MIN_CONFIDENT_CHARS = 20
    #: How far ahead of the RUNNER-UP the winner has to be.
    #:
    #: This used to be an absolute 0.75 and that was a mistake: lingua
    #: normalises its confidence values across the candidate set, so the
    #: same sentence scores differently depending on how many languages
    #: are in play. "Ruto is becoming so unpopular." reaches en=1.00
    #: against Swahili alone and only en=0.57 against all thirty — so a
    #: fixed threshold silently stopped overruling Whisper as soon as the
    #: identifier was not narrowed, which is exactly when clean English
    #: was being labelled Swahili and sent through a Swahili translation.
    #: A ratio against the runner-up does not move with the set size.
    MIN_CONFIDENCE_RATIO = 2.0
    #: ...with a floor, so winning 0.30 to 0.10 on thin evidence is not
    #: enough on its own.
    MIN_CONFIDENCE = 0.30
    #: How many identifiable words a unanimous vote needs before it counts
    #: as evidence in its own right.
    MIN_UNANIMOUS_WORDS = 3
    #: Above this many characters, a sentence is scanned word by word for
    #: a switch inside it; at or below, it is judged as a single language.
    #:
    #: This was a hardcoded 120 and it made intra-sentential switching
    #: undetectable, because conversational turns are 25-35 characters.
    #: Scored against the Bangor Miami corpus's own per-word labels, the
    #: detector found 1.4% of 2,879 real switches and scored 0.1% BELOW
    #: the baseline of labelling every word with the matrix language.
    #: It is a constant so the trade it controls — missed switches against
    #: false ones — can be measured with scripts\score_spans.py instead of
    #: argued about. Measured on 2,879 mixed and 3,000 monolingual Miami
    #: utterances:
    #:
    #:     threshold   embedded words   switches found   monolingual kept
    #:           120             9.1%             1.4%            100.0%
    #:            60            26.0%            10.4%             99.8%
    #:            30            41.4%            21.9%             99.5%
    #:             0            43.1%            22.8%             99.5%
    #:
    #: Zero means every sentence is scanned word by word. It buys 16x the
    #: switch recall for 0.5% more false splits, so it is the default. Note
    #: what it does NOT buy: 22.8% recall is still poor, and the remaining
    #: ceiling is the word-level scan itself, not this threshold.
    WORD_SCAN_OVER_CHARS = 0

    #: Words long enough to be worth identifying on their own. Two-letter
    #: function words ("ni", "wa", "is") carry almost no signal.
    _WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)

    def _confident(self, detector, text: str) -> bool:
        """Is the whole-string identifier clear enough to be worth using?"""
        if len(text.strip()) < self.MIN_CONFIDENT_CHARS:
            return False
        try:
            values = detector.compute_language_confidence_values(text)
        except Exception:
            return False
        if not values:
            return False
        top = float(getattr(values[0], "value", 0.0))
        if top < self.MIN_CONFIDENCE:
            return False
        runner_up = (float(getattr(values[1], "value", 0.0))
                     if len(values) > 1 else 0.0)
        if runner_up <= 0.0:
            return True
        return top / runner_up >= self.MIN_CONFIDENCE_RATIO

    def _word_votes(self, detector, text: str) -> dict:
        """What language does each individual word point to?

        A loanword is one word; a language switch is most of the words.
        "Mimi ni customer wa kawaida" is Swahili with one English noun in
        it, and the whole-string detector put English at 0.70 against the
        old 0.75 threshold — the right answer by five hundredths. Counting
        words makes it two Swahili to one English, which is not close.
        """
        votes: dict = {}
        for word in self._WORD.findall(text):
            try:
                result = detector.detect_language_of(word)
            except Exception:
                continue
            if result is None:
                continue
            code = self._iso_to_code.get(result.iso_code_639_1.name.lower())
            if code:
                votes[code] = votes.get(code, 0) + 1
        return votes

    def _overrules(self, detector, text: str, proposed: str,
                   default: Optional[str]) -> bool:
        """May the text identifier overrule the language Whisper heard?

        Whisper heard the audio and is usually right about which language
        it was; what it cannot do is represent a switch. So the text
        identifier only wins when it is clear AND the individual words
        agree with it. Both halves earn their keep: the margin alone lets
        one English loanword relabel a Swahili sentence, and the word vote
        alone calls "Nataka kununua airtime ya hundred shillings" English
        three words to two.
        """
        if not default or proposed == default:
            return True
        votes = self._word_votes(detector, text)
        mine, theirs = votes.get(proposed, 0), votes.get(default, 0)
        if mine <= theirs:
            return False
        # A unanimous vote over several words is evidence in its own
        # right, so a short but unmistakable utterance ("Thank you so
        # much.") is not held back by the length gate above.
        if theirs == 0 and mine >= self.MIN_UNANIMOUS_WORDS:
            return True
        return self._confident(detector, text)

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
            if len(piece) > self.WORD_SCAN_OVER_CHARS:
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

            # Same rule inside a multi-sentence utterance: a sentence
            # has to look like a switch by its words, not by one borrowed
            # noun, before it is labelled away from what Whisper heard.
            if code and default and code != default:
                if not self._overrules(detector, piece, code, default):
                    code = default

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
