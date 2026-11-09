"""Freeze the part of a live transcript that has stopped changing.

A streaming recogniser re-decodes a growing buffer, so it produces a new
whole-sentence hypothesis every tick. Those hypotheses disagree almost
entirely about the last few words and almost never about the first few.
Showing the latest one as-is gives text that rewrites itself constantly,
which is harder to read than no text at all.

LocalAgreement-n (Macháček, Dabre & Bojar, 2023) turns that observation
into a rule: a word is COMMITTED once n consecutive hypotheses agree on it
in the same position, and a committed word is never revised. What remains
is shown as tentative and allowed to flicker.

    agree = LocalAgreement()
    agree.feed("so I went")              -> ""            nothing confirmed yet
    agree.feed("so I went to the")       -> "so I went"   two runs agree
    agree.feed("so I went to the shop")  -> "to the"

The cost is latency: a word waits for one more decode before it is shown
as settled. That is the trade — roughly one tick of delay in exchange for
text that stops moving.

Deliberately free of Whisper, audio and threads, because the interesting
behaviour is the agreement rule and it should be testable without loading
a model or speaking into a microphone.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

#: A word for the purpose of agreement. Keeps letters, digits and the
#: apostrophes inside contractions; everything else is a separator.
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _normalise(word: str) -> str:
    """The form two hypotheses are compared by.

    Case and accents drift between decodes of the same audio — "Bueno"
    and "bueno", "esta" and "está" — and treating those as disagreement
    would stop anything from ever being committed. This is only the
    comparison key: what gets emitted is the word as the newest agreeing
    hypothesis wrote it, because that decode heard more of the sentence
    and punctuates and accents it better.
    """
    folded = unicodedata.normalize("NFD", word.casefold())
    return "".join(c for c in folded if not unicodedata.combining(c))


def tokenise(text: str) -> List[Tuple[str, str]]:
    """[(comparison key, word as written)] for a hypothesis."""
    return [(_normalise(m.group()), m.group()) for m in _WORD.finditer(text or "")]


class LocalAgreement:
    """Commit the prefix that consecutive hypotheses agree on."""

    def __init__(self, min_agree: int = 2):
        if min_agree < 2:
            raise ValueError("agreement needs at least two hypotheses")
        self.min_agree = min_agree
        self._committed: List[Tuple[str, str]] = []
        #: The last `min_agree - 1` hypotheses, each as a token list.
        self._history: List[List[Tuple[str, str]]] = []
        self._latest: List[Tuple[str, str]] = []

    # --- what the caller reads -------------------------------------------

    @property
    def committed(self) -> str:
        """Text that will not change. Safe to translate, safe to keep."""
        return " ".join(word for _, word in self._committed)

    @property
    def tentative(self) -> str:
        """The unsettled tail of the newest hypothesis. Shown faded."""
        return " ".join(word for _, word in self._latest[len(self._committed):])

    @property
    def text(self) -> str:
        return " ".join(part for part in (self.committed, self.tentative) if part)

    # --- feeding it ------------------------------------------------------

    def feed(self, hypothesis: str) -> str:
        """Take one new whole-buffer hypothesis; return what it committed.

        The returned text is only the words that became final on THIS
        call, so a caller can append rather than re-render — and can hand
        exactly those words to a translator knowing they will not be
        withdrawn.
        """
        tokens = tokenise(hypothesis)
        self._latest = tokens

        self._history.append(tokens)
        if len(self._history) > self.min_agree:
            self._history.pop(0)
        if len(self._history) < self.min_agree:
            return ""

        start = len(self._committed)

        # A hypothesis is supposed to begin with what we already
        # committed. When it does not — the model revised its own past,
        # which it does on noisy audio — we do not rewrite history. We
        # also cannot trust its indices any more, so nothing new is
        # committed from this round and the next one starts fresh.
        for candidate in self._history:
            if len(candidate) < start:
                return ""
            if candidate[:start] != self._committed:
                self._history = [tokens]
                return ""

        agreed: List[Tuple[str, str]] = []
        for index in range(start, min(len(c) for c in self._history)):
            keys = {candidate[index][0] for candidate in self._history}
            if len(keys) != 1:
                break
            agreed.append(self._history[-1][index])

        # The newest hypothesis is still growing at its tail, and the last
        # word of a decode is the one most likely to be half-heard. Hold
        # it back unless the speaker has clearly moved past it.
        if agreed and len(self._history[-1]) == len(self._committed) + len(agreed):
            agreed.pop()

        self._committed.extend(agreed)
        return " ".join(word for _, word in agreed)

    def finish(self) -> str:
        """Commit everything left over. Called when the speaker stops."""
        rest = self._latest[len(self._committed):]
        self._committed.extend(rest)
        self._history = []
        return " ".join(word for _, word in rest)

    def reset(self) -> None:
        """Start a new utterance."""
        self._committed, self._history, self._latest = [], [], []
