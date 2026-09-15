"""Measuring transcription accuracy.

Word Error Rate is the standard metric: how many word insertions, deletions
and substitutions it takes to turn what the model heard into what was
actually said, divided by the number of words actually said.

  0.00  perfect
  0.15  good — reads naturally, occasional wrong word
  0.30  usable with effort — the gist survives
  0.50  the gist is gone
  1.00+ worse than useless (it can exceed 1.0 by inventing words)

WER needs a reference: someone has to write down what was really said.
There is no way around that, and it is why an honest accuracy number costs
more effort than a latency number.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List

_PUNCT = re.compile(r"[^\w\s']", flags=re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation and accents, collapse whitespace.

    Without this, "Habari!" and "habari" count as an error, and the number
    measures punctuation habits rather than recognition.
    """
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    normalized = normalize(text)
    return normalized.split() if normalized else []


def verdict_for(wer: float) -> str:
    """Plain-language reading of a WER number."""
    if wer <= 0.10:
        return "excellent"
    if wer <= 0.20:
        return "good"
    if wer <= 0.35:
        return "usable"
    if wer <= 0.55:
        return "poor"
    return "unusable"


@dataclass
class WERResult:
    wer: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def __str__(self) -> str:
        return (
            f"WER {self.wer:5.1%}  "
            f"(sub {self.substitutions}, del {self.deletions}, "
            f"ins {self.insertions}, of {self.reference_words} words)"
        )

    @property
    def verdict(self) -> str:
        return verdict_for(self.wer)


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Edit distance over characters, ignoring spaces.

    Why this matters more than WER for a lot of languages: Swahili is
    agglutinative, so where one word ends and the next begins is genuinely
    ambiguous. "Nitakuwa hapo" and "Nita kuwaha po" are the same sounds
    split differently — word-level WER calls that 100% wrong, character
    level calls it 20%.

    The gap between the two is diagnostic, and it is the single most useful
    signal we have:

      high WER + high CER  ->  the model cannot hear this language
      high WER + LOW  CER  ->  it hears fine, it just segments differently

    Those need completely different fixes, and WER alone cannot tell them
    apart.
    """
    ref = normalize(reference).replace(" ", "")
    hyp = normalize(hypothesis).replace(" ", "")

    if not ref:
        return 0.0 if not hyp else 1.0

    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, start=1):
        current = [i]
        for j, hyp_char in enumerate(hyp, start=1):
            current.append(min(
                previous[j] + 1,                        # deletion
                current[j - 1] + 1,                     # insertion
                previous[j - 1] + (ref_char != hyp_char),  # substitution
            ))
        previous = current
    return previous[-1] / len(ref)


def diagnose(reference: str, hypothesis: str) -> str:
    """One line saying what kind of failure this is."""
    wer = word_error_rate(reference, hypothesis).wer
    cer = character_error_rate(reference, hypothesis)

    if wer <= 0.20:
        return "good"
    if cer <= 0.25 and wer > 0.50:
        return "SEGMENTATION — right sounds, wrong word boundaries"
    if cer > 0.60:
        return "NOT HEARD — wrong language or wrong script"
    return "mixed errors"


def word_error_rate(reference: str, hypothesis: str) -> WERResult:
    """Levenshtein distance over words, with the edit types broken out.

    Knowing the split matters: lots of substitutions means the model is
    mishearing words, lots of insertions usually means it is hallucinating
    or stuck in a repetition loop. Those call for different fixes.
    """
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)

    if not ref:
        return WERResult(
            wer=0.0 if not hyp else 1.0,
            substitutions=0, deletions=0, insertions=len(hyp),
            reference_words=0,
        )

    # distance[i][j] = (cost, sub, del, ins) for ref[:i] vs hyp[:j]
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    ops = [[(0, 0, 0)] * cols for _ in range(rows)]

    for i in range(1, rows):
        cost[i][0] = i
        ops[i][0] = (0, i, 0)
    for j in range(1, cols):
        cost[0][j] = j
        ops[0][j] = (0, 0, j)

    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
                ops[i][j] = ops[i - 1][j - 1]
                continue

            sub_cost = cost[i - 1][j - 1] + 1
            del_cost = cost[i - 1][j] + 1
            ins_cost = cost[i][j - 1] + 1
            best = min(sub_cost, del_cost, ins_cost)
            cost[i][j] = best

            if best == sub_cost:
                s, d, n = ops[i - 1][j - 1]
                ops[i][j] = (s + 1, d, n)
            elif best == del_cost:
                s, d, n = ops[i - 1][j]
                ops[i][j] = (s, d + 1, n)
            else:
                s, d, n = ops[i][j - 1]
                ops[i][j] = (s, d, n + 1)

    subs, dels, ins = ops[len(ref)][len(hyp)]
    return WERResult(
        wer=cost[len(ref)][len(hyp)] / len(ref),
        substitutions=subs, deletions=dels, insertions=ins,
        reference_words=len(ref),
    )
