"""Bonga — score the language-span detector against human labels.

bonga/lid.py decides where one language stops and the next begins inside a
single utterance. Every translation downstream depends on that decision: a
missed switch sends Spanish through an English translation, and a false
switch chops a monolingual sentence into pieces that get translated
separately. It is the most consequential untested component in the project,
and its decision rule was last changed on the strength of a dozen
hand-written test cases.

The Bangor Miami corpus labels the language of every word. fetch_miami.py
writes those labels into references.json as `spans`, in the same shape
lid.split() returns, so the two can be compared directly.

    python scripts\\score_spans.py
    python scripts\\score_spans.py --clips-dir testset_miami --worst 10

Scores the detector on the REFERENCE text, not on recogniser output. That
is deliberate: feeding it what the model heard would measure recognition
and span detection together, and the point here is to isolate the second.

The baseline to beat is printed beside it: label every word with the
utterance's matrix language and never detect a switch at all. If the
detector cannot beat that, the span machinery is costing complexity for
nothing — and on a corpus where most words are in the matrix language, the
baseline is strong. That comparison is the whole value of this script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bonga.lid import LanguageIdentifier  # noqa: E402


def words_with_language(spans) -> list:
    """Flatten [{lang, text}] or [(lang, text)] into one language per word."""
    labelled = []
    for span in spans:
        if isinstance(span, dict):
            lang, text = span.get("lang"), span.get("text") or ""
        else:
            lang, text = span.lang, span.text
        for word in str(text).split():
            labelled.append((lang, word))
    return labelled


def matrix_language(gold: list) -> str:
    """The language most of the words are in — the baseline's one guess."""
    counts = Counter(lang for lang, _ in gold)
    return counts.most_common(1)[0][0] if counts else "en"


def compare(gold: list, predicted: list) -> dict:
    """Word-by-word agreement between two span labellings of one utterance.

    Both sides come from the same text, so the word sequences should match.
    When they do not — the identifier's cleaning can drop a token — the
    pairs are aligned by position for as far as they agree and the rest is
    counted as unscored rather than silently treated as correct.
    """
    scored, correct = 0, 0
    confusion = Counter()
    unscored = 0

    for index in range(max(len(gold), len(predicted))):
        if index >= len(gold) or index >= len(predicted):
            unscored += 1
            continue
        gold_lang, gold_word = gold[index]
        pred_lang, pred_word = predicted[index]
        if gold_word != pred_word:
            unscored += 1
            continue
        scored += 1
        if gold_lang == pred_lang:
            correct += 1
        confusion[(gold_lang, pred_lang)] += 1

    return {"scored": scored, "correct": correct, "confusion": confusion,
            "unscored": unscored}


def main() -> int:
    p = argparse.ArgumentParser(description="Score lid.py against human labels")
    p.add_argument("--clips-dir", dest="clips_dir", default="testset_miami")
    p.add_argument("--worst", type=int, default=0)
    p.add_argument("--min-words", dest="min_words", type=int, default=3)
    args = p.parse_args()

    path = os.path.join(args.clips_dir, "references.json")
    if not os.path.exists(path):
        print(f"\n  No references.json in {args.clips_dir}")
        print("  Fetch the Bangor Miami corpus first — it is the only data")
        print("  here with per-word language labels:")
        print("    python scripts\\fetch_miami.py --transcripts Miami "
              "--media Miami --eval-out testset_miami\n")
        return 2

    with open(path, "r", encoding="utf-8") as fh:
        references = json.load(fh)

    labelled = {name: entry for name, entry in references.items()
                if isinstance(entry, dict) and entry.get("spans")}
    if not labelled:
        print(f"\n  Nothing in {path} carries a 'spans' field.")
        print("  Only fetch_miami.py writes those; other corpora have no")
        print("  per-word language ground truth to score against.\n")
        return 2

    languages = sorted({s.get("lang") for entry in labelled.values()
                        for s in entry["spans"] if s.get("lang")})
    identifier = LanguageIdentifier(languages)
    if not identifier.available:
        print("\n  lingua is not installed, so there is no span detector to")
        print("  score:  pip install lingua-language-detector\n")
        return 2

    print()
    print("=" * 78)
    print("  BONGA — span detector against human labels")
    print("=" * 78)
    print(f"  clips with labels   {len(labelled)}")
    print(f"  languages           {', '.join(languages)}")

    totals = {"scored": 0, "correct": 0, "unscored": 0,
              "base_scored": 0, "base_correct": 0}
    embedded = {"scored": 0, "correct": 0, "base_correct": 0}
    switch = {"gold_mixed": 0, "found_mixed": 0,
              "gold_single": 0, "kept_single": 0}
    confusion = Counter()
    worst = []

    for name, entry in sorted(labelled.items()):
        gold = words_with_language(entry["spans"])
        if len(gold) < args.min_words:
            continue
        text = entry.get("text") or " ".join(w for _, w in gold)
        matrix = matrix_language(gold)

        predicted = words_with_language(
            identifier.split(text, default=matrix))
        result = compare(gold, predicted)

        totals["scored"] += result["scored"]
        totals["correct"] += result["correct"]
        totals["unscored"] += result["unscored"]
        confusion.update(result["confusion"])

        # The baseline: one guess, the matrix language, for every word.
        base = compare(gold, [(matrix, word) for _, word in gold])
        totals["base_scored"] += base["scored"]
        totals["base_correct"] += base["correct"]

        # The words that actually matter: the ones NOT in the matrix
        # language. Overall accuracy is dominated by matrix words, so a
        # detector can look excellent while getting every switch wrong.
        for index, (gold_lang, gold_word) in enumerate(gold):
            if gold_lang == matrix:
                continue
            embedded["scored"] += 1
            if index < len(predicted) and predicted[index][1] == gold_word \
                    and predicted[index][0] == gold_lang:
                embedded["correct"] += 1
            # the baseline never gets an embedded word right, by definition

        gold_languages = {lang for lang, _ in gold}
        predicted_languages = {lang for lang, _ in predicted}
        if len(gold_languages) > 1:
            switch["gold_mixed"] += 1
            if len(predicted_languages) > 1:
                switch["found_mixed"] += 1
        else:
            switch["gold_single"] += 1
            if len(predicted_languages) == 1:
                switch["kept_single"] += 1

        if result["scored"]:
            worst.append((result["correct"] / result["scored"], name,
                          entry["spans"],
                          identifier.split(text, default=matrix)))

    if not totals["scored"]:
        print("\n  No utterance could be scored.\n")
        return 1

    accuracy = totals["correct"] / totals["scored"]
    baseline = (totals["base_correct"] / totals["base_scored"]
                if totals["base_scored"] else 0.0)

    print()
    print("  WORD-LEVEL LANGUAGE ACCURACY")
    print("  " + "-" * 74)
    print(f"    lid.py                      {accuracy:>6.1%} "
          f"of {totals['scored']} words")
    print(f"    matrix-language baseline    {baseline:>6.1%}")
    print(f"    difference                  {accuracy - baseline:>+6.1%}")
    if totals["unscored"]:
        print(f"    unscored (token mismatch)   {totals['unscored']}")

    if embedded["scored"]:
        share = embedded["correct"] / embedded["scored"]
        print()
        print("  THE WORDS THAT MATTER — not in the matrix language")
        print("  " + "-" * 74)
        print(f"    embedded words              {embedded['scored']}")
        print(f"    labelled correctly          {share:>6.1%}")
        print("    the baseline gets 0% of these by construction, which is")
        print("    why overall accuracy alone cannot justify the machinery")

    print()
    print("  SWITCH DETECTION")
    print("  " + "-" * 74)
    if switch["gold_mixed"]:
        found = switch["found_mixed"] / switch["gold_mixed"]
        print(f"    utterances that switch      {switch['gold_mixed']}")
        print(f"    detected as mixed           {found:>6.1%}  "
              f"(a miss translates a span as the wrong language)")
    if switch["gold_single"]:
        kept = switch["kept_single"] / switch["gold_single"]
        print(f"    monolingual utterances      {switch['gold_single']}")
        print(f"    left whole                  {kept:>6.1%}  "
              f"(a false switch chops a clean sentence)")

    print()
    print("  CONFUSIONS  (gold -> predicted, most common first)")
    print("  " + "-" * 74)
    for (gold_lang, pred_lang), count in confusion.most_common(8):
        mark = "  " if gold_lang == pred_lang else "<-"
        print(f"    {mark} {gold_lang} -> {pred_lang:<6} {count}")

    if args.worst:
        print()
        print("  WORST UTTERANCES")
        print("  " + "-" * 74)
        for value, name, gold_spans, predicted_spans in sorted(worst)[:args.worst]:
            print(f"\n    {name}  {value:.0%} of words correct")
            print("      human  " + "  ".join(
                f"[{s['lang']}] {s['text']}" for s in gold_spans))
            print("      lid    " + "  ".join(
                f"[{s.lang}] {s.text}" for s in predicted_spans))

    print()
    print("=" * 78)
    print("  H9 in the proposal assumes span-level translation beats")
    print("  whole-utterance translation. These numbers are the evidence for")
    print("  or against the half of it that lid.py controls.")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
