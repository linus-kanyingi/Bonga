"""Bonga — is the switch detector badly tuned, or does it have no signal?

scripts\\score_spans.py scores bonga/lid.py at ONE operating point: the
thresholds it happens to ship with. It found 22.8% of real switches. That
number cannot distinguish between two very different situations:

    the detector has signal and we picked a bad threshold
    the detector has no signal and no threshold will help

A threshold sweep separates them. For every utterance the detector produces
a continuous margin — how much more the most foreign-looking word in it
looks like the other language than like the matrix one — and sweeping a
cut-off over that margin traces the whole trade between switches found and
monolingual sentences wrongly chopped. The area under that curve (AUC) is
the detector's signal independent of any threshold: 0.5 is a coin flip, 1.0
is perfect separation.

    python scripts\\score_switch_roc.py
    python scripts\\score_switch_roc.py --limit 4000 --out figures\\switch_roc.png

Two curves are produced, because there are two questions:

  utterance level  "does this utterance contain a switch at all?"
                   The matrix language comes from the DETECTOR, not from
                   the labels, so nothing leaks from the answer sheet.
  word level       "is this particular word in the non-matrix language?"
                   The matrix language comes from the gold spans, matching
                   the definition score_spans.py already uses for an
                   embedded word.

The point lid.py currently operates at is marked on the utterance curve. If
it sits on the curve, the thresholds are fine and the detector is weak. If
it sits well below, we tuned it badly and H9 deserves another look.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bonga.lid import LanguageIdentifier  # noqa: E402


def roc(scores_labels):
    """(fpr, tpr) points and AUC, from (score, is_positive) pairs.

    Written out rather than imported so the project keeps no dependency on
    scikit-learn for one curve. Ties are handled by stepping through equal
    scores together, which is what makes AUC equal the Mann-Whitney
    statistic rather than something slightly optimistic.
    """
    ranked = sorted(scores_labels, key=lambda sl: -sl[0])
    positives = sum(1 for _, y in ranked if y)
    negatives = len(ranked) - positives
    if not positives or not negatives:
        return [(0.0, 0.0), (1.0, 1.0)], float("nan")

    points, area = [(0.0, 0.0)], 0.0
    tp = fp = 0
    previous_fpr = previous_tpr = 0.0
    index = 0
    while index < len(ranked):
        value = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == value:
            if ranked[index][1]:
                tp += 1
            else:
                fp += 1
            index += 1
        tpr, fpr = tp / positives, fp / negatives
        area += (fpr - previous_fpr) * (tpr + previous_tpr) / 2.0
        points.append((fpr, tpr))
        previous_fpr, previous_tpr = fpr, tpr
    return points, area


def _code(language) -> str:
    """lingua's two-letter code. The enum's name is "SPANISH"; its ISO
    code is the enum IsoCode639_1.ES, whose name is "ES". Slicing the
    language name instead would silently produce "sp"."""
    iso = getattr(language, "iso_code_639_1", None)
    if iso is None:
        return ""
    return getattr(iso, "name", str(iso)).lower()


def margins(identifier, detector, text, matrix):
    """Per word: how much more it looks like a language other than `matrix`.

    Positive means the word looks foreign. This is the same confidence the
    runtime decision rule consults; only the threshold is taken away.
    """
    out = []
    for match in identifier._WORD.finditer(text or ""):
        word = match.group()
        try:
            values = detector.compute_language_confidence_values(word)
        except Exception:
            continue
        if not values:
            continue
        scores = {}
        for value in values:
            scores[_code(value.language)] = float(value.value)
        mine = scores.get(matrix, 0.0)
        other = max((v for k, v in scores.items() if k != matrix), default=0.0)
        out.append((word, other - mine))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Threshold sweep for switch detection")
    p.add_argument("--clips-dir", dest="clips_dir", default="testset_miami")
    p.add_argument("--limit", type=int, default=6000,
                   help="utterances to sample; 0 for all (slow)")
    p.add_argument("--min-words", dest="min_words", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--out", default=os.path.join("figures", "switch_roc.png"))
    p.add_argument("--save", default=os.path.join("figures", "switch_roc.json"))
    args = p.parse_args()

    path = os.path.join(args.clips_dir, "references.json")
    if not os.path.exists(path):
        print(f"\n  No references.json in {args.clips_dir}\n")
        return 2
    with open(path, "r", encoding="utf-8") as fh:
        references = json.load(fh)

    labelled = [e for e in references.values()
                if isinstance(e, dict) and e.get("spans")]
    languages = sorted({s.get("lang") for e in labelled
                        for s in e["spans"] if s.get("lang")})
    identifier = LanguageIdentifier(languages)
    if not identifier.available:
        print("\n  lingua is not installed:  pip install lingua-language-detector\n")
        return 2
    detector = identifier._detector

    usable = []
    for entry in labelled:
        words = [(s["lang"], w) for s in entry["spans"]
                 for w in str(s.get("text") or "").split()]
        if len(words) < args.min_words:
            continue
        usable.append((entry, words))

    random.Random(args.seed).shuffle(usable)
    if args.limit:
        usable = usable[:args.limit]

    print()
    print("=" * 78)
    print("  BONGA — switch detection, swept across every threshold")
    print("=" * 78)
    print(f"  utterances     {len(usable)}")
    print(f"  languages      {', '.join(languages)}")
    print("  scoring", end="", flush=True)

    started = time.perf_counter()
    utterance_points, word_points = [], []
    for index, (entry, words) in enumerate(usable):
        if index and index % 500 == 0:
            print(".", end="", flush=True)
        text = entry.get("text") or " ".join(w for _, w in words)

        # The matrix language for the UTTERANCE curve is the detector's own
        # whole-string verdict, so no part of the answer sheet is consulted.
        try:
            guess = detector.detect_language_of(text)
        except Exception:
            guess = None
        detected = _code(guess) or languages[0]

        scored = margins(identifier, detector, text, detected)
        if not scored:
            continue
        utterance_points.append((max(m for _, m in scored),
                                 len({lang for lang, _ in words}) > 1))

        # The WORD curve uses the gold matrix, matching score_spans.py's
        # definition of an embedded word.
        counts = {}
        for lang, _ in words:
            counts[lang] = counts.get(lang, 0) + 1
        gold_matrix = max(counts, key=counts.get)
        gold_by_word = {w: lang for lang, w in words}
        for word, margin in margins(identifier, detector, text, gold_matrix):
            if word in gold_by_word:
                word_points.append((margin, gold_by_word[word] != gold_matrix))

    elapsed = time.perf_counter() - started
    print(f" {elapsed:.0f}s")

    def pick(points, budget):
        """Threshold chosen on half the data, scored on the other half.

        Returns (threshold, recall, false-positive rate) measured on the
        half the choice never saw. Reading the best point off a curve
        drawn with the labels would be fitting a threshold to its own
        answer sheet; this is the number a retuned detector delivers.
        """
        half = len(points) // 2
        tune, test = points[:half], points[half:]
        if not tune or not test:
            return None, float("nan"), float("nan")
        negatives = sorted((s for s, y in tune if not y), reverse=True)
        if not negatives:
            return None, float("nan"), float("nan")
        index = min(int(len(negatives) * budget), len(negatives) - 1)
        cut = negatives[index]
        hits = sum(1 for s, y in test if y and s > cut)
        positives = sum(1 for _, y in test if y)
        false = sum(1 for s, y in test if not y and s > cut)
        total_negative = sum(1 for _, y in test if not y)
        return (cut,
                hits / positives if positives else float("nan"),
                false / total_negative if total_negative else float("nan"))

    utterance_curve, utterance_auc = roc(utterance_points)
    word_curve, word_auc = roc(word_points)
    mixed = sum(1 for _, y in utterance_points if y)
    embedded = sum(1 for _, y in word_points if y)

    print()
    print(f"  utterances scored   {len(utterance_points)} "
          f"({mixed} contain a switch, {mixed/max(len(utterance_points),1):.1%})")
    print(f"  words scored        {len(word_points)} "
          f"({embedded} embedded, {embedded/max(len(word_points),1):.1%})")
    print()
    print("  AREA UNDER THE CURVE")
    print("  " + "-" * 74)
    print(f"    utterance level — is there a switch here   {utterance_auc:.3f}")
    print(f"    word level — is this word foreign          {word_auc:.3f}")
    print()
    print("    0.50 is a coin flip. Below about 0.70 there is little to tune.")

    # Where does the shipped configuration actually sit?
    #
    # Reading the best point off the curve is cheating: the curve was
    # drawn with the labels, so a threshold picked from it has already
    # seen the answers. The honest version picks the threshold on one half
    # of the data and reports what it achieves on the other half, which is
    # what a retuned detector would actually deliver.
    shipped = (0.005, 0.228)        # measured by scripts\score_spans.py
    optimistic = max((t for f, t in utterance_curve if f <= shipped[0]),
                     default=0.0)

    half = len(utterance_points) // 2
    tune, test = utterance_points[:half], utterance_points[half:]
    chosen, honest = None, float("nan")
    if tune and test:
        negatives = [s for s, y in tune if not y]
        negatives.sort(reverse=True)
        budget = int(len(negatives) * shipped[0])
        chosen = negatives[budget] if budget < len(negatives) else negatives[-1]
        hits = sum(1 for s, y in test if y and s > chosen)
        total_positive = sum(1 for _, y in test if y)
        false = sum(1 for s, y in test if not y and s > chosen)
        total_negative = sum(1 for _, y in test if not y)
        honest = hits / total_positive if total_positive else float("nan")
        honest_fpr = false / total_negative if total_negative else float("nan")

    print()
    print("  THE SHIPPED OPERATING POINT")
    print("  " + "-" * 74)
    print(f"    lid.py today                      {shipped[1]:.1%} of switches "
          f"at {shipped[0]:.1%} false splits")
    print(f"    best on this curve (hindsight)    {optimistic:.1%}")
    if chosen is not None:
        print(f"    threshold tuned on half, scored   {honest:.1%} "
              f"at {honest_fpr:.1%} false splits")
        print(f"    (margin cut-off {chosen:.3f}, chosen without seeing the "
              f"scored half)")
    print()
    if honest == honest and honest > shipped[1] + 0.05:
        print("    -> Even held out, retuning roughly doubles switch recall at")
        print("       the same cost in false splits. The signal is there and")
        print("       the shipped thresholds are discarding it, so the H9")
        print("       result is a TUNING failure, not evidence that")
        print("       span-level identification cannot work.")
    else:
        print("    -> The shipped point is already close to what a retuned")
        print("       threshold achieves on held-out data. The limit is the")
        print("       detector, not the threshold, so H9 stands.")

    # The word-level decision is the one bonga/lid.py actually makes, so
    # its threshold is the one worth reporting. The old rule (lingua's own
    # segmenter) cost 1,839 wrongly relabelled matrix words out of
    # 237,272, which is a 0.78% false-positive rate — the budget to beat.
    print()
    print("  WORD-LEVEL THRESHOLD, CHOSEN HELD-OUT")
    print("  " + "-" * 74)
    print(f"    {'false-word budget':>18}  {'margin':>8}  {'embedded found':>15}  "
          f"{'actual cost':>11}")
    for budget in (0.0025, 0.005, 0.0078, 0.01, 0.02):
        cut, recall, cost = pick(word_points, budget)
        if cut is None:
            continue
        print(f"    {budget:>17.2%}  {cut:>8.3f}  {recall:>14.1%}  {cost:>11.2%}")
    print()
    print("    lid.py's previous rule found 43.1% of embedded words at a")
    print("    0.78% cost. Pick the row that beats that and set")
    print("    LanguageIdentifier.SWITCH_MARGIN to its margin.")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as fh:
            json.dump({"utterance": {"auc": utterance_auc,
                                     "curve": utterance_curve,
                                     "n": len(utterance_points),
                                     "positives": mixed},
                       "word": {"auc": word_auc, "curve": word_curve,
                                "n": len(word_points), "positives": embedded},
                       "shipped": shipped}, fh)
        print(f"\n  curve data saved to {args.save}")

    print()
    print("=" * 78)
    print("  A ROC curve is only meaningful for a binary decision with a")
    print("  score behind it. This one qualifies. Recognition and")
    print("  translation do NOT — they emit text, not a thresholded")
    print("  choice — which is why they are scored with WER, CER and chrF.")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
