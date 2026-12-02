"""Bonga — do humans agree with chrF, and with each other?

Reads the filled-in sheets from scripts\\build_rating_sheet.py and answers
three questions, in order of how much they matter.

1. Do the raters agree with each other? If they do not, "did the meaning
   survive" is not a well-defined question for this material, and no
   correlation with chrF below is worth reading. That would itself be a
   finding, and a sharper one than agreement.

2. Does chrF separate what humans separate? The clearest evidence is the
   mean chrF of the clips humans called 'same', 'partly' and 'lost'. If
   those three numbers are far apart, the automatic score is tracking
   something real.

3. Where do they disagree, and is it negation? A dropped "not" reverses a
   sentence while barely moving chrF. Clips humans called 'lost' that chrF
   scored highly are the most quotable thing this experiment can produce.

    python scripts\\score_ratings.py
    python scripts\\score_ratings.py --dir ratings --worst 10
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

SCALE = ["same", "partly", "lost"]
RANK = {name: index for index, name in enumerate(SCALE)}
NEGATION = re.compile(r"\b(not|no|never|nothing|nobody|none|cannot|can't|"
                      r"won't|don't|doesn't|didn't|isn't|aren't|wasn't)\b|n't",
                      re.I)


def read_sheets(folder: str) -> dict:
    """rater -> {item: rating}, ignoring blanks and unknown labels."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "ratings_*.csv"))):
        name = os.path.basename(path)[len("ratings_"):-len(".csv")]
        marks = {}
        with open(path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                item = (row.get("item") or "").strip()
                value = ""
                for field, cell in row.items():
                    if field and field.startswith("rating"):
                        value = (cell or "").strip().lower()
                if item and value in RANK:
                    marks[item] = value
        if marks:
            out[name] = marks
            print(f"  {name:12} {len(marks)} rated")
        else:
            print(f"  {name:12} nothing filled in yet")
    return out


def fleiss_kappa(table: list) -> float:
    """table: one row per item, counts per category. Needs equal raters."""
    if not table:
        return float("nan")
    n = sum(table[0])
    if n < 2 or any(sum(row) != n for row in table):
        return float("nan")
    N, k = len(table), len(table[0])
    agreement = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    p_bar = sum(agreement) / N
    p_j = [sum(row[j] for row in table) / (N * n) for j in range(k)]
    p_e = sum(x * x for x in p_j)
    return (p_bar - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def spearman(xs: list, ys: list) -> float:
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            average = (i + j) / 2.0 + 1
            for index in order[i:j + 1]:
                out[index] = average
            i = j + 1
        return out
    if len(xs) < 3:
        return float("nan")
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def main() -> int:
    p = argparse.ArgumentParser(description="Score the human ratings")
    p.add_argument("--dir", default="ratings")
    p.add_argument("--worst", type=int, default=8)
    args = p.parse_args()

    key_path = os.path.join(args.dir, "key.json")
    if not os.path.exists(key_path):
        print(f"\n  No key.json in {args.dir}. Build the sheets first.\n")
        return 2
    with open(key_path, encoding="utf-8") as fh:
        key = json.load(fh)

    print()
    print("=" * 76)
    print("  BONGA — human adequacy judgement")
    print("=" * 76)
    sheets = read_sheets(args.dir)
    if not sheets:
        print("\n  Nothing rated yet.\n")
        return 2

    items = sorted({i for marks in sheets.values() for i in marks})
    complete = [i for i in items
                if all(i in marks for marks in sheets.values())]
    print(f"\n  {len(items)} items seen, {len(complete)} rated by all "
          f"{len(sheets)} raters")
    if not complete:
        print("  No item has been rated by everyone yet.\n")
        return 1

    print()
    print("  WHAT EACH RATER SAW")
    print("  " + "-" * 72)
    for name, marks in sheets.items():
        counts = Counter(marks[i] for i in complete)
        print(f"    {name:12} " + "  ".join(
            f"{label} {counts.get(label, 0):>3}" for label in SCALE))

    if len(sheets) >= 2:
        print()
        print("  DO THE RATERS AGREE WITH EACH OTHER?")
        print("  " + "-" * 72)
        names = list(sheets)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                one, two = sheets[names[a]], sheets[names[b]]
                exact = sum(one[i] == two[i] for i in complete)
                near = sum(abs(RANK[one[i]] - RANK[two[i]]) <= 1
                           for i in complete)
                pair = f"{names[a]} vs {names[b]}"
                print(f"    {pair:<26} "
                      f"exact {exact/len(complete):>6.0%}   "
                      f"within one {near/len(complete):>6.0%}")
        table = [[sum(1 for m in sheets.values() if m[i] == label)
                  for label in SCALE] for i in complete]
        kappa = fleiss_kappa(table)
        if kappa == kappa:
            print(f"    Fleiss' kappa {kappa:>6.2f}   "
                  f"(0 is chance; 0.4-0.6 moderate; above 0.6 substantial)")
            if kappa < 0.2:
                print("    Raters barely agree. Treat the correlation below")
                print("    with great suspicion and report the disagreement")
                print("    itself as the result.")

    # Majority label per item, ties resolved to the harsher judgement.
    verdict = {}
    for item in complete:
        counts = Counter(sheets[name][item] for name in sheets)
        best = max(counts.values())
        tied = [label for label in SCALE if counts.get(label, 0) == best]
        verdict[item] = tied[-1]

    print()
    print("  DOES chrF SEPARATE WHAT HUMANS SEPARATE?")
    print("  " + "-" * 72)
    by_label = defaultdict(list)
    for item, label in verdict.items():
        score = key.get(item, {}).get("chrf")
        if score is not None:
            by_label[label].append(score)
    print(f"    {'humans said':<14} {'n':>4} {'mean chrF':>11}")
    for label in SCALE:
        values = by_label.get(label, [])
        if values:
            print(f"    {label:<14} {len(values):>4} "
                  f"{sum(values)/len(values):>10.1%}")
    xs = [RANK[verdict[i]] for i in complete if key.get(i, {}).get("chrf") is not None]
    ys = [key[i]["chrf"] for i in complete if key.get(i, {}).get("chrf") is not None]
    rho = spearman(xs, ys)
    if rho == rho:
        print(f"\n    Spearman correlation {rho:>6.2f} "
              f"(negative is expected: 'lost' ranks high, chrF ranks low)")

    print()
    print("  WHERE chrF AND HUMANS DISAGREE")
    print("  " + "-" * 72)
    rows = [(key[i]["chrf"], i) for i in complete
            if verdict[i] == "lost" and key.get(i, {}).get("chrf") is not None]
    rows.sort(reverse=True)
    if not rows:
        print("    No clip was called 'lost' while scoring well.")
    for score, item in rows[:args.worst]:
        entry = key[item]
        print(f"\n    {item}  humans: lost, chrF {score:.0%}  ({entry['clip']})")
        print(f"      meant  {str(entry.get('said'))[:80]}")
        print(f"      heard  {str(entry.get('heard'))[:80]}")

    flips = []
    for item in complete:
        entry = key.get(item, {})
        meant, heard = entry.get("said") or "", entry.get("heard") or ""
        if bool(NEGATION.search(meant)) != bool(NEGATION.search(heard)):
            flips.append((item, verdict[item], entry.get("chrf")))
    if flips:
        print()
        print("  NEGATION GAINED OR LOST")
        print("  " + "-" * 72)
        print(f"    {len(flips)} clips where a negation appears on one side "
              f"and not the other.")
        kept = [f for f in flips if f[1] == "same"]
        if kept:
            print(f"    {len(kept)} of those were still rated 'same' by the "
                  f"majority — worth reading by hand.")
        scores = [f[2] for f in flips if f[2] is not None]
        if scores:
            print(f"    Their mean chrF is {sum(scores)/len(scores):.0%}, "
                  f"which is the blind spot this experiment exists to find.")

    print()
    print("=" * 76)
    print("  This validates whether chrF tracks human judgement of")
    print("  RECOGNITION damage. Both sides of every pair are machine")
    print("  translations, so it says nothing about translation quality")
    print("  in absolute terms. Word the write-up accordingly.")
    print("=" * 76)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
