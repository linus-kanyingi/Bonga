"""Bonga — build blind rating sheets for human adequacy judgement.

Every "meaning kept" number in this project is chrF: character n-gram
overlap between what the pipeline produced and what it would have produced
from a perfect transcript. That is an automatic score and it has a known
blind spot. A dropped "not" reverses a sentence and barely moves chrF.

So we ask people. Each rater gets a CSV of pairs:

    ceiling   English produced from the CORRECT human transcript
    output    English produced from what the system actually HEARD

Both sides are English, so a rater needs no Spanish or Swahili. The
question is only whether recognition damaged the message.

    python scripts\\build_rating_sheet.py --raters 3 --count 50

Three things make this a measurement rather than an opinion:

* the chrF score is not in the sheet, so nobody can confirm the metric
  they are supposed to be testing;
* the row order differs per rater, so position cannot drive agreement;
* the item id is stable across raters, so the sheets can be joined.

What this validates is whether chrF tracks human judgement of RECOGNITION
damage. It does not ask whether the translation is good in absolute terms
— the ceiling is machine-translated too. Say that in the write-up.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

SCALE = ["same", "partly", "lost"]


def load_rows(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    rows = payload.get("rows") or []
    usable = []
    for row in rows:
        ceiling = (row.get("ceiling") or "").strip()
        if not ceiling:
            continue            # nothing to compare against
        # A row whose text the run log cut off at 180 characters would be
        # rated "lost" because the LOGGER truncated it, not because the
        # system failed. That is a false judgement against our own
        # pipeline, so it never reaches a rater.
        if row.get("log_truncated"):
            continue
        # Some rows carry text we will not put in front of a human rater
        # without warning — the translator occasionally renders a Spanish
        # diminutive as an English racial slur. The row stays in the
        # results file so no reported average changes; it just does not
        # go into a spreadsheet handed to a teammate. The reason is
        # recorded on the row itself, not hidden here.
        if row.get("rater_excluded"):
            continue
        usable.append(row)
    return usable


def main() -> int:
    p = argparse.ArgumentParser(description="Blind sheets for human rating")
    p.add_argument("--run", default=os.path.join("testset", "end_to_end.json"),
                   help="the end-to-end run to sample from. Use the run that "
                        "matches the system being submitted, or the ratings "
                        "describe a configuration nobody ships.")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--raters", type=int, default=3)
    p.add_argument("--names", default="",
                   help="comma-separated rater names for the filenames")
    p.add_argument("--outdir", default="ratings")
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()

    if not os.path.exists(args.run):
        print(f"\n  No run at {args.run}\n")
        return 2
    rows = load_rows(args.run)
    if not rows:
        print(f"\n  {args.run} has no rows with a ceiling to compare against.\n")
        return 2

    rng = random.Random(args.seed)
    # Sample across the score range rather than at random, so the sheet
    # contains clips the metric rates badly AND clips it rates well. A
    # purely random sample of mostly-good output would not test the
    # disagreement we are looking for.
    ranked = sorted(rows, key=lambda r: r.get("chrf") or 0.0)
    count = min(args.count, len(ranked))
    step = len(ranked) / count
    picked = [ranked[min(int(i * step), len(ranked) - 1)] for i in range(count)]

    os.makedirs(args.outdir, exist_ok=True)
    key = {}
    items = []
    for index, row in enumerate(picked, 1):
        item = f"item-{index:03d}"
        key[item] = {"clip": row.get("clip"), "chrf": row.get("chrf"),
                     "wer": row.get("transcript_wer"),
                     "said": row.get("said"), "heard": row.get("heard")}
        items.append({"item": item,
                      "what_was_meant": row.get("ceiling", "").strip(),
                      "what_the_system_said": row.get("output", "").strip()})

    with open(os.path.join(args.outdir, "key.json"), "w", encoding="utf-8") as fh:
        json.dump(key, fh, ensure_ascii=False, indent=1)

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    while len(names) < args.raters:
        names.append(f"rater{len(names) + 1}")

    for number, name in enumerate(names[:args.raters], 1):
        order = list(items)
        rng.shuffle(order)          # a different order for each rater
        path = os.path.join(args.outdir, f"ratings_{name}.csv")
        # utf-8-sig so Excel shows accented characters correctly.
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["item", "what_was_meant", "what_the_system_said",
                             "rating (same / partly / lost)", "notes"])
            for row in order:
                writer.writerow([row["item"], row["what_was_meant"],
                                 row["what_the_system_said"], "", ""])
        print(f"  wrote {path}  ({len(order)} items)")

    print(f"  wrote {os.path.join(args.outdir, 'key.json')} "
          f"— do NOT give this to the raters")
    print()
    print("  Each rater fills the rating column with one of: "
          + " / ".join(SCALE))
    print("  Then:  python scripts\\score_ratings.py")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
