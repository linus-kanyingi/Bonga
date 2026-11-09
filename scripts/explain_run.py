"""Bonga — ask questions of a saved comparison run, without re-decoding.

compare_models.py writes every transcript to testset\\last_run.json. This
reads that file and slices it whatever way you ask, in under a second.

    python scripts\\explain_run.py                      overview
    python scripts\\explain_run.py --by set             per prompt set
    python scripts\\explain_run.py --by length          short vs long clips
    python scripts\\explain_run.py --worst 10           the clips doing the damage

Why this exists: a WER is an average, and an average is a summary of a
distribution you have not looked at. Two models can score 60% because
every clip is 60%, or because half the clips are perfect and half are
catastrophic. Those are different problems with different fixes, and the
summary line cannot tell them apart. Neither can a gap between two
summary lines, which is what most of our conclusions so far have been.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.metrics import character_error_rate, word_error_rate  # noqa: E402
from bonga.prompts import REGISTERS  # noqa: E402

DEFAULT = os.path.join("testset", "last_run.json")


def load(path: str) -> dict:
    if not os.path.exists(path):
        print(f"\n  No saved run at {path}.")
        print("  Run compare_models.py first — it writes one every time.\n")
        raise SystemExit(1)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def clip_set(name: str) -> str:
    """Which prompt set a clip came from, by filename."""
    stem = os.path.basename(name)
    if stem.startswith("free-"):
        return "free"
    match = re.match(r"([a-z]+)-", stem)
    if match and (match.group(1) in REGISTERS or match.group(1) in ("sw", "en")):
        return match.group(1)
    return "other"


def scored(run: dict, model: str):
    """(key, entry, wer, cer) for every clip this model has a score on."""
    out = []
    for key, entry in run["clips"].items():
        reference = (entry.get("reference") or "").strip()
        row = entry.get("models", {}).get(model)
        if not reference or not row:
            continue
        wer = word_error_rate(reference, row["text"]).wer
        cer = character_error_rate(reference, row["text"])
        out.append((key, entry, wer, cer))
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def table(run, models, group_of, title, order=None):
    groups = sorted({group_of(k, e) for m in models
                     for k, e, _, _ in scored(run, m)})
    if order:
        groups = [g for g in order if g in groups] + \
                 [g for g in groups if g not in order]

    print()
    print(f"  {title}")
    print("  " + "-" * 76)
    print(f"  {'model':<24}" + "".join(f" {g:>10}" for g in groups))
    print("  " + "-" * 76)
    for model in models:
        rows = scored(run, model)
        label = model if len(model) <= 24 else "..." + model[-21:]
        cells = ""
        for group in groups:
            picked = [w for k, e, w, _ in rows if group_of(k, e) == group]
            cells += f" {mean(picked):10.0%}" if picked else f" {'-':>10}"
        print(f"  {label:<24}{cells}")

    counts = defaultdict(int)
    for k, e, _, _ in scored(run, models[0]):
        counts[group_of(k, e)] += 1
    print(f"  {'(clips)':<24}" + "".join(f" {counts.get(g, 0):>10}"
                                         for g in groups))


def length_bucket(key, entry):
    words = len((entry.get("reference") or "").split())
    if words <= 8:
        return "1-8 w"
    if words <= 20:
        return "9-20 w"
    return "21+ w"


def show_worst(run, models, limit):
    model = models[-1]
    rows = sorted(scored(run, model), key=lambda r: -r[2])[:limit]
    print()
    print(f"  WORST {limit} CLIPS for {model}")
    print("  " + "-" * 76)
    for key, entry, wer, cer in rows:
        ref = (entry.get("reference") or "").strip()
        got = entry["models"][model]["text"].strip()
        print(f"\n  {key}   WER {wer:.0%}   CER {cer:.0%}   "
              f"({len(ref.split())} words, {entry.get('kind')})")
        print(f"    said:  {ref[:100]}")
        print(f"    heard: {got[:100] or '(nothing)'}")


def main() -> int:
    p = argparse.ArgumentParser(description="Slice a saved comparison run")
    p.add_argument("--run", default=DEFAULT)
    p.add_argument("--by", default="set",
                   choices=["set", "kind", "lang", "length"])
    p.add_argument("--worst", type=int, default=0,
                   help="also show the N worst clips, with transcripts")
    args = p.parse_args()

    run = load(args.run)
    models = run["models"]

    print()
    print("=" * 72)
    print(f"  BONGA — saved run from {run.get('when', '?')}")
    print("=" * 72)
    print(f"  models   {', '.join(models)}")
    print(f"  clips    {len(run['clips'])}")

    if args.by == "set":
        table(run, models, lambda k, e: clip_set(k), "BY PROMPT SET")
        print()
        print("  Prompt sets differ in more than register. The matatu and")
        print("  street sets carry Sheng, which is neither Swahili nor")
        print("  English and which no public model has ever seen. If those")
        print("  columns are far worse than market, the problem is Sheng")
        print("  vocabulary, not code-switching or spontaneity.")
    elif args.by == "kind":
        table(run, models, lambda k, e: e.get("kind") or "?", "BY REGISTER",
              order=["read", "read-mixed", "free"])
    elif args.by == "lang":
        table(run, models, lambda k, e: e.get("lang") or "?", "BY LANGUAGE")
    else:
        table(run, models, length_bucket, "BY REFERENCE LENGTH",
              order=["1-8 w", "9-20 w", "21+ w"])
        print()
        print("  WER divides errors by reference length, so a short clip")
        print("  punishes harder: one wrong word in six is 17%, and a model")
        print("  that hallucinates an extra clause can exceed 100%. If the")
        print("  short column is much worse, part of every gap you have")
        print("  measured is clip length rather than difficulty.")

    if args.worst:
        show_worst(run, models, args.worst)

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
