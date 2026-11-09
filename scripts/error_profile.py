"""Bonga — what KIND of wrong is each language, not just how wrong.

A WER tells you how much was missed. It does not tell you whether the
model heard the language badly or failed to recognise it at all, and those
call for opposite responses: the first is fixable by fine-tuning, the
second is not.

The FLEURS run made the difference visible. Swahili scored 81.5% WER but
only 19.8% CER — the model heard the sounds and split the words wrongly,
because Swahili stacks morphemes into long words and one misplaced
boundary ruins two of them. Nepali scored a better 77.7% WER but a far
worse 50.2% CER, and several clips came back in Kannada or Telugu script:
not misheard, unrecognised. Ranked by WER, Swahili looks worst; ranked by
CER, Nepali does. CER is the one telling the truth.

    python scripts\\error_profile.py
    python scripts\\error_profile.py --runs "testset\\runs\\*.json"
    python scripts\\error_profile.py --worst 5

Reads the archived runs compare_models.py keeps, so it costs nothing and
needs no model. Reports, per language and model: the error rates, the gap
between them, how many clips came back in the wrong writing system, how
many came back empty, and the dominant error type.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import unicodedata
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bonga.metrics import (  # noqa: E402
    character_error_rate,
    diagnose,
    word_error_rate,
)


def scripts_in(text: str) -> Counter:
    """Which writing systems the characters belong to.

    unicodedata names every letter after its script — LATIN SMALL LETTER A,
    DEVANAGARI LETTER KA, KANNADA LETTER KA — so the script comes free and
    no range table has to be maintained. Digits and punctuation are shared
    between scripts and say nothing about which language was decoded, so
    they are left out.
    """
    found = Counter()
    for char in text:
        if not char.isalpha():
            continue
        try:
            name = unicodedata.name(char)
        except ValueError:
            continue
        found[name.split()[0]] += 1
    return found


def main_script(text: str):
    found = scripts_in(text)
    return found.most_common(1)[0][0] if found else None


def wrong_script(reference: str, hypothesis: str) -> bool:
    """Did the model answer in a different writing system than it was asked?

    This is the failure that WER cannot distinguish from ordinary error:
    both score near 100%, but one means "try a better model for this
    language" and the other means "the model does not know this language
    is a language".
    """
    want = main_script(reference)
    got = main_script(hypothesis)
    if want is None or got is None:
        return False
    return want != got


def load_runs(pattern: str) -> list:
    runs = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            print(f"  could not read {path}: {exc}")
            continue
        if payload.get("clips"):
            payload["_path"] = path
            runs.append(payload)
    return runs


def profile(clips: dict, model: str) -> dict:
    wers, cers, kinds = [], [], Counter()
    wrong, empty, total = 0, 0, 0
    worst = []

    for name, entry in clips.items():
        said = (entry.get("models") or {}).get(model)
        if not said:
            continue
        reference = entry.get("reference") or ""
        hypothesis = said.get("text") or ""
        if not reference.strip():
            continue
        total += 1
        result = word_error_rate(reference, hypothesis)
        cer = character_error_rate(reference, hypothesis)
        wers.append(result.wer)
        cers.append(cer)
        kinds[diagnose(reference, hypothesis)] += 1
        if not hypothesis.strip():
            empty += 1
        elif wrong_script(reference, hypothesis):
            wrong += 1
        worst.append((result.wer, cer, name, reference, hypothesis))

    if not total:
        return {}
    worst.sort(reverse=True)
    return {
        "clips": total,
        "wer": sum(wers) / len(wers),
        "cer": sum(cers) / len(cers),
        "wrong_script": wrong,
        "empty": empty,
        "kinds": kinds,
        "worst": worst,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Profile the errors in saved runs")
    p.add_argument("--runs", default=os.path.join("testset", "runs", "*.json"))
    p.add_argument("--worst", type=int, default=0,
                   help="show this many worst clips per language")
    args = p.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        print(f"\n  No saved runs matched {args.runs}")
        print("  Run compare_models.py first — it keeps a copy of every run")
        print("  in testset\\runs\\ so this needs no models.\n")
        return 2

    print()
    print("=" * 78)
    print("  BONGA — error profile")
    print("=" * 78)
    print(f"  {len(runs)} run(s) from {args.runs}")

    rows = []
    for run in runs:
        clips = run["clips"]
        languages = sorted({(e.get("lang") or "??") for e in clips.values()})
        for model in run.get("models", []):
            for code in languages:
                subset = {k: v for k, v in clips.items()
                          if (v.get("lang") or "??") == code}
                stats = profile(subset, model)
                if stats:
                    rows.append((code, model, run.get("when", ""), stats))

    if not rows:
        print("\n  The runs held no scoreable clips.\n")
        return 1

    print()
    print(f"  {'lang':<5} {'model':<30} {'n':>4} {'WER':>7} {'CER':>7} "
          f"{'gap':>6} {'script':>7} {'empty':>6}")
    print("  " + "-" * 76)
    for code, model, _, s in sorted(rows, key=lambda r: r[3]["cer"]):
        # Both rates are fractions, so the gap has to be scaled before it
        # is called a number of points — printed raw it rounded to 0pt for
        # every language, which is the one value that would have made the
        # whole column look like it was working.
        gap = (s["wer"] - s["cer"]) * 100
        print(f"  {code:<5} {os.path.basename(model)[:30]:<30} "
              f"{s['clips']:>4} {s['wer']:>6.1%} {s['cer']:>6.1%} "
              f"{gap:>4.0f}pt {s['wrong_script']:>7} {s['empty']:>6}")

    print()
    print("  Sorted by CER, which is the order that reflects what the model")
    print("  actually heard. 'gap' is WER minus CER in points: a large gap")
    print("  means the sounds arrived and the word boundaries did not, which")
    print("  fine-tuning can fix. 'script' counts clips answered in a")
    print("  different writing system than the reference — those are not")
    print("  mishearings, they are the model failing to recognise the")
    print("  language at all, and no amount of decoding fixes that.")

    print()
    print("  DOMINANT ERROR TYPE")
    print("  " + "-" * 76)
    for code, model, _, s in sorted(rows, key=lambda r: r[3]["cer"]):
        top = ", ".join(f"{k} {v}" for k, v in s["kinds"].most_common(3))
        print(f"  {code:<5} {os.path.basename(model)[:24]:<24} {top}")

    if args.worst:
        print()
        print("  WORST CLIPS")
        print("  " + "-" * 76)
        for code, model, _, s in sorted(rows, key=lambda r: r[3]["cer"]):
            print(f"\n  {code} / {os.path.basename(model)}")
            for wer, cer, name, reference, hypothesis in s["worst"][:args.worst]:
                flag = ""
                if not hypothesis.strip():
                    flag = "  [EMPTY]"
                elif wrong_script(reference, hypothesis):
                    flag = (f"  [{main_script(hypothesis)}, "
                            f"expected {main_script(reference)}]")
                print(f"    {name}  WER {wer:.0%}  CER {cer:.0%}{flag}")
                print(f"      said  {reference[:68]}")
                print(f"      got   {hypothesis[:68] or '(nothing)'}")

    print()
    print("=" * 78)
    print("  A number says how much was lost. This says what kind of loss it")
    print("  was, and only the kind tells you what to do about it.")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
