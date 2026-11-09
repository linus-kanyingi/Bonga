"""Bonga — how much meaning does the TRANSLATOR lose on its own?

Every measurement so far has run recognition and translation together, so
every failure has been charged to recognition. Then hotwords cut word error
by 7-14 points and bought the listener one point, and one clip made the
reason obvious:

    said     Hii ni ngapi? Hapana, hiyo ni bei ya juu sana.
    heard    Hii ni ngapi.Apana hiyo ni bei ya juu sana      (WER 10%)
    OUTPUT   This is how much. The width is very high.
    ceiling  How much is this? No, that is a very high price.

Same translator, same words, opposite results. What differs is punctuation
and casing — a question mark, a comma, a capital. Speech recognisers emit
text that looks like that all the time, and if NLLB is that brittle to it
then a large part of what we have been calling a recognition problem is a
translation problem wearing its coat.

This runs NLLB alone, no audio, on three versions of each reference:

    CLEAN    the sentence as written, punctuation and all
    ROUGH    the same words, lowercased, punctuation stripped
    HEARD    what recognition actually produced (from a saved run)

CLEAN is the ceiling. ROUGH changes nothing but the typography, so the gap
between CLEAN and ROUGH is the cost of punctuation ALONE, with every word
correct. The gap between ROUGH and HEARD is what mishearing costs on top.

    python scripts\\probe_translator.py
    python scripts\\probe_translator.py --clips "testset\\market-*.wav"

If the CLEAN-to-ROUGH drop is large, the fix is restoring punctuation
before translating, which is cheap. If it is small, the translator is not
the problem and recognition really is where the work is.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.config import BongaConfig  # noqa: E402
from bonga.metrics import chrf  # noqa: E402
from bonga.mt import build_translator  # noqa: E402
from bonga.lid import LanguageIdentifier  # noqa: E402

DEFAULT_RUN = os.path.join("testset", "end_to_end.json")


def roughen(text: str) -> str:
    """Strip the typography a recogniser usually fails to produce.

    Deliberately conservative: casing and sentence punctuation only. The
    words, their order and their spelling are untouched, so anything this
    costs is the translator reacting to shape rather than to content.
    """
    # Apostrophes stay: recognisers do emit them, and splitting "don't"
    # into "don t" would be a word change smuggled in as a typography one.
    stripped = re.sub(r"[.,!?;:…\"()\[\]]", " ", text)
    return re.sub(r"\s+", " ", stripped).strip().lower()


def translate_all(translator, lid, text: str, source_hint: str, target: str) -> str:
    """Translate a whole utterance span by span, as the pipeline does."""
    if not text.strip():
        return ""
    spans = lid.split(text, default=source_hint)
    out = []
    for span in spans:
        if span.lang == target:
            out.append(span.text)
            continue
        try:
            out.append(translator.translate(span.text, span.lang, target).text)
        except Exception as exc:
            out.append(f"[{type(exc).__name__}]")
    return " ".join(p for p in out if p).strip()


def main() -> int:
    p = argparse.ArgumentParser(description="Probe the translator alone")
    p.add_argument("--run", default=DEFAULT_RUN,
                   help="saved end_to_end.json, for the HEARD column")
    p.add_argument("--clips", default=None,
                   help="glob to restrict which clips are probed")
    p.add_argument("--out", default="en")
    p.add_argument("--expect", default="sw,en")
    args = p.parse_args()

    if not os.path.exists(args.run):
        print(f"\n  No saved run at {args.run}.")
        print("  Run end_to_end.py first — it writes one every time.\n")
        return 1

    with open(args.run, "r", encoding="utf-8") as fh:
        rows = json.load(fh)["rows"]

    if args.clips:
        pattern = os.path.basename(args.clips)
        rows = [r for r in rows if fnmatch.fnmatch(r["clip"], pattern)]
    if not rows:
        print("\n  No clips matched.\n")
        return 2

    expected = tuple(x.strip() for x in args.expect.split(",") if x.strip())
    config = BongaConfig(output_lang=args.out, expected_langs=expected)
    lid = LanguageIdentifier(list(expected))
    translator = build_translator(config.mt)

    print()
    print("=" * 76)
    print("  BONGA — the translator on its own")
    print("=" * 76)
    print(f"  clips     {len(rows)}")
    print(f"  output    {args.out}")
    print("  loading the translator...")
    translator.warmup("sw", args.out)

    results = []
    for index, row in enumerate(rows, start=1):
        said = (row.get("said") or "").strip()
        heard = (row.get("heard") or "").strip()
        hint = row.get("ref_lang") or "sw"
        if not said:
            continue

        clean = translate_all(translator, lid, said, hint, args.out)
        rough = translate_all(translator, lid, roughen(said), hint, args.out)
        heard_out = translate_all(translator, lid, heard, hint, args.out)

        punct_cost = chrf(clean, rough)
        hearing_cost = chrf(clean, heard_out)

        results.append({
            "clip": row["clip"], "kind": row.get("kind"),
            "said": said, "heard": heard,
            "clean": clean, "rough": rough, "heard_out": heard_out,
            "punct": round(punct_cost, 3), "total": round(hearing_cost, 3),
        })

        print()
        print("-" * 76)
        print(f"  {index}/{len(rows)}  {row['clip']}   "
              f"punctuation alone keeps {punct_cost:.0%}   "
              f"with mishearing {hearing_cost:.0%}")
        print(f"    CLEAN   {clean[:150]}")
        print(f"    ROUGH   {rough[:150]}")
        print(f"    HEARD   {heard_out[:150]}")

    translator.close()

    if not results:
        print("\n  Nothing had a reference to probe.\n")
        return 2

    mean_punct = sum(r["punct"] for r in results) / len(results)
    mean_total = sum(r["total"] for r in results) / len(results)

    print()
    print("=" * 76)
    print("  SUMMARY")
    print("=" * 76)
    print(f"  clips                                      {len(results)}")
    print(f"  meaning kept, every word right but no punctuation   "
          f"{mean_punct:.0%}")
    print(f"  meaning kept, real recognition output               "
          f"{mean_total:.0%}")

    by_kind = {}
    for r in results:
        by_kind.setdefault(r["kind"] or "?", []).append(r)
    if len(by_kind) > 1:
        print()
        print(f"  {'kind':<14} {'clips':>6} {'no punctuation':>16} {'real output':>13}")
        for kind in sorted(by_kind):
            group = by_kind[kind]
            print(f"  {kind:<14} {len(group):>6} "
                  f"{sum(r['punct'] for r in group)/len(group):>15.0%} "
                  f"{sum(r['total'] for r in group)/len(group):>12.0%}")

    lost_to_punct = 1 - mean_punct
    lost_total = 1 - mean_total
    share = lost_to_punct / lost_total if lost_total > 0.01 else 0.0

    print()
    if lost_to_punct >= 0.20:
        print(f"  Punctuation alone costs {lost_to_punct:.0%} of the meaning, with")
        print("  every single word correct. That is a translation problem, not a")
        print(f"  recognition one, and it accounts for roughly {share:.0%} of")
        print("  everything currently being lost.")
        print()
        print("  Worth trying before any data collection: ask the recogniser for")
        print("  punctuation, or restore sentence breaks before translating.")
    elif lost_to_punct >= 0.08:
        print(f"  Punctuation costs {lost_to_punct:.0%} — real but secondary. Worth a")
        print("  cheap fix, not worth a project.")
    else:
        print(f"  Punctuation costs only {lost_to_punct:.0%}. The translator is not")
        print("  unusually brittle, and the losses really are coming from")
        print("  mishearing. Recognition is where the work is.")

    print()
    print("  Read the three lines per clip before believing any of this. If")
    print("  CLEAN itself is wrong, the ceiling is lower than we have been")
    print("  assuming and every 'meaning kept' number is measured against it.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
