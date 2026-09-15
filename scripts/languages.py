"""Bonga — what to expect from each language, and what is registered.

    python scripts\\languages.py
    python scripts\\languages.py --weak          # only the ones that need work
    python scripts\\languages.py --register sw models\\whisper-swahili-small-ct2

The tiers are expectations, not measurements. They exist to decide what to
test first, not to stand in for testing. Once compare_models.py gives you a
real WER, record it — a measured number outranks any tier here.

    python scripts\\languages.py --register sw <model> --wer 0.22
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.config import LANGUAGES  # noqa: E402
from bonga.registry import (  # noqa: E402
    TIER_NOTES,
    TIER_ORDER,
    load_registry,
    register,
    tier,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Bonga language support")
    p.add_argument("--weak", action="store_true",
                   help="only languages that need a specialised model")
    p.add_argument("--register", nargs=2, metavar=("LANG", "MODEL"),
                   help="register a recogniser for one language")
    p.add_argument("--wer", type=float, default=None,
                   help="measured WER to record with --register, e.g. 0.22")
    p.add_argument("--note", default="", help="note to store with --register")
    args = p.parse_args()

    if args.register:
        code, model = args.register
        if code not in LANGUAGES:
            print(f"\n  Unknown language {code!r}. "
                  f"Add it to LANGUAGES in bonga/config.py first.\n")
            return 2
        path = register(code, model, args.note, args.wer)
        score = f", {args.wer:.0%} WER" if args.wer is not None else ""
        print(f"\n  {LANGUAGES[code].name}: {model}{score}")
        print(f"  saved to {path}\n")
        return 0

    entries = load_registry()

    print()
    print("=" * 74)
    print("  BONGA — language support")
    print("=" * 74)
    print(f"  {len(LANGUAGES)} languages known, "
          f"{len(entries)} with a registered model\n")

    by_tier = {t: [] for t in TIER_ORDER + ["unknown"]}
    for code, lang in LANGUAGES.items():
        by_tier.setdefault(tier(code), []).append((code, lang))

    for level in TIER_ORDER:
        rows = by_tier.get(level) or []
        if not rows:
            continue
        if args.weak and level not in ("weak", "fair"):
            continue

        print(f"  {level.upper()}  — {TIER_NOTES[level]}")
        print("  " + "-" * 70)
        for code, lang in sorted(rows, key=lambda r: r[1].name):
            entry = entries.get(code)
            if entry:
                mark = "[registered]"
                detail = entry.describe()
            elif level == "weak":
                mark = "[NEEDS ONE]"
                detail = "stock whisper — expect unusable output"
            else:
                mark = ""
                detail = "stock whisper"
            print(f"    {code:<4} {lang.name:<14} {mark:<13} {detail}")
        print()

    print("  The tier is a starting expectation. Measure before believing it:")
    print("    python scripts\\record_set.py --lang <code>")
    print("    python scripts\\compare_models.py --models small,medium")
    print()
    print("  Found something better for a language? Register it, and every")
    print("  part of Bonga picks it up:")
    print("    python scripts\\languages.py --register sw <model> --wer 0.22")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
