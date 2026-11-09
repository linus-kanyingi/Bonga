"""Bonga — does the code do what the proposal says it does?

A proposal is a set of promises. This checks each one against the code and
the data on disk, and prints what is missing. Run it before every meeting
and before every submission; a promise that quietly stopped being true is
worse than one that was never made.

    python scripts\\check_proposal.py
    python scripts\\check_proposal.py --strict     # non-zero exit on any gap

What it cannot check: whether the system is any GOOD at a language. That
needs recordings and a measurement run. This answers the narrower question
of whether the machinery exists at all — which is the one that silently
goes wrong when a proposal grows faster than the code.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.config import LANGUAGES, can_translate  # noqa: E402
from bonga.prompts import CLEAN, REGISTERS  # noqa: E402

#: Section 2 of the proposal: the six language categories.
PROPOSED_LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "hi": "Hindi",
    "ne": "Nepali",
    "sw": "Swahili",
    "jam": "Jamaican Patois",
}

#: Objective O5: the five pairs, each with the register set that exercises it.
PROPOSED_PAIRS = [
    ("es", "en", "spanglish"),
    ("hi", "en", "hinglish"),
    ("hi", "ne", "hinepali"),
    ("sw", "en", "market"),
    ("jam", "en", "patwa"),
]

OK, GAP, WARN = "ok", "GAP", "note"


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, area, detail):
        self.rows.append((status, area, detail))

    def section(self, title):
        print()
        print(f"  {title}")
        print("  " + "-" * 74)

    def line(self, status, text):
        mark = {OK: "[ok ]", GAP: "[GAP]", WARN: "[note]"}[status]
        print(f"  {mark} {text}")

    @property
    def gaps(self):
        return [r for r in self.rows if r[0] == GAP]


def check_languages(rep: Report) -> None:
    rep.section("Languages — are the six categories in the language table?")
    for code, name in PROPOSED_LANGUAGES.items():
        entry = LANGUAGES.get(code)
        if entry is None:
            rep.add(GAP, "language", code)
            rep.line(GAP, f"{name} ({code}) is not in LANGUAGES — "
                          f"the pipeline cannot be asked for it at all")
            continue
        if not can_translate(code):
            rep.add(WARN, "language", code)
            rep.line(WARN, f"{name} ({code}) is recognised via the "
                           f"'{entry.whisper}' decoder but has no translation "
                           f"model; spans are shown as spoken")
        else:
            rep.add(OK, "language", code)
            rep.line(OK, f"{name} ({code}): whisper={entry.whisper}, "
                         f"nllb={entry.nllb}")


def check_pairs(rep: Report) -> None:
    rep.section("Pairs (O5) — can each one be run end to end?")
    for source, target, prompt_set in PROPOSED_PAIRS:
        names = f"{PROPOSED_LANGUAGES[source]}–{PROPOSED_LANGUAGES[target]}"
        missing = [c for c in (source, target) if c not in LANGUAGES]
        if missing:
            rep.add(GAP, "pair", f"{source}->{target}")
            rep.line(GAP, f"{names}: {', '.join(missing)} missing from the "
                          f"language table")
            continue
        if not can_translate(source):
            rep.add(WARN, "pair", f"{source}->{target}")
            rep.line(WARN, f"{names}: recognition only — no translation out "
                           f"of {PROPOSED_LANGUAGES[source]}")
        else:
            rep.add(OK, "pair", f"{source}->{target}")
            rep.line(OK, f"{names}: translatable both ways")
        if prompt_set not in REGISTERS:
            rep.add(GAP, "prompts", prompt_set)
            rep.line(GAP, f"   no '{prompt_set}' prompt set, so this pair has "
                          f"nothing code-switched to record")


def check_prompts(rep: Report) -> None:
    rep.section("Prompt sets — can we record for every language we promised?")
    for code, name in PROPOSED_LANGUAGES.items():
        if code == "jam":
            continue        # covered by the patwa register set, not a clean one
        if code in CLEAN:
            rep.add(OK, "clean", code)
            rep.line(OK, f"{name}: {len(CLEAN[code])} single-language prompts")
        else:
            rep.add(GAP, "clean", code)
            rep.line(GAP, f"{name}: no single-language prompt set, so no "
                          f"clean baseline can be measured for it")


def check_recordings(rep: Report, outdirs) -> None:
    """Count what is on disk across EVERY test set, not just one folder.

    This used to take a single --outdir and default to the testset
    folder, which
    meant that after 240 FLEURS clips were fetched into testset_fleurs\
    it still reported Spanish, Hindi and Nepali as having nothing
    recorded. An audit that says a promise is unmet when it has been met
    gets ignored, and then it is no longer an audit.
    """
    rep.section("Recordings — what exists on disk?")

    have, sources, found_any = {}, {}, False
    for outdir in outdirs:
        path = os.path.join(outdir, "references.json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                refs = json.load(fh)
        except Exception as exc:
            rep.line(WARN, f"{path} could not be read: {exc}")
            continue
        found_any = True

        here = {}
        for name, entry in refs.items():
            if not isinstance(entry, dict):
                continue
            if not (entry.get("text") or "").strip():
                continue
            lang = entry.get("lang")
            here[lang] = here.get(lang, 0) + 1
            have[lang] = have.get(lang, 0) + 1
            sources.setdefault(lang, set()).add(outdir)

        clips = len(glob.glob(os.path.join(outdir, "*.wav")))
        rep.line(WARN, f"{outdir}: {clips} clips, "
                       f"{sum(here.values())} with a transcript "
                       f"({', '.join(f'{k} {v}' for k, v in sorted(here.items(), key=lambda kv: str(kv[0]))) or 'none'})")

    if not found_any:
        rep.add(GAP, "data", "references")
        rep.line(GAP, f"no references.json in any of: "
                      f"{', '.join(outdirs)}; nothing is recorded yet")
        return
    for code, name in PROPOSED_LANGUAGES.items():
        count = have.get(code, 0)
        if count == 0:
            rep.add(GAP, "recordings", code)
            rep.line(GAP, f"{name}: nothing recorded")
        elif count < 30:
            rep.add(WARN, "recordings", code)
            rep.line(WARN, f"{name}: {count} clips — a direction, "
                           f"not a measurement")
        else:
            rep.add(OK, "recordings", code)
            where = ", ".join(sorted(sources.get(code, [])))
            rep.line(OK, f"{name}: {count} clips ({where})")


def check_claims(rep: Report) -> None:
    rep.section("Claims the proposal makes that need evidence")
    registry_path = os.path.join("models", "registry.json")
    registry = {}
    if os.path.exists(registry_path):
        try:
            with open(registry_path, "r", encoding="utf-8") as fh:
                registry = json.load(fh)
        except Exception:
            registry = {}

    if registry:
        for code, entry in registry.items():
            wer = entry.get("measured_wer")
            name = PROPOSED_LANGUAGES.get(code, code)
            if wer is None:
                rep.line(WARN, f"{name}: a model is registered with no "
                               f"measured WER beside it")
            else:
                rep.line(WARN, f"{name}: registered at {wer:.0%} WER — "
                               f"confirm the sample size behind that number")
    else:
        rep.line(WARN, "no models registered yet")

    # H2 is the paper's central claim, so the audit should say whether it
    # has evidence rather than assuming it never will. Three or more
    # languages measured on the same material is what makes the spread a
    # comparison instead of three unrelated numbers.
    measured = {code: entry.get("measured_wer")
                for code, entry in registry.items()
                if entry.get("measured_wer") is not None
                and code in PROPOSED_LANGUAGES}
    if len(measured) >= 3:
        low = min(measured.values())
        high = max(measured.values())
        best = min(measured, key=measured.get)
        worst = max(measured, key=measured.get)
        rep.line(OK, f"H11 (cross-language spread) has evidence: "
                     f"{len(measured)} languages measured, "
                     f"{low:.0%} ({PROPOSED_LANGUAGES[best]}) to "
                     f"{high:.0%} ({PROPOSED_LANGUAGES[worst]})")
        rep.line(WARN, "confirm every one of those came from the SAME "
                       "sentences — the spread means nothing otherwise")
    else:
        rep.line(WARN, f"H11 (cross-language spread): {len(measured)} of "
                       f"{len(PROPOSED_LANGUAGES)} languages measured so far")
    rep.line(WARN, "H6 (code-switching in a high-resource pair) is the "
                   "CENTRAL claim and is still untested — it needs "
                   "code-switched audio, which no read corpus has")
    # The numbering here drifted from the proposal document: this audit
    # called the central claim H2 and the span claim H5, while the document
    # has H6 and H9 — and H5 there is the punctuation hypothesis, already
    # rejected. An audit that cites the wrong hypothesis number is worse
    # than one that cites none, because it looks authoritative.
    rep.line(WARN, "H9 (span pass-through beats whole-utterance "
                   "translation) is assumed, not tested")


def main() -> int:
    p = argparse.ArgumentParser(description="Audit the code against the proposal")
    p.add_argument("--outdir", action="append", default=None,
                   help="a folder holding clips and references.json; "
                        "repeat it for several (default: every testset* "
                        "folder present)")
    p.add_argument("--strict", action="store_true",
                   help="exit non-zero if anything is missing")
    args = p.parse_args()

    print()
    print("=" * 78)
    print("  BONGA — proposal vs code")
    print("=" * 78)

    # Default to every test set on disk. A new corpus should widen the
    # audit automatically, not wait to be named in a flag.
    outdirs = args.outdir or sorted(
        d for d in glob.glob("testset*") if os.path.isdir(d))
    if not outdirs:
        outdirs = ["testset"]

    rep = Report()
    check_languages(rep)
    check_pairs(rep)
    check_prompts(rep)
    check_recordings(rep, outdirs)
    check_claims(rep)

    gaps = rep.gaps
    print()
    print("=" * 78)
    if gaps:
        print(f"  {len(gaps)} gaps between what the proposal promises and what "
              f"the code does:")
        for _, area, detail in gaps:
            print(f"    {area:<12} {detail}")
    else:
        print("  No structural gaps. Everything the proposal names exists in "
              "the code.")
    print()
    print("  This checks that the machinery EXISTS, not that it works well.")
    print("  Accuracy needs recordings and a measurement run.")
    print("=" * 78)
    print()
    return 1 if (gaps and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
