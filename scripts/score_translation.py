"""Bonga — measure the half of the product nobody has measured yet.

Every number this project has produced is a recognition number. Bonga is a
translator, and the translation has never been scored against a human
translation — only against itself, via the "ceiling" trick of translating a
perfect transcript and comparing the real output to that. The ceiling
separates mishearing from mistranslation, but it cannot say whether the
translation was any good, because both sides come from the same translator.

FLEURS makes a real reference available for free. Its sentences are read
from FLORES-200, which is n-way parallel, so the **English version of every
sentence already exists** and is keyed by the same sentence id. Fetching
the English transcripts costs one small TSV and no audio.

That gives three quantities per clip instead of two:

    reference translation   what a human wrote in English
    ceiling                 translate(correct transcript)
    end to end              translate(what the model heard)

chrF against the human reference scores translation quality. The gap
between ceiling and end-to-end attributes loss to recognition. Together
they answer "is the output useful", which no WER can.

    python scripts\\score_translation.py
    python scripts\\score_translation.py --langs es,sw --model small
    python scripts\\score_translation.py --run testset\\runs\\<file>.json

Reads recognition output from the archived runs, so no model is re-run for
the recognition half. The translator does have to load.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from collections import Counter  # noqa: E402

from bonga.metrics import chrf  # noqa: E402

ENGLISH_CONFIG = "en_us"


def load_references(clips_dir: str) -> dict:
    path = os.path.join(clips_dir, "references.json")
    if not os.path.exists(path):
        raise SystemExit(f"\n  No references.json in {clips_dir}\n")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def english_by_sentence(split: str, cache: str) -> dict:
    """sentence id -> the English FLORES sentence, from FLEURS en_us.

    No audio is downloaded: the TSV alone carries the text, and the text is
    all a translation reference needs.
    """
    from fetch_fleurs import text_index

    index = text_index(ENGLISH_CONFIG, split, cache)
    english = {}
    for sid, rows in index.items():
        for row in rows:
            text = (row.get("transcript") or "").strip()
            if text:
                english[str(sid)] = text
                break
    return english


def load_hypotheses(pattern: str, model: str = None) -> dict:
    """clip name -> what a recogniser produced, from the archived runs."""
    heard = {}
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:
            continue
        for name, entry in (payload.get("clips") or {}).items():
            models = entry.get("models") or {}
            if not models:
                continue
            chosen = model if model in models else sorted(models)[0]
            text = (models.get(chosen) or {}).get("text")
            if text is not None:
                # A later run of the same clip wins, so re-measuring
                # replaces rather than accumulates.
                heard[name] = {"text": text, "model": chosen}
    return heard


def score(references: dict, english: dict, heard: dict, translate,
          languages=None) -> dict:
    """Per-language chrF for the ceiling and for the whole pipeline.

    `translate` is passed in rather than built here so the arithmetic can
    be tested without loading a translation model.
    """
    results = {}
    for name, entry in sorted(references.items()):
        if not isinstance(entry, dict):
            continue
        lang = entry.get("lang")
        if languages and lang not in languages:
            continue
        sid = str(entry.get("sentence_id"))
        target = english.get(sid)
        source = (entry.get("text") or "").strip()
        if not target or not source:
            continue

        bucket = results.setdefault(lang, {
            "clips": 0, "ceiling": [], "end_to_end": [], "missing_audio": 0,
            "worst": [], "models": Counter(),
        })
        bucket["clips"] += 1

        ceiling_text, _ = translate(source, lang)
        ceiling = chrf(target, ceiling_text)
        bucket["ceiling"].append(ceiling)

        said = heard.get(name)
        if said is None:
            bucket["missing_audio"] += 1
            continue
        bucket["models"][said["model"]] += 1
        heard_text, _ = translate(said["text"], lang)
        end_to_end = chrf(target, heard_text)
        bucket["end_to_end"].append(end_to_end)
        bucket["worst"].append((end_to_end, name, target, ceiling_text,
                                heard_text))
    return results


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    p = argparse.ArgumentParser(description="Score translation, not just ASR")
    p.add_argument("--clips-dir", dest="clips_dir", default="testset_fleurs")
    p.add_argument("--run", default=os.path.join("testset", "runs", "*.json"))
    p.add_argument("--model", default=None,
                   help="which recogniser's output to use (default: the "
                        "first in each run, alphabetically)")
    p.add_argument("--langs", default=None,
                   help="comma-separated, e.g. es,sw (default: all present)")
    p.add_argument("--split", default="test")
    p.add_argument("--cache", default=os.path.join("cache", "fleurs"))
    p.add_argument("--out", default="en", help="output language")
    p.add_argument("--worst", type=int, default=0)
    args = p.parse_args()

    languages = ([c.strip() for c in args.langs.split(",") if c.strip()]
                 if args.langs else None)

    references = load_references(args.clips_dir)
    heard = load_hypotheses(args.run, args.model)

    print()
    print("=" * 78)
    print("  BONGA — translation quality against a human reference")
    print("=" * 78)
    print(f"  clips           {len(references)} in {args.clips_dir}")
    print(f"  recognised      {len(heard)} from {args.run}")

    english = english_by_sentence(args.split, args.cache)
    print(f"  English FLORES  {len(english)} sentences")

    wanted = {str(e.get("sentence_id")) for e in references.values()
              if isinstance(e, dict)}
    matched = len(wanted & set(english))
    print(f"  matched by id   {matched} of {len(wanted)}")
    if matched == 0:
        print()
        print("  No sentence id matched the English set, so there are no")
        print("  reference translations to score against. The ids are")
        print("  supposed to be shared FLORES line numbers; if they are not,")
        print("  this corpus cannot be scored this way.")
        print()
        return 2

    from bonga.config import BongaConfig  # noqa: E402
    from bonga.pipeline import BongaPipeline  # noqa: E402

    present = sorted({e.get("lang") for e in references.values()
                      if isinstance(e, dict) and e.get("lang")})
    config = BongaConfig(output_lang=args.out,
                         expected_langs=tuple(languages or present))
    print(f"  loading the translator for {args.out}")
    pipeline = BongaPipeline(config=config)

    def translate(text, lang):
        return pipeline.translate_text(text, output_lang=args.out,
                                       default_lang=lang or "en")

    results = score(references, english, heard, translate, languages)
    if not results:
        print("\n  Nothing scoreable.\n")
        return 1

    print()
    print(f"  {'lang':<6} {'n':>4} {'ceiling':>9} {'end-to-end':>11} "
          f"{'kept':>7}  recogniser")
    print("  " + "-" * 70)
    used = set()
    for lang in sorted(results, key=lambda k: -mean(results[k]["end_to_end"])):
        s = results[lang]
        ceiling = mean(s["ceiling"])
        actual = mean(s["end_to_end"])
        kept = (actual / ceiling) if ceiling else 0.0
        names = s["models"].most_common()
        used.update(n for n, _ in names)
        label = os.path.basename(names[0][0]) if names else "?"
        if len(names) > 1:
            label += f" (+{len(names) - 1} more)"
        print(f"  {lang:<6} {s['clips']:>4} {ceiling:>8.1%} "
              f"{actual:>10.1%} {kept:>6.0%}  {label}")

    # The recogniser column is not decoration. When several models appear
    # in the archived runs the hypotheses are chosen per clip, and a
    # Swahili row produced by a fine-tuned specialist sitting beside three
    # rows produced by the general model reads as a language comparison
    # while being a model comparison. That happened on the first run of
    # this script, and nothing in the output said so.
    if len(used) > 1:
        print()
        print("  WARNING: these rows do NOT share a recogniser, so the")
        print("  end-to-end column compares models as much as languages.")
        print(f"  Models in play: {', '.join(sorted(os.path.basename(u) for u in used))}")
        print("  For a language comparison, pin one model:")
        print("    python scripts\\score_translation.py --model small")

    print()
    print("  'ceiling' is chrF against the human English sentence when the")
    print("  transcript is correct — it measures the TRANSLATOR alone.")
    print("  'end-to-end' is the same score on what the recogniser actually")
    print("  heard. 'kept' is the fraction of the achievable quality that")
    print("  survives recognition, so a low ceiling and a high 'kept' means")
    print("  the translator is the bottleneck, and the reverse means the")
    print("  recogniser is.")

    if args.worst:
        print()
        print("  WORST CLIPS BY END-TO-END SCORE")
        print("  " + "-" * 74)
        for lang in sorted(results):
            rows = sorted(results[lang]["worst"])[:args.worst]
            if rows:
                print(f"\n  {lang}")
            for value, name, target, ceiling_text, heard_text in rows:
                print(f"    {name}  chrF {value:.0%}")
                print(f"      wanted   {target[:66]}")
                print(f"      ceiling  {ceiling_text[:66]}")
                print(f"      got      {heard_text[:66] or '(nothing)'}")

    print()
    print("=" * 78)
    print("  This is the first number in the project that describes the")
    print("  product rather than one of its parts.")
    print("=" * 78)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
