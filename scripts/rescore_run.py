"""Bonga — re-score a saved run after fixing the references.

A measurement has two halves: what the model said, and what it should have
said. When the second half turns out to be wrong, the first half is still
perfectly good — the models said what they said. Re-running them to get a
corrected number costs minutes of CPU and changes nothing, so this reads
the transcripts compare_models.py already saved and scores them again.

    python scripts\\rescore_run.py
    python scripts\\rescore_run.py --run testset\\last_run.json --min-seconds 5

Why it exists: KenSpeech writes a "< s>" sentence marker into its
transcripts. Tokenised, that is the word "s", which no recogniser will
produce, so every clip was charged one guaranteed error. On a one-word
clip that is half the reference — a perfect transcription scoring 50% WER.
The registry held 58% for Swahili because of it.

This never touches a model, so it cannot be used to make a model look
better; it can only correct the yardstick. If you change what the model
does, re-run compare_models.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bonga.metrics import (  # noqa: E402
    character_error_rate,
    tokenize,
    verdict_for,
    word_error_rate,
)
from fetch_kencorpus import clean_transcript, usable_reference  # noqa: E402


def mean(values):
    return sum(values) / len(values) if values else 0.0


def score(clips, model, names):
    """Per-clip and corpus-level error rates for one model."""
    wers, cers, errors, ref_words = [], [], 0, 0
    for name in names:
        entry = clips[name]
        reference = entry["_clean"]
        said = (entry["models"].get(model) or {}).get("text") or ""
        result = word_error_rate(reference, said)
        wers.append(result.wer)
        cers.append(character_error_rate(reference, said))
        errors += result.errors
        ref_words += result.reference_words
    return {
        "per_clip_wer": mean(wers),
        "per_clip_cer": mean(cers),
        "corpus_wer": (errors / ref_words) if ref_words else 0.0,
        "clips": len(names),
        "words": ref_words,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Re-score a saved run")
    p.add_argument("--run", default=os.path.join("testset", "last_run.json"))
    p.add_argument("--min-seconds", type=float, default=5.0,
                   help="boundary between the short and long groups")
    args = p.parse_args()

    if not os.path.exists(args.run):
        print(f"\n  No saved run at {args.run}.")
        print("  Run compare_models.py with --save first.\n")
        return 2

    with open(args.run, "r", encoding="utf-8") as fh:
        run = json.load(fh)

    clips = run.get("clips") or {}
    models = run.get("models") or []
    if not clips or not models:
        print(f"\n  {args.run} holds no clips or no models.\n")
        return 2

    changed, dropped = [], []
    for name, entry in clips.items():
        before = entry.get("reference") or ""
        after = clean_transcript(before)
        entry["_clean"] = after
        if not usable_reference(after):
            dropped.append(name)
        elif tokenize(after) != tokenize(before):
            changed.append(name)

    keep = [n for n in sorted(clips) if n not in dropped]

    print()
    print("=" * 74)
    print("  BONGA — re-scored from saved transcripts")
    print("=" * 74)
    print(f"  run        {run.get('when', 'unknown time')}")
    print(f"  clips      {len(clips)} saved, {len(keep)} scoreable")
    print(f"  references {len(changed)} had markup stripped, "
          f"{len(dropped)} had nothing scoreable left")
    if dropped:
        print(f"             dropped: {', '.join(dropped)}")

    first = models[0]
    short = [n for n in keep
             if (clips[n]["models"].get(first) or {}).get("seconds", 0)
             < args.min_seconds]
    long = [n for n in keep if n not in short]

    print()
    print(f"  {'model':<32} {'WER':>7} {'CER':>7} {'corpus WER':>11}"
          f"   verdict")
    print("  " + "-" * 72)
    for model in models:
        s = score(clips, model, keep)
        print(f"  {model:<32} {s['per_clip_wer']:>6.1%} "
              f"{s['per_clip_cer']:>6.1%} {s['corpus_wer']:>10.1%}"
              f"   {verdict_for(s['per_clip_wer'])}")

    if short and long:
        print()
        print(f"  BY LENGTH  (the boundary is {args.min_seconds:.0f}s)")
        print("  " + "-" * 72)
        print(f"  {'model':<32} {'under':>12} {'over':>12}")
        for model in models:
            a = score(clips, model, short)
            b = score(clips, model, long)
            print(f"  {model:<32} {a['per_clip_wer']:>11.1%} "
                  f"{b['per_clip_wer']:>11.1%}")
        print(f"  {len(short)} short clips, {len(long)} long ones. A short "
              f"clip is a station")
        print("  ident or a single word: one missed word is the whole clip, "
              "so the")
        print("  per-clip average weights it the same as half a minute of "
              "news.")

    best = min(models, key=lambda m: score(clips, m, keep)["per_clip_wer"])
    final = score(clips, best, keep)
    long_only = score(clips, best, long) if (short and long) else None
    print()
    print("  'WER' and 'CER' are averaged per clip, which is what every "
          "other")
    print("  number in this project uses, so it is the comparable one. "
          "'corpus WER'")
    print("  pools every error over every reference word — the standard "
          "figure in")
    print("  the ASR literature, and the one that does not let a "
          "one-word clip")
    print("  outweigh a news bulletin. Expect them to differ; worry if "
          "they differ")
    print("  by a lot, because that means the set is two sets.")
    print()
    print(f"  Best here: {best} at {final['per_clip_wer']:.0%} WER "
          f"over {final['clips']} clips.")
    print()
    # One line, no continuation character: PowerShell does not take a
    # trailing backslash, and a command that has to be repaired before it
    # runs is a command that gets retyped by hand with a made-up number.
    print(f"    python scripts\\languages.py --register sw {best} "
          f"--wer {final['per_clip_wer']:.2f} "
          f"--note \"{final['clips']} KenSpeech clips, speaker-disjoint, "
          f"markup stripped\"")
    print()
    print("  The note is not decoration. A bare percentage in the registry "
          "invites")
    print("  the next person — including you in a month — to compare it "
          "against a")
    print("  number measured on something else entirely.")

    if long_only and abs(long_only["per_clip_wer"]
                         - final["per_clip_wer"]) > 0.05:
        print()
        print("  The two length groups are far enough apart that one average "
              "over both")
        print("  describes neither. If what you care about is connected "
              "speech, the")
        print("  honest figure is that group's alone, with the exclusion "
              "stated:")
        print()
        print(f"    python scripts\\languages.py --register sw {best} "
              f"--wer {long_only['per_clip_wer']:.2f} "
              f"--note \"{long_only['clips']} KenSpeech news clips "
              f"{args.min_seconds:.0f}s+, speaker-disjoint\"")
        print()
        print("  Excluding clips is only defensible when the reason is "
              "written down")
        print("  and the full figure stays visible. Both are printed above.")

    print()
    print("  Nothing here re-ran a model: the audio and the transcripts are")
    print("  unchanged, only the references were repaired.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
