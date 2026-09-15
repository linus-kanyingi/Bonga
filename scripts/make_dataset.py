"""Bonga — turn recorded clips into a training set.

Fine-tuning needs (audio, text) pairs. We already produce them every time
record_set.py runs, and every live session saves its audio; this gathers
them into the layout Hugging Face `datasets` expects and reports whether
there is enough to be worth training on.

    python scripts\\make_dataset.py --lang sw
    python scripts\\make_dataset.py --lang sw --out dataset\\sw
    python scripts\\make_dataset.py --lang sw --check     # just the numbers

Output:

    dataset/sw/
        metadata.csv        file_name,transcription   (the HF audiofolder format)
        clips/*.wav         16 kHz mono, as trained on
        summary.json

**Your own voice is the highest-value data here.** A public corpus teaches
a model the language; half an hour of you, on your microphone, in your
accent, teaches it the thing that is actually failing. Both help, and the
mix is usually better than either alone — but if you only have time for
one, record yourself.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import load_audio, save_wav  # noqa: E402
from bonga.config import SAMPLE_RATE  # noqa: E402

#: Rough guidance for fine-tuning Whisper on one language, in minutes of
#: labelled audio. These are working thresholds, not guarantees.
TIERS = [
    (0, 10, "not enough to move the needle — keep recording"),
    (10, 30, "enough for a LoRA adapter to start helping on YOUR voice"),
    (30, 120, "a useful adapter; expect a real drop in word error"),
    (120, 10_000, "enough for a full fine-tune, not just an adapter"),
]


def load_references(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:
        return {}

    out = {}
    for key, value in raw.items():
        if isinstance(value, str):
            out[key] = {"text": value, "lang": None}
        elif isinstance(value, dict):
            out[key] = {"text": str(value.get("text", "")),
                        "lang": value.get("lang")}
    return out


def gather(sources, lang):
    """Every clip that has a written reference in the wanted language."""
    found = []
    for folder in sources:
        references = load_references(os.path.join(folder, "references.json"))
        if not references:
            continue
        for clip in sorted(glob.glob(os.path.join(folder, "*.wav"))):
            name = os.path.basename(clip)
            entry = references.get(name)
            if not entry or not entry["text"].strip():
                continue
            if lang and entry.get("lang") and entry["lang"] != lang:
                continue
            found.append((clip, entry["text"].strip(), entry.get("lang") or lang))
    return found


def describe(minutes: float) -> str:
    for low, high, note in TIERS:
        if low <= minutes < high:
            return note
    return "plenty"


def main() -> int:
    p = argparse.ArgumentParser(description="Build a fine-tuning dataset")
    p.add_argument("--lang", default="sw", help="language to collect (default sw)")
    p.add_argument("--sources", nargs="*",
                   default=["testset", "recordings"],
                   help="folders holding clips plus a references.json")
    p.add_argument("--out", default=None,
                   help="output folder (default dataset\\<lang>)")
    p.add_argument("--check", action="store_true",
                   help="report what exists without writing anything")
    args = p.parse_args()

    out = args.out or os.path.join("dataset", args.lang)
    clips = gather(args.sources, args.lang)

    total_seconds = 0.0
    usable = []
    for path, text, lang in clips:
        try:
            audio = load_audio(path, SAMPLE_RATE)
        except Exception as exc:
            print(f"  skipped {os.path.basename(path)}: {exc}")
            continue
        seconds = audio.size / SAMPLE_RATE
        if seconds < 0.5:
            continue
        total_seconds += seconds
        usable.append((path, text, lang, audio, seconds))

    minutes = total_seconds / 60.0

    print()
    print("=" * 66)
    print(f"  BONGA — training data for '{args.lang}'")
    print("=" * 66)
    print(f"  searched      {', '.join(args.sources)}")
    print(f"  clips with a written reference   {len(usable)}")
    print(f"  total audio                      {minutes:.1f} minutes")
    print(f"  verdict                          {describe(minutes)}")

    if not usable:
        print()
        print("  Nothing to build from yet. Every clip needs a reference —")
        print("  record_set.py writes one automatically because it shows you")
        print("  the sentence before you speak it:")
        print()
        print(f"    python scripts\\record_set.py --lang {args.lang}")
        print()
        return 1

    if args.check:
        print()
        for path, text, _, _, seconds in usable[:6]:
            print(f"    {seconds:5.1f}s  {os.path.basename(path):<28} {text[:42]}")
        if len(usable) > 6:
            print(f"    ... and {len(usable) - 6} more")
        print()
        return 0

    clips_dir = os.path.join(out, "clips")
    os.makedirs(clips_dir, exist_ok=True)

    rows = []
    for path, text, lang, audio, seconds in usable:
        name = os.path.basename(path)
        # Re-save rather than copy: training expects 16 kHz mono, and a clip
        # that came from somewhere else may not be.
        save_wav(audio, os.path.join(clips_dir, name), SAMPLE_RATE)
        rows.append({"file_name": f"clips/{name}",
                     "transcription": text,
                     "language": lang,
                     "seconds": round(seconds, 2)})

    metadata = os.path.join(out, "metadata.csv")
    with open(metadata, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file_name", "transcription", "language", "seconds"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "language": args.lang,
        "clips": len(rows),
        "minutes": round(minutes, 2),
        "sample_rate": SAMPLE_RATE,
        "verdict": describe(minutes),
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print()
    print(f"  wrote {metadata}")
    print(f"  wrote {clips_dir}\\  ({len(rows)} clips)")
    print()
    print("  This is Hugging Face 'audiofolder' layout, so training loads it")
    print("  in one line:")
    print()
    print("    from datasets import load_dataset")
    print(f"    ds = load_dataset('audiofolder', data_dir='{out}')")
    print()
    if minutes < 30:
        print(f"  {minutes:.0f} minutes is thin. More of your own voice is worth")
        print("  more than more public data, because your accent and your")
        print("  microphone are what the model is currently failing on.")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
