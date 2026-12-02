"""Bonga — build a Jamaican Patois reading sheet.

Patois is the one language in this project with no model support anywhere
in the stack. Whisper does not list it; NLLB has no code for it, so
`get_language("jam").nllb` is None and the translation stage cannot run at
all. That means a Patois measurement can only ever be a RECOGNITION
measurement, and the report should say so rather than imply an end-to-end
number is coming.

What it can tell us is how far off recognition is, and the WER-CER gap
separates two very different failures: a large gap means the model heard
the sounds and spelled them in English orthography, a small gap with high
CER means it did not hear them at all.

Read, not spontaneous. Patois has no agreed spelling standard, so if a
speaker talks freely and then writes down what they said, their spelling
choices BECOME the reference and word error rate measures orthography as
much as recognition. Reading a fixed text makes the reference exact and
defined outside this project.

    python scripts\\fetch_patois.py                      try JamPatoisNLI
    python scripts\\fetch_patois.py --from-file mine.txt one sentence per line
    python scripts\\fetch_patois.py --check              after recording

Writes a numbered sheet and a references.json whose text is exactly what
the sheet says, so no transcription is needed afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

#: Where JamPatoisNLI lives. Tried in order; the first that parses wins.
SOURCES = [
    "https://raw.githubusercontent.com/ruth-ann/jampatoisnli/main/data/jampatoisnli-train.csv",
    "https://raw.githubusercontent.com/ruth-ann/jampatoisnli/main/data/jampatoisnli-test.csv",
    "https://raw.githubusercontent.com/ruth-ann/jampatoisnli/main/jampatoisnli-train.csv",
]

#: Roughly the words that fit the 8-15 second clips FLEURS uses, which is
#: what makes a Patois row comparable to the Spanish and Swahili rows.
WORDS_PER_CLIP = 26
MIN_WORDS, MAX_WORDS = 4, 40


def fetch(url: str):
    import urllib.request
    request = urllib.request.Request(url, headers={"User-Agent": "bonga"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", "replace")


def patois_sentences(text: str) -> list:
    """Pull the Patois side out of whatever shape the file is in.

    JamPatoisNLI is a natural-language-inference set: pairs of sentences
    with a label. Only the Patois text is wanted, and only once each.
    """
    import csv, io as _io

    rows = list(csv.DictReader(_io.StringIO(text)))
    if not rows:
        return []
    fields = [f for f in (rows[0].keys() or []) if f]
    # Prefer columns that name themselves; fall back to the usual NLI pair.
    wanted = [f for f in fields
              if re.search(r"patois|patwa|jam|premise|hypothesis|sentence",
                           f, re.I)]
    if not wanted:
        wanted = fields[:2]

    seen, out = set(), []
    for row in rows:
        for field in wanted:
            value = (row.get(field) or "").strip()
            if not value:
                continue
            key = value.lower()
            if key in seen:
                continue
            seen.add(key)
            if MIN_WORDS <= len(value.split()) <= MAX_WORDS:
                out.append(value)
    return out


def group(sentences: list, per_clip_words: int) -> list:
    """Pack sentences into clips of roughly the target length."""
    clips, current, count = [], [], 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > per_clip_words:
            clips.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += words
    if current:
        clips.append(" ".join(current))
    return clips


def write_sheet(clips: list, outdir: str, label: str) -> None:
    os.makedirs(outdir, exist_ok=True)

    prompts_path = os.path.join(outdir, "prompts.json")
    with open(prompts_path, "w", encoding="utf-8") as fh:
        json.dump({"name": label, "lang": "jam", "kind": "read",
                   "about": "Jamaican Patois, read aloud. Recognition only "
                            "— no translation model covers Patois.",
                   "prompts": clips}, fh, ensure_ascii=False, indent=1)

    refs = {}
    for index, text in enumerate(clips, 1):
        refs[f"{label}-{index:02d}.wav"] = {
            "text": text, "lang": "jam", "kind": "read",
            "source": "JamPatoisNLI (read aloud)"}
    with open(os.path.join(outdir, "references.json"), "w",
              encoding="utf-8") as fh:
        json.dump(refs, fh, ensure_ascii=False, indent=1)

    sheet = os.path.join(outdir, "recording_sheet.md")
    with open(sheet, "w", encoding="utf-8") as fh:
        fh.write(f"# Patois reading sheet — {len(clips)} clips\n\n")
        fh.write("Read each block as one recording, at your normal speed.\n"
                 "If a line is not something you would really say, change it\n"
                 "and tell us — a sentence you have to perform measures the\n"
                 "wrong thing.\n\n")
        for index, text in enumerate(clips, 1):
            fh.write(f"**{index:02d}** &nbsp; `{label}-{index:02d}.wav`"
                     f" &nbsp; ({len(text.split())} words)\n\n> {text}\n\n")
    print(f"  wrote {prompts_path}")
    print(f"  wrote {os.path.join(outdir, 'references.json')}")
    print(f"  wrote {sheet}")


def check(outdir: str) -> int:
    """After recording: does every clip exist, and nothing extra?"""
    path = os.path.join(outdir, "references.json")
    if not os.path.exists(path):
        print(f"\n  No references.json in {outdir}. Build the sheet first.\n")
        return 2
    with open(path, encoding="utf-8") as fh:
        refs = json.load(fh)

    import glob
    have = {os.path.basename(p) for p in glob.glob(os.path.join(outdir, "*.wav"))}
    want = set(refs)
    missing, extra = sorted(want - have), sorted(have - want)

    print()
    print(f"  expected {len(want)} clips, found {len(have)}")
    if missing:
        print(f"  MISSING {len(missing)}: " + ", ".join(missing[:10])
              + (" ..." if len(missing) > 10 else ""))
    if extra:
        print(f"  not on the sheet ({len(extra)}): " + ", ".join(extra[:10]))
        print("  These have no reference text, so they cannot be scored.")

    if have:
        try:
            import soundfile as sf
            total = 0.0
            odd = []
            for name in sorted(have & want):
                info = sf.info(os.path.join(outdir, name))
                total += info.duration
                if info.samplerate != 16000 or info.channels != 1:
                    odd.append(f"{name} ({info.samplerate}Hz, "
                               f"{info.channels}ch)")
            print(f"  {total/60:.1f} minutes of audio, "
                  f"{total/max(len(have & want),1):.1f}s average")
            if odd:
                print(f"  WRONG FORMAT ({len(odd)}): " + ", ".join(odd[:5]))
                print("  Expected 16 kHz mono. record_set.py produces that;")
                print("  a phone recorder does not.")
        except ImportError:
            pass

    if not missing and not extra:
        print("\n  Complete. Score it:")
        print(f"    python scripts\\compare_models.py --clips "
              f"\"{outdir}\\*.wav\" --source en\n")
        print("  --source en is deliberate: Whisper has no Patois, so this")
        print("  measures how it does when told the nearest language it has.")
        print("  Read the WER-CER gap, not just the WER.\n")
    return 0 if not missing else 1


def main() -> int:
    p = argparse.ArgumentParser(description="Build a Patois reading sheet")
    p.add_argument("--outdir", default="testset_patois")
    p.add_argument("--label", default="pat")
    p.add_argument("--clips", type=int, default=60,
                   help="how many clips to put on the sheet (FLEURS uses 60 "
                        "per language, which makes the rows comparable)")
    p.add_argument("--words", type=int, default=WORDS_PER_CLIP,
                   help="target words per clip; 26 is about 10 seconds")
    p.add_argument("--from-file", dest="from_file", default=None,
                   help="a text file, one Patois sentence per line, instead "
                        "of downloading")
    p.add_argument("--url", default=None, help="override the download URL")
    p.add_argument("--check", action="store_true",
                   help="verify recordings against the sheet")
    args = p.parse_args()

    if args.check:
        return check(args.outdir)

    print()
    print("=" * 74)
    print("  BONGA — Patois reading sheet")
    print("=" * 74)

    sentences = []
    if args.from_file:
        with open(args.from_file, encoding="utf-8") as fh:
            sentences = [line.strip() for line in fh if line.strip()]
        print(f"  {len(sentences)} sentences from {args.from_file}")
    else:
        for url in ([args.url] if args.url else SOURCES):
            try:
                print(f"  trying {url.rsplit('/', 1)[-1]} ...", end="", flush=True)
                sentences = patois_sentences(fetch(url))
                print(f" {len(sentences)} sentences")
                if sentences:
                    break
            except Exception as exc:
                print(f" no ({type(exc).__name__})")

    if not sentences:
        print()
        print("  Could not get JamPatoisNLI automatically. That is fine —")
        print("  the speaker's own sentences are better evidence anyway,")
        print("  because they are certainly natural.")
        print()
        print("  Put one Patois sentence per line in a text file and run:")
        print("    python scripts\\fetch_patois.py --from-file mine.txt")
        print()
        print("  Or download the dataset by hand from")
        print("    https://github.com/ruth-ann/jampatoisnli")
        print("  and point --url at the raw CSV.")
        print()
        return 2

    clips = group(sentences, args.words)[:args.clips]
    print(f"  {len(clips)} clips, "
          f"{sum(len(c.split()) for c in clips)/max(len(clips),1):.0f} words each "
          f"on average")
    if len(clips) < args.clips:
        print(f"  (asked for {args.clips}; the source had only enough for "
              f"{len(clips)})")
    write_sheet(clips, args.outdir, args.label)

    print()
    print("  Next, record them:")
    print(f"    python scripts\\record_set.py --prompts-file "
          f"{args.outdir}\\prompts.json --outdir {args.outdir} "
          f"--count {len(clips)}")
    print()
    print("  Then check:")
    print(f"    python scripts\\fetch_patois.py --check")
    print()
    print("  Patois has no NLLB code, so the translation stage cannot run on")
    print("  it. This is a recognition measurement only, and the report")
    print("  should say so plainly.")
    print("=" * 74)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
