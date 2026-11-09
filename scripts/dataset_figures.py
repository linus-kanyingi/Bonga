"""Bonga — sample figures and size tables, one per data category.

A speech dataset has no images to display, so "show an instance from each
class" means showing what an utterance looks like: its waveform, its
spectrogram, and the transcript that labels it. This renders one figure per
category and prints the size table that goes beside them.

    python scripts\\dataset_figures.py --clips "testset\\*.wav"
    python scripts\\dataset_figures.py --clips "testset_ken\\*.wav" --out figures\\ken
    python scripts\\dataset_figures.py --clips "testset\\*.wav" --table-only

Categories are language x register, because those are the two axes the
project actually varies: `sw / read`, `sw / read-mixed`, `es / read-mixed`,
and so on. Picking the category axis wrong is how a table ends up reporting
one number for English, Swahili and free speech averaged together.

The clip chosen for each category is the one closest to that category's
median duration, so the figure shows something typical rather than the
shortest or the most dramatic. That choice is deterministic: the same clip
is picked every run, so a figure in a draft still matches the data later.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import load_audio  # noqa: E402
from bonga.config import SAMPLE_RATE  # noqa: E402
from bonga.prompts import REGISTERS  # noqa: E402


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
            out[key] = {"text": value, "lang": None, "kind": None}
        elif isinstance(value, dict):
            out[key] = {
                "text": str(value.get("text", "")),
                "lang": value.get("lang"),
                "kind": value.get("kind"),
                "speaker": value.get("speaker"),
            }
    return out


def kind_of(name: str, references: dict) -> str:
    kind = (references.get(name, {}) or {}).get("kind")
    if kind:
        return kind
    if name.startswith("free-"):
        return "free"
    if any(name.startswith(f"{reg}-") for reg in REGISTERS):
        return "read-mixed"
    return "read"


def category_of(name: str, references: dict, fallback_lang: str) -> str:
    entry = references.get(name, {}) or {}
    lang = entry.get("lang") or fallback_lang or "?"
    return f"{lang} / {kind_of(name, references)}"


def gather(clips, references, fallback_lang: str) -> dict:
    """Group clips into categories, with duration and transcript."""
    groups = {}
    for path in clips:
        name = os.path.basename(path)
        entry = references.get(name)
        if not entry or not (entry.get("text") or "").strip():
            continue
        try:
            audio = load_audio(path, SAMPLE_RATE)
        except Exception as exc:
            print(f"  skipped {name}: {exc}")
            continue
        seconds = audio.size / SAMPLE_RATE
        if seconds <= 0:
            continue
        groups.setdefault(
            category_of(name, references, fallback_lang), []
        ).append({
            "name": name, "path": path, "audio": audio,
            "seconds": seconds, "text": entry["text"].strip(),
            "speaker": entry.get("speaker"),
        })
    return groups


def representative(items):
    """The clip nearest this category's median length."""
    ordered = sorted(items, key=lambda i: i["seconds"])
    median = ordered[len(ordered) // 2]["seconds"]
    return min(items, key=lambda i: (abs(i["seconds"] - median), i["name"]))


def summarise(groups) -> list:
    rows = []
    for category in sorted(groups):
        items = groups[category]
        seconds = [i["seconds"] for i in items]
        words = [len(i["text"].split()) for i in items]
        speakers = {i["speaker"] for i in items if i["speaker"]}
        rows.append({
            "category": category,
            "clips": len(items),
            "minutes": sum(seconds) / 60.0,
            "mean_seconds": sum(seconds) / len(seconds),
            "min_seconds": min(seconds),
            "max_seconds": max(seconds),
            "mean_words": sum(words) / len(words),
            # None, not 1. FLEURS publishes gender but no speaker id,
            # so there is nothing to count — and `or 1` turned that
            # absence into the assertion "one speaker", which contradicts
            # the limitation the proposal states and reads as a fact.
            "speakers": len(speakers) if speakers else None,
        })
    return rows


def print_table(rows) -> None:
    print()
    print(f"  {'category':<18} {'clips':>6} {'minutes':>8} {'mean s':>7} "
          f"{'range s':>12} {'mean words':>11} {'speakers':>9}")
    print("  " + "-" * 78)
    for r in rows:
        span = f"{r['min_seconds']:.1f}-{r['max_seconds']:.1f}"
        print(f"  {r['category']:<18} {r['clips']:>6} {r['minutes']:>8.1f} "
              f"{r['mean_seconds']:>7.1f} {span:>12} "
              f"{r['mean_words']:>11.1f} "
              f"{(r['speakers'] if r['speakers'] is not None else 'n/a'):>9}")
    total_clips = sum(r["clips"] for r in rows)
    total_minutes = sum(r["minutes"] for r in rows)
    print("  " + "-" * 78)
    print(f"  {'TOTAL':<18} {total_clips:>6} {total_minutes:>8.1f}")


def write_markdown(rows, groups, path: str) -> None:
    """A table and caption block ready to paste into the proposal."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("### Data categories\n\n")
        fh.write("| Category | Clips | Minutes | Mean duration | "
                 "Mean words per label | Speakers |\n")
        fh.write("|---|---|---|---|---|---|\n")
        for r in rows:
            fh.write(f"| `{r['category']}` | {r['clips']} | "
                     f"{r['minutes']:.1f} | {r['mean_seconds']:.1f} s | "
                     f"{r['mean_words']:.1f} | "
                     f"{r['speakers'] if r['speakers'] is not None else 'not labelled'} |\n")
        fh.write("\nLabel type: free-text transcription (sequence), not a "
                 "class. Audio is 16 kHz mono.\n")
        fh.write("\n### Sample instance per category\n\n")
        for category in sorted(groups):
            item = representative(groups[category])
            stem = category.replace(" / ", "_").replace("/", "_")
            fh.write(f"**`{category}`** — {item['name']}, "
                     f"{item['seconds']:.1f} s\n\n")
            fh.write(f"![{category}](sample_{stem}.png)\n\n")
            fh.write(f"> {item['text']}\n\n")
    print(f"  wrote {path}")


def draw(groups, outdir: str) -> int:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib is not installed:")
        print("    pip install matplotlib\n")
        return 0

    os.makedirs(outdir, exist_ok=True)
    made = 0

    for category in sorted(groups):
        item = representative(groups[category])
        audio = item["audio"]
        times = [n / SAMPLE_RATE for n in range(audio.size)]

        figure, (top, bottom) = plt.subplots(
            2, 1, figsize=(9, 5), sharex=True,
            gridspec_kw={"height_ratios": [1, 2]})

        top.plot(times, audio, linewidth=0.5)
        top.set_ylabel("amplitude")
        top.set_title(f"{category}   —   {item['name']}  "
                      f"({item['seconds']:.1f}s)")
        top.margins(x=0)

        # specgram rather than a mel scale on purpose: no extra dependency,
        # and the point of the figure is to show that this is speech with
        # structure, not to be a feature extractor.
        # A digitally silent sample makes specgram take log10(0). The
        # warning is harmless but it buries the real messages in the
        # output, and a floor one bit below the quietest representable
        # sample changes nothing anyone can see.
        import numpy as _np
        bottom.specgram(audio + _np.float32(1e-10), Fs=SAMPLE_RATE,
                        NFFT=512, noverlap=384, cmap="magma")
        bottom.set_ylabel("frequency (Hz)")
        bottom.set_xlabel("time (s)")

        caption = item["text"]
        if len(caption) > 150:
            caption = caption[:147] + "..."
        # Matplotlib warns "Glyph 2309 (DEVANAGARI LETTER A) missing from
        # font(s) DejaVu Sans" for every Hindi and Nepali character, and
        # the warning is noise: it falls back to a font that has them and
        # the captions render correctly. Checked by cropping the caption
        # strip out of the saved PNG and reading it. An earlier version of
        # this file "fixed" the warning by pinning an explicit font per
        # script, which would have DISABLED that fallback — a repair to
        # something that was not broken, and one that could have broken it.
        figure.text(0.5, 0.005, caption, ha="center", fontsize=8,
                    wrap=True, style="italic")
        figure.tight_layout(rect=(0, 0.06, 1, 1))

        stem = category.replace(" / ", "_").replace("/", "_")
        target = os.path.join(outdir, f"sample_{stem}.png")
        figure.savefig(target, dpi=150)
        plt.close(figure)
        print(f"  wrote {target}")
        made += 1

    return made


def main() -> int:
    p = argparse.ArgumentParser(
        description="Sample figures and size tables per data category")
    p.add_argument("--clips", default=os.path.join("testset", "*.wav"))
    p.add_argument("--references", default=None,
                   help="default: references.json beside the clips")
    p.add_argument("--out", default="figures",
                   help="where the PNGs and the markdown table go")
    p.add_argument("--lang", default=None,
                   help="language to assume for clips with no label")
    p.add_argument("--table-only", action="store_true",
                   help="print the sizes and draw nothing")
    args = p.parse_args()

    clips = sorted(glob.glob(args.clips))
    if not clips:
        print(f"\n  No clips matched {args.clips}\n")
        return 2

    ref_path = args.references or os.path.join(
        os.path.dirname(clips[0]) or ".", "references.json")
    references = load_references(ref_path)
    if not references:
        print(f"\n  No references at {ref_path} — every clip needs a written")
        print("  transcript before it can be described as labelled data.\n")
        return 2

    print()
    print("=" * 82)
    print("  BONGA — data categories")
    print("=" * 82)
    print(f"  clips matched   {len(clips)}")
    print(f"  references      {ref_path}")

    groups = gather(clips, references, args.lang)
    if not groups:
        print("\n  Nothing had both audio and a transcript.\n")
        return 2

    rows = summarise(groups)
    print_table(rows)

    thin = [r for r in rows if r["clips"] < 30]
    if thin:
        print()
        print("  Categories under 30 clips, where a mean is a direction and")
        print("  not a measurement:")
        for r in thin:
            print(f"    {r['category']:<18} {r['clips']} clips")

    if args.table_only:
        print()
        return 0

    print()
    made = draw(groups, args.out)
    if made:
        write_markdown(rows, groups,
                       os.path.join(args.out, "data_categories.md"))
        print()
        print(f"  {made} figures in {args.out}\\ — one per category, each")
        print("  showing waveform, spectrogram and the transcript that")
        print("  labels it.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
