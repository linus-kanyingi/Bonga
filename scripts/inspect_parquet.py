"""Bonga — look inside a parquet shard before trusting it.

Written after a corpus turned out to hold three surprises at once: a quarter
of its clips in a container libsndfile cannot open, a whole speaker with
empty transcripts, and a row count that meant something different from the
usable clip count. None of those are visible from a dataset's web page.

    python scripts\\inspect_parquet.py cache\\kenspeech\\train-00000-of-00011.parquet
    python scripts\\inspect_parquet.py <file> --rows 5

Reports, per column: type, how many values are missing or empty, and a few
real values. For audio columns it reads the container magic bytes and counts
the formats, which is the thing that decides whether a clip is usable at
all. Reads only the first row groups, so it is quick on a large shard.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def container_of(raw) -> str:
    """Name the audio container from its first bytes."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 12:
        return "not bytes"
    raw = bytes(raw)
    if raw[4:8] == b"ftyp":
        brand = raw[8:12].decode("ascii", "replace").strip()
        return f"MP4/M4A ({brand})"
    for magic, name in ((b"RIFF", "WAV"), (b"fLaC", "FLAC"), (b"OggS", "OGG"),
                        (b"ID3", "MP3"), (b"\xff\xfb", "MP3"),
                        (b"\xff\xf3", "MP3"), (b"\xff\xf2", "MP3"),
                        (b"FORM", "AIFF")):
        if raw.startswith(magic):
            return name
    return f"unknown {raw[:4]!r}"


def main() -> int:
    p = argparse.ArgumentParser(description="Inspect a parquet shard")
    p.add_argument("path")
    p.add_argument("--rows", type=int, default=3,
                   help="sample values to print per column")
    p.add_argument("--groups", type=int, default=2,
                   help="row groups to read (keeps it quick)")
    args = p.parse_args()

    if not os.path.exists(args.path):
        print(f"\n  No such file: {args.path}\n")
        return 2

    try:
        from fastparquet import ParquetFile
    except ImportError:
        print("\n  Needs fastparquet:  pip install fastparquet\n")
        return 2

    pf = ParquetFile(args.path)
    size = os.path.getsize(args.path)

    print()
    print("=" * 74)
    print(f"  {os.path.basename(args.path)}   {size / 1e6:.0f} MB")
    print("=" * 74)
    print(f"  rows in file     {pf.count()}")
    print(f"  row groups       {len(pf.row_groups)}")
    print(f"  columns          {', '.join(pf.columns)}")

    frames = []
    for number, chunk in enumerate(pf.iter_row_groups()):
        frames.append(chunk)
        if number + 1 >= args.groups:
            break
    if not frames:
        print("\n  No row groups could be read.\n")
        return 1

    import pandas as pd
    df = pd.concat(frames, ignore_index=True)
    print(f"  rows inspected   {len(df)}")

    for column in df.columns:
        series = df[column]
        missing = int(series.isna().sum())
        print()
        print(f"  {column}")
        print(f"    dtype          {series.dtype}")
        print(f"    missing        {missing} of {len(series)}")

        if column.endswith("bytes") or column == "audio":
            formats = Counter(container_of(v) for v in series.dropna())
            sizes = [len(v) for v in series.dropna()
                     if isinstance(v, (bytes, bytearray))]
            print(f"    containers     "
                  f"{', '.join(f'{k}: {v}' for k, v in formats.most_common())}")
            if sizes:
                print(f"    bytes          min {min(sizes)}, "
                      f"median {sorted(sizes)[len(sizes) // 2]}, "
                      f"max {max(sizes)}")
            continue

        text = series.dropna().astype(str)
        blank = int((text.str.strip() == "").sum())
        if blank:
            print(f"    blank strings  {blank}")
        unique = text.nunique()
        print(f"    distinct       {unique}")
        if unique <= 15:
            counts = text.value_counts()
            for value, count in counts.items():
                shown = value if value.strip() else "(empty)"
                print(f"      {shown[:40]:<42} {count}")
        else:
            for value in text.head(args.rows):
                print(f"      {value[:70]!r}")

    # the question that actually matters: how many rows are usable?
    if "transcript" in df.columns:
        audio_col = next((c for c in df.columns if c.endswith("bytes")), None)
        text_ok = df["transcript"].fillna("").astype(str).str.strip() != ""
        print()
        print("  USABLE ROWS")
        print("  " + "-" * 70)
        print(f"    with a transcript           {int(text_ok.sum())}")
        if audio_col:
            decodable = df[audio_col].dropna().apply(
                lambda v: not container_of(v).startswith(("unknown", "not")))
            print(f"    with recognisable audio     {int(decodable.sum())}")
            both = int((text_ok & df[audio_col].notna()).sum())
            print(f"    with both                   {both}")
        if "speaker" in df.columns:
            print()
            print("    transcripts per speaker:")
            grouped = df.assign(_ok=text_ok).groupby(
                df["speaker"].astype(str))["_ok"].agg(["sum", "count"])
            for speaker, row in grouped.iterrows():
                print(f"      {speaker:<16} {int(row['sum'])} of "
                      f"{int(row['count'])}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
