"""Bonga — pull the Kencorpus KenSpeech corpus into our own formats.

KenSpeech is ~5,800 Kenyan Swahili clips with transcripts, CC BY 4.0. Two
reasons to want it, in order of how much they are worth to us:

**1. A test set we can actually trust.** Every wrong turn in this project
came from reasoning over 8 or 16 clips: we "found" a register problem, then
a code-switching problem, then a metric problem, then a translator problem,
and each one dissolved when the next measurement arrived. A few hundred
labelled clips from Kenyan speakers gives numbers that do not move when you
look at them again.

**2. Fine-tuning material.** Secondary, and worth being honest about: the
transcripts read like narrated prose, so this is READ speech. Read Swahili
is already our best bucket (71% of meaning reaching the listener). Our worst
is market and matatu talk at 32%. Training on read speech may not touch it.
What this corpus does bring is Kenyan voices, which is closer to the target
than a corpus of standard Tanzanian Swahili.

**The split is by SPEAKER, never random.** There are only about 13 speakers.
Put the same voice in train and test and a fine-tune will look far better
than it is, because the model has learnt that voice rather than the
language. The chosen split is written to SPLIT.json so training can never
quietly reuse an evaluation speaker.

    pip install "datasets==4.0.0" "huggingface_hub==0.36.2" soundfile

    python scripts\\fetch_kencorpus.py --inspect
    python scripts\\fetch_kencorpus.py --eval-out testset_ken --limit 300
    python scripts\\fetch_kencorpus.py --train-out dataset\\kenspeech --train-limit 2000

A note on punctuation: these transcripts look unpunctuated and lowercase.
That is fine for word error rate, which normalises anyway, but it means the
end-to-end "ceiling" measured on this corpus is a translation of
unpunctuated text — and we measured punctuation to cost around 14% of
meaning. Compare WER across corpora freely; compare meaning-kept only
within one corpus.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import load_audio, save_wav  # noqa: E402
from bonga.config import SAMPLE_RATE  # noqa: E402

REPO = "Kencorpus/KenSpeech"
LICENCE = (
    "KenSpeech, Kencorpus (Maseno University), used under CC BY 4.0.\n"
    "https://huggingface.co/datasets/Kencorpus/KenSpeech\n"
    "See also arXiv:2208.12081.\n"
    "\n"
    "CC BY 4.0 requires attribution wherever this data or anything trained\n"
    "on it is published or demonstrated. Keep this file with the data.\n"
)

#: Fraction of SPEAKERS (not clips) held out for evaluation.
EVAL_SPEAKER_SHARE = 0.25


#: Corpus markup that is written in the transcript but never spoken.
#: KenSpeech marks a sentence boundary with "< s>". Tokenised, that becomes
#: the word "s", which no recogniser will ever produce, so it is counted as
#: a missed word every time. On a one-word clip like "asante  < s>" it is
#: half the reference: a perfect transcription scores 50% WER. Left in, it
#: inflated the Swahili baseline, and inflated it WORST on the shortest
#: clips — which is a bias in the measurement, not noise around it.
MARKUP = re.compile(r"<\s*/?\s*[A-Za-z]{1,4}\s*>")


def clean_transcript(raw) -> str:
    """Strip corpus markup and normalise whitespace. Never changes words."""
    return " ".join(MARKUP.sub(" ", str(raw or "")).split())


def usable_reference(text: str) -> bool:
    """Could a recogniser plausibly be scored against this line?

    Rejects two kinds of row this corpus really contains: references that
    are nothing but markup, empty once cleaned (four clips in shard 4, each
    scoring an automatic 100% WER and 300-400% CER), and stray bookkeeping
    like "1170)" with no speech in it at all. Scoring against either
    measures the corpus, not the model.
    """
    return any(ch.isalpha() for ch in text)


def speaker_bucket(speaker: str) -> float:
    """A stable 0..1 position for a speaker, from their id alone.

    Hashing the id rather than shuffling means the same speakers land in
    the same side of the split on every machine and every re-run, so an
    evaluation number stays comparable to the one before it.
    """
    digest = hashlib.sha256(str(speaker).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def choose_eval_speakers(speakers, share: float = EVAL_SPEAKER_SHARE):
    """Split speakers by a fixed threshold on their own hash.

    Deliberately NOT "take the lowest-hashed quarter of whoever we have".
    That version moved a speaker between train and evaluation whenever the
    set changed — and the set changes every time another shard of the corpus
    is read. A speaker who was held out on Monday would be trained on by
    Friday, and the evaluation would quietly stop being held out at all.
    Thresholding each speaker independently means a speaker's side is fixed
    by their id alone, whatever else is present.
    """
    unique = sorted(set(speakers))
    evaluation = {s for s in unique if speaker_bucket(s) < share}
    training = {s for s in unique if s not in evaluation}
    # A tiny speaker set can land entirely on one side; fall back to ranking
    # so the split is never empty, and say nothing clever about it.
    if not evaluation or not training:
        ranked = sorted(unique, key=speaker_bucket)
        count = max(1, min(len(ranked) - 1, round(len(ranked) * share)))
        evaluation, training = set(ranked[:count]), set(ranked[count:])
    return evaluation, training


#: Versions known to coexist with the rest of Bonga.
#:
#: `pip install datasets` pulls the newest release, which currently demands
#: huggingface_hub >= 1.31. transformers — which Bonga needs for translation
#: — demands huggingface_hub < 1.0. pip installs both anyway, warns in
#: passing, and leaves you with a broken translator. datasets 4.0.0 accepts
#: any hub from 0.24 up, so it coexists.
KNOWN_GOOD = 'pip install "datasets==4.0.0" "huggingface_hub==0.36.2" soundfile'


def _installed(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "not installed"


def import_parquet(need_fsspec: bool = False):
    """fastparquet's ParquetFile, or a message that names the real cause.

    This function exists because of a mistake this project has now made
    three times: catching ImportError and reporting "not installed". Every
    time, the package WAS installed and the real cause was something else
    — pyarrow's DLL blocked by Windows Application Control, and later a
    fastparquet that imports but will not load. A message that misnames
    the cause costs more time than no message at all, because it sends
    you off to fix something that is not broken.

    So: print the exception, print the versions, and only then guess.
    """
    try:
        from fastparquet import ParquetFile
        if need_fsspec:
            import fsspec  # noqa: F401
        return ParquetFile
    except BaseException as exc:          # not just ImportError
        print()
        print("  fastparquet could not be loaded.")
        print(f"    {type(exc).__name__}: {exc}")
        print()
        print("  Installed here:")
        for package in ("fastparquet", "pandas", "numpy", "cramjam",
                        "fsspec"):
            print(f"    {package:<14} {_installed(package)}")
        print()
        if isinstance(exc, ModuleNotFoundError):
            missing = getattr(exc, "name", "") or "it"
            print(f"  {missing} is genuinely missing. Install it:")
            print("    pip install fastparquet fsspec")
        else:
            print("  It is present but will not load. The usual cause is a")
            print("  compiled extension built against a different numpy")
            print("  than the one now installed under it, which is what")
            print("  happens when numpy is upgraded or downgraded after")
            print("  fastparquet. Rebuilding both against the current")
            print("  numpy fixes it:")
            print()
            print("    pip install --force-reinstall --no-cache-dir "
                  "fastparquet cramjam")
            print()
            print("  If that does not help, the two blocks above — the")
            print("  exception and the versions — are what identifies the")
            print("  problem. They are more use than a traceback.")
        print()
        raise SystemExit(2)


def _import_datasets():
    """Import datasets, and on failure say what actually went wrong.

    This used to catch ImportError and print "the datasets library is not
    installed" whatever the cause — so a version conflict between datasets
    and transformers reported itself as a missing package, and the fix it
    suggested was the command that caused the problem. An error message that
    names the wrong cause is worse than no error message.
    """
    try:
        from datasets import Audio, load_dataset
        return Audio, load_dataset
    except Exception as exc:
        print()
        print("  Could not import 'datasets'.")
        print(f"    {type(exc).__name__}: {exc}")
        print()
        print("  Installed versions:")
        for name in ("datasets", "huggingface_hub", "transformers",
                     "fsspec", "pyarrow", "soundfile"):
            print(f"    {name:<18} {_installed(name)}")
        print()
        message = str(exc)
        if "pyarrow" in message or "_dataset" in message:
            print("  This is pyarrow, not a version conflict. The 'datasets'")
            print("  library needs pyarrow's compiled dataset extension, and")
            if "Application Control" in message or "DLL load failed" in message:
                print("  Windows has blocked that DLL by security policy —")
                print("  Smart App Control or an administrator's Application")
                print("  Control rule. No pip command fixes that.")
            print()
            print("  Bonga does not need pyarrow: pass --source api to read")
            print("  the corpus over HTTP instead.")
            print("    python scripts\\fetch_kencorpus.py --inspect --source api")
        elif _installed("datasets") == "not installed":
            print("  datasets really is missing. Install the pinned pair:")
            print(f"    {KNOWN_GOOD}")
        else:
            print("  datasets is installed, so this is a version conflict.")
            print("  Pin the pair that is known to work:")
            print(f"    {KNOWN_GOOD}")
            print()
            print("  Then check nothing else broke:")
            print('    python -c "import transformers, datasets; print(\'ok\')"')
        print()
        return None


def load_corpus(repo: str, limit=None):
    imported = _import_datasets()
    if imported is None:
        raise SystemExit(2)
    Audio, load_dataset = imported

    print(f"  loading {repo} (first run downloads; later runs use the cache)")
    data = load_dataset(repo, split="train")
    # Resample on read, so every clip arrives at the rate Bonga trains and
    # runs at rather than whatever it was recorded at.
    data = data.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    if limit:
        data = data.select(range(min(limit, len(data))))
    return data


# --- reading the corpus without pyarrow -----------------------------------
#
# The 'datasets' library is the convenient way in, but it depends on
# pyarrow's compiled extension, and on a managed Windows machine that DLL
# can be blocked outright by Application Control. No pip command fixes a
# security policy, so there has to be a second way in.
#
# Hugging Face serves every public dataset over a plain JSON API, with audio
# as ordinary URLs. That needs nothing but `requests`, which Bonga already
# depends on.

ROWS_URL = "https://datasets-server.huggingface.co/rows"
API_PAGE = 100          # the endpoint's maximum rows per request


def _get_json(url: str, params: dict) -> dict:
    import requests
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def _audio_url(cell) -> Optional[str]:
    """Pull the audio URL out of whatever shape the cell arrives in."""
    if isinstance(cell, list) and cell:
        cell = cell[0]
    if isinstance(cell, dict):
        return cell.get("src") or cell.get("url")
    if isinstance(cell, str) and cell.startswith("http"):
        return cell
    return None


def _parse_rows(payload: dict) -> list:
    """Turn one API page into plain dicts. Pure, so it can be tested offline."""
    out = []
    for item in payload.get("rows", []):
        row = item.get("row") or {}
        out.append({
            "index": item.get("row_idx", len(out)),
            "url": _audio_url(row.get("audio")),
            "transcript": clean_transcript(row.get("transcript")),
            "speaker": str(row.get("speaker") or "") or None,
            "gender": str(row.get("gender") or "") or None,
        })
    return out


def collect_via_api(repo: str, limit=None, want_audio: bool = True) -> list:
    """Read the corpus over HTTP. Metadata always; audio only when asked."""
    import tempfile

    first = _get_json(ROWS_URL, {"dataset": repo, "config": "default",
                                 "split": "train", "offset": 0, "length": 1})
    total = int(first.get("num_rows_total") or 0)
    if not total:
        raise RuntimeError(f"{repo} reported no rows over the API")
    wanted = min(limit, total) if limit else total
    print(f"  {total} rows available; reading metadata for {wanted}")

    meta = []
    offset = 0
    while offset < wanted:
        page = _get_json(ROWS_URL, {"dataset": repo, "config": "default",
                                    "split": "train", "offset": offset,
                                    "length": min(API_PAGE, wanted - offset)})
        batch = _parse_rows(page)
        if not batch:
            break
        meta.extend(batch)
        offset += len(batch)
        print(f"\r    {len(meta)}/{wanted} rows", end="", flush=True)
    print()

    if not want_audio:
        for row in meta:
            row["array"] = None
            row["seconds"] = 0.0
        return meta

    import requests
    rows = []
    for number, row in enumerate(meta, start=1):
        if not row["url"]:
            continue
        try:
            audio_bytes = requests.get(row["url"], timeout=120).content
            array = decode_audio(audio_bytes, row["url"].split("?")[0])
        except Exception as exc:
            print(f"\n    skipped row {row['index']}: {exc}")
            continue
        row["array"] = array
        row["seconds"] = array.size / SAMPLE_RATE
        rows.append(row)
        print(f"\r    downloaded {number}/{len(meta)} clips", end="", flush=True)
    print()
    return rows


# --- reading the corpus straight from the parquet shards ------------------
#
# The third way in, and the one that depends on the least. The dataset
# viewer is a service and can be down (it answered 502 the first time we
# tried it); `datasets` needs pyarrow's blocked DLL. The repository's own
# files are plain HTTPS downloads from the same host the models come from,
# and fastparquet reads them with no pyarrow at all.

TREE_URL = "https://huggingface.co/api/datasets/{repo}/tree/main/data"
FILE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _list_shards(repo: str) -> list:
    import requests
    response = requests.get(TREE_URL.format(repo=repo), timeout=60)
    response.raise_for_status()
    entries = response.json()
    return sorted(e["path"] for e in entries
                  if str(e.get("path", "")).endswith(".parquet"))


def _download(url: str, dest: str) -> str:
    import requests
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"    cached {os.path.basename(dest)}")
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    partial = dest + ".part"
    with requests.get(url, stream=True, timeout=300) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        done = 0
        with open(partial, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r    {os.path.basename(dest)} "
                          f"{done / 1e6:.0f}/{total / 1e6:.0f} MB", end="",
                          flush=True)
    print()
    os.replace(partial, dest)
    return dest


def _audio_column(columns) -> Optional[str]:
    """fastparquet flattens a struct, so the bytes arrive as 'audio.bytes'."""
    for name in ("audio.bytes", "audio", "audio_bytes"):
        if name in columns:
            return name
    return None


def collect_via_parquet(repo: str, limit=None, want_audio: bool = True,
                        shards: int = 1, cache: str = None,
                        folder: str = None, start: int = 0) -> list:
    ParquetFile = import_parquet()

    import tempfile

    cache = cache or os.path.join("cache", repo.split("/")[-1].lower())
    paths = _list_shards(repo)
    if not paths:
        raise RuntimeError(f"no parquet shards found in {repo}")
    chosen = paths[start:start + max(1, shards)]
    if not chosen:
        raise RuntimeError(
            f"--from-shard {start} is past the end; {len(paths)} shards exist")
    print(f"  {len(paths)} shards in the repository; reading "
          f"{len(chosen)} from index {start}")

    local = [_download(FILE_URL.format(repo=repo, path=path),
                       os.path.join(cache, os.path.basename(path)))
             for path in chosen]

    rows = []
    failures = []
    for shard_number, path in enumerate(chosen, start=start):
        path = local[shard_number - start]
        pf = ParquetFile(path)
        if folder and "source_folder" in pf.columns:
            present = set()
            for chunk in pf.iter_row_groups(columns=["source_folder"]):
                present |= set(chunk["source_folder"].astype(str).unique())
                break
            if folder not in present:
                raise RuntimeError(
                    f"no rows with source_folder={folder!r} in "
                    f"{os.path.basename(path)}. It contains: "
                    f"{', '.join(sorted(present)) or '(none)'}. "
                    f"Run --scan to see every shard before filtering.")
        audio_col = _audio_column(pf.columns)
        wanted = [c for c in ("transcript", "speaker", "gender",
                              "source_folder") if c in pf.columns]
        path_col = "audio.path" if "audio.path" in pf.columns else None
        if want_audio and audio_col:
            wanted = wanted + [audio_col]
            if path_col:
                wanted = wanted + [path_col]

        for chunk in pf.iter_row_groups(columns=wanted):
            for _, record in chunk.iterrows():
                if limit and len(rows) >= limit:
                    break
                if folder and str(record.get("source_folder") or "") != folder:
                    continue
                row = {
                    "index": len(rows),
                    "shard": shard_number,
                    # str() everything: pandas hands back its own scalar
                    # types, and a speaker id that is not a plain str fails
                    # set membership later in a way that is very hard to see.
                    "transcript": clean_transcript(record.get("transcript")),
                    "speaker": str(record.get("speaker") or "") or None,
                    "gender": str(record.get("gender") or "") or None,
                    "folder": str(record.get("source_folder") or "") or None,
                    "array": None,
                    "seconds": 0.0,
                }
                if want_audio and audio_col:
                    raw = record.get(audio_col)
                    if isinstance(raw, dict):
                        raw = raw.get("bytes")
                    if raw:
                        hint = record.get(path_col) if path_col else None
                        try:
                            array = decode_audio(raw, hint)
                            row["array"] = array
                            row["seconds"] = array.size / SAMPLE_RATE
                        except Exception as exc:
                            # Keep the row. Dropping it would hide the
                            # speaker from the census, and the train/test
                            # split would then be decided by which clips
                            # happened to decode — which is not a property
                            # of the data at all.
                            failures.append(str(exc))
                rows.append(row)
                if len(rows) % 50 == 0:
                    print(f"\r    {len(rows)} rows", end="", flush=True)
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
    print(f"\r    {len(rows)} rows")
    if failures:
        print(f"    {len(failures)} clips could not be decoded; first reason:")
        print(f"      {failures[0]}")

    if len(chosen) < len(paths):
        print(f"\n  NOTE: read {len(chosen)} of {len(paths)} shards, so these")
        print("  totals describe a slice, not the whole corpus. The speaker")
        print("  split is thresholded per speaker, so a speaker's side does")
        print("  not change when more shards are read.")
    return rows


#: First bytes of each container we might be handed, so the extension does
#: not have to be guessed. The corpus turned out not to be WAV throughout,
#: and naming every temp file ".wav" made libsndfile reject whole speakers
#: with "Format not recognised" — which looked like corrupt audio rather
#: than a wrong file extension.
MAGIC = (
    (b"RIFF", ".wav"),
    (b"fLaC", ".flac"),
    (b"OggS", ".ogg"),
    (b"ID3", ".mp3"),
    (b"\xff\xfb", ".mp3"),
    (b"\xff\xf3", ".mp3"),
    (b"\xff\xf2", ".mp3"),
    (b"FORM", ".aiff"),
)


def _is_mp4(raw: bytes) -> bool:
    """ISO base media container: a box header with 'ftyp' at offset 4."""
    return len(raw) > 12 and raw[4:8] == b"ftyp"


def _ffmpeg_decode(raw: bytes):
    """Decode through ffmpeg for containers libsndfile does not handle.

    KenSpeech stores a large share of its clips as MP4/AAC, which
    libsndfile cannot open at all. imageio-ffmpeg ships a static binary, so
    this needs no system install and no administrator.
    """
    import subprocess
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
    except Exception:
        raise RuntimeError(
            "this clip is MP4/AAC, which libsndfile cannot decode. "
            "Install a decoder:  pip install imageio-ffmpeg"
        ) from None

    result = subprocess.run(
        [exe, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-f", "wav", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode != 0 or not result.stdout:
        raise RuntimeError(
            f"ffmpeg could not decode the clip: "
            f"{result.stderr.decode('utf-8', 'replace')[:200]}")

    import io as _io
    import numpy as np
    import soundfile as sf
    audio, rate = sf.read(_io.BytesIO(result.stdout), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.asarray(audio, dtype="float32")


def _suffix_for(raw: bytes, path_hint=None) -> str:
    """Pick a file extension from the bytes themselves, not from hope."""
    if _is_mp4(raw):
        return ".m4a"
    for magic, suffix in MAGIC:
        if raw.startswith(magic):
            return suffix
    if path_hint:
        guess = os.path.splitext(str(path_hint))[1].lower()
        if guess:
            return guess
    return ".bin"


def decode_audio(raw: bytes, path_hint=None):
    """Bytes in, 16 kHz mono out. Raises with the magic bytes on failure."""
    import tempfile
    suffix = _suffix_for(raw, path_hint)
    if suffix in (".m4a", ".mp4", ".aac"):
        return _ffmpeg_decode(raw)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(raw)
        temp = fh.name
    try:
        return load_audio(temp, SAMPLE_RATE)
    except Exception as exc:
        # libsndfile only learned mp3 in 1.1, so an older soundfile says
        # "Format not recognised" about a perfectly good file. ffmpeg is
        # already here for m4a and does not care which it is.
        if suffix in (".mp3", ".ogg", ".opus", ".wma", ".aiff", ".aif"):
            try:
                return _ffmpeg_decode(raw)
            except Exception:
                pass
        raise RuntimeError(
            f"could not decode {len(raw)} bytes as '{suffix}' "
            f"(starts with {raw[:4]!r}): {exc}"
        ) from None
    finally:
        try:
            os.unlink(temp)
        except OSError:
            pass


def scan_shards(repo: str, columns=("source_folder", "speaker", "transcript")):
    """Read the small text columns of every shard without downloading audio.

    Parquet is columnar, so the audio bytes can be skipped entirely. Over
    HTTP that means range requests for a few megabytes per shard instead of
    the 150-300 MB each one weighs. This exists because shard 0 of KenSpeech
    turned out to be dictionary words — isolated terms, not sentences — and
    there was no way to tell which shards hold conversational speech without
    either downloading 1.7 GB or looking.
    """
    ParquetFile = import_parquet(need_fsspec=True)
    import fsspec

    def opener(path, mode="rb"):
        return fsspec.open(path, mode).open()

    paths = _list_shards(repo)
    print(f"  {len(paths)} shards; reading text columns only")
    print()
    print(f"  {'shard':<30} {'rows':>7} {'labelled':>9}  folders")
    print("  " + "-" * 74)

    summary = []
    for path in paths:
        url = FILE_URL.format(repo=repo, path=path)
        try:
            pf = ParquetFile(url, open_with=opener)
            wanted = [c for c in columns if c in pf.columns]
            frame = pf.to_pandas(columns=wanted)
        except Exception as exc:
            print(f"  {os.path.basename(path):<30} "
                  f"could not read: {type(exc).__name__}: {exc}")
            continue

        rows = len(frame)
        labelled = 0
        if "transcript" in frame.columns:
            text = (frame["transcript"].fillna("").astype(str)
                    .map(clean_transcript))
            labelled = int(text.map(usable_reference).sum())
        folders = {}
        if "source_folder" in frame.columns:
            folders = frame["source_folder"].astype(str).value_counts().to_dict()
        speakers = (frame["speaker"].astype(str).nunique()
                    if "speaker" in frame.columns else 0)

        summary.append({"path": path, "rows": rows, "labelled": labelled,
                        "folders": folders, "speakers": speakers})
        folder_text = ", ".join(f"{k}: {v}" for k, v in folders.items())
        print(f"  {os.path.basename(path):<30} {rows:>7} {labelled:>9}  "
              f"{folder_text[:34]}")

    total_rows = sum(x["rows"] for x in summary)
    total_labelled = sum(x["labelled"] for x in summary)
    print("  " + "-" * 74)
    print(f"  {'TOTAL':<30} {total_rows:>7} {total_labelled:>9}")

    everywhere = {}
    for item in summary:
        for folder, count in item["folders"].items():
            everywhere[folder] = everywhere.get(folder, 0) + count
    if len(everywhere) > 1:
        print()
        print("  Source folders across the corpus:")
        for folder, count in sorted(everywhere.items(), key=lambda kv: -kv[1]):
            print(f"    {folder:<24} {count}")
        print()
        print("  These are different KINDS of speech. A dictionary of single")
        print("  words and a set of full sentences cannot be averaged into")
        print("  one word error rate — pick one with --folder.")
    return summary


def describe(rows) -> dict:
    """Totals worth knowing before writing several gigabytes to disk."""
    total_seconds = 0.0
    per_speaker = {}
    per_gender = {}
    short = 0
    long = 0

    for row in rows:
        seconds = float(row.get("seconds") or 0.0)
        total_seconds += seconds
        speaker = row.get("speaker")
        per_speaker[speaker] = per_speaker.get(speaker, 0) + 1
        gender = row.get("gender")
        per_gender[gender] = per_gender.get(gender, 0) + 1
        if seconds < 1.0:
            short += 1
        if seconds > 30.0:
            long += 1

    return {
        "clips": len(rows),
        "hours": total_seconds / 3600.0,
        "speakers": per_speaker,
        "genders": per_gender,
        "under_1s": short,
        "over_30s": long,
    }


def summarise(rows) -> None:
    info = describe(rows)
    # --inspect reads metadata only, so there are no durations to report.
    # Printing "0.0 hours" there would be a measurement nobody took.
    metadata_only = all(r.get("array") is None for r in rows)
    with_audio = sum(1 for r in rows if r.get("array") is not None)
    with_text = sum(1 for r in rows if usable_reference(r["transcript"]))
    print(f"  clips                {info['clips']}")
    if not metadata_only:
        print(f"  with audio           {with_audio}")
        print(f"  with a transcript    {with_text}")
        usable = sum(1 for r in rows
                     if r.get("array") is not None
                     and usable_reference(r["transcript"]))
        print(f"  usable (both)        {usable}")
    if metadata_only:
        print("  audio                not downloaded (metadata only)")
    else:
        print(f"  audio                {info['hours']:.1f} hours")
    print(f"  speakers             {len(info['speakers'])}")
    folders = {}
    for r in rows:
        key = r.get("folder")
        if key:
            folders[key] = folders.get(key, 0) + 1
    if folders:
        print(f"  source folders       "
              f"{', '.join(f'{k}: {v}' for k, v in sorted(folders.items()))}")
    print(f"  gender               "
          f"{', '.join(f'{k}: {v}' for k, v in sorted(info['genders'].items(), key=lambda kv: str(kv[0])))}")
    if info["under_1s"] and not metadata_only:
        print(f"  under 1 second       {info['under_1s']}  (skipped on write)")
    if info["over_30s"] and not metadata_only:
        print(f"  over 30 seconds      {info['over_30s']}  (Whisper's window is "
              f"30s — these get truncated)")
    print()
    print("  clips per speaker:")
    for speaker, count in sorted(info["speakers"].items(),
                                 key=lambda kv: -kv[1]):
        print(f"    {str(speaker):<22} {count}")


def collect(data) -> list:
    """Pull the fields we care about into plain dicts."""
    rows = []
    for index, item in enumerate(data):
        audio = item.get("audio") or {}
        array = audio.get("array")
        if array is None:
            continue
        rate = audio.get("sampling_rate") or SAMPLE_RATE
        rows.append({
            "index": index,
            "array": array,
            "seconds": len(array) / float(rate),
            "transcript": clean_transcript(item.get("transcript")),
            "speaker": item.get("speaker"),
            "gender": item.get("gender"),
        })
    return rows


def clip_name(row) -> str:
    """Unique across shards.

    This used to be ken-<position>.wav, where the position restarted at zero
    for every shard. Reading a second shard then overwrote the first shard's
    audio while references.json was rewritten from scratch — so the
    directory ended up holding 56 clips of which exactly one had a label,
    and the "measurement" that followed was one clip wide.
    """
    return f"ken-s{int(row.get('shard', 0)):02d}-{row['index']:05d}.wav"


def write_eval(rows, speakers, outdir: str, limit: int) -> int:
    """Write an evaluation set in the shape compare_models.py already reads."""
    os.makedirs(outdir, exist_ok=True)
    # Merge: a second run adds to the set rather than orphaning the first.
    reference_path = os.path.join(outdir, "references.json")
    references = {}
    if os.path.exists(reference_path):
        try:
            with open(reference_path, "r", encoding="utf-8") as fh:
                references = json.load(fh)
            if references:
                print(f"  merging with {len(references)} existing references")
        except Exception:
            references = {}

    # An earlier run of this script wrote references with the "< s>" markup
    # still in them, and a merge would preserve those rows untouched. Clean
    # them here so the folder cannot hold a mix of scored-fairly and
    # scored-unfairly clips, which is the hardest kind of wrong number to
    # notice: the average moves but nothing looks broken.
    repaired, discarded = 0, []
    for name, entry in list(references.items()):
        if not isinstance(entry, dict):
            continue
        before = entry.get("text") or ""
        after = clean_transcript(before)
        if not usable_reference(after):
            discarded.append(name)
            del references[name]
            continue
        if after != before:
            entry["text"] = after
            repaired += 1
    if repaired:
        print(f"  stripped corpus markup from {repaired} existing reference(s)")
    if discarded:
        print(f"  dropped {len(discarded)} existing reference(s) with nothing "
              f"scoreable in them")
    written = 0

    rejected = {"other speaker": 0, "no transcript": 0,
                "markup only": 0, "no speech in it": 0,
                "under 1 second": 0, "no audio": 0}
    unscoreable = 0

    for row in rows:
        if row["speaker"] not in speakers:
            rejected["other speaker"] += 1
            continue
        if not row["transcript"]:
            # Empty once the markup came off: the line said nothing else.
            rejected["markup only"] += 1
            unscoreable += 1
            continue
        if not usable_reference(row["transcript"]):
            rejected["no speech in it"] += 1
            unscoreable += 1
            continue
        if row.get("array") is None:
            rejected["no audio"] += 1
            continue
        if row["seconds"] < 1.0:
            rejected["under 1 second"] += 1
            continue
        if limit and written >= limit:
            break
        name = clip_name(row)
        save_wav(row["array"], os.path.join(outdir, name), SAMPLE_RATE)
        references[name] = {
            "text": row["transcript"],
            "lang": "sw",
            # Narrated prose read from a page. Tagging it honestly keeps it
            # out of the register comparison, where it would masquerade as
            # spontaneous speech and flatter the result.
            "kind": "read",
            "speaker": str(row["speaker"]),
            "source": REPO,
        }
        written += 1

    with open(os.path.join(outdir, "references.json"), "w",
              encoding="utf-8") as fh:
        json.dump(references, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "ATTRIBUTION.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(LICENCE)

    # A bare "wrote 0 clips" is a dead end. Saying which filter removed
    # them turns it into something fixable.
    if unscoreable:
        print(f"  {unscoreable} row(s) left out: no scoreable reference once")
        print("  corpus markup was stripped. Keeping them would have charged")
        print("  the model for words the speaker never said.")

    stale = [f for f in os.listdir(outdir)
             if f.endswith(".wav") and f not in references]
    if stale:
        print(f"  {len(stale)} clip(s) in {outdir} have no reference and will")
        print("  be ignored by every measurement. Delete them, or re-run the")
        print("  fetch that produced them.")

    if written == 0 and rows:
        print("  Nothing was written. Of "
              f"{len(rows)} rows read, they were rejected as:")
        for reason, count in rejected.items():
            if count:
                print(f"    {reason:<16} {count}")
        print(f"  Evaluation speakers were: "
              f"{', '.join(sorted(str(s) for s in speakers)) or '(none)'}")
    return written


def write_train(rows, speakers, outdir: str, limit: int) -> int:
    """Write the Hugging Face audiofolder layout make_dataset.py mirrors."""
    clips_dir = os.path.join(outdir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    manifest = []
    written = 0

    for row in rows:
        if row["speaker"] not in speakers:
            continue
        if not usable_reference(row["transcript"]) or row["seconds"] < 1.0:
            continue
        if limit and written >= limit:
            break
        name = clip_name(row)
        save_wav(row["array"], os.path.join(clips_dir, name), SAMPLE_RATE)
        manifest.append({
            "file_name": f"clips/{name}",
            "transcription": row["transcript"],
            "language": "sw",
            "speaker": str(row["speaker"]),
            "seconds": round(row["seconds"], 2),
        })
        written += 1

    with open(os.path.join(outdir, "metadata.csv"), "w", encoding="utf-8",
              newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["file_name", "transcription", "language",
                            "speaker", "seconds"])
        writer.writeheader()
        writer.writerows(manifest)
    with open(os.path.join(outdir, "ATTRIBUTION.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(LICENCE)
    return written


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch KenSpeech for Bonga")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--inspect", action="store_true",
                   help="report what is in there and write nothing")
    p.add_argument("--eval-out", default=None,
                   help="write an evaluation set here (e.g. testset_ken)")
    p.add_argument("--limit", type=int, default=300,
                   help="max evaluation clips (default 300)")
    p.add_argument("--train-out", default=None,
                   help="write training data here (e.g. dataset\\kenspeech)")
    p.add_argument("--train-limit", type=int, default=0,
                   help="max training clips, 0 for all (watch your disk)")
    p.add_argument("--source", default="auto",
                   choices=["auto", "datasets", "api", "parquet"],
                   help="auto reads the parquet shards when audio is needed "
                        "and the viewer API for metadata; 'datasets' pulls "
                        "the whole repository and ignores the shard flags")
    p.add_argument("--scan", action="store_true",
                   help="list every shard's rows, labels and source folders "
                        "without downloading any audio")
    p.add_argument("--folder", default=None,
                   help="keep only rows from this source_folder "
                        "(e.g. stt_transcripts for sentences)")
    p.add_argument("--from-shard", dest="from_shard", type=int, default=0,
                   help="first shard to read; --scan shows which ones are "
                        "fully labelled")
    p.add_argument("--shards", type=int, default=1,
                   help="parquet shards to read (each is 100-300 MB)")
    p.add_argument("--read-limit", type=int, default=0,
                   help="only read this many rows from the corpus, for a "
                        "quick look")
    p.add_argument("--eval-share", type=float, default=EVAL_SPEAKER_SHARE,
                   help="fraction of SPEAKERS held out (default 0.25)")
    args = p.parse_args()

    print()
    print("=" * 72)
    print("  BONGA — KenSpeech")
    print("=" * 72)

    if args.scan:
        scan_shards(args.repo)
        print()
        return 0

    want_audio = not args.inspect
    rows = None

    # Which reader to use.
    #
    # The `datasets` library downloads the WHOLE repository — all eleven
    # shards, 1.75 GB — before it yields a single row, and it honours none
    # of --from-shard, --shards or --folder, because those select shards and
    # it has no concept of them. It also hands audio decoding to torchcodec,
    # which is another heavy install. Reading the parquet shards ourselves
    # is controllable and already works, so when audio is wanted that is the
    # default; `datasets` is used only when asked for by name.
    shard_flags = (args.from_shard or args.shards != 1 or args.folder)
    if args.source == "datasets" and shard_flags:
        print("  NOTE: --from-shard, --shards and --folder do not apply to")
        print("  the datasets library; it reads the whole repository.")

    if args.source == "datasets":
        imported = _import_datasets()
        if imported is None:
            return 2
        Audio, load_dataset = imported
        print(f"  loading {args.repo} with the datasets library")
        data = load_dataset(args.repo, split="train")
        data = data.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
        if args.read_limit:
            data = data.select(range(min(args.read_limit, len(data))))
        print("  reading clips into memory...")
        try:
            rows = collect(data)
        except ImportError as exc:
            print()
            print(f"  datasets cannot decode this audio: {exc}")
            print("  Recent versions hand decoding to torchcodec, which is a")
            print("  heavy install. Bonga decodes the shards itself:")
            print("    python scripts\\fetch_kencorpus.py --source parquet "
                  "--eval-out testset_ken --from-shard 1 --shards 4")
            return 2

    # The viewer API is cheap for metadata and slow and flaky for audio: it
    # answered 502 once and timed out once, and it fetches clips one HTTP
    # request at a time. When audio is wanted, go to the parquet shards
    # first — one download, then everything is local.
    if rows is None and args.source in ("auto", "parquet") and want_audio:
        try:
            rows = collect_via_parquet(args.repo, args.read_limit or None,
                                       want_audio=True, shards=args.shards,
                                       folder=args.folder, start=args.from_shard)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n  Reading the parquet shards failed:")
            print(f"    {type(exc).__name__}: {exc}")
            print("\n  Trying the dataset viewer API instead.")

    if rows is None and args.source in ("auto", "api"):
        try:
            rows = collect_via_api(args.repo, args.read_limit or None,
                                   want_audio=want_audio)
        except Exception as exc:
            print(f"\n  The dataset viewer API did not answer:")
            print(f"    {type(exc).__name__}: {exc}")
            if args.source == "api":
                return 1
            print("\n  Falling back to the parquet shards in the repository.")

    if rows is None:
        try:
            rows = collect_via_parquet(args.repo, args.read_limit or None,
                                       want_audio=want_audio,
                                       shards=args.shards,
                                       folder=args.folder, start=args.from_shard)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n  Could not read {args.repo} from its parquet shards:")
            print(f"    {type(exc).__name__}: {exc}\n")
            return 1

    if not rows:
        print("\n  Nothing readable came back.\n")
        return 1

    summarise(rows)

    eval_speakers, train_speakers = choose_eval_speakers(
        [r["speaker"] for r in rows], args.eval_share)

    print()
    print("  SPLIT BY SPEAKER")
    print("  " + "-" * 68)
    print(f"  evaluation  {len(eval_speakers)} speakers: "
          f"{', '.join(sorted(str(s) for s in eval_speakers))}")
    print(f"  training    {len(train_speakers)} speakers: "
          f"{', '.join(sorted(str(s) for s in train_speakers))}")
    print()
    print("  Split by speaker, not at random. With this few voices, a random")
    print("  split puts the same speaker on both sides and any fine-tune then")
    print("  scores well by recognising the voice rather than the language.")

    if args.inspect:
        print()
        print("  Nothing written (--inspect). To write:")
        print("    python scripts\\fetch_kencorpus.py --eval-out testset_ken")
        print()
        return 0

    if not (args.eval_out or args.train_out):
        print()
        print("  Nothing to do. Pass --eval-out and/or --train-out, or")
        print("  --inspect to just look.\n")
        return 0

    record = {
        "source": args.repo,
        "licence": "CC BY 4.0",
        "eval_speakers": sorted(str(s) for s in eval_speakers),
        "train_speakers": sorted(str(s) for s in train_speakers),
        "eval_share": args.eval_share,
    }

    if args.eval_out:
        print()
        written = write_eval(rows, eval_speakers, args.eval_out, args.limit)
        record["eval_dir"] = args.eval_out
        record["eval_clips"] = written
        print(f"  wrote {written} evaluation clips to {args.eval_out}\\")
        if 0 < written < 30:
            print()
            print(f"  {written} clips is too few to measure anything. The")
            print("  split holds out whole speakers, and this slice has few")
            print("  of them. Read more shards so more speakers are seen:")
            print(f"    python scripts\\fetch_kencorpus.py --eval-out "
                  f"{args.eval_out} --from-shard {args.from_shard} "
                  f"--shards {args.shards + 3}")
        print()
        print("  Measure the current models against it:")
        print(f"    python scripts\\compare_models.py "
              f"--clips \"{args.eval_out}\\*.wav\" "
              f"--models \"small,@sw\" --source sw")

    if args.train_out:
        print()
        written = write_train(rows, train_speakers, args.train_out,
                              args.train_limit)
        record["train_dir"] = args.train_out
        record["train_clips"] = written
        print(f"  wrote {written} training clips to {args.train_out}\\")
        print("  loads with: load_dataset('audiofolder', data_dir="
              f"'{args.train_out}')")

    target = args.eval_out or args.train_out
    with open(os.path.join(target, "SPLIT.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    print()
    print(f"  split recorded in {os.path.join(target, 'SPLIT.json')} — check it")
    print("  before any training run, and never train on an eval speaker.")
    print()
    print("  CC BY 4.0: attribution is required wherever this data, or")
    print("  anything trained on it, is shown. ATTRIBUTION.txt is beside")
    print("  the clips; keep it there.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
