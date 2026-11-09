"""Bonga — pull FLEURS, the same sentences read in every language.

FLEURS is read speech in 102 languages, CC BY 4.0, built by reading the
FLORES sentences aloud. The reason it matters here is not its size — about
400 test clips per language — but that it is n-way parallel: Spanish,
Swahili, Hindi and Nepali speakers read THE SAME sentences.

That turns H2 into a controlled comparison. Today the Swahili number comes
from Kenyan news bulletins and a Spanish number would come from Spanish
audiobooks, so any gap between them is part language and part content, and
there is no way to say how much of each. With FLEURS the content is fixed
and language is the only thing that moves.

    python scripts\\fetch_fleurs.py --inspect --langs es
    python scripts\\fetch_fleurs.py --langs es,hi,ne,sw --eval-out testset_fleurs
    python scripts\\fetch_fleurs.py --langs es --train-out dataset\\fleurs-es

It also removes a dependency on people: the Hindi and Nepali prompt sets in
bonga/prompts.py were written by someone who speaks neither, and were
waiting on Aditya to rewrite. FLEURS references come with their audio.

What FLEURS cannot do is code-switching. Nobody reading a FLORES sentence
says "Tengo que ir al meeting ahora mismo", so the mixed-speech condition
needs its own corpus. That is what fetch_miami.py is for.

One honest limitation: FLEURS ships no speaker labels, only gender. The
speaker-disjoint split that fetch_kencorpus.py builds is therefore
impossible here, so this uses FLEURS' own train/dev/test division, which
is disjoint by SENTENCE. A fine-tune on the train split is not guaranteed
to be free of the test split's voices. Say so in the paper rather than
implying otherwise; with ~1000 train clips per language the realistic use
of this data is measurement, not training.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bonga.audio import save_wav  # noqa: E402
from bonga.config import LANGUAGES, SAMPLE_RATE  # noqa: E402
from fetch_kencorpus import (  # noqa: E402  — one implementation of each
    _audio_url,
    _download,
    _get_json,
    clean_transcript,
    decode_audio,
    import_parquet,
    usable_reference,
)

REPO = "google/fleurs"

#: FLEURS config name -> the code Bonga uses. FLEURS names a locale; Bonga
#: names a language, so the mapping is deliberate rather than mechanical.
#: es_419 is Latin American Spanish, which is the right choice for this
#: project — it is the Spanish of the Americas, not of Spain.
CONFIGS = {
    "es": "es_419",
    "sw": "sw_ke",
    "hi": "hi_in",
    "ne": "ne_np",
    "en": "en_us",
    "fr": "fr_fr",
    "pt": "pt_br",
    "ar": "ar_eg",
    "so": "so_so",
    "yo": "yo_ng",
    "am": "am_et",
    "ha": "ha_ng",
}

LICENCE = (
    "FLEURS (Few-shot Learning Evaluation of Universal Representations of\n"
    "Speech), Google Research, used under CC BY 4.0.\n"
    "https://huggingface.co/datasets/google/fleurs\n"
    "Conneau et al., FLEURS: Few-shot Learning Evaluation of Universal\n"
    "Representations of Speech, arXiv:2205.12446.\n"
    "Transcripts derive from FLORES-101/200 (Goyal et al., arXiv:2106.03193).\n"
    "\n"
    "CC BY 4.0 requires attribution wherever this data, or anything trained\n"
    "on it, is published or demonstrated. Keep this file with the data.\n"
)

PARQUET_API = "https://huggingface.co/api/datasets/{repo}/parquet"


def parquet_urls(repo: str, config: str, split: str) -> list:
    """Ask Hugging Face where the parquet files for one split live.

    Going through the parquet conversion rather than the repository's own
    files is deliberate. FLEURS ships audio as per-split tar archives
    beside TSV transcripts, which means downloading a whole language to
    read any of it. The converted parquet is columnar, so the text can be
    read without the audio when inspecting.
    """
    import requests

    url = f"{PARQUET_API.format(repo=repo)}/{config}/{split}"
    response = requests.get(url, timeout=60)
    if response.status_code == 401 or response.status_code == 403:
        raise SystemExit(
            f"\n  Hugging Face refused the request ({response.status_code}).\n"
            f"  FLEURS is CC BY 4.0, but the parquet API can still need a\n"
            f"  token for rate limiting:\n\n"
            f"    pip install huggingface_hub\n"
            f"    huggingface-cli login\n\n"
            f"  Then run this again.\n")
    response.raise_for_status()
    payload = response.json()

    # The endpoint answers either a bare list of files or an object with a
    # "parquet_files" key, depending on the route that served it.
    if isinstance(payload, dict):
        entries = payload.get("parquet_files") or payload.get("files") or []
    else:
        entries = payload
    urls = []
    for entry in entries:
        if isinstance(entry, str):
            urls.append(entry)
        elif isinstance(entry, dict):
            found = entry.get("url") or entry.get("urls")
            if isinstance(found, list):
                urls.extend(found)
            elif found:
                urls.append(found)
    if not urls:
        raise SystemExit(
            f"\n  Hugging Face listed no parquet files for "
            f"{config}/{split}.\n  The reply was:\n    "
            f"{json.dumps(payload)[:300]}\n")
    return urls


#: The dataset viewer: JSON rows and one URL per clip. No parquet reader,
#: no compiled extension, nothing for an Application Control policy to
#: block — which is why this is the default route rather than the fallback.
#: On this project's Windows machine the policy has now blocked pyarrow's
#: _dataset.dll AND fastparquet's cencoding.pyd, so a path that needs
#: neither is not a workaround, it is the reliable road.
ROWS_URL = "https://datasets-server.huggingface.co/rows"
API_PAGE = 100          # the endpoint's maximum rows per request


def read_split_api(config: str, split: str, limit=None,
                   want_audio: bool = True) -> list:
    """Rows of one language's split over HTTP, with no parquet reader."""
    import requests

    try:
        probe = _get_json(ROWS_URL, {"dataset": REPO, "config": config,
                                     "split": split, "offset": 0,
                                     "length": 1})
    except Exception as exc:
        print()
        print(f"  The dataset viewer refused: {exc}")
        print()
        print("  FLEURS is published with a loading script rather than as")
        print("  plain data files, and the viewer cannot always process")
        print("  that kind of dataset — a 500 here is the service failing")
        print("  on the dataset, not on the request.")
        print()
        print("  Use the repository's own files instead. That needs no")
        print("  parquet reader and no viewer, only HTTPS:")
        print(f"    python scripts\\fetch_fleurs.py --source files "
              f"--langs {next((k for k, v in CONFIGS.items() if v == config), 'es')}")
        print()
        raise SystemExit(2)
    total = int(probe.get("num_rows_total") or 0)
    if not total:
        raise SystemExit(
            f"\n  The dataset viewer reports no rows for {config}/{split}.\n"
            f"  Check the split name — FLEURS has train, validation and "
            f"test.\n")
    wanted = min(total, limit) if limit else total
    print(f"  {total} rows in {config}/{split}; reading {wanted}")

    rows = []
    for offset in range(0, wanted, API_PAGE):
        page = _get_json(ROWS_URL, {
            "dataset": REPO, "config": config, "split": split,
            "offset": offset, "length": min(API_PAGE, wanted - offset)})
        for entry in page.get("rows", []):
            record = entry.get("row") or {}
            text = clean_transcript(record.get("raw_transcription")
                                    or record.get("transcription"))
            rows.append({
                "index": len(rows),
                "sentence_id": record.get("id"),
                "transcript": text,
                "gender": record.get("gender"),
                "url": _audio_url(record.get("audio")),
                "array": None,
                "seconds": 0.0,
            })
        print(f"\r    {len(rows)} rows", end="", flush=True)
    print()

    if not want_audio:
        return rows

    for number, row in enumerate(rows, start=1):
        if not row["url"]:
            row["error"] = "no audio URL in the row"
            continue
        try:
            raw = requests.get(row["url"], timeout=120).content
            array = decode_audio(raw, row["url"].split("?")[0])
            row["array"] = array
            row["seconds"] = array.size / SAMPLE_RATE
        except Exception as exc:
            row["error"] = str(exc)
        print(f"\r    downloaded {number}/{len(rows)} clips",
              end="", flush=True)
    print()
    return rows


# --- the repository's own files -------------------------------------------
#
# The route that depends on the least, and after two blocked parquet
# readers and a 500 from the dataset viewer, the only one left standing.
# FLEURS publishes each language as a TSV of transcripts beside a tar of
# wavs. Reading those needs csv and tarfile, both in the standard library,
# and HTTPS to the same host the models already come from.

TREE_URL = "https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _list_repo(repo: str, path: str) -> list:
    """What is actually in a folder of the repository.

    Discovering the paths beats hardcoding them. The layout of a dataset
    is not a promise, and a listing that has changed is a thing to read
    rather than a crash to debug.
    """
    import requests
    response = requests.get(TREE_URL.format(repo=repo, path=path), timeout=60)
    response.raise_for_status()
    return response.json()


def _comparable(text: str) -> str:
    """The same sentence written two ways reduces to the same string here.

    Case and punctuation go; spacing is kept, which is what stops the
    character-transcription column ("e l   g a t o") from being mistaken
    for a transcript of "el gato".
    """
    kept = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else ""
                   for ch in text)
    return " ".join(kept.split())


def _tsv_layout(fields: list) -> dict:
    """Work out which TSV column is which, rather than trusting an order.

    FLEURS ships headerless TSVs. The published column order has been
    stable, but a positional unpack is the kind of assumption that fails
    silently: get it wrong and transcripts end up in the gender column and
    everything still "works". So each column is identified by what is in
    it, and the result is printed for you to check.
    """
    layout = {"numbers": []}
    for index, field in enumerate(fields):
        value = field.strip()
        low = value.lower()
        if low.endswith((".wav", ".mp3", ".flac")):
            layout.setdefault("file", index)
        elif low in ("male", "female", "other"):
            layout.setdefault("gender", index)
        elif value.isdigit():
            layout["numbers"].append(index)

    spoken = [i for i, f in enumerate(fields)
              if i != layout.get("file") and i != layout.get("gender")
              and i not in layout["numbers"]
              and any(ch.isalpha() for ch in f)]

    # Two of these columns are the same sentence: one keeping case and
    # punctuation, one normalised without them. Find them by asking which
    # pair becomes identical once punctuation and case are removed, and
    # take the longer original as the punctuated one.
    #
    # The first version of this looked for capital letters and Latin
    # punctuation instead, which worked for Spanish and Swahili and failed
    # for Hindi: Devanagari has no capitals and ends sentences with a
    # danda, so no column matched and both roles collapsed onto the same
    # column. It happened to land on the right one, which is the worst
    # kind of near-miss — a heuristic that is wrong but lucky.
    raw = plain = None
    for position, left in enumerate(spoken):
        for right in spoken[position + 1:]:
            if _comparable(fields[left]) == _comparable(fields[right]):
                raw, plain = ((left, right)
                              if len(fields[left]) >= len(fields[right])
                              else (right, left))
                break
        if raw is not None:
            break

    if raw is None:
        # No pair matched, so fall back to whichever column carries the
        # most punctuation, and let _describe_layout say it is a guess.
        def punctuation(index):
            return sum(1 for ch in fields[index]
                       if not ch.isalnum() and not ch.isspace())

        if spoken:
            raw = max(spoken, key=punctuation)
            plain = next((i for i in spoken if i != raw), None)
        layout["guessed"] = True

    layout["raw"] = raw
    layout["plain"] = plain
    layout["id"] = layout["numbers"][0] if layout["numbers"] else None
    return layout


def _describe_layout(layout: dict, fields: list) -> None:
    def show(key):
        index = layout.get(key)
        if index is None:
            return "not found"
        return f"column {index} — {fields[index][:40]!r}"

    print(f"    file name        {show('file')}")
    print(f"    transcript       {show('raw')}")
    print(f"    normalised       {show('plain')}")
    print(f"    gender           {show('gender')}")
    if layout.get("guessed"):
        print("    NOTE: no two columns matched once punctuation and case")
        print("    were removed, so the transcript column above is the one")
        print("    with the most punctuation rather than a confirmed match.")
        print("    Check it before trusting any number measured from it.")


def read_split_files(config: str, split: str, cache: str, limit=None,
                     want_audio: bool = True, wanted_files=None) -> list:
    """Rows of one language's split from the repository's TSV and tar."""
    import csv as _csv
    import io as _io
    import tarfile

    folder = f"data/{config}"
    try:
        entries = _list_repo(REPO, folder)
    except Exception as exc:
        raise SystemExit(
            f"\n  Could not list {folder} in {REPO}: {exc}\n"
            f"  Check the config name; known ones are "
            f"{', '.join(sorted(CONFIGS.values()))}\n")

    names = [str(e.get("path", "")) for e in entries]
    tsv_path = next((n for n in names
                     if n.endswith(f"{split}.tsv")), None)
    if tsv_path is None:
        print(f"  No {split}.tsv in {folder}. What is there:")
        for name in names:
            print(f"    {name}")
        raise SystemExit(2)

    local_tsv = _download(RESOLVE_URL.format(repo=REPO, path=tsv_path),
                          os.path.join(cache, os.path.basename(tsv_path)
                                       .replace(".tsv", f"-{config}.tsv")))
    with open(local_tsv, "r", encoding="utf-8", newline="") as fh:
        lines = [row for row in _csv.reader(fh, delimiter="\t") if row]
    if not lines:
        raise SystemExit(f"\n  {tsv_path} is empty\n")

    layout = _tsv_layout(lines[0])
    print(f"  {len(lines)} rows in {os.path.basename(tsv_path)}; "
          f"columns read as:")
    _describe_layout(layout, lines[0])
    if layout.get("file") is None or layout.get("raw") is None:
        raise SystemExit(
            "\n  Could not find a file-name column and a transcript column.\n"
            f"  The first row was: {lines[0]}\n")

    by_file = {}
    for fields in lines:
        if max(layout["file"], layout["raw"]) >= len(fields):
            continue
        name = fields[layout["file"]].strip()
        gender = (fields[layout["gender"]].strip()
                  if layout.get("gender") is not None
                  and layout["gender"] < len(fields) else "")
        by_file[name] = {
            "sentence_id": (fields[layout["id"]].strip()
                            if layout.get("id") is not None
                            and layout["id"] < len(fields) else None),
            "transcript": clean_transcript(fields[layout["raw"]]),
            "gender": gender,
        }

    rows = []
    if not want_audio:
        for name, record in by_file.items():
            if limit and len(rows) >= limit:
                break
            rows.append({"index": len(rows), "array": None, "seconds": 0.0,
                         "file": name, **record})
        return rows

    audio_entries = []
    try:
        audio_entries = _list_repo(REPO, f"{folder}/audio")
    except Exception:
        pass
    audio_names = [str(e.get("path", "")) for e in audio_entries]
    tar_path = next((n for n in audio_names
                     if os.path.basename(n).startswith(split)
                     and n.endswith((".tar.gz", ".tgz", ".tar"))), None)
    if tar_path is None:
        print(f"  No {split} archive in {folder}/audio. What is there:")
        for name in audio_names or ["(could not list the folder)"]:
            print(f"    {name}")
        raise SystemExit(2)

    local_tar = _download(RESOLVE_URL.format(repo=REPO, path=tar_path),
                          os.path.join(cache, f"{config}-"
                                       f"{os.path.basename(tar_path)}"))

    mode = "r:gz" if local_tar.endswith((".tar.gz", ".tgz")) else "r:"
    missed = 0
    with tarfile.open(local_tar, mode) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = os.path.basename(member.name)
            record = by_file.get(name)
            if record is None:
                missed += 1
                continue
            if wanted_files is not None and name not in wanted_files:
                continue
            if limit and len(rows) >= limit:
                break
            handle = tar.extractfile(member)
            if handle is None:
                continue
            row = {"index": len(rows), "file": name, "array": None,
                   "seconds": 0.0, **record}
            try:
                array = decode_audio(handle.read(), name)
                row["array"] = array
                row["seconds"] = array.size / SAMPLE_RATE
            except Exception as exc:
                row["error"] = str(exc)
            rows.append(row)
            print(f"\r    {len(rows)} clips", end="", flush=True)
    print()
    if missed:
        print(f"    {missed} clip(s) in the archive had no row in the TSV")
    return rows


def text_index(config: str, split: str, cache: str) -> dict:
    """sentence id -> every recording of that sentence, from the TSV alone."""
    rows = read_split_files(config, split, cache, limit=None,
                            want_audio=False)
    index = {}
    for row in rows:
        index.setdefault(str(row.get("sentence_id")), []).append(row)
    return index


def align(codes: list, split: str, cache: str, sentences: int,
          per_sentence: int):
    """Pick the SAME sentences in every language, before downloading audio.

    This exists because of a trap in the obvious thing. FLEURS records each
    sentence two or three times with different speakers, and the number of
    recordings differs per language, so --limit N takes a different set of
    sentences in each one. The comparison would still produce numbers, and
    they would still look comparable, and they would be measuring different
    content in each language — which is the exact confound that made FLEURS
    worth choosing over a Spanish-only corpus in the first place.

    Reading the TSVs first costs a few hundred kilobytes and settles which
    clips to pull, so the audio downloaded is the audio used.
    """
    indexes = {}
    print("  Sentences available per language, read from the TSVs:")
    for code in codes:
        indexes[code] = text_index(CONFIGS[code], split, cache)
        every = [r for rows in indexes[code].values() for r in rows]
        female = sum(1 for r in every
                     if str(r.get("gender", "")).upper() == "FEMALE")
        # Printed before anything is downloaded, because a language whose
        # pool is one-sided cannot be balanced by choosing differently —
        # and that is a fact about the corpus worth knowing in advance
        # rather than discovering in the summary afterwards.
        print(f"    {LANGUAGES[code].name:<10} "
              f"{len(indexes[code]):>5} sentences, {len(every):>5} recordings"
              f"  ({len(every) / max(len(indexes[code]), 1):.1f} each, "
              f"{female / max(len(every), 1):.0%} female)")

    common = set(indexes[codes[0]])
    for code in codes[1:]:
        common &= set(indexes[code])
    print(f"  in all {len(codes)} language(s): {len(common)} sentences")
    if not common:
        raise SystemExit(
            "\n  No sentence id appears in every language. The ids are\n"
            "  supposed to be the FLORES line numbers and therefore shared;\n"
            "  if they are not, these languages cannot be compared\n"
            "  sentence by sentence and --langs should be run one at a time.\n")

    ordered = sorted(common, key=lambda s: int(s) if s.isdigit() else s)
    chosen = ordered[:sentences] if sentences else ordered

    # Which RECORDING of each sentence to take. Sorting by file name is
    # deterministic, which is why it was the first choice, but it is also
    # arbitrary with respect to speaker — and arbitrary came out as all 60
    # Nepali clips being male while Spanish was 23 female to 37 male. Any
    # Spanish-versus-Nepali gap measured on that is part language and part
    # voice, which is the same confound FLEURS was chosen to remove.
    #
    # So alternate the preferred gender by sentence, deterministically.
    # Where a sentence has only one gender available nothing changes; where
    # both exist the sample comes out near even.
    plan = {}
    for code in codes:
        files = set()
        for position, sid in enumerate(chosen):
            available = sorted(indexes[code][sid], key=lambda r: r["file"])
            preferred = "FEMALE" if position % 2 else "MALE"
            ordered = (
                [r for r in available
                 if str(r.get("gender", "")).upper() == preferred]
                + [r for r in available
                   if str(r.get("gender", "")).upper() != preferred])
            for row in ordered[:per_sentence]:
                files.add(row["file"])
        plan[code] = files

    print(f"  using {len(chosen)} sentences x {per_sentence} recording(s) "
          f"= {sum(len(f) for f in plan.values())} clips in total")
    return chosen, plan


def _pick(columns, *names):
    """First of several candidate column names that the file actually has."""
    for name in names:
        if name in columns:
            return name
    return None


def read_split(config: str, split: str, cache: str, limit=None,
               want_audio: bool = True) -> list:
    """Rows of one language's split, as plain dicts."""
    ParquetFile = import_parquet()

    rows = []
    urls = parquet_urls(REPO, config, split)
    print(f"  {len(urls)} parquet file(s) for {config}/{split}")

    for number, url in enumerate(urls):
        name = f"fleurs-{config}-{split}-{number:03d}.parquet"
        path = _download(url, os.path.join(cache, name))
        pf = ParquetFile(path)

        audio_col = _pick(pf.columns, "audio") if want_audio else None
        text_col = _pick(pf.columns, "raw_transcription", "transcription")
        if text_col is None:
            print(f"    no transcript column; columns are: "
                  f"{', '.join(pf.columns)}")
            continue

        wanted = []
        for candidate in (text_col, "transcription", "id", "gender",
                          "num_samples", "path", audio_col):
            if candidate and candidate in pf.columns \
                    and candidate not in wanted:
                wanted.append(candidate)

        for chunk in pf.iter_row_groups(columns=wanted):
            for _, record in chunk.iterrows():
                # raw_transcription keeps case and punctuation. WER
                # normalises both away, so nothing is lost there — but the
                # translation ceiling is measured on this text, and we
                # measured punctuation to be worth about 14% of meaning.
                text = clean_transcript(record.get(text_col))
                row = {
                    "index": len(rows),
                    "sentence_id": record.get("id"),
                    "transcript": text,
                    "gender": record.get("gender"),
                    "array": None,
                    "seconds": 0.0,
                }
                if audio_col is not None:
                    raw = record.get(audio_col)
                    if isinstance(raw, dict):
                        raw = raw.get("bytes")
                    if raw:
                        try:
                            array = decode_audio(raw, record.get("path"))
                            row["array"] = array
                            row["seconds"] = array.size / SAMPLE_RATE
                        except Exception as exc:
                            row["error"] = str(exc)
                rows.append(row)
                if limit and len(rows) >= limit:
                    return rows
            print(f"\r    {len(rows)} rows", end="", flush=True)
        print()
    return rows


def summarise(code: str, config: str, rows: list) -> None:
    usable = [r for r in rows if usable_reference(r["transcript"])]
    with_audio = [r for r in rows if r.get("array") is not None]
    broken = [r for r in rows if r.get("error")]
    seconds = sum(r["seconds"] for r in with_audio)

    sentences = {str(r.get("sentence_id")) for r in rows}
    print(f"  {LANGUAGES[code].name} ({config})")
    print(f"    rows                {len(rows)}")
    # A row is a recording, not a sentence. FLEURS records each sentence
    # more than once, with different speakers, and conflating the two is
    # how a 908-row split gets mistaken for 908 distinct test items.
    print(f"    sentences           {len(sentences)}  "
          f"({len(rows) / max(len(sentences), 1):.1f} recordings each)")
    print(f"    with a transcript   {len(usable)}")
    if with_audio:
        print(f"    with audio          {len(with_audio)}")
        print(f"    audio               {seconds / 3600:.2f} hours")
        lengths = sorted(r["seconds"] for r in with_audio)
        print(f"    clip length         "
              f"{lengths[0]:.1f}s min, {lengths[len(lengths) // 2]:.1f}s "
              f"median, {lengths[-1]:.1f}s max")
        over = sum(1 for s in lengths if s > 30)
        if over:
            print(f"    over 30 seconds     {over}  (Whisper's window is 30s)")
    if broken:
        print(f"    undecodable         {len(broken)}  "
              f"(first: {broken[0]['error'][:60]})")
    genders = {}
    for r in rows:
        key = str(r.get("gender"))
        genders[key] = genders.get(key, 0) + 1
    print(f"    gender              "
          f"{', '.join(f'{k}: {v}' for k, v in sorted(genders.items()))}")
    # A one-sided sample is worth saying out loud, because the comparison
    # across languages is only as controlled as its least controlled side.
    if len(rows) >= 10 and genders:
        biggest = max(genders.values())
        if biggest / len(rows) >= 0.8:
            print("    NOTE: this sample is more than 80% one gender, so a")
            print("    difference between it and another language is partly")
            print("    a difference between voices. Either report it, or")
            print("    raise --per-sentence so both are represented.")
    print("    speakers            not labelled by FLEURS — the split is")
    print("                        disjoint by sentence, not by voice")


def clip_name(code: str, row) -> str:
    """Prefixed per language AND per speaker gender.

    The language prefix is there because fetch_kencorpus.py learned the
    hard way that names restarting at zero for each source overwrite each
    other, leaving a folder with more audio than references.

    The gender letter is there so a confound can be checked with a glob
    instead of new code. FLEURS' speaker pools are lopsided and differ by
    language — in this project's first aligned run Spanish came out 19
    female to 41 male while Nepali was 60 male to none — so a gap between
    two languages is partly a gap between voices. With the gender in the
    name, the control costs one command:

        compare_models.py --clips "testset_fleurs\\fl-es-m-*.wav" --source es

    If male-only Spanish scores like all of Spanish, voice is not what is
    driving the number and the cross-language table stands.
    """
    gender = str(row.get("gender", "")).upper()
    letter = {"MALE": "m", "FEMALE": "f"}.get(gender, "x")
    return f"fl-{code}-{letter}-{row['index']:05d}.wav"


def write_eval(code: str, rows: list, outdir: str, limit: int = 0) -> int:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "references.json")
    references = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                references = json.load(fh)
            if references:
                print(f"    merging with {len(references)} existing references")
        except Exception:
            references = {}

    # Clips written before the gender letter existed are still on disk
    # under their old names, and "fl-es-*.wav" matches both schemes — so
    # every sentence would be scored twice, each with a different speaker,
    # and the average would look entirely plausible. Drop those entries so
    # a stale folder cannot be measured by accident, and say so.
    stale = [name for name in references
             if re.match(r"^fl-[a-z]{2,3}-\d", name)]
    for name in stale:
        del references[name]
    if stale:
        print(f"    dropped {len(stale)} reference(s) from the older naming")
        print("    scheme, which had no speaker gender in the name")

    written, skipped = 0, {"no transcript": 0, "no audio": 0, "too short": 0}
    for row in rows:
        if not usable_reference(row["transcript"]):
            skipped["no transcript"] += 1
            continue
        if row.get("array") is None:
            skipped["no audio"] += 1
            continue
        if row["seconds"] < 1.0:
            skipped["too short"] += 1
            continue
        if limit and written >= limit:
            break
        name = clip_name(code, row)
        save_wav(row["array"], os.path.join(outdir, name), SAMPLE_RATE)
        references[name] = {
            "text": row["transcript"],
            "lang": code,
            # Read aloud from a written sentence. Tagged honestly so it
            # cannot drift into the register comparison and pass itself
            # off as spontaneous speech.
            "kind": "read",
            "source": f"{REPO}:{CONFIGS[code]}",
            # Kept so the same sentence can be lined up across languages
            # later, which is what makes this a paired comparison rather
            # than four separate averages.
            "sentence_id": str(row.get("sentence_id")),
            "gender": str(row.get("gender", "")).upper(),
        }
        written += 1

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(references, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "ATTRIBUTION.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(LICENCE)

    if written == 0:
        print(f"    nothing written. Of {len(rows)} rows: "
              + ", ".join(f"{k} {v}" for k, v in skipped.items() if v))

    orphans = [f for f in os.listdir(outdir)
               if f.endswith(".wav") and f not in references]
    if orphans:
        print(f"    NOTE: {len(orphans)} clip(s) here have no reference and")
        print("    will be skipped by every measurement — the run will say")
        print(f"    'scored {written} of {written + len(orphans)}'. They are")
        print("    left over from an earlier naming scheme. Delete the")
        print("    folder and re-fetch to be rid of them; the archives are")
        print("    cached, so it costs a minute:")
        print(f"      Remove-Item -Recurse -Force {outdir}")
    return written


def write_train(code: str, rows: list, outdir: str, limit: int = 0) -> int:
    clips_dir = os.path.join(outdir, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    manifest, written = [], 0
    for row in rows:
        if not usable_reference(row["transcript"]):
            continue
        if row.get("array") is None or row["seconds"] < 1.0:
            continue
        if limit and written >= limit:
            break
        name = clip_name(code, row)
        save_wav(row["array"], os.path.join(clips_dir, name), SAMPLE_RATE)
        manifest.append({
            "file_name": f"clips/{name}",
            "transcription": row["transcript"],
            "language": code,
            "speaker": "",          # FLEURS does not say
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
    p = argparse.ArgumentParser(description="Fetch FLEURS for Bonga")
    p.add_argument("--langs", default="es",
                   help="comma-separated Bonga codes, e.g. es,hi,ne,sw")
    p.add_argument("--split", default="test",
                   help="FLEURS split: test (for measuring) or train")
    p.add_argument("--inspect", action="store_true",
                   help="read transcripts only, download no audio")
    p.add_argument("--eval-out", dest="eval_out", default=None,
                   help="write an evaluation set here")
    p.add_argument("--train-out", dest="train_out", default=None,
                   help="write a training folder here")
    p.add_argument("--limit", type=int, default=0,
                   help="stop after this many rows per language — note "
                        "this picks DIFFERENT sentences in each language; "
                        "use --sentences to keep them aligned")
    p.add_argument("--sentences", type=int, default=0,
                   help="use this many sentences that exist in every "
                        "requested language (the comparable option)")
    p.add_argument("--per-sentence", dest="per_sentence", type=int,
                   default=1,
                   help="recordings to keep per sentence (default 1)")
    p.add_argument("--write-limit", dest="write_limit", type=int, default=0,
                   help="clips to write per language (0 = all usable)")
    p.add_argument("--cache", default=os.path.join("cache", "fleurs"))
    p.add_argument("--source", default="auto",
                   choices=("auto", "files", "api", "parquet"),
                   help="auto and files read the repository's TSV and tar "
                        "with the standard library; api uses the dataset "
                        "viewer; parquet needs fastparquet")
    args = p.parse_args()

    codes = [c.strip() for c in args.langs.split(",") if c.strip()]
    unknown = [c for c in codes if c not in CONFIGS]
    if unknown:
        print(f"\n  No FLEURS config known for: {', '.join(unknown)}")
        print(f"  Known: {', '.join(sorted(CONFIGS))}")
        print("  Jamaican Patois is not in FLEURS at all — it has no "
              "FLORES-200 code\n  either, which is the same reason "
              "bonga/config.py gives it no\n  translation model.\n")
        return 2

    print()
    print("=" * 74)
    print(f"  BONGA — FLEURS  ({args.split} split)")
    print("=" * 74)

    if args.source == "parquet":
        print("  reading the parquet files (needs fastparquet)")
    elif args.source == "api":
        print("  reading over HTTP via the dataset viewer")
    else:
        print("  reading the repository's own TSV and tar files, with csv")
        print("  and tarfile from the standard library. Nothing compiled,")
        print("  so nothing here can be blocked by an Application Control")
        print("  policy, and no dependency on the dataset viewer.")

    # Align first, while it is still only text being read.
    plan = None
    if args.source in ("auto", "files") and (args.sentences
                                             or len(codes) > 1):
        print()
        plan = align(codes, args.split, args.cache, args.sentences,
                     args.per_sentence)[1]

    totals = {}
    for code in codes:
        config = CONFIGS[code]
        print()
        if plan is not None and not args.inspect:
            rows = read_split_files(config, args.split, args.cache,
                                    limit=None, want_audio=True,
                                    wanted_files=plan[code])
        elif args.source == "parquet":
            rows = read_split(config, args.split, args.cache,
                              limit=args.limit or None,
                              want_audio=not args.inspect)
        elif args.source == "api":
            rows = read_split_api(config, args.split,
                                  limit=args.limit or None,
                                  want_audio=not args.inspect)
        else:
            rows = read_split_files(config, args.split, args.cache,
                                    limit=args.limit or None,
                                    want_audio=not args.inspect)
        if not rows:
            print(f"  nothing read for {config}")
            continue
        summarise(code, config, rows)

        if args.inspect:
            print("    three distinct references:")
            seen = set()
            for row in rows:
                text = row["transcript"]
                if not usable_reference(text) or text in seen:
                    continue
                seen.add(text)
                print(f"      {text[:66]!r}")
                if len(seen) >= 3:
                    break
            continue

        if args.eval_out:
            written = write_eval(code, rows, args.eval_out, args.write_limit)
            totals[code] = written
            print(f"    wrote {written} clips to {args.eval_out}\\")
        if args.train_out:
            written = write_train(code, rows, args.train_out,
                                  args.write_limit)
            print(f"    wrote {written} clips to {args.train_out}\\clips\\")

    if totals and args.eval_out:
        print()
        print("  Measure against it, one language at a time:")
        for code in totals:
            print(f"    python scripts\\compare_models.py --clips "
                  f"\"{args.eval_out}\\fl-{code}-*.wav\" "
                  f"--models \"small\" --source {code}")
        print()
        print("  The sentences are the same across languages, so these "
              "numbers are")
        print("  comparable with each other in a way that two different "
              "corpora")
        print("  never are. That comparison IS hypothesis H2.")
        print()
        print("  Use ONE model for all four. A specialist helps only the "
              "language")
        print("  it was tuned for, and mixing it in makes the four numbers")
        print("  stop being comparable, which is the whole point of this "
              "set.")
        print()
        print("  The clip names carry the speaker's gender, so the voice")
        print("  confound can be checked without new code — compare one")
        print("  language's male-only clips against all of them:")
        first = next(iter(totals))
        print(f"    python scripts\\compare_models.py --clips "
              f"\"{args.eval_out}\\fl-{first}-m-*.wav\" "
              f"--models \"small\" --source {first}")

    print()
    print("  CC BY 4.0: attribution is required wherever this data, or")
    print("  anything trained on it, is shown. ATTRIBUTION.txt is beside")
    print("  the clips; keep it there.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
