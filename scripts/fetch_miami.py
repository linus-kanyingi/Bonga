"""Bonga — the Bangor Miami corpus: real Spanish-English code-switching.

Thirty-five hours of informal bilingual conversation recorded in Miami
between 2008 and 2011, 84 speakers, transcribed in CHAT format. It is the
corpus H2 actually needs, because the switching in it is something people
did while talking, not something a script arranged. No read-speech corpus
contains a sentence like "pero el meeting is at five", and that sentence
is the whole point of this project.

    python scripts\\fetch_miami.py --transcripts Miami --inspect
    python scripts\\fetch_miami.py --transcripts Miami --media Miami ^
        --eval-out testset_miami --mixed-only

Getting the data: download it yourself from
https://biling.talkbank.org/access/Bangor/Miami.html — the transcripts as
a zip, and the .wav or .mp3 files from the media link beside them. This
script does not scrape TalkBank; their robots policy says not to, and a
corpus whose licence asks to be cited is not one to take quietly. Unzip
it and point --transcripts at the folder.

WHAT MAKES THIS CORPUS UNUSUALLY VALUABLE HERE: it labels the language of
every word. The Bangor convention gives each conversation a default
language and tags every word that departs from it:

    *MAR:   pero el meeting@s:eng is@s:eng at@s:eng five@s:eng .

So each utterance arrives with a per-word language ground truth. Nothing
in Bonga has ever been measured against that. bonga/lid.py decides where
one language stops and the next begins, every translation downstream
depends on it, and until now the only evidence for it was a handful of
hand-written selftest cases. This writes those labels into references.json
as "spans", so the span detector can finally be scored instead of trusted.

USAGE RESTRICTIONS, from the corpus page: refer to it as the Bangor Miami
corpus, link to the website, and cite it. ATTRIBUTION.txt carries the
reference and belongs with the clips.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bonga.audio import save_wav  # noqa: E402
from bonga.config import SAMPLE_RATE  # noqa: E402
from fetch_kencorpus import (  # noqa: E402
    choose_eval_speakers,
    decode_audio,
)

LICENCE = (
    "The Bangor Miami corpus, used with attribution as the corpus asks.\n"
    "https://biling.talkbank.org/access/Bangor/Miami.html\n"
    "\n"
    "Deuchar, M., & Parafita Couto, M. (2011). The Bangor Miami Corpus.\n"
    "TalkBank. doi:10.21415/T5J01D\n"
    "\n"
    "The corpus page asks that it be referred to as the Bangor Miami\n"
    "corpus, that a link to the website be provided, and that any use of\n"
    "the data be accompanied by the reference above. Keep this file with\n"
    "the data.\n"
)

#: ISO 639-3, as the CHAT headers use, to the codes bonga/config.py uses.
ISO3 = {"spa": "es", "eng": "en", "cym": "cy"}

#: CHAT marks the audio offsets for an utterance in a "bullet": the NAK
#: character, start and end in milliseconds, NAK again.
_BULLET = re.compile("\x15(\\d+)_(\\d+)\x15")
#: An utterance wholly in a non-default language carries a precode.
_PRECODE = re.compile(r"\[-\s*([a-z]{3})\s*\]")
#: Everything in square brackets is annotation, not speech.
_BRACKET = re.compile(r"\[[^\]]*\]")
#: Pauses, and the retracing/overlap marks that survive bracket removal.
#: The '+' alternatives only match a '+' that STARTS a token: CHAT's
#: utterance-linking marks are +/. +" +^ and ++, while a '+' inside a word
#: is the morpheme separator of a language tag like @s:eng+spa. The first
#: version of this pattern matched any '+' and split those tags in half,
#: which is how "enviromento@s:eng+spa" became the two tokens
#: "enviromento@s:eng" and "spa" — a stray word "spa" in the transcript.
_NOISE = re.compile(r"\(\.{1,3}\)|[<>]|(?<![^\W\d_])\+[/\.\"^,<]+"
                    r"|(?<![^\W\d_])\+{1,2}")
#: A word, optionally carrying its language tag.
_TAGGED = re.compile(r"^(?P<word>[^@\s]+)(?:@(?P<tag>\S+))?$")


def language_of(tag: str, default: str, other: str) -> str:
    """Which language a word's @-tag names.

    The published description of the convention lists the explicit forms:

      @s:eng         English
      @s:eng&spa     in both lexicons, source undetermined ("ah", "oh")
      @s:spa+eng     a Spanish stem with an English ending

    What it does not say, and what the data makes obvious, is that the
    workhorse is a BARE @s with no language after it — 12,059 of them in
    this corpus against 37 of every explicit form combined. It means "the
    other language", read against the transcript's default:

      *MAR:  mi@s hermano@s llegó@s el@s sábado@s antes@s de@s Christmas@s:eng

    Reading a bare @s as "no language named, therefore the default" — which
    is what this function did at first — labels every Spanish word in that
    line English, and leaves the corpus looking 0.03% code-switched when it
    is one of the most code-switched corpora in existence.

    An undetermined word (&) is not evidence of a switch, so it keeps the
    default. A mixed-morpheme word (+) is counted as its stem, the first
    language named.
    """
    if not tag:
        return default
    # Trailing punctuation rides along on tags like @s” and @s>.
    tag = tag.rstrip(">\u201d\u2019\"'.,?!;:")
    if tag == "s":
        return other
    if not tag.startswith("s:"):
        return default
    body = tag[2:]
    if "&" in body:            # undetermined between two lexicons
        return default
    first = body.split("+")[0]
    return ISO3.get(first, default)


def clean_word(word: str) -> str:
    """Strip CHAT's in-word notation, keep the word people said."""
    word = word.replace("_", " ")          # New_York -> New York
    word = re.sub(r"[()]", "", word)       # omitted sounds: (be)cause
    return word.strip()


def parse_utterance(line: str, default: str, other: str):
    """One main tier -> (text, spans, start_ms, end_ms) or None.

    Spans are (language, text) pairs in order, merged where neighbours
    agree, which is exactly the shape bonga/lid.py produces — so the two
    can be compared directly.
    """
    bullet = _BULLET.search(line)
    start = int(bullet.group(1)) if bullet else None
    end = int(bullet.group(2)) if bullet else None
    body = _BULLET.sub(" ", line)

    precode = _PRECODE.search(body)
    utterance_default = default
    utterance_other = other
    if precode:
        utterance_default = ISO3.get(precode.group(1), default)
        # Inside an utterance precoded to the second language, "the other
        # language" points back at the transcript's default.
        if utterance_default != default:
            utterance_other = default

    body = _BRACKET.sub(" ", body)
    body = _NOISE.sub(" ", body)

    words, spans = [], []
    for token in body.split():
        if token in ("xxx", "yyy", "www", "0"):
            continue          # unintelligible, phonological, or withheld
        if token.startswith("&"):
            continue          # &=laughs, &-uh: not words
        if not re.search(r"[^\W\d_]", token, re.UNICODE):
            continue          # bare punctuation
        match = _TAGGED.match(token)
        if not match:
            continue
        word = clean_word(match.group("word"))
        if not word:
            continue
        lang = language_of(match.group("tag") or "", utterance_default,
                           utterance_other)
        words.append(word)
        if spans and spans[-1][0] == lang:
            spans[-1] = (lang, f"{spans[-1][1]} {word}")
        else:
            spans.append((lang, word))

    if not words:
        return None
    return " ".join(words), spans, start, end


def parse_cha(path: str) -> dict:
    """Headers and utterances of one CHAT transcript."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        raw = fh.read()

    # Continuation lines are indented; fold them onto their main tier so a
    # bullet split across lines is not lost.
    raw = re.sub(r"\n\t", " ", raw)

    languages, media = [], None
    for line in raw.splitlines():
        if line.startswith("@Languages:"):
            languages = [p.strip() for p in
                         line.split(":", 1)[1].replace("\t", " ").split(",")
                         if p.strip()]
        elif line.startswith("@Media:"):
            media = line.split(":", 1)[1].replace("\t", " ").split(",")[0]
            media = media.strip()

    # "The default language is the one contributing more words, and is
    # listed first in the @Languages header." Words in it carry no tag.
    default = ISO3.get(languages[0], "es") if languages else "es"
    # The second declared language is what a bare @s refers to.
    other = ISO3.get(languages[1], "en") if len(languages) > 1 else default

    utterances = []
    for line in raw.splitlines():
        if not line.startswith("*"):
            continue
        speaker, _, body = line[1:].partition(":")
        parsed = parse_utterance(body, default, other)
        if parsed is None:
            continue
        text, spans, start, end = parsed
        utterances.append({
            "speaker": speaker.strip(),
            "text": text,
            "spans": spans,
            "start_ms": start,
            "end_ms": end,
            "languages": sorted({lang for lang, _ in spans}),
        })

    # eng/sastre01.cha and spa/sastre01.cha are DIFFERENT transcripts of
    # the same recording — different sections of it, no shared timestamps.
    # Naming both "sastre01" gives two transcripts one identity, and the
    # clips they produce would collide the moment two offsets agreed.
    stem = os.path.splitext(os.path.basename(path))[0]
    side = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return {
        "path": path,
        "name": f"{side}-{stem}" if side in ("eng", "spa") else stem,
        "media": media or stem,
        "default": default,
        "declared": languages,
        "utterances": utterances,
    }


AUDIO_EXTENSIONS = (".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".aif",
                    ".aiff")


def find_media(folder: str, name: str):
    """The audio beside a transcript, whatever container it came in.

    The recursive fallback used to accept any extension, so when a
    recording had not been downloaded it matched the transcript it was
    looking beside — handing herring07.cha to the audio decoder and
    killing the run with "Format not recognised". It now only ever
    returns something this project can actually decode.
    """
    if not folder:
        return None
    for extension in AUDIO_EXTENSIONS:
        for candidate in (os.path.join(folder, name + extension),
                          os.path.join(folder, "media", name + extension)):
            if os.path.exists(candidate):
                return candidate
    for hit in sorted(glob.glob(os.path.join(folder, "**", name + ".*"),
                                recursive=True)):
        if os.path.splitext(hit)[1].lower() in AUDIO_EXTENSIONS:
            return hit
    return None


def summarise(transcripts: list) -> None:
    total = sum(len(t["utterances"]) for t in transcripts)
    mixed = [u for t in transcripts for u in t["utterances"]
             if len(u["languages"]) > 1]
    timed = [u for t in transcripts for u in t["utterances"]
             if u["start_ms"] is not None]
    speakers = {u["speaker"] for t in transcripts for u in t["utterances"]}

    print(f"  transcripts          {len(transcripts)}")
    print(f"  utterances           {total}")
    print(f"  with audio offsets   {len(timed)}")
    print(f"  code-switched        {len(mixed)}  "
          f"({(len(mixed) / total if total else 0):.0%} of utterances)")
    print(f"  speakers             {len(speakers)}")

    per_language = {}
    for t in transcripts:
        for u in t["utterances"]:
            for lang, text in u["spans"]:
                per_language[lang] = per_language.get(lang, 0) + len(
                    text.split())
    print(f"  words per language   "
          f"{', '.join(f'{k}: {v}' for k, v in sorted(per_language.items()))}")

    lengths = sorted(len(u["text"].split()) for t in transcripts
                     for u in t["utterances"])
    if lengths:
        print(f"  utterance length     {lengths[0]} min, "
              f"{lengths[len(lengths) // 2]} median, {lengths[-1]} max words")
        print("  Conversation is made of short turns. An utterance of two or")
        print("  three words carries almost no evidence for a recogniser OR")
        print("  for a language identifier, so --min-words matters more here")
        print("  than it did for read corpora.")


def write_eval(transcripts: list, media_dir: str, outdir: str,
               speakers: set, mixed_only: bool, min_words: int,
               limit: int) -> int:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "references.json")
    references = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                references = json.load(fh)
            if references:
                print(f"  merging with {len(references)} existing references")
        except Exception:
            references = {}

    written = 0
    missing = []
    skipped = {"no offsets": 0, "not mixed": 0, "too few words": 0,
               "under a second": 0, "no media": 0, "outside the audio": 0}

    for transcript in transcripts:
        wanted = [u for u in transcript["utterances"]
                  if u["speaker"] in speakers]
        if not wanted:
            continue

        # How many clips this recording would actually yield, so a
        # missing one can be reported by what it is worth rather than by
        # name alone. The corpus is 69 transcripts and the recordings are
        # hundreds of megabytes each, so having only a few of them is the
        # normal case — the useful question is which to fetch next.
        eligible = [u for u in wanted
                    if u["start_ms"] is not None
                    and not (mixed_only and len(u["languages"]) < 2)
                    and len(u["text"].split()) >= min_words]

        media = find_media(media_dir, transcript["media"])
        if media is None:
            skipped["no media"] += len(wanted)
            if eligible:
                missing.append((transcript["media"], len(eligible),
                                {u["speaker"] for u in eligible}))
            continue

        print(f"  {os.path.basename(media)}: decoding", end="", flush=True)
        try:
            with open(media, "rb") as fh:
                audio = decode_audio(fh.read(), media)
        except Exception as exc:
            # A corrupt or half-downloaded file is one transcript's
            # problem. Losing the other sixty-eight to it is ours.
            print(f"\n  could not decode {media}: {exc}")
            skipped["unreadable audio"] = (
                skipped.get("unreadable audio", 0) + len(wanted))
            continue
        print(f" {audio.size / SAMPLE_RATE / 60:.1f} minutes")

        for utterance in wanted:
            if limit and written >= limit:
                break
            if utterance["start_ms"] is None:
                skipped["no offsets"] += 1
                continue
            if mixed_only and len(utterance["languages"]) < 2:
                skipped["not mixed"] += 1
                continue
            if len(utterance["text"].split()) < min_words:
                skipped["too few words"] += 1
                continue

            begin = int(utterance["start_ms"] * SAMPLE_RATE / 1000)
            finish = int(utterance["end_ms"] * SAMPLE_RATE / 1000)
            if begin >= audio.size or finish <= begin:
                skipped["outside the audio"] += 1
                continue
            clip = audio[begin:min(finish, audio.size)]
            if clip.size < SAMPLE_RATE:          # under a second
                skipped["under a second"] += 1
                continue

            name = (f"mia-{transcript['name']}-"
                    f"{utterance['start_ms']:08d}.wav")
            save_wav(clip, os.path.join(outdir, name), SAMPLE_RATE)

            # Which language to name as the source of a mixed utterance.
            # Counting words gives the wrong answer: "pero el meeting is
            # at five" is four English words to two Spanish, but the
            # grammar holding it together is Spanish and an English noun
            # phrase has been dropped into it. Pinning the recogniser to
            # English there is pinning it to the insertion rather than
            # the frame. So a monolingual utterance is its own language,
            # and a mixed one takes the conversation's default, which the
            # corpus defines as the language contributing the most words
            # overall — its matrix language.
            if len(utterance["languages"]) == 1:
                source = utterance["languages"][0]
            else:
                source = transcript["default"]
            references[name] = {
                "text": utterance["text"],
                "lang": source,
                # Spontaneous conversation, not read aloud. This is the
                # register the project exists for and the one it has never
                # had data for.
                "kind": "free",
                "speaker": utterance["speaker"],
                "source": "Bangor Miami",
                "mixed": len(utterance["languages"]) > 1,
                # Ground truth for bonga/lid.py, word by word.
                "spans": [{"lang": lang, "text": text}
                          for lang, text in utterance["spans"]],
            }
            written += 1

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(references, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "ATTRIBUTION.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(LICENCE)

    # How many speakers the clips actually come from. A conversation
    # corpus split by speaker gives each recording one or two evaluation
    # speakers, so a set drawn from one recording measures one voice and
    # one telephone line. That is worth saying out loud before anyone
    # reports a number from it.
    voices = {}
    for entry in references.values():
        if isinstance(entry, dict) and entry.get("source") == "Bangor Miami":
            voices[entry.get("speaker")] = voices.get(entry.get("speaker"),
                                                      0) + 1

    if missing:
        best = {}
        for name, count, speakers in missing:
            clips, who = best.get(name, (0, set()))
            best[name] = (clips + count, who | speakers)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        total = sum(count for count, _ in best.values())
        others = {s for _, who in best.values() for s in who} - set(voices)
        print()
        print(f"  {len(ranked)} more recordings would yield clips, and are")
        print(f"  not in {media_dir}: {total} clips from {len(others)} further")
        print("  speakers. Worth fetching first:")
        print(f"    {'clips':>5}  {'voices':>6}  recording")
        for name, (count, who) in ranked[:8]:
            print(f"    {count:>5}  {len(who):>6}  {name}"
                  f"   [{', '.join(sorted(who))}]")
        if len(ranked) > 8:
            print(f"    ... and {len(ranked) - 8} more")
        print("  media.talkbank.org/biling/Bangor/Miami — a recording serves")
        print("  the eng/ and spa/ transcripts alike, so fetch whichever")
        print("  side has it as mp3 rather than 300-450MB of wav.")

    if voices:
        top = max(voices.values())
        print()
        print(f"  {sum(voices.values())} clips from {len(voices)} speaker"
              f"{'' if len(voices) == 1 else 's'}: "
              + ", ".join(f"{k} {v}" for k, v in
                          sorted(voices.items(), key=lambda kv: -kv[1])[:6]))
        if top / max(sum(voices.values()), 1) > 0.5:
            print("  WARNING: over half of these clips are one person. A")
            print("  number measured here is a number about that voice and")
            print("  that telephone line, not about code-switched Spanish.")
            print("  Fetch the recordings listed above before reporting it.")

    if written == 0:
        print("  Nothing written. Utterances were rejected as: "
              + ", ".join(f"{k} {v}" for k, v in skipped.items() if v))
    else:
        dropped = ", ".join(f"{k} {v}" for k, v in skipped.items() if v)
        if dropped:
            print(f"  also skipped: {dropped}")
    return written


def write_spans_only(transcripts: list, outdir: str, speakers: set,
                     mixed_only: bool, min_words: int, limit: int) -> int:
    """Write the language labels with no audio at all.

    Scoring the span detector needs the TEXT and its per-word languages;
    the audio is irrelevant to it, because the detector never hears
    anything — it reads a transcript. Splitting this out means the whole
    H9 question is answerable from a 3 MB transcript download instead of
    35 hours of media.
    """
    os.makedirs(outdir, exist_ok=True)
    references, written = {}, 0

    for transcript in transcripts:
        for utterance in transcript["utterances"]:
            if limit and written >= limit:
                break
            if speakers and utterance["speaker"] not in speakers:
                continue
            if mixed_only and len(utterance["languages"]) < 2:
                continue
            if len(utterance["text"].split()) < min_words:
                continue

            if len(utterance["languages"]) == 1:
                source = utterance["languages"][0]
            else:
                source = transcript["default"]

            name = (f"mia-{transcript['name']}-"
                    f"{utterance['start_ms'] or written:08d}")
            references[name] = {
                "text": utterance["text"],
                "lang": source,
                "kind": "free",
                "speaker": utterance["speaker"],
                "source": "Bangor Miami",
                "mixed": len(utterance["languages"]) > 1,
                "spans": [{"lang": lang, "text": text}
                          for lang, text in utterance["spans"]],
                # No audio: this entry is for scoring the span detector,
                # not a recogniser. Saying so stops it being mistaken for
                # an evaluation clip whose wav went missing.
                "text_only": True,
            }
            written += 1

    with open(os.path.join(outdir, "references.json"), "w",
              encoding="utf-8") as fh:
        json.dump(references, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "ATTRIBUTION.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(LICENCE)
    return written


def main() -> int:
    p = argparse.ArgumentParser(description="Fetch the Bangor Miami corpus")
    p.add_argument("--transcripts", required=True,
                   help="folder of .cha files, unzipped from TalkBank")
    p.add_argument("--media", default=None,
                   help="folder of .wav/.mp3 files (often the same one)")
    p.add_argument("--eval-out", dest="eval_out", default=None)
    p.add_argument("--spans-out", dest="spans_out", default=None,
                   help="write language labels only, no audio — enough to "
                        "score bonga/lid.py")
    p.add_argument("--inspect", action="store_true",
                   help="parse and report, write nothing")
    p.add_argument("--mixed-only", dest="mixed_only", action="store_true",
                   help="keep only utterances that switch language")
    p.add_argument("--min-words", dest="min_words", type=int, default=4,
                   help="shortest utterance worth keeping")
    p.add_argument("--limit", type=int, default=0,
                   help="stop after this many clips")
    p.add_argument("--files", default=None,
                   help="comma-separated transcript basenames, e.g. "
                        "sastre2,herring1 (default: all of them)")
    args = p.parse_args()

    if not os.path.isdir(args.transcripts):
        print(f"\n  No such folder: {args.transcripts}")
        print("  Download the corpus first, from")
        print("  https://biling.talkbank.org/access/Bangor/Miami.html")
        print("  then unzip it and point --transcripts at the result.\n")
        return 2

    paths = sorted(glob.glob(os.path.join(args.transcripts, "**", "*.cha"),
                             recursive=True))
    if args.files:
        keep = {n.strip() for n in args.files.split(",") if n.strip()}
        paths = [p for p in paths
                 if os.path.splitext(os.path.basename(p))[0] in keep]
    if not paths:
        print(f"\n  No .cha files under {args.transcripts}\n")
        return 2

    print()
    print("=" * 74)
    print("  BONGA — Bangor Miami")
    print("=" * 74)

    transcripts = [parse_cha(path) for path in paths]
    transcripts = [t for t in transcripts if t["utterances"]]
    summarise(transcripts)

    declared = {", ".join(t["declared"]) for t in transcripts}
    print(f"  declared languages   {'; '.join(sorted(declared))}")

    if args.inspect:
        print()
        print("  First code-switched utterances found:")
        shown = 0
        for transcript in transcripts:
            for utterance in transcript["utterances"]:
                if len(utterance["languages"]) < 2:
                    continue
                if len(utterance["text"].split()) < args.min_words:
                    continue
                print(f"    {transcript['name']} @{utterance['start_ms']}ms "
                      f"[{utterance['speaker']}]")
                print(f"      {utterance['text']}")
                print("      " + "  ".join(f"[{lang}] {text}"
                                           for lang, text
                                           in utterance["spans"]))
                shown += 1
                if shown >= 5:
                    break
            if shown >= 5:
                break
        print()
        print("  Those span labels are the corpus's own, not a guess. They")
        print("  are what bonga/lid.py should have produced for the same")
        print("  text, which makes them a test set for it.")
        print()
        return 0

    if args.spans_out:
        # Every speaker, because no model is being trained here and a
        # held-out split would only shrink the test set for no benefit.
        written = write_spans_only(transcripts, args.spans_out, set(),
                                   args.mixed_only, args.min_words,
                                   args.limit)
        print()
        print(f"  wrote {written} labelled utterances to "
              f"{args.spans_out}\\references.json  (no audio)")
        print()
        print("  Score the span detector against them:")
        print(f"    python scripts\\score_spans.py --clips-dir "
              f"{args.spans_out} --worst 10")
        print()
        print("  Cite the corpus wherever these labels or anything derived")
        print("  from them appears. ATTRIBUTION.txt is beside the file.")
        print()
        return 0

    if not args.eval_out:
        print("\n  Nothing to do: pass --eval-out, --spans-out, or "
              "--inspect.\n")
        return 0

    all_speakers = sorted({u["speaker"] for t in transcripts
                           for u in t["utterances"]})
    evaluation, training = choose_eval_speakers(all_speakers)
    print()
    print("  SPLIT BY SPEAKER")
    print("  " + "-" * 70)
    print(f"  evaluation  {len(evaluation)}: {', '.join(sorted(evaluation))}")
    print(f"  training    {len(training)}: {', '.join(sorted(training))}")
    print("  Thresholded per speaker, so a speaker's side does not change")
    print("  when more transcripts are added.")
    print()

    written = write_eval(transcripts, args.media, args.eval_out,
                         evaluation, args.mixed_only, args.min_words,
                         args.limit)
    print()
    print(f"  wrote {written} clips to {args.eval_out}\\")
    if written:
        print()
        print("  Measure recognition on real code-switched speech:")
        print(f"    python scripts\\compare_models.py --clips "
              f"\"{args.eval_out}\\*.wav\" --models \"small,@sw\"")
        print()
        print("  And the whole pipeline, against its own ceiling:")
        print(f"    python scripts\\end_to_end.py --clips "
              f"\"{args.eval_out}\\*.wav\" --out en")
        print()
        print("  Remember what this data is: spontaneous, overlapping,")
        print("  telephone-quality conversation. WER on it will be far")
        print("  worse than on read speech, and that is the finding, not")
        print("  a problem with the run. Compare it against read Spanish")
        print("  from FLEURS to separate 'the language is hard' from")
        print("  'spontaneous speech is hard'.")

    print()
    print("  Cite the corpus wherever this data or anything trained on it")
    print("  appears. ATTRIBUTION.txt is beside the clips; keep it there.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
