"""Bonga Step 2 — compare Whisper sizes on your own recordings.

This is the script that settles arguments. It runs the same clips through
several model sizes with the language pinned, and prints the transcripts side
by side with timings. If you also write down what you actually said, it
reports Word Error Rate, which is the only honest way to compare.

    # first: create the template, then fill in what you really said
    python scripts\\compare_models.py --init-references

    # then compare
    python scripts\\compare_models.py --models small,medium --source sw
    python scripts\\compare_models.py --models tiny,base,small --source en

    # a single clip, every size
    python scripts\\compare_models.py --clips recordings\\clip-001.wav \\
        --models small,medium,large-v3

Pin the language with --source. Auto-detection is itself unreliable, and
leaving it on measures two failures at once instead of the one you care about.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import load_audio  # noqa: E402
from bonga.config import ASRConfig, SAMPLE_RATE  # noqa: E402
from bonga.metrics import (  # noqa: E402
    character_error_rate,
    diagnose,
    verdict_for,
    word_error_rate,
)
from bonga.prompts import REGISTERS  # noqa: E402
from bonga.registry import model_for  # noqa: E402

DEFAULT_REFERENCES = os.path.join("recordings", "references.json")


def resolve_references(pattern: str, given: str, clips) -> str:
    """Pick the references file that actually describes these clips.

    The failure this prevents: --clips pointed at testset\, the references
    defaulted to recordings\, nothing matched, and the run scored nothing
    while auto-detecting every language. It looked like a real experiment
    and measured nothing at all.

    An explicit path that works is always kept. We only look elsewhere when
    the given file describes none of the clips in hand, which is never what
    anyone intended.
    """
    names = {os.path.basename(c) for c in clips}

    existing = load_references(given)
    if any(name in existing and existing[name]["text"].strip()
           for name in names):
        return given

    folder = os.path.dirname(pattern) or "."
    beside = os.path.join(folder, "references.json")
    if os.path.abspath(beside) != os.path.abspath(given) \
            and os.path.exists(beside):
        return beside
    return given


def find_clips(pattern: str):
    clips = sorted(glob.glob(pattern))
    return [c for c in clips if c.lower().endswith((".wav", ".mp3", ".flac", ".m4a"))]


def load_references(path: str) -> dict:
    """Read references.json.

    Two accepted shapes per clip, because clips are rarely all one language:

        "clip-a.wav": "habari yako rafiki"
        "clip-b.wav": {"text": "how are you", "lang": "en"}

    The second form pins the language for that clip alone, which matters
    once your recordings folder holds both Swahili and English.
    """
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:
        print(f"  could not read {path}: {exc}")
        return {}

    out = {}
    for key, value in raw.items():
        if isinstance(value, str):
            out[key] = {"text": value, "lang": None}
        elif isinstance(value, dict):
            out[key] = {
                "text": str(value.get("text", "")),
                "lang": value.get("lang") or None,
                "kind": value.get("kind") or None,
            }
    return out


def reference_text(references: dict, key: str) -> str:
    return references.get(key, {}).get("text", "").strip()


#: --source auto means "decide per clip", and it has to beat the
#: references too. Without this, a references.json carrying lang="es"
#: pinned Spanish on every clip whatever --source said, so the experiment
#: "what happens if we DON'T pin the language" could not be expressed —
#: the run came back byte-identical and looked like a null result.
AUTO = "auto"


def reference_lang(references: dict, key: str, fallback):
    if fallback == AUTO:
        return None
    return references.get(key, {}).get("lang") or fallback


#: The three ways a clip can be produced, in the order they get harder.
#: Two variables move between 'read' and 'free' at once — the speech stops
#: being careful, AND it starts mixing languages — so a single read-vs-free
#: gap cannot say which one is doing the damage. 'read-mixed' holds the
#: register sets: code-switched, but still read off a prompt. It pins
#: language-mixing down while carefulness is held constant, which is the
#: only way to tell "the model can't handle spontaneous speech" from
#: "the model can't handle two languages in one sentence".
KINDS = ("read", "read-mixed", "free")

KIND_LABELS = {
    "read": "read, 1 lang",
    "read-mixed": "read, mixed",
    "free": "talking",
}


def reference_kind(references: dict, key: str) -> str:
    """How the clip was produced. One of KINDS.

    This is the comparison that decides whether a data-collection project
    is worth starting. Read speech is careful and well-punctuated; free
    speech is fast, hesitant and code-switched. If a model handles both
    equally, register is not the problem and there is nothing to collect.
    """
    kind = references.get(key, {}).get("kind")
    if kind in KINDS:
        return kind
    # Clips recorded before the tag existed: the name still says how they
    # were made, and guessing wrong here would silently ruin the very
    # comparison this function exists for.
    name = os.path.basename(key)
    if name.startswith("free-"):
        return "free"
    if any(name.startswith(f"{reg}-") for reg in REGISTERS):
        return "read-mixed"
    return "read"


def save_run(path: str, all_results: dict, references: dict, sizes, args) -> None:
    """Write every transcript, with the reference beside it.

    Enough to recompute any score offline: per-clip WER by language, by
    register, by prompt set, by clip length. None of that needs the models
    again, and a question that costs nothing to ask actually gets asked.
    """
    payload = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": list(sizes),
        "source": args.source,
        "beam": args.beam,
        "fallback": bool(args.fallback),
        "clips": {},
    }
    keys = sorted({k for rows in all_results.values() for k in rows})
    for key in keys:
        entry = {
            "reference": reference_text(references, key),
            "lang": reference_lang(references, key, args.source),
            "kind": reference_kind(references, key),
            "models": {},
        }
        for size in sizes:
            row = all_results.get(size, {}).get(key)
            if not row:
                continue
            entry["models"][size] = {
                "text": row["text"],
                "seconds": round(row.get("audio_seconds", 0.0), 2),
                "latency": round(row.get("latency", 0.0), 2),
            }
        payload["clips"][key] = entry

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n  transcripts saved to {path}")

    # ...and keep a copy that the next run cannot overwrite.
    #
    # Four languages were measured back to back, each run writing to
    # last_run.json, and when they finished only the fourth existed. The
    # summary numbers survived on screen but the per-clip transcripts —
    # the thing needed to count how many Nepali clips came out in the
    # wrong script, or to slice Swahili by clip length — were gone, and
    # getting them back meant running every model again. A run is cheap
    # to keep and expensive to repeat.
    languages = sorted({(e.get("lang") or "??") for e in
                        payload["clips"].values()})
    label = "-".join(languages)[:20] or "unknown"
    models = "_".join(os.path.basename(str(m)) for m in sizes)[:40]
    safe = "".join(c if (c.isalnum() or c in "-_") else "_"
                   for c in f"{label}-{models}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archive = os.path.join(os.path.dirname(path) or ".", "runs",
                           f"{stamp}-{safe}.json")
    os.makedirs(os.path.dirname(archive), exist_ok=True)
    with open(archive, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"  kept as {archive}")


def init_references(clips, path: str) -> int:
    existing = load_references(path)
    added = 0
    for clip in clips:
        key = os.path.basename(clip)
        if key not in existing:
            existing[key] = {"text": "", "lang": None}
            added += 1

    # Write back in whichever shape carries the information: a bare string
    # when there is no per-clip language, the dict form when there is.
    serialized = {}
    for key, value in existing.items():
        if value.get("lang"):
            serialized[key] = {"text": value["text"], "lang": value["lang"]}
        else:
            serialized[key] = value["text"]

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialized, fh, ensure_ascii=False, indent=2)

    print(f"\n  wrote {path} ({added} new, {len(existing)} total)\n")
    print("  Now open it and type what you ACTUALLY said in each clip.")
    print("  Exactly as spoken — no cleaning up, no correcting your grammar.")
    print("  Leave a clip as \"\" to skip it.\n")
    print("  Mixed languages in the folder? Pin one clip like this:")
    print('    "clip-a.wav": {"text": "how are you", "lang": "en"}\n')
    print("  Then run with --only-referenced so you are not waiting on")
    print("  clips that cannot be scored anyway.\n")
    return 0


def run_model(size: str, clips, references: dict, source, compute: str,
              beam: int, fallback: bool) -> dict:
    from bonga.asr.whisper_local import FasterWhisperASR

    print(f"\n  --- {size} ---")
    # "auto" is this script's word for "pin nothing". It is not a language
    # code, and handing it to faster-whisper fails every clip with a list
    # of the 99 codes it does accept.
    pinned = None if source == AUTO else source
    asr = FasterWhisperASR(ASRConfig(
        model_size=size, compute_type=compute, beam_size=beam,
        language=pinned, temperature_fallback=fallback,
    ))

    results = {}
    for clip in clips:
        key = os.path.basename(clip)
        lang = reference_lang(references, key, source)
        audio = load_audio(clip, SAMPLE_RATE)
        seconds = audio.size / SAMPLE_RATE

        started = time.perf_counter()
        transcript = asr.transcribe(audio, language=lang)
        elapsed = time.perf_counter() - started

        rtf = elapsed / seconds if seconds else 0.0
        results[key] = {
            "text": transcript.text,
            "latency": elapsed,
            "audio_seconds": seconds,
            "rtf": rtf,
            "lang": lang or transcript.language,
        }
        print(f"    {key:<30} {seconds:5.1f}s audio  "
              f"{elapsed:5.1f}s  ({rtf:.2f}x)  [{lang or 'auto'}]")
    asr.close()
    return results


def main() -> int:
    p = argparse.ArgumentParser(description="Compare Whisper sizes")
    p.add_argument("--clips", default=os.path.join("recordings", "*.wav"),
                   help="glob of clips (default recordings\\*.wav)")
    p.add_argument("--models", default="small,medium",
                   help="comma-separated whisper sizes")
    p.add_argument("--source", default=None,
                   help="pin the spoken language, e.g. sw or en. "
                        "Strongly recommended. 'auto' pins nothing and "
                        "overrides the per-clip labels in references.json, "
                        "which is how you measure what the pin is worth.")
    p.add_argument("--compute", default="int8")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--fallback", action="store_true",
                   help="re-enable Whisper's temperature retries (off by "
                        "default; they cost 5-6x on mixed-language audio)")
    p.add_argument("--references", default=DEFAULT_REFERENCES,
                   help="references file (default recordings\\references.json)")
    p.add_argument("--init-references", action="store_true",
                   help="create the references template and exit")
    p.add_argument("--save", default=os.path.join("testset", "last_run.json"),
                   help="where to write every transcript (empty to skip)")
    p.add_argument("--only-referenced", action="store_true",
                   help="skip clips with no reference written. Clips without "
                        "one cannot be scored, and on a slow model they are "
                        "pure waiting.")
    args = p.parse_args()

    clips = find_clips(args.clips)
    if not clips:
        print(f"\n  no clips matched {args.clips}\n")
        return 2

    # A references.json sitting beside the clips is almost certainly the
    # right one. Requiring --references meant one broken line-continuation
    # silently scored against the WRONG file and reported nothing.
    if args.references == DEFAULT_REFERENCES:
        beside = os.path.join(os.path.dirname(clips[0]), "references.json")
        if os.path.exists(beside):
            args.references = beside
            print(f"\n  using references found beside the clips: {beside}")

    if args.init_references:
        return init_references(clips, args.references)

    # "@sw" means "whatever is registered for Swahili" — so a comparison
    # command keeps working after you swap the model behind a language.
    sizes = []
    for token in args.models.split(","):
        token = token.strip()
        if not token:
            continue
        if token.startswith("@"):
            code = token[1:]
            resolved = model_for(code, "small")
            if resolved == "small":
                print(f"\n  nothing registered for {code!r}; "
                      f"skipping {token}")
                continue
            sizes.append(resolved)
        else:
            sizes.append(token)
    if not sizes:
        print("\n  no models to compare.\n")
        return 2
    references_path = resolve_references(args.clips, args.references, clips)
    if references_path != args.references:
        print(f"\n  using {references_path} (found next to the clips)")
    references = load_references(references_path)
    filled = {k: v for k, v in references.items() if v["text"].strip()}

    if args.only_referenced:
        clips = [c for c in clips if reference_text(references,
                                                    os.path.basename(c))]
        if not clips:
            print(f"\n  nothing in {references_path} has text filled in yet.\n")
            print("  Open it and type what you actually said in a few clips.\n")
            return 2

    print()
    print("=" * 72)
    print("  BONGA — model comparison")
    print("=" * 72)
    print(f"  clips     {len(clips)}")
    print(f"  models    {', '.join(sizes)}")
    per_clip = {reference_lang(references, os.path.basename(c), args.source)
                for c in clips}
    if per_clip and None not in per_clip:
        print(f"  language  {', '.join(sorted(per_clip))} (pinned per clip)")
        if args.source == AUTO:
            print("  language  auto-detect, nothing pinned")
    else:
        print(f"  language  {'auto-detect, nothing pinned' if args.source == AUTO else (args.source or 'auto-detect (not recommended here)')}")
    matched = [c for c in clips if reference_text(references,
                                                  os.path.basename(c))]
    if matched:
        print(f"  scored    {len(matched)} of {len(clips)} clips")
    else:
        print("  scored    NOTHING")
        print()
        print("  " + "!" * 66)
        print("  None of these clips has a reference, so this run cannot")
        print("  measure accuracy — it will only print transcripts.")
        if filled:
            sample = sorted(filled)[:3]
            print(f"\n  {references_path} does have {len(filled)} entries, but")
            print(f"  they are for different files ({', '.join(sample)}...).")
            print("  That usually means --clips and --references point at")
            print("  different folders.")
        else:
            print(f"\n  {references_path} has no text filled in.")
        print("  " + "!" * 66)

    if not args.source and not all(
        reference_lang(references, os.path.basename(c), None) for c in clips
    ):
        print("\n  !! Without --source you are measuring detection errors and")
        print("     recognition errors together. Pin the language.")

    all_results = {}
    for size in sizes:
        try:
            all_results[size] = run_model(
                size, clips, references, args.source, args.compute,
                args.beam, args.fallback,
            )
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")

    # Keep the transcripts. Decoding 26 clips across two models costs
    # minutes; every follow-up question about WHY a number moved otherwise
    # costs those minutes again, which in practice means the question does
    # not get asked and the number gets believed instead.
    if all_results and args.save:
        save_run(args.save, all_results, references, sizes, args)

    # --- side by side ---
    print()
    print("=" * 72)
    print("  TRANSCRIPTS")
    print("=" * 72)
    for clip in clips:
        key = os.path.basename(clip)
        print(f"\n  {key}")
        reference = reference_text(references, key)
        if reference:
            print(f"    {'actually said':<14} {reference}")
        for size in sizes:
            row = all_results.get(size, {}).get(key)
            if not row:
                continue
            print(f"    {size:<14} {row['text'] or '(nothing)'}")
            if reference:
                wer = word_error_rate(reference, row["text"])
                cer = character_error_rate(reference, row["text"])
                print(f"    {'':<14} -> WER {wer.wer:5.0%}  CER {cer:5.0%}  "
                      f"{diagnose(reference, row['text'])}")

    # --- summary ---
    print()
    print("=" * 72)
    print("  SUMMARY")
    print("=" * 72)
    header = f"  {'model':<28} {'avg speed':>10} {'worst':>8}"
    if matched:
        header += f" {'avg WER':>9} {'avg CER':>9} {'verdict':>10}"
    print(header)
    print("  " + "-" * 78)

    measured = {}
    for size in sizes:
        rows = all_results.get(size)
        if not rows:
            continue
        rtfs = [r["rtf"] for r in rows.values() if r["rtf"]]
        avg_rtf = sum(rtfs) / len(rtfs) if rtfs else 0.0
        worst = max(rtfs) if rtfs else 0.0

        label = size if len(size) <= 28 else "..." + size[-25:]
        line = f"  {label:<28} {avg_rtf:9.2f}x {worst:7.2f}x"
        scored = [k for k in rows if reference_text(references, k)]
        if scored:
            wers = [word_error_rate(reference_text(references, k),
                                    rows[k]["text"]).wer for k in scored]
            cers = [character_error_rate(reference_text(references, k),
                                         rows[k]["text"]) for k in scored]
            avg_wer = sum(wers) / len(wers)
            avg_cer = sum(cers) / len(cers)
            measured[size] = avg_wer
            line += (f" {avg_wer:8.1%} {avg_cer:8.1%} "
                     f"{verdict_for(avg_wer):>10}")
        print(line)

    print()
    print("  speed is latency / audio length. Below 1.00x is faster than")
    print("  real time; 'worst' is the clip that struggled most, which is")
    print("  what actually breaks a live conversation.")

    lengths = [r["audio_seconds"] for rows in all_results.values()
               for r in rows.values()]
    if lengths and sum(lengths) / len(lengths) < 10:
        print()
        print("  NOTE: these clips average "
              f"{sum(lengths) / len(lengths):.1f}s, and Whisper always")
        print("  processes a 30-second window no matter how short the audio")
        print("  is. So a 4s clip costs nearly what a 25s clip costs, and")
        print("  the ratio above looks far worse than it does on real")
        print("  sentences. Compare short clips against short clips only.")

    # --- read speech versus real speech ---------------------------------
    # Split by language before comparing registers. Read and free clips are
    # almost never the same mix of languages — you read prompts in two
    # languages and then talk freely in one — so a single read-vs-spoken
    # number compares "English and Swahili, read" against "Swahili, spoken"
    # and reports the language difference as a register gap. Comparing only
    # within one language is the whole point of the table.
    kinds = {reference_kind(references, os.path.basename(c)) for c in clips}
    if len(kinds) > 1 and measured:
        print()
        print("  REGISTER   (within one language — see note below)")
        print("  " + "-" * 78)
        print(f"  {'model':<22} {'lang':>5}" +
              "".join(f" {KIND_LABELS[k]:>12}" for k in KINDS) +
              f"  {'n':>9}")
        print("  " + "-" * 78)

        register_langs = sorted({
            reference_lang(references, os.path.basename(c), args.source)
            for c in clips
        } - {None})
        seen_kinds = {code: set() for code in register_langs}
        # Keep the per-cell scores so the diagnosis below reasons about the
        # measured numbers rather than restating a generic caution.
        table = {}

        for code in register_langs:
            for size in sizes:
                rows = all_results.get(size)
                if not rows:
                    continue
                scores, counts = {}, {}
                for kind in KINDS:
                    keys = [k for k in rows
                            if reference_kind(references, k) == kind
                            and reference_lang(references, k,
                                               args.source) == code
                            and reference_text(references, k)]
                    if keys:
                        counts[kind] = len(keys)
                        scores[kind] = sum(
                            word_error_rate(reference_text(references, k),
                                            rows[k]["text"]).wer
                            for k in keys) / len(keys)

                if not scores:
                    continue
                seen_kinds[code] |= set(scores)
                table[(code, size)] = scores
                label = size if len(size) <= 22 else "..." + size[-19:]
                cells = "".join(
                    f" {scores[k]:11.0%}" if k in scores else f" {'-':>12}"
                    for k in KINDS)
                n = "/".join(str(counts.get(k, 0)) for k in KINDS)
                print(f"  {label:<22} {code:>5}{cells}  {n:>9}")

        print()
        print("  Two things change between 'read, 1 lang' and 'talking': the")
        print("  speech stops being careful, and it starts mixing languages.")
        print("  'read, mixed' holds carefulness constant and changes only the")
        print("  language mixing, so the two effects can be told apart:")
        print()
        print("    mixed ~ 1 lang, talking much worse -> SPONTANEITY is the")
        print("      problem. Record free speech; reading prompts will not help.")
        print("    mixed much worse, talking similar  -> CODE-SWITCHING is the")
        print("      problem. Mixed-language training data is the fix, and it")
        print("      can be read from prompts, which is far cheaper to collect.")
        print("    both worse -> both, and the gaps say how much each costs.")

        for code in register_langs:
            missing = [k for k in KINDS if k not in seen_kinds[code]]
            if missing:
                names = ", ".join(f"'{KIND_LABELS[k]}'" for k in missing)
                print()
                print(f"  '{code}' has no {names} clips, so that comparison")
                print("  cannot be made. Until it exists, any claim about why")
                print(f"  {code} degrades is a guess, not a measurement.")

        print()
        print("  Read a gap only where the counts are healthy. Eight clips")
        print("  against ten is a direction, not a measurement.")

    # --- per-language breakdown ----------------------------------------
    # This is the check that matters after registering a specialised model.
    # A Swahili fine-tune buys Swahili accuracy by SPECIALISING, and what it
    # usually gives up is every other language. If a model wins on sw and
    # collapses on en, it cannot be used for code-switched speech, which is
    # most real speech. One aggregate number hides that completely.
    langs_present = sorted({
        reference_lang(references, os.path.basename(c), args.source)
        for c in clips
    } - {None})

    if len(langs_present) > 1 and measured:
        print()
        print("  BY LANGUAGE")
        print("  " + "-" * 78)
        header = f"  {'model':<28}" + "".join(f" {code:>10}" for code in langs_present)
        print(header + "     (WER)")
        print("  " + "-" * 78)

        per_lang = {}
        for size in sizes:
            rows = all_results.get(size)
            if not rows:
                continue
            label = size if len(size) <= 28 else "..." + size[-25:]
            line = f"  {label:<28}"
            per_lang[size] = {}
            for code in langs_present:
                keys = [k for k in rows
                        if reference_lang(references, k, args.source) == code
                        and reference_text(references, k)]
                if not keys:
                    line += f" {'-':>10}"
                    continue
                wer = sum(word_error_rate(reference_text(references, k),
                                          rows[k]["text"]).wer
                          for k in keys) / len(keys)
                per_lang[size][code] = wer
                line += f" {wer:9.0%}"
            print(line)

        # Name the trade-off explicitly rather than leaving it in the table.
        best_per_lang = {
            code: min((m for m in per_lang if code in per_lang[m]),
                      key=lambda m: per_lang[m][code])
            for code in langs_present
            if any(code in per_lang[m] for m in per_lang)
        }
        if len(set(best_per_lang.values())) > 1:
            print()
            print("  !! No single model wins every language:")
            for code, model in sorted(best_per_lang.items()):
                print(f"       {code}: {model} ({per_lang[model][code]:.0%})")
            print()
            print("  That matters for code-switched speech, where both")
            print("  languages occur in ONE utterance and only one model")
            print("  gets to run. Check what the specialised model costs")
            print("  the other language before making it the default.")

    print()
    print("  WER counts whole words, CER counts characters. A large gap")
    print("  between them means the model heard the sounds correctly but")
    print("  split the words differently — a completely different problem")
    print("  from not hearing the language, and a much smaller one.")

    if measured:
        best_model, best_wer = min(measured.items(), key=lambda kv: kv[1])
        langs = {reference_lang(references, os.path.basename(c), args.source)
                 for c in clips}
        langs.discard(None)
        mixed_kinds = len({reference_kind(references, os.path.basename(c))
                           for c in clips}) > 1

        # A registry entry is per LANGUAGE. An average over two languages,
        # or over both careful reading and real speech, describes neither —
        # and a wrong number in the registry is worse than an empty field,
        # because every later decision trusts it.
        if len(langs) != 1 or mixed_kinds:
            reasons = []
            if len(langs) != 1:
                reasons.append(f"{len(langs)} languages")
            if mixed_kinds:
                reasons.append("both read and spoken clips")
            print()
            print(f"  NOT offering a --register line: this run mixes "
                  f"{' and '.join(reasons)},")
            print(f"  so {best_wer:.0%} is an average that describes no single")
            print("  language or register. Re-run over one language and one")
            print("  kind of clip to get a number worth recording:")
            print()
            print("    python scripts\\compare_models.py --clips "
                  "\"testset\\sw-*.wav\" --source sw")
            print()
            return 0

        code = sorted(langs)[0]

        # The registry answers "which recogniser should Bonga use for this
        # language". Offering to overwrite a better entry with a worse one
        # is how a measured improvement gets thrown away by a later run
        # that was only ever meant to be a baseline — and the suggested
        # command looks identical either way.
        existing = {}
        registry_path = os.path.join("models", "registry.json")
        if os.path.exists(registry_path):
            try:
                with open(registry_path, "r", encoding="utf-8") as fh:
                    existing = json.load(fh).get(code) or {}
            except Exception:
                existing = {}
        held = existing.get("measured_wer")
        held_model = existing.get("model")

        # A note naming the clips, so the registry records WHAT was
        # measured and not only the number.
        #
        # `scored` is a LIST, built per model inside the loop above, and
        # using it here printed all 117 filenames into the suggested
        # --register command. The count of clips that had a reference is
        # `matched`, which is also what the header reports.
        total_scored = len(matched)
        # basename("testset_miami_audio\\*.wav") is ".wav", so the label
        # used to be the word "wav". What identifies a test set is the
        # folder, plus whatever the pattern narrowed it to — "testset sw"
        # and "testset" are different measurements.
        pattern = str(args.clips).replace("\\", "/")
        folder = os.path.basename(os.path.dirname(pattern))
        stem = os.path.splitext(os.path.basename(pattern))[0]
        stem = stem.replace("*", "").strip("-_.")
        label = " ".join(p for p in (folder, stem) if p)
        note = f"{total_scored} clips, {label or args.clips}"

        print()
        # Same model, different number: the registry holds one WER per
        # language, so this would replace a measurement on one test set
        # with a measurement on another. That is how a 30% figure from 60
        # read FLEURS sentences gets silently overwritten by 72% from 16
        # code-switched market clips — both correct, about different
        # things, and indistinguishable once stored.
        if (held is not None and str(held_model) == str(best_model)
                and abs(held - best_wer) > 0.02):
            print(f"  Best here: {best_model} at {best_wer:.0%} WER on "
                  f"these {total_scored} clips.")
            print(f"  {code} is already registered to the SAME model at "
                  f"{held:.0%}, measured")
            print(f"  on different material{': ' + repr(existing.get('note')) if existing.get('note') else ''}.")
            print()
            print("  The registry keeps one number per language, so these")
            print("  cannot both live there. Register whichever test set")
            print("  represents the use case, and say which in the note:")
            print()
            print(f"    python scripts\\languages.py --register {code} "
                  f"{best_model} --wer {best_wer:.2f} --note \"{note}\"")
            print()
            print("  Keeping the existing entry is also a decision, and")
            print("  often the right one — a harder test set producing a")
            print("  worse number is not news about the model.")
        elif (held is not None and held < best_wer
                and str(held_model) != str(best_model)):
            print(f"  Best here: {best_model} at {best_wer:.0%} WER — but")
            print(f"  {code} is already registered to {held_model}")
            print(f"  at {held:.0%}, which is better. NOT offering a")
            print("  --register line: it would replace a stronger model")
            print("  with a weaker one, and nothing would warn you later.")
            print()
            print(f"  This run measured the baseline, not a replacement. To")
            print(f"  compare them on the same clips, name both models:")
            print(f"    --models \"{best_model},{held_model}\"")
        else:
            print(f"  Best here: {best_model} at {best_wer:.0%} WER. "
                  f"To record it:")
            print()
            print(f"    python scripts\\languages.py --register {code} "
                  f"{best_model} --wer {best_wer:.2f} --note \"{note}\"")
            print()
            print("  Copy that line — do not type a number by hand. A "
                  "registry")
            print("  entry is only worth having if it came from a "
                  "measurement,")
            print("  and a plausible-looking guess in there is worse than an")
            print("  empty field, because later decisions will trust it.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
