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
            }
    return out


def reference_text(references: dict, key: str) -> str:
    return references.get(key, {}).get("text", "").strip()


def reference_lang(references: dict, key: str, fallback):
    return references.get(key, {}).get("lang") or fallback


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
    asr = FasterWhisperASR(ASRConfig(
        model_size=size, compute_type=compute, beam_size=beam,
        language=source, temperature_fallback=fallback,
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
                        "Strongly recommended.")
    p.add_argument("--compute", default="int8")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--fallback", action="store_true",
                   help="re-enable Whisper's temperature retries (off by "
                        "default; they cost 5-6x on mixed-language audio)")
    p.add_argument("--references", default=DEFAULT_REFERENCES,
                   help="references file (default recordings\\references.json)")
    p.add_argument("--init-references", action="store_true",
                   help="create the references template and exit")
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
    else:
        print(f"  language  {args.source or 'auto-detect (not recommended here)'}")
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
        code = sorted(langs)[0] if len(langs) == 1 else "<lang>"

        print()
        print(f"  Best here: {best_model} at {best_wer:.0%} WER. To record it:")
        print()
        print(f"    python scripts\\languages.py --register {code} "
              f"{best_model} --wer {best_wer:.2f}")
        print()
        print("  Copy that line — do not type a number by hand. A registry")
        print("  entry is only worth having if it came from a measurement,")
        print("  and a plausible-looking guess in there is worse than an")
        print("  empty field, because later decisions will trust it.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
