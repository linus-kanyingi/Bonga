"""Bonga — record clips for measuring accuracy or for training.

Two modes, because they answer different questions.

**Read a prompt** — the sentence is known before you speak, so the
reference writes itself. Fast, and the only honest way to measure.

    python scripts\\record_set.py --set sw          one language, for WER
    python scripts\\record_set.py --set market      real register, code-switched
    python scripts\\record_set.py --list            every set

**Speak freely** — you talk about a situation, the current model writes a
draft, and you correct it afterwards. Slower, but it captures how you
actually speak rather than how you read, and reading is not the thing that
breaks.

    python scripts\\record_set.py --free
    (edit testset\\corrections.json)
    python scripts\\record_set.py --import

A rule that matters more than it looks: **a draft is never a reference
until a human has checked it.** The import step ignores anything still
marked unchecked. Letting model output become its own training label is
how a model learns its own mistakes and gets confidently worse.

Read naturally. Do not enunciate for the machine — a model that only works
when you speak carefully is not a model that works.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import describe_level, record_until_enter, resolve_device, save_wav  # noqa: E402
from bonga.config import SAMPLE_RATE, ASRConfig, AudioConfig  # noqa: E402
from bonga.prompts import (  # noqa: E402
    CLEAN,
    REGISTERS,
    SCENARIOS,
    all_sets,
    describe_set,
    prompt_set,
)

OUTDIR = "testset"


def default_lang(set_name: str) -> str:
    """Which language to label a prompt set's clips with.

    A clean set is named after its language, so it names itself. A register
    set is code-switched and gets the language it is mostly in. Guessing
    "sw" for everything, as this used to, silently labelled Spanish clips
    Swahili — and a wrong language label is worse than none, because the
    benchmark then pins the decoder to the wrong language and reports the
    result as a recognition failure.
    """
    if set_name in CLEAN:
        return set_name
    mostly = {"spanglish": "es", "hinglish": "hi",
              "hinepali": "ne", "patwa": "jam"}
    return mostly.get(set_name, "sw")


def set_kind(name: str) -> str:
    """Which measurement bucket a prompt set belongs in.

    The register sets are read off a prompt like the clean sets, but they
    code-switch. Filing them as plain 'read' would average code-switched
    speech into the one-language number and quietly ruin it — the clean
    read score is the baseline every other number is compared against.
    """
    return "read-mixed" if name in REGISTERS else "read"


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def show_sets() -> int:
    print("\n  Prompt sets\n")
    print("  ONE LANGUAGE — for measuring word error")
    for name in sorted(CLEAN):
        print(f"    {name:<10} {len(CLEAN[name])} sentences")
    print("\n  REAL REGISTER — for training, code-switched as people speak")
    for name in sorted(REGISTERS):
        print(f"    {name:<10} {len(REGISTERS[name]['prompts'])} sentences"
              f"  — {REGISTERS[name]['about']}")
    print("\n  FREE SPEECH — no prompt, you correct the draft afterwards")
    print(f"    --free     {len(SCENARIOS)} situations to talk about")
    print()
    print("  Edit bonga\\prompts.py if any sentence is not something you")
    print("  would really say. A prompt you have to perform measures the")
    print("  wrong thing.")
    print()
    return 0


def capture(cfg, label: str) -> "tuple":
    """Record one clip, returning (audio, level) or (None, None) if skipped."""
    answer = input("  Enter to record (or 's' to skip): ").strip().lower()
    if answer == "s":
        print("  skipped\n")
        return None, None

    audio = record_until_enter(
        cfg, on_ready=lambda: print("  >> SPEAK NOW (Enter when done)",
                                    flush=True))
    if audio.size == 0:
        print("  nothing captured, skipping\n")
        return None, None
    return audio, describe_level(audio)


# --- reading prompts -------------------------------------------------------

def run_prompts(args, cfg) -> int:
    # A prompt set normally comes from bonga/prompts.py. It can also come
    # from a file, so a set built by a fetch script — Patois read from
    # JamPatoisNLI, say — can be recorded with the same metering, the same
    # 16 kHz mono output and the same references file as everything else.
    custom = getattr(args, "prompts_file", None)
    if custom:
        with open(custom, encoding="utf-8") as fh:
            spec = json.load(fh)
        prompts = spec.get("prompts") or []
        if not prompts:
            print(f"\n  No prompts in {custom}\n")
            return 2
        args.set = spec.get("name") or args.set or "custom"
        lang = args.lang or spec.get("lang") or "en"
        kind = spec.get("kind") or "read"
        about = spec.get("about") or ""
    else:
        prompts = prompt_set(args.set)
        lang = args.lang or default_lang(args.set)
        kind = set_kind(args.set)
        about = describe_set(args.set)
    ref_path = os.path.join(args.outdir, "references.json")
    references = load_json(ref_path)

    first = max(1, args.start)
    last = min(len(prompts), first + args.count - 1)

    print()
    print("=" * 68)
    print(f"  BONGA — reading '{args.set}'  (sentences {first}-{last})")
    print("=" * 68)
    if about:
        print(f"  {about}")
    print("  Read each line at your normal speed. Ctrl+C to stop.\n")

    recorded = 0
    try:
        for index in range(first, last + 1):
            sentence = prompts[index - 1]
            name = f"{args.set}-{index:02d}.wav"

            print("-" * 68)
            print(f"  {index}/{last}   say:\n")
            print(f"      {sentence}\n")

            audio, level = capture(cfg, name)
            if audio is None:
                continue

            save_wav(audio, os.path.join(args.outdir, name), SAMPLE_RATE)
            references[name] = {"text": sentence, "lang": lang,
                                "kind": kind}
            save_json(ref_path, references)
            recorded += 1
            print(f"  {level}\n")
    except KeyboardInterrupt:
        print("\n\n  stopped early.\n")

    print("=" * 68)
    print(f"  {recorded} clips, references written to {ref_path}")
    print("=" * 68)
    if recorded:
        print("\n  Measure:")
        print(f"    python scripts\\compare_models.py "
              f"--clips \"{args.outdir}\\{args.set}-*.wav\"\n")
    return 0


# --- free speech -----------------------------------------------------------

def run_free(args, cfg) -> int:
    """Talk freely; the model drafts; you correct afterwards."""
    from bonga.asr.whisper_local import FasterWhisperASR
    from bonga.registry import model_for_session

    model = args.asr_model or model_for_session([args.lang or "sw"], "small")
    corrections_path = os.path.join(args.outdir, "corrections.json")
    corrections = load_json(corrections_path)

    print()
    print("=" * 68)
    print("  BONGA — free speech")
    print("=" * 68)
    print(f"  drafting with  {model}")
    print("  Talk about each situation for 15-30 seconds, however you")
    print("  normally would. Switch languages freely — that is the point.")
    print("  Ctrl+C to stop.\n")

    asr = FasterWhisperASR(ASRConfig(model_size=model))
    print("  loading the model...")
    asr.warmup()

    scenarios = SCENARIOS[args.start - 1:args.start - 1 + args.count]
    recorded = 0

    try:
        for offset, scenario in enumerate(scenarios):
            index = args.start + offset
            stamp = datetime.now().strftime("%H%M%S")
            name = f"free-{index:02d}-{stamp}.wav"

            print("-" * 68)
            print(f"  {offset + 1}/{len(scenarios)}   talk about:\n")
            print(f"      {scenario}\n")

            audio, level = capture(cfg, name)
            if audio is None:
                continue

            save_wav(audio, os.path.join(args.outdir, name), SAMPLE_RATE)
            print(f"  {level}")
            print("  transcribing a draft...", flush=True)

            transcript = asr.transcribe(audio)
            corrections[name] = {
                "text": transcript.text,
                "lang": args.lang or transcript.language,
                "checked": False,
                "kind": "free",
                "scenario": scenario,
            }
            save_json(corrections_path, corrections)
            recorded += 1

            print(f"\n  draft: {transcript.text or '(nothing)'}\n")
    except KeyboardInterrupt:
        print("\n\n  stopped early.\n")
    finally:
        asr.close()

    print("=" * 68)
    print(f"  {recorded} clips, drafts written to {corrections_path}")
    print("=" * 68)
    if recorded:
        pending = sum(1 for v in corrections.values() if not v.get("checked"))
        print(f"\n  {pending} drafts are waiting to be corrected.\n")
        print(f"  1. Open {corrections_path}")
        print("  2. Fix each \"text\" to exactly what you said — including")
        print("     false starts, filler and code-switching. Do not tidy it.")
        print("  3. Set \"checked\": true on the ones you have fixed")
        print("  4. python scripts\\record_set.py --import\n")
        print("  Unchecked drafts are ignored on import. Model output that")
        print("  becomes its own training label teaches the model its own")
        print("  mistakes.\n")
    return 0


def run_import(args) -> int:
    corrections_path = os.path.join(args.outdir, "corrections.json")
    ref_path = os.path.join(args.outdir, "references.json")

    corrections = load_json(corrections_path)
    if not corrections:
        print(f"\n  Nothing in {corrections_path}.")
        print("  Record some free speech first: "
              "python scripts\\record_set.py --free\n")
        return 1

    references = load_json(ref_path)
    imported, waiting, empty = 0, 0, 0

    for name, entry in corrections.items():
        text = (entry.get("text") or "").strip()
        if not entry.get("checked"):
            waiting += 1
            continue
        if not text:
            empty += 1
            continue
        references[name] = {"text": text, "lang": entry.get("lang") or "sw",
                            "kind": entry.get("kind", "free")}
        imported += 1

    save_json(ref_path, references)

    print()
    print("=" * 68)
    print("  BONGA — importing corrected drafts")
    print("=" * 68)
    print(f"  imported        {imported}")
    if waiting:
        print(f"  still unchecked {waiting}   (set \"checked\": true to include)")
    if empty:
        print(f"  empty text      {empty}")
    print(f"\n  references now at {ref_path}\n")
    if imported:
        print("  Build the training set:")
        print(f"    python scripts\\make_dataset.py --lang {args.lang or 'sw'}\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Record clips for Bonga")
    p.add_argument("--prompts-file", dest="prompts_file", default=None,
                   help="a prompts.json built by a fetch script, instead of "
                        "a set from bonga/prompts.py")
    p.add_argument("--set", default=None,
                   help="prompt set to read (see --list)")
    p.add_argument("--free", action="store_true",
                   help="talk freely, correct the draft afterwards")
    p.add_argument("--import", dest="do_import", action="store_true",
                   help="move corrected drafts into references.json")
    p.add_argument("--list", action="store_true", help="show every prompt set")

    p.add_argument("--lang", default=None,
                   help="language label for these clips (default sw)")
    p.add_argument("--count", type=int, default=8, help="how many clips")
    p.add_argument("--start", type=int, default=1, help="start at this number")
    p.add_argument("--device", default=None, help="input device index or name")
    p.add_argument("--asr-model", default=None,
                   help="model used to draft free speech")
    p.add_argument("--outdir", default=OUTDIR)
    args = p.parse_args()

    if args.list or not (args.set or args.free or args.do_import
                         or args.prompts_file):
        return show_sets()

    if args.do_import:
        return run_import(args)

    try:
        device_index = resolve_device(args.device)
    except ValueError as exc:
        print(f"\n{exc}\n")
        return 2
    cfg = AudioConfig(device=device_index)

    if args.free:
        return run_free(args, cfg)

    try:
        prompt_set(args.set)
    except ValueError as exc:
        print(f"\n  {exc}\n")
        return 2
    return run_prompts(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
