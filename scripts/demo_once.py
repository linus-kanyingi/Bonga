"""Bonga Step 1 — mic to transcription to translation, one clip at a time.

This is the whole pipeline, without streaming. It proves the models work on
your machine and tells you how fast they are, which is what decides whether
Step 3 (live streaming) is even feasible on this CPU.

    # talk into the mic, press Enter to stop
    python scripts\\demo_once.py

    # keep going until Ctrl+C — the natural way to try a real conversation
    python scripts\\demo_once.py --loop

    # re-run on a file you already recorded (no mic needed, fully repeatable)
    python scripts\\demo_once.py --file recordings\\sw1-20260912-120000.wav

    # pick the language YOU want to read, whatever gets spoken
    python scripts\\demo_once.py --output en
    python scripts\\demo_once.py --output fr     # speak English+Swahili, read French

    # see exactly what was said, code-switching preserved, no translation
    python scripts\\demo_once.py --output original

    # try the fast translator instead of NLLB
    python scripts\\demo_once.py --mt opus

Every run saves its audio into recordings\\, so anything interesting becomes
a permanent test case.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import (  # noqa: E402
    describe_level,
    load_audio,
    record_fixed,
    record_until_enter,
    resolve_device,
    save_wav,
)
from bonga.config import (  # noqa: E402
    LANGUAGES,
    ORIGINAL,
    ASRConfig,
    AudioConfig,
    BongaConfig,
    MTConfig,
    SAMPLE_RATE,
    is_known,
)
from bonga.pipeline import BongaPipeline, format_result  # noqa: E402
from bonga.registry import load_registry, model_for_session, tier  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bonga one-shot speech translation demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--file", default=None,
                   help="transcribe an existing audio file instead of the mic")
    p.add_argument("--device", default=None,
                   help="input device index or name substring")
    p.add_argument("--seconds", type=float, default=None,
                   help="record a fixed number of seconds instead of "
                        "waiting for Enter")
    p.add_argument("--loop", action="store_true",
                   help="keep recording clip after clip until Ctrl+C")

    p.add_argument("--output", "-o", default="en",
                   help="the ONE language you want to read, e.g. en, sw, fr. "
                        "Independent of what is spoken: speak English and "
                        "Swahili, read French. Use 'original' to see the "
                        "transcript exactly as spoken, mixed.")
    p.add_argument("--source", default=None,
                   help="force the spoken language. Testing only — forcing "
                        "one language damages code-switched speech.")
    p.add_argument("--no-passthrough", action="store_true",
                   help="translate even the parts already in the output "
                        "language, instead of keeping your own words")

    p.add_argument("--expect", default=None,
                   help="languages you expect to be SPOKEN, e.g. sw or sw,en. "
                        "If one of them has a model registered "
                        "(scripts\\languages.py), that model is used instead "
                        "of the stock one.")
    p.add_argument("--asr-model", default=None,
                   help="whisper size (tiny/base/small/medium/large-v3) OR a "
                        "path to a converted fine-tuned model, e.g. "
                        "models\\whisper-swahili-small-ct2")
    p.add_argument("--compute", default="int8",
                   choices=["int8", "int8_float32", "float32"],
                   help="whisper compute type (default int8)")
    p.add_argument("--beam", type=int, default=1,
                   help="whisper beam size, 1 = greedy and fastest")
    p.add_argument("--mt", default="nllb", choices=["nllb", "opus"],
                   help="translation backend (default nllb)")
    p.add_argument("--threads", type=int, default=0,
                   help="CPU threads, 0 = auto")
    p.add_argument("--fallback", action="store_true",
                   help="re-enable Whisper's temperature retries (off by "
                        "default). They cost 5-6x on code-switched speech "
                        "and do not fix it, but help on hard single-language "
                        "audio.")

    p.add_argument("--outdir", default="recordings",
                   help="where clips are saved")
    p.add_argument("--no-save", action="store_true",
                   help="do not save recorded audio")
    return p


def capture_clip(args, audio_cfg: AudioConfig):
    """Get one clip, either from the mic or from disk."""
    if args.file:
        path = args.file
        if not os.path.exists(path):
            raise SystemExit(f"No such file: {path}")
        audio = load_audio(path, SAMPLE_RATE)
        print(f"  loaded {path}  "
              f"({audio.size / SAMPLE_RATE:.2f}s)")
        return audio, path

    if args.seconds:
        print(f"\n  speak now — recording {args.seconds:.0f}s")
        audio = record_fixed(args.seconds, audio_cfg)
    else:
        audio = record_until_enter(
            audio_cfg,
            on_ready=lambda: print("\n  >> SPEAK NOW — press Enter when you finish",
                                   flush=True),
        )

    if audio.size == 0:
        return audio, None

    print(f"  level: {describe_level(audio)}")

    saved = None
    if not args.no_save:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        saved = save_wav(
            audio, os.path.join(args.outdir, f"clip-{stamp}.wav"), SAMPLE_RATE
        )
    return audio, saved


def main() -> int:
    args = build_parser().parse_args()
    output_lang = args.output.strip().lower()

    if output_lang != ORIGINAL and not is_known(output_lang):
        known = ", ".join(sorted(LANGUAGES))
        print(f"\n  Cannot output {output_lang!r}.")
        print(f"  Known: {known}, or '{ORIGINAL}' for the raw transcript.\n")
        return 2

    # Which recogniser? An explicit --asr-model always wins. Otherwise
    # consult the registry for the languages the user expects to speak,
    # which is the whole point of registering one.
    expected = [c.strip().lower() for c in (args.expect or "").split(",")
                if c.strip()]
    asr_model = args.asr_model
    registry_used = False
    if asr_model is None:
        resolved = model_for_session(expected, "small")
        registry_used = resolved != "small"
        asr_model = resolved

    registry = load_registry()
    weak_unregistered = [c for c in expected
                         if tier(c) == "weak" and c not in registry]

    try:
        device_index = resolve_device(args.device)
    except ValueError as exc:
        print(f"\n{exc}\n")
        return 2

    audio_cfg = AudioConfig(device=device_index)
    config = BongaConfig(
        audio=audio_cfg,
        asr=ASRConfig(
            model_size=asr_model,
            compute_type=args.compute,
            beam_size=args.beam,
            language=args.source,
            temperature_fallback=args.fallback,
        ),
        mt=MTConfig(backend=args.mt),
        output_lang=output_lang,
        source_lang=args.source,
        passthrough_matching=not args.no_passthrough,
    )

    print()
    print("=" * 64)
    print("  BONGA — step 1")
    print("=" * 64)
    print(f"  output        {output_lang}"
          + ("  (transcript as spoken, no translation)"
             if output_lang == ORIGINAL else "  (whatever is spoken)"))
    print(f"  asr           {asr_model} ({args.compute}, beam={args.beam})"
          + ("   <- from the registry" if registry_used else ""))
    if expected:
        print(f"  expecting     {', '.join(expected)}")
    if weak_unregistered:
        names = ", ".join(weak_unregistered)
        print(f"\n  !! {names}: stock Whisper is not usable for this language,")
        print(f"     and nothing is registered. Expect nonsense words.")
        print(f"     python scripts\\convert_model.py --list")
    print(f"  mt            {args.mt}")
    print()

    pipeline = BongaPipeline(config=config)

    print("  loading models — nothing will ask you to speak until this finishes.")
    print("  first run downloads several GB; later runs load from cache.\n")
    try:
        pipeline.warmup(output_lang)
    except KeyboardInterrupt:
        print("\n  cancelled during model download.")
        print("  Downloads resume where they stopped — just run it again.\n")
        return 1
    except Exception as exc:
        print(f"\n  model loading FAILED: {type(exc).__name__}: {exc}\n")
        print("  Common causes:")
        print("    - interrupted download   -> run: python scripts\\fetch_models.py")
        print("    - no disk space          -> models need ~3.5 GB free")
        print("    - torch not installed    -> pip install torch "
              "--index-url https://download.pytorch.org/whl/cpu")
        print()
        return 1

    try:
        while True:
            audio, saved = capture_clip(args, audio_cfg)

            if audio.size == 0:
                print("  nothing recorded.")
            else:
                result = pipeline.process(
                    audio,
                    output_lang=output_lang,
                    source_lang=args.source,
                )
                print(format_result(result))
                if saved:
                    print(f"  audio: {saved}\n")

            if not args.loop or args.file:
                break
            print("  --- next clip (Ctrl+C to stop) ---")
    except KeyboardInterrupt:
        print("\n  stopped.\n")
    finally:
        pipeline.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
