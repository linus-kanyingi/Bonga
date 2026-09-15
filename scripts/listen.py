"""Bonga Step 3 — continuous listening. Just talk.

No Enter key. It detects when you start and stop speaking, and translates
each utterance while you carry on with the next one.

    python scripts\\listen.py --output en
    python scripts\\listen.py --output en --expect sw,en
    python scripts\\listen.py --output fr
    python scripts\\listen.py --output original

Ctrl+C to stop. A summary of how well it kept up is printed at the end.

What to expect: you speak, you pause, the translation appears about three
seconds later. That is consecutive interpretation, not simultaneous, and it
is what this CPU allows — Whisper encodes a fixed 30-second window whatever
you feed it, so short chunks cost nearly as much as long ones and chopping
speech finer makes it slower, not faster.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import resolve_device, save_wav  # noqa: E402
from bonga.audio.vad import VADConfig  # noqa: E402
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
from bonga.registry import model_for_session  # noqa: E402
from bonga.stream import StreamEvent, StreamingSession  # noqa: E402


class ConsoleView:
    """Everything the user sees while it is running."""

    def __init__(self, outdir: str, save: bool, verbose: bool):
        self.outdir = outdir
        self.save = save
        self.verbose = verbose
        self.count = 0

    def __call__(self, event: StreamEvent) -> None:
        if event.kind == "listening":
            print("\n" + "=" * 66)
            print("  LISTENING — just talk. Ctrl+C to stop.")
            print("=" * 66)

        elif event.kind == "speech_start":
            print("\n  ... hearing you", end="", flush=True)

        elif event.kind == "utterance":
            u = event.utterance
            note = "  (hit the 22s cap)" if u.truncated else ""
            joined = event.meta.get("pieces", 1)
            merged = f"  ({joined} parts joined)" if joined > 1 else ""
            queued = f"  [{event.backlog} waiting]" if event.backlog else ""
            print(f"\r  ... {u.seconds:.1f}s captured, "
                  f"working{merged}{note}{queued}", flush=True)

        elif event.kind == "partial":
            print(f"\r  ~ {event.text[-90:]}", end="", flush=True)

        elif event.kind == "transcript":
            print(f"\n  heard: {event.text}")
            print("  translating...", flush=True)

        elif event.kind == "result":
            self.count += 1
            print(format_result(event.result))
            if self.save and event.utterance is not None:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = save_wav(
                    event.utterance.audio,
                    os.path.join(self.outdir, f"live-{stamp}.wav"),
                    SAMPLE_RATE,
                )
                if self.verbose:
                    print(f"  audio: {path}\n")

        elif event.kind == "backlog":
            print(f"\n  !! {event.text}\n")

        elif event.kind == "error":
            print(f"\n  [error] {event.text}\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Bonga — continuous listening")
    p.add_argument("--output", "-o", default="en",
                   help="the ONE language you want to read, or 'original'")
    p.add_argument("--expect", default=None,
                   help="languages you expect to be spoken, e.g. sw,en — "
                        "picks a registered model when one covers them")
    p.add_argument("--device", default=None, help="input device index or name")
    p.add_argument("--asr-model", default=None, help="override the recogniser")
    p.add_argument("--mt", default="nllb", choices=["nllb", "opus"])
    p.add_argument("--compute", default="int8")
    p.add_argument("--beam", type=int, default=5,
                   help="beam width (default 5). 1 is greedy and fastest, "
                        "5 typically cuts word errors 10-20%% for ~1.5-2x "
                        "the decode.")

    p.add_argument("--silence", type=int, default=700,
                   help="ms of silence that ends an utterance (default 700). "
                        "Lower feels snappier but cuts people off mid-sentence.")
    p.add_argument("--max-utterance", type=float, default=22.0,
                   help="hard cut in seconds (default 22, below Whisper's "
                        "30s window)")
    p.add_argument("--sensitivity", type=float, default=3.5,
                   help="how far above the noise floor counts as speech. "
                        "Lower = more sensitive (default 3.5)")
    p.add_argument("--batch", type=float, default=4.0,
                   help="seconds of speech to gather before transcribing "
                        "(default 4). A decode costs the same whatever its "
                        "length, so sending short fragments separately is "
                        "what makes it fall behind. Lower = snappier but "
                        "much more expensive.")
    p.add_argument("--live", action="store_true",
                   help="show provisional captions while you are still "
                        "speaking, decoded by a small fast model")
    p.add_argument("--live-model", default="tiny",
                   help="model used for live captions (default tiny)")
    p.add_argument("--hotwords", default=None,
                   help="names and words to expect, comma separated — "
                        "proper nouns are where recognition fails worst")
    p.add_argument("--patience", type=float, default=1.2,
                   help="seconds of silence after which a short utterance is "
                        "sent anyway, rather than waiting for more (default 1.2)")

    p.add_argument("--outdir", default="recordings")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    output_lang = args.output.strip().lower()
    if output_lang != ORIGINAL and not is_known(output_lang):
        print(f"\n  Cannot output {output_lang!r}.")
        print(f"  Known: {', '.join(sorted(LANGUAGES))}, or '{ORIGINAL}'.\n")
        return 2

    expected = [c.strip().lower() for c in (args.expect or "").split(",")
                if c.strip()]
    asr_model = args.asr_model or model_for_session(expected, "small")

    try:
        device_index = resolve_device(args.device)
    except ValueError as exc:
        print(f"\n{exc}\n")
        return 2

    audio_cfg = AudioConfig(device=device_index)
    config = BongaConfig(
        audio=audio_cfg,
        asr=ASRConfig(model_size=asr_model, compute_type=args.compute,
                      beam_size=args.beam,
                      hotwords=args.hotwords),
        mt=MTConfig(backend=args.mt),
        output_lang=output_lang,
        expected_langs=tuple(expected),
    )

    print()
    print("=" * 66)
    print("  BONGA — step 3, continuous")
    print("=" * 66)
    print(f"  output        {output_lang}")
    print(f"  asr           {asr_model}")
    print(f"  mt            {args.mt}")
    print(f"  ends after    {args.silence}ms of silence")
    print(f"  batches       {args.batch:.1f}s of speech per decode")
    if expected:
        print(f"  expecting     {', '.join(expected)}")
    print()
    print("  loading models — nothing is listening yet.\n")

    pipeline = BongaPipeline(config=config)
    try:
        pipeline.warmup(output_lang)
    except Exception as exc:
        print(f"\n  model loading FAILED: {type(exc).__name__}: {exc}\n")
        return 1

    session = StreamingSession(
        pipeline=pipeline,
        output_lang=output_lang,
        audio_config=audio_cfg,
        vad_config=VADConfig(
            end_ms=args.silence,
            max_utterance_s=args.max_utterance,
            energy_ratio=args.sensitivity,
        ),
        on_event=ConsoleView(args.outdir, not args.no_save, args.verbose),
        min_dispatch_seconds=args.batch,
        coalesce_gap=args.patience,
        partial_model=args.live_model if args.live else None,
    )

    try:
        stats = session.run()
    except KeyboardInterrupt:
        session.stop()
        stats = session.stats
    finally:
        pipeline.close()

    print()
    print("=" * 66)
    print("  SESSION")
    print("=" * 66)
    print(f"  utterances heard    {stats.utterances}")
    print(f"  translated          {stats.processed}")
    if stats.dropped:
        print(f"  DROPPED             {stats.dropped}  (could not keep up)")
    print(f"  speech captured     {stats.total_audio:.1f}s")
    print(f"  time processing     {stats.total_processing:.1f}s")
    if stats.total_audio > 0:
        rtf = stats.realtime_factor
        print(f"  kept up at          {rtf:.2f}x realtime")
        if rtf > 1.0:
            print("  ^ slower than speech: a long conversation will fall behind.")
            print("    Each decode costs the same regardless of length, so the")
            print("    fix is FEWER, LONGER utterances before anything else:")
            print("      --batch 6 --silence 1200")
            print("    Then --asr-model base, or --mt opus.")
        elif rtf > 0.7:
            print("  ^ little headroom. Fine for turn-taking, tight for a")
            print("    fast back-and-forth.")
    if stats.max_backlog:
        print(f"  deepest backlog     {stats.max_backlog}")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

