"""Bonga Step 0 — microphone test.

Proves the mic works and that we are getting real audio, before we spend
3.5 GB downloading models that would only be listening to silence.

    python scripts/record_test.py
    python scripts/record_test.py --list
    python scripts/record_test.py --device 3 --seconds 5

Say something in Swahili and something in English. Keep the wav files —
they become our first test set in Step 2.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

# Let this run as `python scripts/record_test.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonga.audio import (  # noqa: E402
    describe_level,
    format_device_table,
    record_fixed,
    resolve_device,
    save_wav,
)
from bonga.config import AudioConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Bonga microphone test")
    parser.add_argument("--list", action="store_true",
                        help="list input devices and exit")
    parser.add_argument("--device", default=None,
                        help="device index or name substring")
    parser.add_argument("--seconds", type=float, default=5.0,
                        help="how long to record (default 5)")
    parser.add_argument("--label", default="test",
                        help="label for the saved file, e.g. sw1 or en1")
    parser.add_argument("--outdir", default="recordings",
                        help="where to save the wav")
    args = parser.parse_args()

    if args.list:
        print("\nInput devices:\n")
        print(format_device_table())
        print("\n(* = system default)\n")
        return 0

    try:
        device_index = resolve_device(args.device)
    except ValueError as exc:
        print(f"\n{exc}\n")
        return 2

    cfg = AudioConfig(device=device_index)

    print()
    print(f"Recording {args.seconds:.0f} seconds from "
          f"device {device_index if device_index is not None else 'default'}.")
    print("Speak normally, at your usual distance from the mic.")
    print()
    input("Press Enter to start... ")
    print()

    try:
        audio = record_fixed(args.seconds, cfg)
    except RuntimeError as exc:
        print(f"\n{exc}\n")
        return 2

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(args.outdir, f"{args.label}-{stamp}.wav")
    saved = save_wav(audio, path, cfg.sample_rate)

    print()
    print(f"  samples       : {audio.size} ({audio.size / cfg.sample_rate:.2f}s)")
    print(f"  level         : {describe_level(audio)}")
    print(f"  saved         : {saved}")
    print()
    print("Play that file back. If you can hear yourself clearly, Step 0 is done.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
