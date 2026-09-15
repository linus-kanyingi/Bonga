"""Bonga Step 4 — the web interface.

    python scripts\serve.py

Then open http://127.0.0.1:8000 in a browser.

The microphone stays on this machine, not in the browser. Streaming audio
out of a browser and back would add a network hop, a codec and a resampling
step to a pipeline whose whole budget is a few seconds — and the browser is
on the same machine anyway. The page is the screen and the controls.

    python scripts\serve.py --host 0.0.0.0      # reachable from your phone
    python scripts\serve.py --port 9000
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    p = argparse.ArgumentParser(description="Bonga web interface")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 to reach it from other devices on your wifi")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    args = p.parse_args()

    try:
        import uvicorn
    except ImportError:
        print("\n  The web UI needs FastAPI and uvicorn:")
        print("    pip install fastapi uvicorn\n")
        return 1

    from bonga.web.server import create_app

    shown = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    print()
    print("=" * 60)
    print("  BONGA — web interface")
    print("=" * 60)
    print(f"  open   http://{shown}:{args.port}")
    if args.host == "0.0.0.0":
        print("  also reachable from other devices on this network")
    print("  models load when you press Start, not now")
    print("  Ctrl+C to stop")
    print()

    uvicorn.run(create_app(), host=args.host, port=args.port,
                log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
