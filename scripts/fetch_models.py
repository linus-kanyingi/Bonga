"""Bonga — download the models, separately from using them.

Downloads are the slowest and most fragile part of first setup, so they get
their own script. Run this once, watch the progress bars, then every later
run of demo_once.py loads from cache in seconds.

    python scripts\\fetch_models.py
    python scripts\\fetch_models.py --asr-model base --mt opus
    python scripts\\fetch_models.py --check          # what is already cached

Downloads resume where they left off, so a dropped connection costs you the
current file, not the whole 3.5 GB.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZES = {
    "tiny": 0.08, "base": 0.15, "small": 0.5, "medium": 1.5, "large-v3": 3.1,
}
MT_MODELS = {
    "nllb": ("facebook/nllb-200-distilled-600M", 2.5),
    "opus": ("Helsinki-NLP/opus-mt-en-swc", 0.3),
}


def cache_dir() -> str:
    return os.environ.get(
        "HF_HOME",
        os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
    )


def check_xet() -> None:
    """hf_xet makes Hugging Face downloads several times faster."""
    try:
        import hf_xet  # noqa: F401
    except ImportError:
        print("  tip: downloads will be much faster with hf_xet installed:")
        print("         pip install hf_xet")
        print()


def free_gb() -> float:
    try:
        return shutil.disk_usage(os.path.expanduser("~")).free / (1024 ** 3)
    except Exception:
        return -1.0


def fetch_whisper(size: str) -> bool:
    print(f"\n  whisper '{size}' (~{SIZES.get(size, 0.5):.1f} GB)")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("    faster-whisper not installed: pip install faster-whisper")
        return False

    started = time.perf_counter()
    try:
        WhisperModel(size, device="cpu", compute_type="int8")
    except Exception as exc:
        print(f"    FAILED: {type(exc).__name__}: {exc}")
        return False
    print(f"    ready in {time.perf_counter() - started:.1f}s")
    return True


def fetch_mt(backend: str) -> bool:
    repo, gb = MT_MODELS[backend]
    print(f"\n  translator '{repo}' (~{gb:.1f} GB)")
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        print("    transformers not installed.")
        print("    pip install torch --index-url "
              "https://download.pytorch.org/whl/cpu")
        print("    pip install transformers sentencepiece")
        return False

    started = time.perf_counter()
    try:
        AutoTokenizer.from_pretrained(repo)
        AutoModelForSeq2SeqLM.from_pretrained(repo)
    except Exception as exc:
        print(f"    FAILED: {type(exc).__name__}: {exc}")
        return False
    print(f"    ready in {time.perf_counter() - started:.1f}s")

    if backend == "opus":
        # The reverse direction is a separate model.
        reverse = "Helsinki-NLP/opus-mt-swc-en"
        print(f"\n  translator '{reverse}' (~0.3 GB)")
        try:
            AutoTokenizer.from_pretrained(reverse)
            AutoModelForSeq2SeqLM.from_pretrained(reverse)
            print("    ready")
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            return False
    return True


def report_cache() -> None:
    root = os.path.join(cache_dir(), "hub")
    print(f"\n  cache: {root}")
    if not os.path.isdir(root):
        print("    (nothing cached yet)")
        return
    total = 0
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry)
        if not entry.startswith("models--"):
            continue
        size = sum(
            os.path.getsize(os.path.join(dirpath, f))
            for dirpath, _, files in os.walk(path)
            for f in files
            if not os.path.islink(os.path.join(dirpath, f))
        )
        total += size
        name = entry.replace("models--", "").replace("--", "/")
        print(f"    {size / (1024 ** 3):6.2f} GB  {name}")
    print(f"    {total / (1024 ** 3):6.2f} GB  total")


def main() -> int:
    p = argparse.ArgumentParser(description="Pre-download Bonga's models")
    p.add_argument("--asr-model", default="small",
                   choices=list(SIZES), help="whisper size (default small)")
    p.add_argument("--mt", default="nllb", choices=list(MT_MODELS),
                   help="translation backend (default nllb)")
    p.add_argument("--check", action="store_true",
                   help="only report what is already cached")
    args = p.parse_args()

    print()
    print("=" * 60)
    print("  BONGA — model download")
    print("=" * 60)

    if args.check:
        report_cache()
        print()
        return 0

    needed = SIZES.get(args.asr_model, 0.5) + MT_MODELS[args.mt][1]
    available = free_gb()
    print(f"  need ~{needed:.1f} GB, free {available:.1f} GB")
    if 0 <= available < needed * 1.3:
        print("  !! not much headroom. Free some space first.")
    print()
    check_xet()

    ok = fetch_whisper(args.asr_model)
    ok = fetch_mt(args.mt) and ok

    report_cache()
    print()
    if ok:
        print("  All models cached. Now run:")
        print(f"    python scripts\\demo_once.py --asr-model {args.asr_model} "
              f"--mt {args.mt} --loop")
    else:
        print("  Something failed above. Re-run this script — "
              "downloads resume where they stopped.")
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
