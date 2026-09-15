"""Bonga — convert a fine-tuned Whisper model for CPU use.

faster-whisper runs CTranslate2 models, not raw Hugging Face ones. Community
Swahili fine-tunes are published in HF format, so they need converting once
before we can use them.

    # see the candidates
    python scripts\\convert_model.py --list

    # convert one
    python scripts\\convert_model.py PaschalK/whisper-swahili-small

    # then use it exactly like a built-in size
    python scripts\\demo_once.py --asr-model models\\whisper-swahili-small-ct2
    python scripts\\compare_models.py --models small,models\\whisper-swahili-small-ct2 --source sw

Why this matters here: on this CPU, model SIZE is capped by speed — medium
already runs slower than real time. A fine-tuned `small` keeps small's speed
and changes only the weights, which is the one lever that buys Swahili
accuracy without costing latency.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

# Community Swahili / multilingual-African Whisper fine-tunes.
# Sizes are what governs speed — prefer `small` on a CPU.
CANDIDATES = [
    ("Mollel/ASR-Swahili-Small", "small",
     "Swahili fine-tune at small size — same speed as your current model"),
    ("PaschalK/whisper-swahili-small", "small",
     "Swahili fine-tune at small size — same speed as your current model"),
    ("Sunbird/asr-whisper-51-african-languages", "?",
     "51 African languages, from Sunbird AI"),
    ("Zelyanoth/whisper-large-v3-turbo-swahili", "large-turbo",
     "Swahili turbo fine-tune. Fast DECODER, but a large ENCODER — "
     "likely still too slow on CPU. Test before trusting."),
    ("microsoft/paza-whisper-large-v3-turbo", "large-turbo",
     "Microsoft, African languages. Same encoder caveat."),
]


def list_candidates() -> int:
    print("\n  Swahili / African-language Whisper fine-tunes to try:\n")
    for repo, size, note in CANDIDATES:
        print(f"    {repo}")
        print(f"      size: {size}")
        print(f"      {note}\n")
    print("  On a CPU, start with a `small`-sized one. Bigger encoders are")
    print("  what made `medium` run slower than real time for you, and a")
    print("  fine-tune does not change that arithmetic.\n")
    print("  These are community models — quality varies and is unverified.")
    print("  Convert, measure with compare_models.py, keep what wins.\n")
    return 0


def default_output(repo: str) -> str:
    return os.path.join("models", repo.split("/")[-1] + "-ct2")


def convert(repo: str, outdir: str, quantization: str, force: bool) -> int:
    if os.path.exists(outdir):
        if not force:
            print(f"\n  {outdir} already exists. Use --force to overwrite,")
            print(f"  or just use it:\n")
            print(f"    python scripts\\demo_once.py --asr-model {outdir}\n")
            return 0
        shutil.rmtree(outdir)

    if shutil.which("ct2-transformers-converter") is None:
        print("\n  ct2-transformers-converter not found.")
        print("  It ships with ctranslate2, which faster-whisper installs:")
        print("    pip install --upgrade ctranslate2 transformers\n")
        return 1

    os.makedirs(os.path.dirname(outdir) or ".", exist_ok=True)

    base = [
        "ct2-transformers-converter",
        "--model", repo,
        "--output_dir", outdir,
        "--quantization", quantization,
    ]
    # Whisper needs its tokenizer and feature-extractor config copied in.
    # Not every repo ships tokenizer.json, so fall back if the copy fails.
    attempts = [
        base + ["--copy_files", "tokenizer.json", "preprocessor_config.json"],
        base + ["--copy_files", "preprocessor_config.json"],
        base,
    ]

    for i, cmd in enumerate(attempts, start=1):
        print(f"\n  attempt {i}: {' '.join(cmd)}\n")
        result = subprocess.run(cmd)
        if result.returncode == 0:
            break
        if os.path.exists(outdir):
            shutil.rmtree(outdir)
        if i == len(attempts):
            print("\n  Conversion failed. Common causes:")
            print("    - the repo is not a Whisper model")
            print("    - it is gated and needs `huggingface-cli login`")
            print("    - not enough disk space\n")
            return 1

    size_gb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, files in os.walk(outdir) for f in files
    ) / (1024 ** 3)

    print(f"\n  converted -> {outdir}  ({size_gb:.2f} GB)\n")
    print("  Register it so the rest of Bonga uses it for that language:")
    print(f"    python scripts\\languages.py --register <lang> {outdir}\n")
    print("  Measure it against the stock model before trusting it:\n")
    print(f"    python scripts\\compare_models.py --models small,{outdir} \\")
    print("        --source sw --only-referenced\n")
    print("  A fine-tune is only better if it wins on YOUR voice and YOUR")
    print("  microphone. Community benchmarks are not evidence about that.\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        description="Convert a Hugging Face Whisper model for faster-whisper")
    p.add_argument("repo", nargs="?",
                   help="Hugging Face repo id, e.g. PaschalK/whisper-swahili-small")
    p.add_argument("--out", default=None, help="output directory")
    p.add_argument("--quantization", default="int8",
                   choices=["int8", "int8_float16", "float16", "float32"],
                   help="int8 is the fast CPU path (default)")
    p.add_argument("--list", action="store_true",
                   help="list candidate Swahili fine-tunes and exit")
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing conversion")
    args = p.parse_args()

    if args.list or not args.repo:
        return list_candidates()

    outdir = args.out or default_output(args.repo)

    print()
    print("=" * 64)
    print("  BONGA — model conversion")
    print("=" * 64)
    print(f"  from   {args.repo}")
    print(f"  to     {outdir}")
    print(f"  quant  {args.quantization}")

    return convert(args.repo, outdir, args.quantization, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
