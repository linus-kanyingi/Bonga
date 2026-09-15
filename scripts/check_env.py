"""Bonga Step 0 — environment check.

Run this FIRST, before installing anything heavy, and again after installing.
It only uses the standard library for the parts that matter, so it will run
even in a completely bare environment.

    python scripts/check_env.py

Paste the whole output back into the chat.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import platform
import sys

LINE = "-" * 66

# name -> (why we need it, which step needs it)
PACKAGES = [
    ("numpy",           "array maths everywhere",              0),
    ("sounddevice",     "microphone capture",                  0),
    ("soundfile",       "saving wav files",                    0),
    ("faster_whisper",  "speech recognition",                  1),
    ("ctranslate2",     "CPU inference engine for whisper",    1),
    ("torch",           "runs the translation model",          1),
    ("transformers",    "loads NLLB / Opus-MT",                1),
    ("sentencepiece",   "tokenizer for NLLB",                  1),
]


def header(title: str) -> None:
    print()
    print(LINE)
    print(title)
    print(LINE)


def total_ram_gb() -> str:
    """Total physical RAM, without requiring psutil."""
    try:
        if sys.platform == "win32":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total = stat.ullTotalPhys / (1024 ** 3)
            avail = stat.ullAvailPhys / (1024 ** 3)
            return f"{total:.1f} GB total, {avail:.1f} GB free"
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return f"{total / (1024 ** 3):.1f} GB total"
    except Exception:
        return "unknown"


def check_system() -> None:
    header("SYSTEM")
    print(f"  python        : {platform.python_version()} ({platform.architecture()[0]})")
    print(f"  executable    : {sys.executable}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"  virtualenv    : {'YES' if in_venv else 'NO  <-- you want a venv'}")
    print(f"  os            : {platform.system()} {platform.release()}")
    print(f"  machine       : {platform.machine()}")
    print(f"  cpu cores     : {os.cpu_count()}")
    print(f"  ram           : {total_ram_gb()}")

    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 9):
        print("\n  !! Python 3.9+ required. Please upgrade.")
    elif (major, minor) >= (3, 14):
        print("\n  !! Python 3.14 is very new; torch wheels may not exist yet.")
        print("     If install fails, use Python 3.11 or 3.12.")


def check_packages() -> list:
    header("PACKAGES")
    missing = []
    for name, why, step in PACKAGES:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, "__version__", "?")
            print(f"  [ok]      {name:<16} {version:<12} {why}")
        except ImportError:
            print(f"  [MISSING] {name:<16} {'':<12} {why}  (needed for step {step})")
            missing.append((name, step))
        except Exception as exc:  # a broken install is worse than a missing one
            print(f"  [BROKEN]  {name:<16} {'':<12} {type(exc).__name__}: {exc}")
            missing.append((name, step))
    return missing


def check_torch() -> None:
    try:
        import torch
    except Exception:
        return
    header("TORCH")
    print(f"  version       : {torch.__version__}")
    print(f"  cuda available: {torch.cuda.is_available()}")
    print(f"  threads       : {torch.get_num_threads()}")


def check_audio() -> None:
    header("AUDIO INPUT DEVICES")
    try:
        import sounddevice as sd
    except Exception as exc:
        print(f"  cannot check — sounddevice not importable ({exc})")
        return

    try:
        host_apis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception as exc:
        print(f"  PortAudio error: {exc}")
        return

    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None

    found = False
    for i, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) < 1:
            continue
        found = True
        api = host_apis[dev["hostapi"]]["name"]
        star = "*" if i == default_in else " "
        print(
            f"  {star}[{i:>2}] {dev['name'][:38]:<38} "
            f"{api:<12} {dev['max_input_channels']}ch "
            f"{dev['default_samplerate']:.0f}Hz"
        )
    if not found:
        print("  !! No input devices found. Is a microphone connected and enabled?")
    else:
        print("\n  (* = system default. Note the index of the mic you want to use.)")

    # Can we actually open it at Bonga's settings?
    print()
    try:
        sd.check_input_settings(channels=1, samplerate=16000, dtype="float32")
        print("  16 kHz mono float32 on the default device: OK")
    except Exception as exc:
        print(f"  !! Default device will not open at 16 kHz mono: {exc}")
        print("     Try another device index with scripts/record_test.py --device N")


def check_disk() -> None:
    header("DISK")
    import shutil

    cache = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    try:
        usage = shutil.disk_usage(os.path.expanduser("~"))
        print(f"  free on home  : {usage.free / (1024 ** 3):.1f} GB")
    except Exception:
        print("  free on home  : unknown")
    print(f"  model cache   : {cache}")
    print("  Step 1 downloads roughly 3.5 GB of models (whisper-small + NLLB-600M).")


def main() -> int:
    print()
    print("=" * 66)
    print("  BONGA — environment check")
    print("=" * 66)

    check_system()
    missing = check_packages()
    check_torch()
    check_audio()
    check_disk()

    header("VERDICT")
    step0 = [n for n, s in missing if s == 0]
    step1 = [n for n, s in missing if s == 1]

    if not step0 and not step1:
        print("  Everything is installed. Ready for Step 1.")
    else:
        if step0:
            print(f"  Step 0 blocked. Install: {' '.join(step0)}")
            print("    pip install numpy sounddevice soundfile")
        else:
            print("  Step 0 dependencies are satisfied — you can run record_test.py.")
        if step1:
            print(f"\n  Step 1 still needs: {' '.join(step1)}")
            print("    See README.md for the torch install command.")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
