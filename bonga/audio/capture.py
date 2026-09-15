"""Pulling audio off the microphone.

Two capture modes for now:
  record_fixed()        - record exactly N seconds
  record_until_enter()  - record until the user presses Enter

Both return a 1-D float32 numpy array at cfg.sample_rate, which is exactly
what the ASR layer wants. Streaming capture with VAD arrives in Step 3.
"""

from __future__ import annotations

import math
import queue
import sys
import threading
from typing import Optional

import numpy as np

from bonga.audio.devices import _sd
from bonga.config import AudioConfig


# --- level helpers ---------------------------------------------------------

def rms(audio: np.ndarray) -> float:
    """Root-mean-square amplitude, 0.0 .. ~1.0."""
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def dbfs(audio: np.ndarray) -> float:
    """Level in dBFS. Silence is about -90; normal speech is -30 to -15."""
    r = rms(audio)
    if r <= 1e-9:
        return -90.0
    return 20.0 * math.log10(r)


def describe_level(audio: np.ndarray) -> str:
    """Plain-language verdict on whether the mic actually heard anything."""
    level = dbfs(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0

    if level < -60:
        verdict = "SILENT — the mic captured nothing. Wrong device, or muted."
    elif level < -45:
        verdict = "very quiet — move closer or raise the input level."
    elif level < -12:
        verdict = "good."
    elif peak >= 0.99:
        verdict = "CLIPPING — too loud, lower the input gain."
    else:
        verdict = "loud but usable."

    return f"{level:.1f} dBFS (peak {peak:.2f}) — {verdict}"


# --- capture ---------------------------------------------------------------

def _check_device(cfg: AudioConfig) -> None:
    """Fail early and clearly instead of deep inside PortAudio."""
    sd = _sd()
    try:
        sd.check_input_settings(
            device=cfg.device,
            channels=cfg.channels,
            samplerate=cfg.sample_rate,
            dtype="float32",
        )
    except Exception as exc:
        from bonga.audio.devices import format_device_table

        raise RuntimeError(
            f"Cannot open input device {cfg.device!r} at "
            f"{cfg.sample_rate} Hz mono.\n"
            f"  PortAudio said: {exc}\n"
            f"Available input devices:\n{format_device_table()}"
        ) from exc


def record_fixed(seconds: float, cfg: Optional[AudioConfig] = None,
                 show_meter: bool = True) -> np.ndarray:
    """Record exactly `seconds` of mono audio."""
    cfg = cfg or AudioConfig()
    sd = _sd()
    _check_device(cfg)

    frames = int(seconds * cfg.sample_rate)
    buf = sd.rec(
        frames,
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        device=cfg.device,
    )

    if show_meter:
        _countdown(seconds)
    sd.wait()

    return buf.reshape(-1).astype(np.float32, copy=False)


def record_until_enter(cfg: Optional[AudioConfig] = None,
                       max_seconds: float = 60.0,
                       on_ready=None,
                       prime_seconds: float = 0.35) -> np.ndarray:
    """Record until the user presses Enter (or max_seconds elapses).

    `on_ready` is called once the stream is genuinely capturing, and that
    ordering is the whole point. Opening a PortAudio stream takes a few
    hundred milliseconds; anything printed before it opens invites the
    speaker to start talking into a microphone that is not recording yet.

    We lost the words "Good morning" from a test clip that way — every
    model 'failed' to transcribe audio that was never captured, which for a
    while looked like a recognition problem.
    """
    cfg = cfg or AudioConfig()
    sd = _sd()
    _check_device(cfg)

    blocks: "queue.Queue[np.ndarray]" = queue.Queue()
    stop = threading.Event()

    def callback(indata, _frames, _time, status):
        if status:
            print(f"  [audio] {status}", file=sys.stderr)
        blocks.put(indata.copy())

    def wait_for_enter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    collected = []
    with sd.InputStream(
        samplerate=cfg.sample_rate,
        channels=cfg.channels,
        dtype="float32",
        blocksize=cfg.block_frames,
        device=cfg.device,
        callback=callback,
    ):
        # The stream is open but the first blocks are unreliable. Wait for
        # real audio to start flowing, THEN tell the speaker to go.
        import time as _time

        deadline = _time.perf_counter() + prime_seconds
        while _time.perf_counter() < deadline:
            _time.sleep(0.02)
        while True:
            try:
                blocks.get_nowait()      # drop the priming blocks
            except queue.Empty:
                break

        if on_ready is not None:
            on_ready()
        threading.Thread(target=wait_for_enter, daemon=True).start()

        elapsed = 0.0
        warned = False
        while not stop.is_set() and elapsed < max_seconds:
            try:
                block = blocks.get(timeout=0.1)
            except queue.Empty:
                continue
            collected.append(block)
            elapsed += len(block) / cfg.sample_rate

            if not warned and elapsed > max_seconds - 10:
                warned = True
                print(f"\n  [audio] {max_seconds:.0f}s limit in 10s — "
                      f"recording will stop on its own.", flush=True)

        if elapsed >= max_seconds:
            # Silently truncating is how you end up puzzling over a clip
            # that is exactly 60.00s long and missing its ending.
            print(f"\n  [audio] hit the {max_seconds:.0f}s limit — "
                  f"the end of what you said was NOT recorded.", flush=True)

    # Drain anything still queued.
    while True:
        try:
            collected.append(blocks.get_nowait())
        except queue.Empty:
            break

    if not collected:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(collected).reshape(-1).astype(np.float32, copy=False)


def _countdown(seconds: float) -> None:
    """Simple visible progress so the user knows recording is live."""
    import time

    total = int(math.ceil(seconds))
    for remaining in range(total, 0, -1):
        bar = "#" * (total - remaining + 1) + "." * (remaining - 1)
        print(f"\r  recording [{bar}] {remaining}s ", end="", flush=True)
        time.sleep(min(1.0, seconds))
    print("\r  recording [" + "#" * total + "] done   ", flush=True)


# --- persistence -----------------------------------------------------------

def load_audio(path: str, target_rate: int = 16_000) -> np.ndarray:
    """Read an audio file as mono float32 at `target_rate`.

    Resampling is plain linear interpolation — fine for reloading our own
    16 kHz recordings, and adequate for speech. If we ever need to ingest
    48 kHz podcast audio properly we add a real resampler here.
    """
    import soundfile as sf

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = data.mean(axis=1)                      # downmix to mono

    if rate != target_rate:
        duration = audio.size / rate
        new_length = int(round(duration * target_rate))
        audio = np.interp(
            np.linspace(0.0, duration, new_length, endpoint=False),
            np.linspace(0.0, duration, audio.size, endpoint=False),
            audio,
        ).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


def save_wav(audio: np.ndarray, path: str,
             sample_rate: int = 16_000) -> str:
    """Write a 16-bit PCM wav. Keeping clips around makes debugging sane."""
    import os

    import soundfile as sf

    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)

    sf.write(path, audio, sample_rate, subtype="PCM_16")
    return os.path.abspath(path)
