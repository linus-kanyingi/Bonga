"""Finding and choosing an input device.

Windows typically exposes the same physical microphone several times
(MME, WASAPI, DirectSound). They are not equivalent: MME has the highest
latency, WASAPI the lowest. We surface the host API so a bad pick is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


def _sd():
    """Import sounddevice lazily.

    PortAudio is a native library. Importing it at module scope means a
    machine with no audio hardware cannot even run `demo_once.py --file`,
    which is exactly the mode you want on a headless box or in CI.
    """
    try:
        import sounddevice
    except OSError as exc:
        raise RuntimeError(
            "PortAudio is not available, so the microphone cannot be used.\n"
            f"  ({exc})\n"
            "  On Windows this normally means sounddevice installed wrong:\n"
            "    pip install --force-reinstall sounddevice\n"
            "  File-based modes (--file) work without it."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "sounddevice is not installed.\n  pip install sounddevice"
        ) from exc
    return sounddevice


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    default_samplerate: float
    is_default: bool = False

    def __str__(self) -> str:
        star = "*" if self.is_default else " "
        return (
            f"{star} [{self.index:>2}] {self.name}  "
            f"({self.host_api}, {self.max_input_channels}ch, "
            f"{self.default_samplerate:.0f} Hz)"
        )


def _default_input_index() -> Optional[int]:
    sd = _sd()
    try:
        idx = sd.default.device[0]
    except Exception:
        return None
    return idx if isinstance(idx, int) and idx >= 0 else None


def list_input_devices() -> List[InputDevice]:
    """Every device that can record, newest PortAudio view."""
    sd = _sd()
    host_apis = sd.query_hostapis()
    default_idx = _default_input_index()

    devices: List[InputDevice] = []
    for i, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) < 1:
            continue
        api_index = dev.get("hostapi", 0)
        api_name = host_apis[api_index]["name"] if api_index < len(host_apis) else "?"
        devices.append(
            InputDevice(
                index=i,
                name=dev["name"].strip(),
                host_api=api_name,
                max_input_channels=int(dev["max_input_channels"]),
                default_samplerate=float(dev["default_samplerate"]),
                is_default=(i == default_idx),
            )
        )
    return devices


def default_input_device() -> Optional[InputDevice]:
    for dev in list_input_devices():
        if dev.is_default:
            return dev
    return None


def resolve_device(spec: Optional[str]) -> Optional[int]:
    """Turn a CLI --device value into a PortAudio index.

    Accepts an integer index, a case-insensitive substring of the device
    name, or None (meaning: use the system default).
    """
    if spec is None or spec == "":
        return None

    try:
        return int(spec)
    except ValueError:
        pass

    needle = spec.lower()
    matches = [d for d in list_input_devices() if needle in d.name.lower()]
    if not matches:
        raise ValueError(
            f"No input device matching {spec!r}.\n"
            f"Available:\n{format_device_table()}"
        )
    if len(matches) > 1:
        # Prefer WASAPI on Windows — lowest latency of the duplicates.
        wasapi = [d for d in matches if "wasapi" in d.host_api.lower()]
        if len(wasapi) == 1:
            return wasapi[0].index
        listing = "\n".join(str(d) for d in matches)
        raise ValueError(
            f"{spec!r} matches several devices; pass the index instead:\n{listing}"
        )
    return matches[0].index


def format_device_table() -> str:
    devices = list_input_devices()
    if not devices:
        return "  (no input devices found)"
    return "\n".join("  " + str(d) for d in devices)
