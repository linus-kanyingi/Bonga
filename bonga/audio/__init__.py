"""Microphone capture and audio device handling."""

from bonga.audio.devices import (
    InputDevice,
    list_input_devices,
    default_input_device,
    resolve_device,
    format_device_table,
)
from bonga.audio.capture import (
    record_fixed,
    record_until_enter,
    load_audio,
    save_wav,
    rms,
    dbfs,
    describe_level,
)

__all__ = [
    "InputDevice",
    "list_input_devices",
    "default_input_device",
    "resolve_device",
    "format_device_table",
    "record_fixed",
    "record_until_enter",
    "load_audio",
    "save_wav",
    "rms",
    "dbfs",
    "describe_level",
]
