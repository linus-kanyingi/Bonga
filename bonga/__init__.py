"""Bonga — real-time multilingual speech-to-speech translation.

Package layout (modular by design):

    bonga.config    shared configuration + language table
    bonga.audio     microphone capture and device selection
    bonga.asr       speech recognition backends (pluggable)
    bonga.mt        machine translation backends (pluggable)
    bonga.pipeline  wiring, added in Step 1
"""

__version__ = "0.1.0"
