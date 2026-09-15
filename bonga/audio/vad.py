"""Deciding when someone started and stopped talking.

Why utterances and not fixed chunks: Whisper always encodes a 30-second
window, whatever you feed it. A 2-second chunk costs almost exactly what a
20-second one costs — we measured 4.6s clips at 0.53x and 25s clips at
0.14x on the same model. So cutting speech into small pieces for "low
latency" would multiply the cost per second of audio and fall behind
immediately. The efficient unit is a whole utterance.

That makes Bonga a consecutive interpreter rather than a simultaneous one:
you speak, you pause, the translation appears. The pause is what tells us
you finished, and it is also what makes the work affordable.

Two details that matter more than the algorithm:

* **Pre-roll.** Speech is detected a moment after it starts, so the trigger
  always arrives late. We keep a rolling buffer of the audio just before
  the trigger and prepend it, otherwise every utterance loses its first
  syllable. (We already lost the words "Good morning" to a variant of this
  bug at the recording layer — worth not repeating.)

* **An adaptive noise floor.** A fixed threshold works in one room and
  fails in the next. This tracks the quiet level continuously and calls
  speech relative to it.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class VADConfig:
    frame_ms: int = 30
    #: Speech must persist this long before an utterance starts. Rejects
    #: keyboard clicks and door slams.
    start_ms: int = 150
    #: Silence this long ends it. Too short and you chop people off
    #: mid-sentence; too long and they wait. 700ms is about a comma.
    end_ms: int = 700
    #: Audio kept from BEFORE the trigger, so onsets survive.
    preroll_ms: int = 300
    #: Hard cut. Whisper's window is 30s; going past it doubles the cost
    #: of the whole utterance, so we finish before reaching it.
    max_utterance_s: float = 22.0
    #: Shorter than this is a cough, not a sentence.
    min_utterance_s: float = 0.4
    #: Speech is this many times louder than the tracked noise floor.
    energy_ratio: float = 3.5
    #: Absolute floor so a silent room does not make noise look like speech.
    absolute_floor: float = 0.004
    #: How fast the noise floor adapts. Low = slow and stable.
    noise_adapt: float = 0.05


@dataclass
class Utterance:
    audio: np.ndarray
    seconds: float
    peak: float
    truncated: bool = False     # hit max_utterance_s rather than a pause


def frame_rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


class UtteranceDetector:
    """Feed it frames, it hands back complete utterances.

    Deliberately stateful and simple: one method in, optional utterance out.
    That keeps the streaming loop readable and makes this testable without
    a microphone.
    """

    def __init__(self, config: Optional[VADConfig] = None,
                 sample_rate: int = 16_000):
        self.config = config or VADConfig()
        self.sample_rate = sample_rate

        self.frame_samples = int(sample_rate * self.config.frame_ms / 1000)
        self._start_frames = max(1, self.config.start_ms // self.config.frame_ms)
        self._end_frames = max(1, self.config.end_ms // self.config.frame_ms)
        self._preroll_frames = max(1, self.config.preroll_ms // self.config.frame_ms)
        self._max_frames = int(self.config.max_utterance_s * 1000
                               / self.config.frame_ms)

        self._preroll: deque = deque(maxlen=self._preroll_frames)
        self._collected: List[np.ndarray] = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._speech_frames = 0      # actual speech, not pre-roll or pauses

        # Start pessimistic; the floor drops quickly once we hear the room.
        self.noise_floor = self.config.absolute_floor
        self._calibrated = False

    # --- state ------------------------------------------------------------

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def current_seconds(self) -> float:
        return sum(f.size for f in self._collected) / self.sample_rate

    def current_audio(self) -> Optional[np.ndarray]:
        """Everything captured in the utterance so far.

        Used for live captions: a provisional decode of a sentence still
        being spoken. Returns a copy, because the caller hands it to a
        model on another thread while this one keeps appending.
        """
        if not self._speaking or not self._collected:
            return None
        return np.concatenate(list(self._collected)).astype(np.float32,
                                                            copy=False)

    @property
    def threshold(self) -> float:
        return max(self.config.absolute_floor,
                   self.noise_floor * self.config.energy_ratio)

    def level_db(self, frame: np.ndarray) -> float:
        rms = frame_rms(frame)
        return 20.0 * math.log10(rms) if rms > 1e-9 else -90.0

    # --- the loop ---------------------------------------------------------

    def feed(self, frame: np.ndarray) -> Optional[Utterance]:
        """Feed one frame. Returns an Utterance when one has just finished."""
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        rms = frame_rms(frame)
        is_speech = rms > self.threshold

        # Track the quiet level from non-speech frames only, or the floor
        # creeps upward during long speech and we go deaf mid-sentence.
        if not is_speech:
            rate = 0.25 if not self._calibrated else self.config.noise_adapt
            self.noise_floor = (1 - rate) * self.noise_floor + rate * rms
            self._calibrated = True

        if not self._speaking:
            self._preroll.append(frame)
            if is_speech:
                self._speech_run += 1
                if self._speech_run >= self._start_frames:
                    self._begin()
            else:
                self._speech_run = 0
            return None

        self._collected.append(frame)

        if is_speech:
            self._silence_run = 0
            self._speech_frames += 1
        else:
            self._silence_run += 1
            if self._silence_run >= self._end_frames:
                return self._finish(truncated=False)

        if len(self._collected) >= self._max_frames:
            return self._finish(truncated=True)

        return None

    def flush(self) -> Optional[Utterance]:
        """End any utterance in progress — for Ctrl+C or end of stream."""
        if self._speaking:
            return self._finish(truncated=False)
        return None

    # --- internals --------------------------------------------------------

    def _begin(self) -> None:
        self._speaking = True
        self._silence_run = 0
        self._speech_frames = self._speech_run   # the frames that triggered us
        self._speech_run = 0
        # Prepend the pre-roll so the first syllable is not clipped.
        self._collected = list(self._preroll)
        self._preroll.clear()

    def _finish(self, truncated: bool) -> Optional[Utterance]:
        frames = self._collected
        trailing = self._silence_run
        speech_frames = self._speech_frames

        self._collected = []
        self._speaking = False
        self._silence_run = 0
        self._speech_run = 0
        self._speech_frames = 0
        self._preroll.clear()

        if not frames:
            return None

        # Judge length by SPEECH, not by everything captured. The buffer
        # also holds pre-roll and the trailing pause that told us the
        # utterance ended — counting those made a 0.15s cough look like a
        # 1.1s sentence and sent it to the recogniser.
        speech_seconds = (speech_frames * self.frame_samples) / self.sample_rate
        if speech_seconds < self.config.min_utterance_s:
            return None      # a cough, a chair, a click

        # Drop most of the trailing silence. Whisper would happily decode
        # it, and hallucinates words out of near-silence given the chance.
        if not truncated and trailing > 1:
            keep = max(1, len(frames) - trailing + 2)
            frames = frames[:keep]

        audio = np.concatenate(frames).astype(np.float32, copy=False)

        return Utterance(
            audio=audio,
            seconds=audio.size / self.sample_rate,
            peak=float(np.max(np.abs(audio))) if audio.size else 0.0,
            truncated=truncated,
        )


def frames_from_blocks(blocks, frame_samples: int):
    """Re-chunk arbitrary audio blocks into fixed-size VAD frames.

    The microphone hands us whatever block size PortAudio feels like; the
    detector needs a steady frame size. This bridges the two without
    dropping the remainder between blocks.
    """
    carry = np.zeros(0, dtype=np.float32)
    for block in blocks:
        data = np.asarray(block, dtype=np.float32).reshape(-1)
        carry = np.concatenate([carry, data]) if carry.size else data
        while carry.size >= frame_samples:
            yield carry[:frame_samples]
            carry = carry[frame_samples:]
