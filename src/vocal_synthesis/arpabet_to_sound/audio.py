"""Turning float samples into something you can hear: WAV files and playback."""

import io
import wave
from pathlib import Path

import numpy as np

from .synthesizer import SAMPLE_RATE


def to_pcm16(samples: np.ndarray) -> bytes:
    """Floats in [-1, 1] -> 16 bit signed integers, the format WAV files store.
    Anything outside the range is clipped (and will sound distorted)."""
    return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def wav_bytes(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)  # mono
        wav.setsampwidth(2)  # 16 bit
        wav.setframerate(sample_rate)
        wav.writeframes(to_pcm16(samples))
    return buffer.getvalue()


def write_wav(
    path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE
) -> None:
    Path(path).write_bytes(wav_bytes(samples, sample_rate))


def play(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Play through the default output device and wait until it finishes.
    Windows only: winsound is in the standard library there. For other
    platforms, `sounddevice.play(samples, sample_rate)` is the usual choice."""
    import winsound

    winsound.PlaySound(wav_bytes(samples, sample_rate), winsound.SND_MEMORY)
