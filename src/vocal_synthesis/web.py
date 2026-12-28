"""The web demo's backend: one piece of text -> everything the page shows.

build_response runs the whole pipeline and keeps each stage's output, so
visitors can see how text becomes sound:
  1. normalization:  "Dr. Smith paid $5." -> doctor smith paid five dollars .
  2. tagging and pronunciation: each word's POS tag, its ARPAbet and where
     that came from (CMUdict, CMUdict picked by tag, or the letter to ARPAbet HMM)
  3. prosody:        each phoneme's timing, as the synthesizer will say it
  4. sound:          the WAV, plus a spectrogram to draw

api/speak.py serves it over HTTP; this module has no web code of its own, so
it can be tested like the rest of the pipeline.
"""

import base64

import numpy as np

from . import text_normalization as tn
from .arpabet_to_sound.audio import wav_bytes
from .arpabet_to_sound.parameters import build_tracks
from .arpabet_to_sound.prosody import assign_prosody
from .arpabet_to_sound.synthesizer import SAMPLE_RATE, synthesize_tracks
from .pipeline import pronounce_sentence, split_sentences, to_arpabet

# Longest text accepted, in characters: about 30 seconds of speech. Keeps each request quick and the
# response (the WAV is sent inline) well under Vercel's 4.5 MB limit.
MAX_TEXT_LENGTH = 400

# Spectrogram: 25 ms windows every 10 ms, the usual settings for speech. 512-point FFTs give 257 frequency
# bins from 0 to 8 kHz; pairs are averaged down to SPECTROGRAM_BINS to halve the size.
WINDOW_MS = 25
HOP_MS = 10
FFT_SIZE = 512
SPECTROGRAM_BINS = 128
# Levels more than this far below the loudest are drawn as silence.
DB_RANGE = 70


class TextError(ValueError):
    """The text can't be spoken (empty, too long, or nothing to say); the message is for the visitor."""


def spectrogram(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Samples -> loudness by time and frequency, shape (frames, SPECTROGRAM_BINS),
    as 0-255 (0 is DB_RANGE below the loudest point, 255 the loudest).

    Each row is one HOP_MS step; each column a band of frequencies, from 0 Hz
    up to sample_rate / 2. Formants show up as bright horizontal bands.
    """
    window = round(WINDOW_MS / 1000 * sample_rate)
    hop = round(HOP_MS / 1000 * sample_rate)
    if len(samples) < window:
        samples = np.pad(samples, (0, window - len(samples)))
    n_frames = 1 + (len(samples) - window) // hop
    frames = np.stack([samples[i * hop : i * hop + window] for i in range(n_frames)])
    power = np.abs(np.fft.rfft(frames * np.hanning(window), FFT_SIZE)) ** 2
    power = power[:, : 2 * SPECTROGRAM_BINS].reshape(n_frames, SPECTROGRAM_BINS, 2).mean(axis=2)
    db = 10 * np.log10(power + 1e-12)
    db = np.clip(db - db.max() + DB_RANGE, 0, DB_RANGE)
    return np.round(db / DB_RANGE * 255).astype(np.uint8)


def build_response(text: str, max_length: int | None = MAX_TEXT_LENGTH) -> dict:
    """Text -> a JSON-ready dict with every stage of the pipeline (see the
    module docstring). Raises TextError for text that can't be spoken.

    max_length is the longest text accepted, or None for no limit (the desktop
    app, where there's no response size limit or hosting bill to protect).
    """
    text = text.strip()
    if not text:
        raise TextError("Type something to say.")
    if max_length is not None and len(text) > max_length:
        raise TextError(f"Please keep it under {max_length} characters.")

    normalized = tn.normalize_as_list(text)
    pronounced = [item for sentence in split_sentences(normalized) for item in pronounce_sentence(sentence)]
    if all(isinstance(item, str) for item in pronounced):
        raise TextError("There are no words to say in that.")
    arpabet = to_arpabet(pronounced)

    segments = assign_prosody(arpabet)
    samples = synthesize_tracks(build_tracks(segments))

    timings = []
    elapsed = 0.0
    for segment in segments:
        timings.append({
            "phoneme": segment.phoneme,  # "" for a pause
            "stress": segment.stress,
            "start_ms": round(elapsed, 1),
            "end_ms": round(elapsed + segment.duration_ms, 1),
        })
        elapsed += segment.duration_ms

    image = spectrogram(samples)
    return {
        "text": text,
        "normalized": normalized,
        "words": [
            {"punctuation": item}
            if isinstance(item, str)
            else {"word": item.word, "tag": item.tag, "phonemes": item.phonemes, "source": item.source}
            for item in pronounced
        ],
        "arpabet": arpabet,
        "segments": timings,
        "sample_rate": SAMPLE_RATE,
        "duration_ms": round(len(samples) / SAMPLE_RATE * 1000, 1),
        "wav_base64": base64.b64encode(wav_bytes(samples)).decode("ascii"),
        "spectrogram": {
            "frames": image.shape[0],
            "bins": image.shape[1],
            "hop_ms": HOP_MS,
            "max_hz": SAMPLE_RATE / 2,
            "data_base64": base64.b64encode(image.tobytes()).decode("ascii"),
        },
    }
