"""
Tests for arpabet_to_sound.

Run with: python -m pytest tests/test_arpabet_to_sound.py -v
(from the project root; pyproject.toml puts src/ on the import path)

Signal tests check measurable properties (where the energy is, how often pulses
repeat) since there's no "correct" waveform to compare against.
"""

import io
import wave

import numpy as np
import pytest

from vocal_synthesis.arpabet_to_sound.audio import wav_bytes
from vocal_synthesis.arpabet_to_sound.phoneme_targets import VOWEL_FORMANTS
from vocal_synthesis.arpabet_to_sound.synthesizer import (
    SAMPLE_RATE,
    glottal_source,
    resonator,
    synthesize_vowel,
)


def peak_frequency(signal, sample_rate=SAMPLE_RATE):
    spectrum = np.abs(np.fft.rfft(signal))
    return np.fft.rfftfreq(len(signal), 1 / sample_rate)[np.argmax(spectrum)]


# --- glottal source ---


@pytest.mark.parametrize("f0", [100.0, 120.0, 200.0])
def test_source_repeats_at_f0(f0):
    source = glottal_source(f0, SAMPLE_RATE)  # 1 second
    pulse_starts = np.flatnonzero((source[1:] > 0) & (source[:-1] <= 0))
    assert len(pulse_starts) == pytest.approx(f0, abs=1)


def test_source_accepts_pitch_contour():
    contour = np.linspace(100, 200, SAMPLE_RATE)
    assert glottal_source(contour, SAMPLE_RATE).shape == (SAMPLE_RATE,)


# --- resonator ---


@pytest.mark.parametrize("frequency", [500.0, 1500.0, 2500.0])
def test_resonator_peaks_at_its_frequency(frequency):
    impulse = np.zeros(SAMPLE_RATE)
    impulse[0] = 1.0
    response = resonator(impulse, frequency, bandwidth=50)
    assert peak_frequency(response) == pytest.approx(frequency, abs=10)


def test_resonator_constant_arrays_match_scalars():
    source = glottal_source(120.0, SAMPLE_RATE // 4)
    n = len(source)
    scalar = resonator(source, 768, 60)
    arrays = resonator(source, np.full(n, 768.0), np.full(n, 60.0))
    np.testing.assert_allclose(arrays, scalar)


def test_resonator_follows_a_frequency_glide():
    # White noise has energy at every frequency, so the output's peak shows where the resonator is.
    noise = np.random.default_rng(0).standard_normal(SAMPLE_RATE)
    glide = np.linspace(800, 2000, SAMPLE_RATE)
    out = resonator(noise, glide, bandwidth=50)
    quarter = SAMPLE_RATE // 4
    assert peak_frequency(out[:quarter]) == pytest.approx(950, abs=200)
    assert peak_frequency(out[-quarter:]) == pytest.approx(1850, abs=200)


def test_resonator_passes_dc_at_unity_gain():
    steady = resonator(np.ones(SAMPLE_RATE), 1000, 100)
    assert steady[-1] == pytest.approx(1.0)


# --- vowels ---


@pytest.mark.parametrize("phoneme", sorted(VOWEL_FORMANTS))
def test_vowel_is_normalized_and_starts_silent(phoneme):
    samples = synthesize_vowel(phoneme, duration=0.5)
    assert len(samples) == SAMPLE_RATE // 2
    assert np.max(np.abs(samples)) == pytest.approx(0.9)
    assert samples[0] == 0.0 and samples[-1] == 0.0  # faded in and out


def test_unknown_vowel_raises():
    with pytest.raises(ValueError):
        synthesize_vowel("ZZ")


# --- audio ---


def test_wav_round_trip():
    samples = np.sin(np.linspace(0, 100, 1600)) * 0.5
    with wave.open(io.BytesIO(wav_bytes(samples)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == len(samples)
