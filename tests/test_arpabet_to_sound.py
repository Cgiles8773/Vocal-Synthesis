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
from vocal_synthesis.arpabet_to_sound.parameters import (
    DEFAULT_F0,
    build_tracks,
    flatten,
    formant_keyframes,
    formant_targets,
    interpolate,
    pitch_keyframes,
    segment_bounds,
    voicing_keyframes,
)
from vocal_synthesis.arpabet_to_sound.phoneme_targets import (
    DIPHTHONG_ENDPOINTS,
    VOWEL_FORMANTS,
)
from vocal_synthesis.arpabet_to_sound.prosody import Segment
from vocal_synthesis.arpabet_to_sound.synthesizer import (
    SAMPLE_RATE,
    glottal_source,
    resonator,
    synthesize_tracks,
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


# --- parameter tracks ---

AA_F = [f for f, _ in VOWEL_FORMANTS["AA"]]
IY_F = [f for f, _ in VOWEL_FORMANTS["IY"]]


def ms(n):
    """Milliseconds -> samples."""
    return n * SAMPLE_RATE // 1000


def test_segment_bounds_are_back_to_back_from_zero():
    bounds = segment_bounds([Segment("AA", 200), Segment("", 50), Segment("IY", 100)])
    assert bounds == [(0, ms(200)), (ms(200), ms(250)), (ms(250), ms(350))]


def test_segment_bounds_round_from_the_running_total():
    # 0.1 ms is 1.6 samples. Rounding each separately gives 2 + 2 + 2 = 6; the true total is 4.8 -> 5.
    assert segment_bounds([Segment("AA", 0.1)] * 3)[-1][1] == 5


def test_flatten_puts_frequencies_before_bandwidths():
    assert flatten([(768, 60), (1333, 90), (2522, 150)]) == [768, 1333, 2522, 60, 90, 150]


def test_formant_targets():
    assert formant_targets("") is None
    assert formant_targets("AA") == (VOWEL_FORMANTS["AA"], VOWEL_FORMANTS["AA"])
    for diphthong, (first, last) in DIPHTHONG_ENDPOINTS.items():
        assert formant_targets(diphthong) == (VOWEL_FORMANTS[first], VOWEL_FORMANTS[last])
    with pytest.raises(ValueError):
        formant_targets("ZZ")


def test_diphthong_endpoints_are_known_vowels():
    for first, last in DIPHTHONG_ENDPOINTS.values():
        assert first in VOWEL_FORMANTS and last in VOWEL_FORMANTS


def test_formant_keyframes_worked_example():
    # The example from formant_keyframes' docstring.
    segments = [Segment("AA", 200), Segment("IY", 200)]
    keyframes = formant_keyframes(segments, segment_bounds(segments))
    assert [position for position, _ in keyframes] == [320, 2880, 3520, 6080]
    assert [values[:3] for _, values in keyframes] == [AA_F, AA_F, IY_F, IY_F]


def test_formant_keyframes_skip_pauses():
    segments = [Segment("AA", 200), Segment("", 100), Segment("IY", 200)]
    assert len(formant_keyframes(segments, segment_bounds(segments))) == 4


def test_formant_keyframes_stay_inside_short_segments():
    # 20 ms is shorter than the 40 ms transition, so both keyframes clamp to the middle.
    segments = [Segment("AA", 20)]
    positions = [p for p, _ in formant_keyframes(segments, segment_bounds(segments))]
    assert positions == [ms(10), ms(10)]


def test_voicing_keyframes_are_zero_in_pauses_and_one_elsewhere():
    segments = [Segment("AA", 100), Segment("", 100)]
    levels = [level for _, level in voicing_keyframes(segments, segment_bounds(segments))]
    assert levels == [1.0, 1.0, 0.0, 0.0]


def test_pitch_keyframes_convert_ms_to_absolute_samples():
    segments = [Segment("AA", 100, [(50, 130.0)]), Segment("IY", 100, [(50, 110.0)])]
    assert pitch_keyframes(segments, segment_bounds(segments)) == [(ms(50), 130.0), (ms(150), 110.0)]


def test_pitch_keyframes_default_without_targets():
    segments = [Segment("AA", 100)]
    assert pitch_keyframes(segments, segment_bounds(segments)) == [(0, DEFAULT_F0)]


def test_interpolate_holds_outside_and_is_linear_between():
    track = interpolate([(10, [0.0, 100.0]), (20, [10.0, 200.0])], 30)
    assert track.shape == (30, 2)
    assert list(track[0]) == [0.0, 100.0]  # held before the first keyframe
    assert list(track[15]) == [5.0, 150.0]  # halfway
    assert list(track[29]) == [10.0, 200.0]  # held after the last


def test_build_tracks_shapes():
    tracks = build_tracks([Segment("AA", 200), Segment("IY", 200)])
    n = ms(400)
    assert tracks.f0.shape == tracks.voicing_amplitude.shape == (n,)
    assert tracks.formant_frequencies.shape == tracks.formant_bandwidths.shape == (n, 3)


def test_build_tracks_holds_targets_and_glides_across_the_boundary():
    tracks = build_tracks([Segment("AA", 200), Segment("IY", 200)])
    f = tracks.formant_frequencies
    np.testing.assert_allclose(f[ms(100)], AA_F)  # middle of AA
    np.testing.assert_allclose(f[ms(300)], IY_F)  # middle of IY
    np.testing.assert_allclose(f[ms(200)], (np.array(AA_F) + IY_F) / 2)  # boundary: halfway
    assert np.all(np.diff(f[:, 0]) <= 0)  # F1 only ever falls from AA's 768 to IY's 342


def test_build_tracks_diphthong_glides_within_one_segment():
    f1 = build_tracks([Segment("AY", 300)]).formant_frequencies[:, 0]
    assert f1[0] == AA_F[0] and f1[-1] == IY_F[0]


def test_build_tracks_silences_pauses():
    tracks = build_tracks([Segment("AA", 200), Segment("", 200), Segment("IY", 200)])
    assert tracks.voicing_amplitude[ms(100)] == 1.0
    assert tracks.voicing_amplitude[ms(300)] == 0.0
    assert tracks.voicing_amplitude[ms(500)] == 1.0
    assert np.all(tracks.f0 == DEFAULT_F0)


def test_build_tracks_handles_only_pauses_and_nothing():
    tracks = build_tracks([Segment("", 300)])
    assert np.all(tracks.voicing_amplitude == 0.0)
    assert np.all(np.isfinite(tracks.formant_frequencies))
    assert len(build_tracks([]).f0) == 0


# --- synthesis from tracks ---


def test_synthesize_tracks_length_and_level():
    samples = synthesize_tracks(build_tracks([Segment("AA", 200), Segment("IY", 200)]))
    assert len(samples) == ms(400)
    assert np.max(np.abs(samples)) == pytest.approx(0.9)
    assert samples[0] == 0.0 and samples[-1] == 0.0


def test_synthesize_tracks_is_silent_in_pauses():
    samples = synthesize_tracks(build_tracks([Segment("AA", 200), Segment("", 300), Segment("IY", 200)]))
    # The resonators ring briefly after voicing stops, so check well inside the pause.
    assert np.max(np.abs(samples[ms(300) : ms(400)])) < 1e-3


def test_synthesize_tracks_follows_a_diphthong():
    # A voiced vowel's strongest harmonic sits near F1: AY should start near AA's (768) and end near IY's (342).
    samples = synthesize_tracks(build_tracks([Segment("AY", 400)]))
    assert peak_frequency(samples[ms(20) : ms(120)]) == pytest.approx(AA_F[0], abs=130)
    assert peak_frequency(samples[ms(280) : ms(380)]) == pytest.approx(IY_F[0], abs=130)


def test_synthesize_tracks_handles_only_pauses_and_nothing():
    assert np.all(synthesize_tracks(build_tracks([Segment("", 300)])) == 0.0)
    assert len(synthesize_tracks(build_tracks([]))) == 0


# --- audio ---


def test_wav_round_trip():
    samples = np.sin(np.linspace(0, 100, 1600)) * 0.5
    with wave.open(io.BytesIO(wav_bytes(samples)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == len(samples)
