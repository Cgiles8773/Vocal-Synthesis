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

from vocal_synthesis.arpabet_to_sound.arpabet_to_sound import arpabet_to_sound
from vocal_synthesis.arpabet_to_sound.audio import (
    PLAYBACK_LEAD_SECONDS,
    PLAYBACK_TAIL_SECONDS,
    play,
    wav_bytes,
    write_wav,
)
from vocal_synthesis.arpabet_to_sound.parameters import (
    CONSONANT_VOICING,
    DEFAULT_F0,
    STOP_ASPIRATION_LEVEL,
    aspiration_keyframes,
    borrowed_targets,
    build_tracks,
    flatten,
    formant_keyframes,
    formant_targets,
    frication_keyframes,
    interpolate,
    nasal_zero_keyframes,
    noise_keyframes,
    pitch_keyframes,
    segment_bounds,
    voicing_keyframes,
)
from vocal_synthesis.arpabet_to_sound.phoneme_targets import (
    AFFRICATES,
    ASPIRATES,
    BURSTS,
    CONSONANT_FORMANTS,
    DIPHTHONG_ENDPOINTS,
    FRICATION,
    FRICATIVES,
    NASAL_ZERO_HZ,
    STOPS,
    VOICED_FRICATIVES,
    VOICED_STOPS,
    VOWEL_FORMANTS,
)
from vocal_synthesis.arpabet_to_sound.prosody import (
    ACCENT_HZ,
    DURATION_MS,
    PAUSE_MS,
    PRE_PAUSE_LENGTHENING,
    QUESTION_END_F0,
    SENTENCE_END_F0,
    SENTENCE_START_F0,
    Segment,
    assign_durations,
    assign_pitch,
    assign_prosody,
    parse_token,
    split_sentences,
)
from vocal_synthesis.arpabet_to_sound.stops import (
    ASPIRATION,
    ASPIRATION_MS,
    BURST_MS,
    UNSTRESSED_ASPIRATION_MS,
    burst_label,
    burst_stop,
    expand_stops,
    is_release,
    split_segment,
)
from vocal_synthesis.arpabet_to_sound.synthesizer import (
    NASAL_POLE_HZ,
    SAMPLE_RATE,
    antiresonator,
    glottal_source,
    parallel_bank,
    peak_gain,
    resonator,
    VOICED_NOISE_DIP,
    synthesize_tracks,
    synthesize_vowel,
    voiced_noise_envelope,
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


def test_antiresonator_undoes_a_resonator():
    # How the nasal pole and zero cancel outside nasals.
    source = glottal_source(120.0, SAMPLE_RATE // 4)
    restored = antiresonator(resonator(source, 270, 100), 270, 100)
    np.testing.assert_allclose(restored, source, atol=1e-9)


def test_antiresonator_undoes_a_gliding_resonator():
    source = glottal_source(120.0, SAMPLE_RATE // 4)
    glide = np.linspace(270, 450, len(source))
    restored = antiresonator(resonator(source, glide, 100), glide, 100)
    np.testing.assert_allclose(restored, source, atol=1e-9)


def test_antiresonator_dips_at_its_frequency():
    noise = np.random.default_rng(0).standard_normal(SAMPLE_RATE)
    out = antiresonator(noise, 1000, 50)
    spectrum = np.abs(np.fft.rfft(out))
    frequencies = np.fft.rfftfreq(len(out), 1 / SAMPLE_RATE)
    band = (frequencies > 300) & (frequencies < 3000)
    assert frequencies[band][np.argmin(spectrum[band])] == pytest.approx(1000, abs=50)


def test_resonator_passes_dc_at_unity_gain():
    steady = resonator(np.ones(SAMPLE_RATE), 1000, 100)
    assert steady[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("frequency, bandwidth", [(500.0, 60.0), (2700.0, 600.0), (6800.0, 1500.0)])
def test_peak_gain_is_the_resonators_gain_at_its_frequency(frequency, bandwidth):
    impulse = np.zeros(SAMPLE_RATE)
    impulse[0] = 1.0
    spectrum = np.abs(np.fft.rfft(resonator(impulse, frequency, bandwidth)))  # 1 second: one bin per Hz
    assert spectrum[int(frequency)] == pytest.approx(peak_gain(frequency, bandwidth), rel=0.001)
    # For narrow bumps that's also the very top of the peak; wide ones near 8 kHz lean slightly.
    if bandwidth < 1000:
        assert spectrum.max() == pytest.approx(peak_gain(frequency, bandwidth), rel=0.01)


def bank_spectrum(bumps, n_samples=SAMPLE_RATE):
    """Power spectrum of white noise through a parallel bank of constant (frequency, bandwidth, gain) bumps."""
    columns = [np.full((n_samples, len(bumps)), [bump[i] for bump in bumps]) for i in range(3)]
    noise = np.random.default_rng(1).standard_normal(n_samples)
    out = parallel_bank(noise, *columns)
    return np.abs(np.fft.rfft(out)) ** 2, np.fft.rfftfreq(n_samples, 1 / SAMPLE_RATE)


def band_power(spectrum, frequencies, low, high):
    """Mean power per frequency bin between low and high Hz."""
    return spectrum[(frequencies >= low) & (frequencies < high)].mean()


def test_parallel_bank_gain_sets_each_bump_independently():
    # Turning one bump up by 12 dB raises the spectrum around it by about 12 dB, and barely touches the other.
    quiet, frequencies = bank_spectrum([(2000, 300, 1.0), (5000, 300, 1.0)])
    loud, _ = bank_spectrum([(2000, 300, 1.0), (5000, 300, 10 ** (12 / 20))])

    def change_db(low, high):
        return 10 * np.log10(band_power(loud, frequencies, low, high) / band_power(quiet, frequencies, low, high))

    assert change_db(4800, 5200) == pytest.approx(12, abs=1)
    assert abs(change_db(1800, 2200)) < 1


def test_parallel_bank_flips_signs_so_neighboring_bumps_dont_cancel():
    # Between two bumps, adding them with the same sign makes a deep dip; Klatt's alternating signs fill it.
    spectrum, frequencies = bank_spectrum([(2600, 500, 1.0), (3800, 1200, 0.5)])
    between = band_power(spectrum, frequencies, 3000, 3400)
    assert between > 0.5 * band_power(spectrum, frequencies, 2400, 2800)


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


# --- stops ---


def labels(segments):
    return [segment.phoneme for segment in segments]


def test_burst_labels():
    assert burst_label("T") == "T:burst" and burst_stop("T:burst") == "T"
    assert burst_stop("T") is None and burst_stop(ASPIRATION) is None
    assert is_release("T:burst") and is_release(ASPIRATION)
    assert not is_release("T") and not is_release("") and not is_release("HH")


def test_aspirated_stop_is_closure_burst_and_aspiration():
    expanded = expand_stops([Segment("T", 100), Segment("AA", 200)])
    assert labels(expanded) == ["T", "T:burst", ASPIRATION, "AA"]
    assert [s.duration_ms for s in expanded[:3]] == [100 - BURST_MS - ASPIRATION_MS, BURST_MS, ASPIRATION_MS]


@pytest.mark.parametrize("phonemes, stop", [
    (["S", "T", "AA"], "T"),  # after S ("stop")
    (["AA", "T", ""], "T"),  # before a pause
    (["AA", "T"], "T"),  # at the end
    (["AA", "K", "T", "AA"], "K"),  # before another stop ("act")
    (["D", "AA"], "D"),  # voiced
])
def test_unaspirated_stops_are_closure_and_burst(phonemes, stop):
    expanded = labels(expand_stops([Segment(p, 100) for p in phonemes]))
    burst = expanded.index(burst_label(stop))
    assert expanded[burst - 1] == stop
    assert expanded[burst + 1 :][:1] != [ASPIRATION]


def test_stops_before_liquids_and_glides_are_aspirated():
    for following in ["L", "R", "W"]:
        assert ASPIRATION in labels(expand_stops([Segment("P", 100), Segment(following, 70)]))


def test_affricates_are_closure_then_fricative():
    expanded = expand_stops([Segment("CH", 100), Segment("JH", 80)])
    assert labels(expanded) == ["CH", "SH", "JH", "ZH"]
    assert [s.duration_ms for s in expanded] == [50, 50, 40, 40]


def test_expansion_keeps_every_duration():
    segments = assign_prosody("P IY T ER | P IH K T | AH | CH IY Z | JH AE M .".split())
    expanded = expand_stops(segments)
    assert sum(s.duration_ms for s in expanded) == pytest.approx(sum(s.duration_ms for s in segments))
    assert len(expanded) > len(segments)
    assert expand_stops([]) == []


def test_aspiration_is_short_before_an_unstressed_vowel():
    def aspiration_ms(arpabet):
        expanded = expand_stops(assign_durations(arpabet.split()))
        return sum(s.duration_ms for s in expanded if s.phoneme == ASPIRATION)

    assert aspiration_ms("P EH1 P ER0") == ASPIRATION_MS + UNSTRESSED_ASPIRATION_MS  # "pepper"
    assert aspiration_ms("P EY1") == aspiration_ms("P EY") == ASPIRATION_MS  # stressed or unmarked: full
    assert aspiration_ms("P L EY1") == ASPIRATION_MS  # looks past L to the vowel
    assert aspiration_ms("P L AH0") == UNSTRESSED_ASPIRATION_MS


def test_short_stops_keep_some_closure():
    closure, burst, aspiration = expand_stops([Segment("T", 20), Segment("AA", 100)])[:3]
    assert closure.duration_ms > 0 and burst.duration_ms > 0 and aspiration.duration_ms > 0
    assert closure.duration_ms + burst.duration_ms + aspiration.duration_ms == 20


def test_split_segment_moves_pitch_targets_into_their_part():
    segment = Segment("D", 100, [(10.0, 130.0), (80.0, 120.0), (100.0, 110.0)])
    closure, burst = split_segment(segment, [("D", 70), ("D:burst", 30)])
    assert closure.pitch_targets == [(10.0, 130.0)]
    assert burst.pitch_targets == [(10.0, 120.0), (30.0, 110.0)]  # the target at the very end stays too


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
    assert formant_targets("Y") == (CONSONANT_FORMANTS["Y"], CONSONANT_FORMANTS["Y"])
    with pytest.raises(ValueError):
        formant_targets("ZZ")


def test_diphthong_endpoints_are_known_vowels():
    for first, last in DIPHTHONG_ENDPOINTS.values():
        assert first in VOWEL_FORMANTS and last in VOWEL_FORMANTS


@pytest.mark.parametrize("phoneme", sorted({**VOWEL_FORMANTS, **CONSONANT_FORMANTS}))
def test_targets_are_sane(phoneme):
    # Catches typos in the tables: formants in order, below Nyquist, and bandwidths wide enough to keep the
    # resonators stable (PLAN.md, common pitfalls).
    targets = {**VOWEL_FORMANTS, **CONSONANT_FORMANTS}[phoneme]
    frequencies = [f for f, _ in targets]
    assert len(targets) == 3
    assert frequencies == sorted(frequencies) and frequencies[-1] < SAMPLE_RATE / 2
    assert all(b >= 40 for _, b in targets)


def test_every_consonant_but_hh_has_targets():
    # HH borrows its targets from its neighbors (borrowed_targets).
    consonants = {"W", "Y", "L", "R", "M", "N", "NG"} | FRICATIVES | STOPS | AFFRICATES
    assert set(CONSONANT_FORMANTS) == consonants - ASPIRATES


def test_stop_loci_have_their_defining_features():
    f2 = {p: CONSONANT_FORMANTS[p][1][0] for p in STOPS}
    f3 = {p: CONSONANT_FORMANTS[p][2][0] for p in STOPS}
    for labial, alveolar, velar in [("P", "T", "K"), ("B", "D", "G")]:
        assert f2[labial] < f2[alveolar] < f2[velar]  # lips pull F2 down, the tongue back up
        assert f3[velar] - f2[velar] < f3[alveolar] - f2[alveolar]  # velars bring F2 and F3 together


@pytest.mark.parametrize("stop", sorted(STOPS))
def test_burst_bumps_are_sane(stop):
    bumps = BURSTS[stop]
    assert len(bumps) == len(FRICATION["S"])  # they share the frication track
    assert all(f < SAMPLE_RATE / 2 and b >= 40 for f, b, _ in bumps)


def test_voiced_bursts_are_quieter_versions_of_unvoiced_ones():
    for voiced, unvoiced in [("B", "P"), ("D", "T"), ("G", "K")]:
        for (fv, bv, gv), (fu, bu, gu) in zip(BURSTS[voiced], BURSTS[unvoiced]):
            assert (fv, bv) == (fu, bu) and gv < gu


def test_every_fricative_but_hh_has_hiss():
    # HH's noise goes through the formants instead (aspiration_keyframes).
    assert set(FRICATION) == FRICATIVES - ASPIRATES
    assert VOICED_FRICATIVES < FRICATIVES


def test_voiced_fricatives_are_quieter_versions_of_unvoiced_ones():
    # Same bumps, each turned down: the air that makes the hiss is partly spent vibrating the vocal folds.
    for voiced, unvoiced in [("Z", "S"), ("ZH", "SH"), ("V", "F"), ("DH", "TH")]:
        for (fv, bv, gv), (fu, bu, gu) in zip(FRICATION[voiced], FRICATION[unvoiced]):
            assert (fv, bv) == (fu, bu) and gv < gu


def test_f_and_th_are_told_apart_by_f2():
    # Their hiss is nearly the same, so the transitions carry the difference: F2 is lower for the lips.
    f2 = {p: CONSONANT_FORMANTS[p][1][0] for p in ["F", "V", "TH", "DH"]}
    assert f2["F"] == f2["V"] < f2["TH"] == f2["DH"]


@pytest.mark.parametrize("phoneme", sorted(FRICATION))
def test_frication_bumps_are_sane(phoneme):
    # Every fricative needs formant targets too (for the transitions), the same number of bumps (they share
    # one track), and resonators that stay stable.
    bumps = FRICATION[phoneme]
    assert phoneme in CONSONANT_FORMANTS
    assert len(bumps) == len(FRICATION["S"])
    assert all(f < SAMPLE_RATE / 2 and b >= 40 for f, b, _ in bumps)


def test_consonant_targets_have_their_defining_features():
    f3 = {p: t[2][0] for p, t in CONSONANT_FORMANTS.items()}
    assert f3["R"] == min(f3.values()) and f3["R"] < 1600  # R's low F3
    f2 = {p: CONSONANT_FORMANTS[p][1][0] for p in ["M", "N", "NG"]}
    assert f2["M"] < f2["N"] < f2["NG"]  # lips, tongue tip, tongue back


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


def test_r_colors_its_neighbors_but_l_does_not():
    # R's slow transition spreads its low F3 into the vowels around it; that's much of what makes it R.
    aa_f3 = VOWEL_FORMANTS["AA"][2][0]
    for consonant, colored in [("R", True), ("L", False)]:
        segments = [Segment("AA", 200), Segment(consonant, 70), Segment("AA", 200)]
        f3 = build_tracks(segments).formant_frequencies[:, 2]
        before, after = f3[ms(200 - 30)], f3[ms(270 + 30)]
        assert (before < aa_f3 - 150 and after < aa_f3 - 150) == colored
    f3 = build_tracks([Segment("AA", 200), Segment("R", 70), Segment("AA", 200)]).formant_frequencies[:, 2]
    assert f3.min() == CONSONANT_FORMANTS["R"][2][0]  # still reaches its target, even though it's short


def test_keyframes_never_overlap():
    # Slow transitions next to short segments must not push keyframes past each other.
    segments = assign_prosody("W IH L | Y UW | M EH R IY | Y R IY | R ?".split())
    positions = [p for p, _ in formant_keyframes(segments, segment_bounds(segments))]
    assert positions == sorted(positions)


def test_voicing_keyframes_are_zero_in_pauses_and_one_elsewhere():
    segments = [Segment("AA", 100), Segment("", 100)]
    levels = [level for _, level in voicing_keyframes(segments, segment_bounds(segments))]
    assert levels == [1.0, 1.0, 0.0, 0.0]


def test_voicing_follows_the_segments_amplitude():
    segments = [Segment("IY", 100), Segment("IY", 100, amplitude=0.6), Segment("M", 100, amplitude=0.5)]
    levels = [level for _, level in voicing_keyframes(segments, segment_bounds(segments))][::2]
    assert levels == pytest.approx([1.0, 0.6, CONSONANT_VOICING["M"] * 0.5])


def test_voicing_is_quieter_for_vowel_like_consonants():
    segments = [Segment("AA", 100), Segment("M", 100), Segment("L", 100), Segment("", 100)]
    levels = [level for _, level in voicing_keyframes(segments, segment_bounds(segments))][::2]
    assert levels == [1.0, CONSONANT_VOICING["M"], CONSONANT_VOICING["L"], 0.0]
    assert CONSONANT_VOICING["M"] < CONSONANT_VOICING["L"] < 1.0


def test_nasal_zero_moves_only_during_nasals():
    segments = [Segment("AA", 100), Segment("M", 100), Segment("L", 100), Segment("NG", 100)]
    levels = [hz for _, hz in nasal_zero_keyframes(segments, segment_bounds(segments))][::2]
    assert levels == [NASAL_POLE_HZ, NASAL_ZERO_HZ, NASAL_POLE_HZ, NASAL_ZERO_HZ]


def test_voicing_is_off_and_noise_on_during_fricatives():
    segments = [Segment("AA", 100), Segment("S", 100), Segment("SH", 100), Segment("", 100)]
    bounds = segment_bounds(segments)
    assert [level for _, level in voicing_keyframes(segments, bounds)][::2] == [1.0, 0.0, 0.0, 0.0]
    assert [level for _, level in noise_keyframes(segments, bounds)][::2] == [0.0, 1.0, 1.0, 0.0]


def test_voiced_fricatives_have_both_voicing_and_noise():
    segments = [Segment("S", 100), Segment("Z", 100), Segment("V", 100), Segment("AA", 100)]
    bounds = segment_bounds(segments)
    assert [level for _, level in voicing_keyframes(segments, bounds)][::2] == [
        0.0, CONSONANT_VOICING["Z"], CONSONANT_VOICING["V"], 1.0
    ]
    assert 0 < CONSONANT_VOICING["Z"] < 1
    assert [level for _, level in noise_keyframes(segments, bounds)][::2] == [1.0, 1.0, 1.0, 0.0]


def test_hh_is_breath_noise_not_hiss():
    segments = [Segment("AA", 100), Segment("HH", 100), Segment("AA", 100)]
    bounds = segment_bounds(segments)
    assert [level for _, level in aspiration_keyframes(segments, bounds)][::2] == [0.0, 1.0, 0.0]
    assert [level for _, level in noise_keyframes(segments, bounds)][::2] == [0.0, 0.0, 0.0]
    assert [level for _, level in voicing_keyframes(segments, bounds)][::2] == [1.0, 0.0, 1.0]


def test_hh_borrows_the_next_phonemes_formants():
    assert borrowed_targets(["HH", "IY"], 0) == VOWEL_FORMANTS["IY"]
    assert borrowed_targets(["AA", "HH", "AY"], 1) == VOWEL_FORMANTS["AA"]  # AY starts at AA
    # A pause or the end next: the previous phoneme's end instead. AY ends at IY.
    assert borrowed_targets(["AY", "HH", ""], 1) == VOWEL_FORMANTS["IY"]
    assert borrowed_targets(["AY", "HH"], 1) == VOWEL_FORMANTS["IY"]
    # Nothing to borrow from: the neutral vowel.
    assert borrowed_targets(["HH"], 0) == VOWEL_FORMANTS["AH"]
    assert borrowed_targets(["", "HH", "HH", ""], 1) == VOWEL_FORMANTS["AH"]


def test_hh_holds_the_next_vowels_formants_in_the_tracks():
    tracks = build_tracks([Segment("AA", 200), Segment("HH", 100), Segment("IY", 200)])
    np.testing.assert_allclose(tracks.formant_frequencies[ms(250)], IY_F)  # middle of HH
    np.testing.assert_allclose(tracks.formant_frequencies[ms(400)], IY_F)  # and on into IY, unchanged


def test_stop_voicing_noise_and_aspiration():
    # P: silent closure, a burst of hiss, then breath noise; B: a faint buzz through closure and burst.
    def levels(keyframes_of, segments):
        expanded = expand_stops(segments)
        return [level for _, level in keyframes_of(expanded, segment_bounds(expanded))][::2]

    p = [Segment("AA", 100), Segment("P", 100), Segment("AA", 100)]  # AA P P:burst aspiration AA
    assert levels(voicing_keyframes, p) == [1.0, 0.0, 0.0, 0.0, 1.0]
    assert levels(noise_keyframes, p) == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert levels(aspiration_keyframes, p) == [0.0, 0.0, 0.0, STOP_ASPIRATION_LEVEL, 0.0]
    b = [Segment("AA", 100), Segment("B", 100), Segment("AA", 100)]  # AA B B:burst AA
    voice_bar = CONSONANT_VOICING["B"]
    assert levels(voicing_keyframes, b) == [1.0, voice_bar, voice_bar, 1.0]
    assert 0 < voice_bar < CONSONANT_VOICING["M"]


def test_releases_start_suddenly():
    # The noise of a burst, and the hiss of CH, reach full strength within about a millisecond; a plain SH
    # fades in over NOISE_RAMP_MS.
    def rise_samples(segments):
        """How many samples the noise spends on its way up to full strength."""
        noise = build_tracks(segments).noise_amplitude
        rising = noise[: np.argmax(noise)]
        return np.count_nonzero((rising > 0.05) & (rising < 0.95))

    assert rise_samples([Segment("AA", 100), Segment("T", 100), Segment("AA", 100)]) <= ms(1)
    assert rise_samples([Segment("", 100), Segment("CH", 200), Segment("", 100)]) <= ms(1)
    assert rise_samples([Segment("", 100), Segment("SH", 100), Segment("", 100)]) > ms(15)


def test_formants_leave_from_the_stops_locus_at_the_release():
    # The closure holds the locus right up to the release, and the formants glide from there into the vowel.
    for stop in ["B", "D", "G"]:
        segments = [Segment("AA", 200), Segment(stop, 75), Segment("AA", 200)]
        tracks = build_tracks(segments)
        release = segment_bounds(expand_stops(segments))[1][1]
        locus_f2 = CONSONANT_FORMANTS[stop][1][0]
        f2 = tracks.formant_frequencies[:, 1]
        assert f2[release - 1] == pytest.approx(locus_f2)
        assert f2[ms(400)] == pytest.approx(AA_F[1])  # the vowel's target, reached later
    # So the start of the vowel after B has a lower F2 than after D: the place cue.
    def f2_after(stop):
        return build_tracks([Segment(stop, 75), Segment("AA", 200)]).formant_frequencies[ms(80), 1]
    assert f2_after("B") < f2_after("D")


def test_bursts_use_their_own_bumps():
    segments = expand_stops([Segment("AA", 100), Segment("K", 100), Segment("AA", 100)])
    keyframes = frication_keyframes(segments, segment_bounds(segments))
    n = len(BURSTS["K"])
    assert [values[:n] for _, values in keyframes] == [[f for f, _, _ in BURSTS["K"]]] * 2


def test_keyframes_never_overlap_with_stops():
    segments = expand_stops(assign_prosody("P IY T ER | P IH K T | S T AA P | CH IY Z | JH AH JH ?".split()))
    bounds = segment_bounds(segments)
    for keyframes in [formant_keyframes(segments, bounds), frication_keyframes(segments, bounds)]:
        positions = [p for p, _ in keyframes]
        assert positions == sorted(positions)


def test_frication_keyframes_hold_each_fricative_and_skip_the_rest():
    segments = [Segment("AA", 100), Segment("S", 100), Segment("SH", 100), Segment("AA", 100)]
    keyframes = frication_keyframes(segments, segment_bounds(segments))
    assert len(keyframes) == 4  # two each for S and SH, none for the vowels
    positions = [p for p, _ in keyframes]
    assert positions == sorted(positions) and len(set(positions)) == 4  # S -> SH never on one sample
    s_frequencies = [f for f, _, _ in FRICATION["S"]]
    s_gains = [10 ** (g / 20) for _, _, g in FRICATION["S"]]
    n = len(s_frequencies)
    assert keyframes[0][1][:n] == s_frequencies
    assert keyframes[0][1][2 * n :] == pytest.approx(s_gains)  # dB -> linear


def test_frication_keyframes_without_fricatives():
    segments = [Segment("AA", 100)]
    assert len(frication_keyframes(segments, segment_bounds(segments))) == 1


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
    assert tracks.noise_amplitude.shape == tracks.aspiration_amplitude.shape == (n,)
    n_bumps = len(FRICATION["S"])
    assert (tracks.frication_frequencies.shape == tracks.frication_bandwidths.shape
            == tracks.frication_gains.shape == (n, n_bumps))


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


def test_build_tracks_nasal_zero_track():
    tracks = build_tracks([Segment("AA", 200), Segment("N", 100), Segment("AA", 200)])
    assert tracks.nasal_zero_frequency.shape == tracks.f0.shape
    assert tracks.nasal_zero_frequency[ms(100)] == NASAL_POLE_HZ
    assert tracks.nasal_zero_frequency[ms(250)] == NASAL_ZERO_HZ


def test_build_tracks_handles_only_pauses_and_nothing():
    tracks = build_tracks([Segment("", 300)])
    assert np.all(tracks.voicing_amplitude == 0.0)
    assert np.all(np.isfinite(tracks.formant_frequencies))
    assert len(build_tracks([]).f0) == 0
    assert build_tracks([]).frication_gains.shape == (0, len(FRICATION["S"]))
    assert len(build_tracks([]).aspiration_amplitude) == 0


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


def level_db(samples, start_ms, end_ms):
    return 20 * np.log10(np.sqrt(np.mean(samples[ms(start_ms) : ms(end_ms)] ** 2)))


@pytest.mark.parametrize("consonant", ["M", "N", "NG"])
def test_nasal_murmur_is_much_quieter_than_vowels(consonant):
    samples = synthesize_tracks(build_tracks([Segment("AA", 200), Segment(consonant, 200), Segment("AA", 200)]))
    assert level_db(samples, 250, 350) < level_db(samples, 50, 150) - 8


def test_nasals_change_the_spectrum_not_just_the_level():
    # Same formants and voicing; only the nasal zero differs. The zero takes energy out around 450 Hz.
    def spectrum_of(nasal_zero_hz):
        tracks = build_tracks([Segment("M", 300)])
        tracks.nasal_zero_frequency[:] = nasal_zero_hz
        samples = synthesize_tracks(tracks)[ms(50) : ms(250)]
        return np.abs(np.fft.rfft(samples)), np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)

    plain, frequencies = spectrum_of(NASAL_POLE_HZ)
    nasal, _ = spectrum_of(NASAL_ZERO_HZ)
    near_zero = (frequencies > 400) & (frequencies < 500)
    assert nasal[near_zero].sum() / nasal.sum() < plain[near_zero].sum() / plain.sum()


def fricative_spectrum(phoneme):
    """Power spectrum of the middle of a held fricative."""
    samples = synthesize_tracks(build_tracks([Segment(phoneme, 400)]))[ms(100) : ms(300)]
    return np.abs(np.fft.rfft(samples)) ** 2, np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)


def test_s_hiss_is_high():
    spectrum, frequencies = fricative_spectrum("S")
    assert spectrum[frequencies >= 4000].sum() > 0.85 * spectrum.sum()
    assert band_power(spectrum, frequencies, 5000, 7500) > 10 * band_power(spectrum, frequencies, 2000, 3500)


def test_sh_hiss_is_lower_than_s():
    spectrum, frequencies = fricative_spectrum("SH")
    peak = band_power(spectrum, frequencies, 2500, 4000)
    assert peak > 2 * band_power(spectrum, frequencies, 5500, 8000)
    assert peak > 10 * band_power(spectrum, frequencies, 500, 1500)


def test_fricatives_are_quieter_than_vowels_and_sh_is_louder_than_s():
    def level(phoneme):
        samples = synthesize_tracks(build_tracks([Segment("AA", 300), Segment(phoneme, 300), Segment("AA", 300)]))
        return level_db(samples, 400, 500) - level_db(samples, 100, 200)

    s, sh = level("S"), level("SH")
    assert -14 < s < sh < -3


def test_z_and_zh_hiss_matches_s_and_sh():
    # The voicing sits low (below 1 kHz), so compare the hiss above it.
    z, frequencies = fricative_spectrum("Z")
    zh, _ = fricative_spectrum("ZH")
    assert band_power(z, frequencies, 5000, 7500) > 10 * band_power(z, frequencies, 2000, 3500)
    assert band_power(zh, frequencies, 2500, 4000) > 2 * band_power(zh, frequencies, 5500, 8000)


def test_f_and_th_are_weak_and_spread_out():
    def level(phoneme):
        samples = synthesize_tracks(build_tracks([Segment("AA", 300), Segment(phoneme, 300), Segment("AA", 300)]))
        return level_db(samples, 400, 500) - level_db(samples, 100, 200)

    s = level("S")
    for phoneme in ["F", "TH"]:
        assert level(phoneme) < s - 8
        spectrum, frequencies = fricative_spectrum(phoneme)
        # No one narrow region holds the hiss, unlike S and SH: both halves of 2.5-8 kHz carry a good share.
        high = spectrum[frequencies >= 2500].sum()
        assert spectrum[(frequencies >= 2500) & (frequencies < 5000)].sum() > 0.15 * high
        assert spectrum[frequencies >= 5000].sum() > 0.15 * high


@pytest.mark.parametrize("phoneme", sorted(VOICED_FRICATIVES))
def test_voiced_fricatives_are_voiced_and_quieter_than_vowels(phoneme):
    samples = synthesize_tracks(build_tracks([Segment("AA", 300), Segment(phoneme, 300), Segment("AA", 300)]))
    assert level_db(samples, 400, 500) < level_db(samples, 100, 200) - 5
    # Voicing puts energy at the pitch (120 Hz by default) and its first harmonics; the hiss has none there.
    middle = samples[ms(400) : ms(500)]
    spectrum = np.abs(np.fft.rfft(middle)) ** 2
    frequencies = np.fft.rfftfreq(len(middle), 1 / SAMPLE_RATE)
    assert spectrum[frequencies < 500].sum() > 0.3 * spectrum.sum()


def test_voiced_fricative_hiss_pulses_with_the_voice():
    tracks = build_tracks([Segment("S", 200), Segment("Z", 200)])
    envelope = voiced_noise_envelope(tracks)
    assert np.all(envelope[ms(50) : ms(150)] == 1.0)  # S: unvoiced, untouched
    z = envelope[ms(250) : ms(350)]
    assert set(np.unique(z)) == {1 - VOICED_NOISE_DIP, 1.0}
    # The dips repeat once per pitch period.
    dips = np.flatnonzero(np.diff(z) < 0)
    assert np.diff(dips) == pytest.approx(SAMPLE_RATE / DEFAULT_F0, abs=1)


def test_hh_is_a_whisper_of_the_next_vowel():
    # HH's noise goes through the next vowel's formants: before IY (F2 2322) it has much more energy around
    # 2.3 kHz than before AA (F2 1333), and less around AA's F1 and F2.
    def hh_spectrum(vowel):
        samples = synthesize_tracks(build_tracks([Segment("HH", 300), Segment(vowel, 200)]))[ms(50) : ms(250)]
        spectrum = np.abs(np.fft.rfft(samples)) ** 2
        return spectrum / spectrum.sum(), np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)

    before_iy, frequencies = hh_spectrum("IY")
    before_aa, _ = hh_spectrum("AA")
    assert band_power(before_iy, frequencies, 2100, 2500) > 5 * band_power(before_aa, frequencies, 2100, 2500)
    assert band_power(before_aa, frequencies, 700, 1400) > 5 * band_power(before_iy, frequencies, 700, 1400)


def test_hh_is_quieter_than_vowels_and_unvoiced():
    samples = synthesize_tracks(build_tracks([Segment("AA", 300), Segment("HH", 300), Segment("AA", 300)]))
    assert level_db(samples, 100, 200) - 25 < level_db(samples, 400, 500) < level_db(samples, 100, 200) - 8
    # No glottal pulses: no sharp harmonics at multiples of the pitch, so neighboring bins are similar.
    middle = samples[ms(350) : ms(550)]
    spectrum = np.abs(np.fft.rfft(middle))
    frequencies = np.fft.rfftfreq(len(middle), 1 / SAMPLE_RATE)
    harmonics = [np.argmin(np.abs(frequencies - k * DEFAULT_F0)) for k in range(5, 10)]
    between = [np.argmin(np.abs(frequencies - (k + 0.5) * DEFAULT_F0)) for k in range(5, 10)]
    assert spectrum[harmonics].sum() < 3 * spectrum[between].sum()


@pytest.mark.parametrize("stop", sorted(STOPS))
def test_closures_are_silent_or_a_faint_buzz(stop):
    samples = synthesize_tracks(build_tracks([Segment("AA", 300), Segment(stop, 200), Segment("AA", 300)]))
    closure = level_db(samples, 330, 380)  # well inside the closure, after the vowel has rung out
    vowel = level_db(samples, 100, 200)
    if stop in VOICED_STOPS:
        assert vowel - 35 < closure < vowel - 15
    else:
        assert closure < vowel - 60


def held_burst_spectrum(stop):
    """Power spectrum of a burst held for 300 ms, long enough to measure."""
    samples = synthesize_tracks(build_tracks([Segment(burst_label(stop), 300)]))[ms(50) : ms(250)]
    return np.abs(np.fft.rfft(samples)) ** 2, np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)


def test_bursts_differ_by_place():
    t, frequencies = held_burst_spectrum("T")
    k, _ = held_burst_spectrum("K")
    p, _ = held_burst_spectrum("P")
    # T: high, like a short S. K: gathered in the middle. P: lower and spread out.
    assert t[frequencies >= 4000].sum() > 0.8 * t.sum()
    assert k[(frequencies >= 1500) & (frequencies < 4000)].sum() > 0.8 * k.sum()
    assert p[frequencies < 2500].sum() > 0.4 * p.sum()


def test_burst_loudness_by_place():
    def level(stop):
        tracks = build_tracks([Segment("AA", 300), Segment(burst_label(stop), 300)])
        # Only the pop: a B D G burst also carries the faint voice bar, which is louder than B's quiet pop
        n = int(0.3 * SAMPLE_RATE)
        tracks.voicing_amplitude[n:] = 0
        samples = synthesize_tracks(tracks)
        return level_db(samples, 400, 500) - level_db(samples, 100, 200)

    assert level("P") < level("T") and level("P") < level("K")  # the lips' pop is the weakest
    assert all(level(voiced) < level(unvoiced) for voiced, unvoiced in [("B", "P"), ("D", "T"), ("G", "K")])


def test_aspiration_is_heard_between_release_and_vowel():
    segments = [Segment("AA", 300), Segment("T", 100), Segment("AA", 300)]
    samples = synthesize_tracks(build_tracks(segments))
    # AA (0-300), closure (300-350), burst (350-355), aspiration (355-400), AA (400-)
    aspiration = level_db(samples, 365, 395)
    assert level_db(samples, 100, 200) - 30 < aspiration < level_db(samples, 100, 200) - 10
    # Without aspiration (after S), the same stretch is silent.
    unaspirated = synthesize_tracks(build_tracks([Segment("S", 300), Segment("T", 100), Segment("AA", 300)]))
    assert np.max(np.abs(unaspirated[ms(320) : ms(345)])) < 1e-3


def test_fricative_is_unvoiced():
    # No glottal pulses: almost nothing below 1 kHz, where a voice's pitch and strongest harmonics are.
    spectrum, frequencies = fricative_spectrum("S")
    assert spectrum[frequencies < 1000].sum() < 0.01 * spectrum.sum()


@pytest.mark.parametrize("phoneme", ["S", "Z", "HH", "T", "CH"])
def test_noise_is_repeatable(phoneme):
    tracks = build_tracks([Segment("AA", 200), Segment(phoneme, 100)])
    np.testing.assert_array_equal(synthesize_tracks(tracks), synthesize_tracks(tracks))


def test_synthesize_tracks_handles_only_pauses_and_nothing():
    assert np.all(synthesize_tracks(build_tracks([Segment("", 300)])) == 0.0)
    assert len(synthesize_tracks(build_tracks([]))) == 0


# --- prosody ---

# What text_to_arpabet gives for "I owe you." (milestone 4's "done when" sentence).
I_OWE_YOU = ["AY", "|", "OW", "|", "Y", "UW", "."]


def pitch_at_middles(segments):
    """The pitch target of each voiced segment, in order."""
    return [f0 for s in segments for _, f0 in s.pitch_targets]


def test_every_cmudict_phoneme_has_a_duration():
    from vocal_synthesis.arpabet_to_sound import phoneme_targets as pt

    groups = [pt.MONOPHTHONGS, pt.DIPHTHONGS, pt.NASALS, pt.LIQUIDS, pt.GLIDES, pt.FRICATIVES, pt.STOPS, pt.AFFRICATES]
    every_phoneme = set().union(*groups)
    assert len(every_phoneme) == 39
    assert set(DURATION_MS) == every_phoneme


def test_split_sentences_keeps_punctuation_with_its_sentence():
    tokens = ["W", "AY", ",", "AY", ".", "Y", "UW", "?", "OW"]
    assert split_sentences(tokens) == [["W", "AY", ",", "AY", "."], ["Y", "UW", "?"], ["OW"]]
    assert split_sentences([]) == []


def test_durations_turn_punctuation_into_pauses_and_drop_word_boundaries():
    segments = assign_durations(["IH", "|", "IH", ",", "IH", "."])
    assert [s.phoneme for s in segments] == ["IH", "IH", "", "IH", ""]
    assert segments[2].duration_ms == PAUSE_MS[","]
    assert segments[4].duration_ms == PAUSE_MS["."]


def test_word_initial_dh_becomes_a_stop():
    # "the other, the brother": DH starting a word (or after a pause) is D; inside a word it stays DH
    tokens = "DH AH0 | AH1 DH ER0 , DH AH0 | B R AH1 DH ER0 .".split()
    phonemes = [s.phoneme for s in assign_durations(tokens)]
    assert phonemes == ["D", "AH", "AH", "DH", "ER", "", "D", "AH", "B", "R", "AH", "DH", "ER", ""]
    assert assign_durations(["DH", "AH"])[0].duration_ms == DURATION_MS["D"]


def test_short_vowels_are_shorter_than_long_ones():
    assert DURATION_MS["IH"] < DURATION_MS["IY"] < DURATION_MS["AY"]


def test_voiced_stops_and_affricates_are_shorter_than_unvoiced_ones():
    # The unvoiced ones carry their aspiration (P T K) or a longer hiss (CH).
    assert all(DURATION_MS[v] < DURATION_MS[u] for v, u in [("B", "P"), ("D", "T"), ("G", "K"), ("JH", "CH")])


def test_voiced_fricatives_are_shorter_than_unvoiced_ones():
    assert all(DURATION_MS[v] < DURATION_MS[u] for v, u in [("Z", "S"), ("ZH", "SH"), ("V", "F"), ("DH", "TH")])


def test_parse_token_splits_off_stress():
    assert parse_token("AH0") == ("AH", 0)
    assert parse_token("AY1") == ("AY", 1)
    assert parse_token("AH") == ("AH", None)
    assert parse_token("S") == ("S", None)
    with pytest.raises(ValueError):
        parse_token("S1")  # only vowels carry stress


def test_stressed_tokens_become_bare_phonemes_with_stress():
    segments = assign_durations(["P", "EH1", "P", "ER0", "S"])
    assert [s.phoneme for s in segments] == ["P", "EH", "P", "ER", "S"]
    assert [s.stress for s in segments] == [None, 1, None, 0, None]
    with pytest.raises(ValueError):
        assign_durations(["ZZ1"])


def test_unstressed_vowels_are_shorter_and_quieter():
    # Each is the last vowel before the end, so each is lengthened by the same factor too.
    stressed, secondary, unstressed, unmarked = [
        assign_durations([vowel, "M"])[0] for vowel in ["IY1", "IY2", "IY0", "IY"]
    ]
    assert unstressed.duration_ms < secondary.duration_ms < stressed.duration_ms
    assert unmarked.duration_ms == stressed.duration_ms == DURATION_MS["IY"] * PRE_PAUSE_LENGTHENING
    assert unstressed.amplitude < secondary.amplitude < stressed.amplitude == unmarked.amplitude == 1.0


def test_last_vowel_before_each_pause_is_lengthened():
    # Only the IH before "," and the IH at the end; the first IH is followed by another vowel.
    segments = assign_durations(["IH", "IH", ",", "IH", "M"])
    base = DURATION_MS["IH"]
    assert [s.duration_ms for s in segments] == [
        base, base * PRE_PAUSE_LENGTHENING, PAUSE_MS[","], base * PRE_PAUSE_LENGTHENING, DURATION_MS["M"]
    ]


def test_unknown_token_raises():
    with pytest.raises(ValueError):
        assign_durations(["ZZ"])


def test_pitch_declines_across_a_statement():
    segments = assign_prosody(I_OWE_YOU)
    f0s = pitch_at_middles(segments)
    assert f0s[0] == SENTENCE_START_F0 and f0s[-1] == SENTENCE_END_F0
    assert all(a > b for a, b in zip(f0s, f0s[1:]))
    assert segments[-1].pitch_targets == []  # the pause


def test_question_falls_then_rises_at_the_end():
    segments = assign_prosody(I_OWE_YOU[:-1] + ["?"])
    uw = segments[-2]
    assert [f0 for _, f0 in uw.pitch_targets] == [SENTENCE_END_F0, QUESTION_END_F0]


def test_pitch_resets_for_each_sentence():
    segments = assign_prosody(["AA", "IY", ".", "AA", "IY", "."])
    assert pitch_at_middles(segments) == [SENTENCE_START_F0, SENTENCE_END_F0] * 2


def test_commas_dont_reset_pitch():
    f0s = pitch_at_middles(assign_prosody(["AA", ",", "IY", ",", "UW", "."]))
    assert f0s == [SENTENCE_START_F0, (SENTENCE_START_F0 + SENTENCE_END_F0) / 2, SENTENCE_END_F0]


def test_unvoiced_segments_get_no_pitch():
    segments = [Segment("AA", 100), Segment("S", 100), Segment("IY", 100)]
    assign_pitch(segments)
    assert segments[1].pitch_targets == []
    assert pitch_at_middles(segments) == [SENTENCE_START_F0, SENTENCE_END_F0]


def test_single_vowel_sentence_glides_within_itself():
    [oh, _] = assign_prosody(["OW", "."])
    assert [f0 for _, f0 in oh.pitch_targets] == [SENTENCE_START_F0, SENTENCE_END_F0]
    [oh, _] = assign_prosody(["OW", "?"])
    assert [f0 for _, f0 in oh.pitch_targets] == [SENTENCE_START_F0, QUESTION_END_F0]


def test_pitch_targets_stay_inside_their_segments():
    for segment in assign_prosody(["W", "AY", ",", "AY", "|", "OW", "|", "Y", "UW", "?"]):
        assert all(0 < t < segment.duration_ms for t, _ in segment.pitch_targets)


def test_primary_stress_is_raised_above_the_declining_line():
    # "pepper pepper": the decline alone would make every target lower than the one before.
    f0s = pitch_at_middles(assign_prosody("P EH1 P ER0 | P EH1 P ER0 .".split()))
    assert f0s[0] == SENTENCE_START_F0 + ACCENT_HZ
    assert f0s[0] > f0s[1] < f0s[2] > f0s[3]  # each stressed vowel higher than the unstressed one before it
    assert f0s[3] == SENTENCE_END_F0  # the unstressed last vowel stays on the line


def test_question_still_rises_with_stress():
    segments = assign_prosody("Y UW1 ?".split()) + assign_prosody("P EH1 P ER0 ?".split())
    assert [f0 for _, f0 in segments[-2].pitch_targets] == [SENTENCE_END_F0, QUESTION_END_F0]


def test_pauses_only_and_empty_input():
    assert [s.pitch_targets for s in assign_prosody([".", "."])] == [[], []]
    assert assign_prosody([]) == []


# --- full pipeline ---


def test_i_owe_you_end_to_end():
    segments = assign_prosody(I_OWE_YOU)
    samples = arpabet_to_sound(I_OWE_YOU)
    assert len(samples) == segment_bounds(segments)[-1][1]
    assert np.max(np.abs(samples)) == pytest.approx(0.9)


def test_question_pitch_rises_in_the_audio_tracks():
    tracks = build_tracks(assign_prosody(I_OWE_YOU[:-1] + ["?"]))
    voiced = tracks.f0[tracks.voicing_amplitude > 0]
    assert voiced[-1] > voiced[len(voiced) // 2]


def test_milestone_5_sentences_end_to_end():
    # text_to_arpabet output for "Will you marry me?" and "We are all well."
    for arpabet in ["W IH L | Y UW | M EH R IY | M IY ?", "W IY | AA R | AO L | W EH L ."]:
        samples = arpabet_to_sound(arpabet.split())
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) == pytest.approx(0.9)


def test_milestone_6_fricatives_end_to_end():
    for arpabet in [
        "S IY | Y UW .",
        "SH IY | S EH L",
        "AA S AA . AA SH AA .",
        "DH AH | Z UW | HH AE Z | F AY V | TH IH N | V EY S AH Z .",  # the zoo has five thin vases
        "HH IY | M EH ZH ER Z | HH ER | F IY V ER ?",  # he measures her fever?
        "HH .",  # HH with nothing to borrow formants from
    ]:
        samples = arpabet_to_sound(arpabet.split())
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) == pytest.approx(0.9)


def test_milestone_7_stops_end_to_end():
    for arpabet in [
        "AA P AA . AA T AA . AA K AA . AA B AA . AA D AA . AA G AA .",
        "P IY T ER | P IH K T | AH | P EH K | AH V | P IH K AH L D | P EH P ER Z .",  # Peter picked a peck...
        "D IH D | B AA B | G EH T | DH AH | CH IY Z | AH N D | JH AE M ?",  # did Bob get the cheese and jam?
        "S T AA P .",  # stop: unaspirated T, final P
        "T", "CH",  # nothing around them
    ]:
        samples = arpabet_to_sound(arpabet.split())
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) == pytest.approx(0.9)


def test_milestone_8_stressed_arpabet_end_to_end():
    # text_to_arpabet output, with stress, for "Peter picked a peck of pickled peppers." and "Is it here?"
    for arpabet in [
        "P IY1 T ER0 | P IH1 K T | AH0 | P EH1 K | AH1 V | P IH1 K AH0 L D | P EH1 P ER0 Z .",
        "IH1 Z | IH1 T | HH IY1 R ?",
    ]:
        samples = arpabet_to_sound(arpabet.split())
        assert np.isfinite(samples).all() and np.max(np.abs(samples)) == pytest.approx(0.9)


def test_unstressed_vowel_is_quieter_in_the_audio():
    samples = arpabet_to_sound("P EH1 P ER0 | M AA1 M AA0 | M AA1 .".split())
    segments = expand_stops(assign_prosody("P EH1 P ER0 | M AA1 M AA0 | M AA1 .".split()))
    bounds = segment_bounds(segments)
    aa = [(start, end) for s, (start, end) in zip(segments, bounds) if s.phoneme == "AA"]

    def level(start, end):
        middle = samples[start + (end - start) // 4 : end - (end - start) // 4]
        return 20 * np.log10(np.sqrt(np.mean(middle ** 2)))

    assert level(*aa[1]) < level(*aa[0]) - 2  # AA0 quieter than the AA1 before it


def test_pipeline_handles_empty_and_pause_only_input():
    assert len(arpabet_to_sound([])) == 0
    assert np.all(arpabet_to_sound(["."]) == 0.0)


# --- audio ---


def test_wav_round_trip():
    samples = np.sin(np.linspace(0, 100, 1600)) * 0.5
    with wave.open(io.BytesIO(wav_bytes(samples)), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == len(samples)


def read_wav_samples(data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


def test_play_pads_with_silence(monkeypatch):
    winsound = pytest.importorskip("winsound")
    played = []
    monkeypatch.setattr(winsound, "PlaySound", lambda data, flags: played.append(data))
    samples = np.full(1600, 0.5)
    play(samples)

    frames = read_wav_samples(played[0])
    lead = round(PLAYBACK_LEAD_SECONDS * SAMPLE_RATE)
    tail = round(PLAYBACK_TAIL_SECONDS * SAMPLE_RATE)
    assert len(frames) == lead + len(samples) + tail
    assert np.all(frames[:lead] == 0) and np.all(frames[-tail:] == 0)
    assert np.all(frames[lead:-tail] != 0)  # the sound itself is untouched


def test_write_wav_is_not_padded(tmp_path):
    samples = np.full(1600, 0.5)
    write_wav(tmp_path / "out.wav", samples)
    assert len(read_wav_samples((tmp_path / "out.wav").read_bytes())) == len(samples)
