"""Parameter tracks: per-phoneme targets -> smooth, sample-by-sample values
the synthesizer can follow."""

from dataclasses import dataclass

import numpy as np

from .phoneme_targets import (
    AFFRICATES,
    ASPIRATES,
    BURSTS,
    CONSONANT_FORMANTS,
    DIPHTHONG_ENDPOINTS,
    FRICATION,
    GLIDES,
    LIQUIDS,
    NASAL_ZERO_HZ,
    NASALS,
    STOPS,
    VOICED_FRICATIVES,
    VOICED_STOPS,
    VOWEL_FORMANTS,
)
from .prosody import UNVOICED, Segment
from .stops import ASPIRATION, burst_stop, expand_stops, is_release
from .synthesizer import NASAL_POLE_HZ, SAMPLE_RATE

# How long the formants take to glide from one phoneme's targets to the next. Half the transition sits on
# each side of the boundary. Real transitions are roughly 30-60 ms; tune by ear.
TRANSITION_MS = 40
# Phonemes whose transitions are slower than TRANSITION_MS. The tongue moves into and out of R slowly, so
# its low F3 spreads into the neighboring vowels ("r-coloring"); much of what's heard as R is in those
# vowels. With the default 40 ms, R's low F3 lasted only 30 ms and R sounded like L.
SLOW_TRANSITIONS_MS = {"R": 100}
# How long voicing takes to fade in or out around a pause. Short, but nonzero to avoid clicks.
VOICING_RAMP_MS = 10
# Voicing level of the vowel-like consonants, relative to vowels (1.0). The mouth is closed or narrowed for
# these, so less sound gets out: a nasal murmur is roughly 10 dB quieter than the vowels around it, and
# that dip is part of how listeners hear the closure. Measured levels vs AA: nasals about -11 dB, liquids
# about -6 dB, glides -4 dB (W) and -2 dB (Y). Tune by ear.
CONSONANT_VOICING = {
    **{phoneme: 0.35 for phoneme in NASALS},
    **{phoneme: 0.6 for phoneme in LIQUIDS},
    **{phoneme: 0.6 for phoneme in GLIDES},
    # The narrow gap holds back the air, so the folds vibrate weakly; mostly a low buzz under the hiss.
    **{phoneme: 0.3 for phoneme in VOICED_FRICATIVES},
    # V and DH are weaker still: the lips or the tongue against the teeth block more of the sound. At 0.3,
    # DH was only 4 dB quieter than L and had nearly the same formants, so "that" sounded like "let".
    "V": 0.15,
    "DH": 0.15,
    # The closure of B D G (and JH): the mouth is sealed, so only a faint, low buzz gets through the walls of
    # the throat (the "voice bar"). It's what tells B from P during the closure.
    **{phoneme: 0.1 for phoneme in VOICED_STOPS | {"JH"}},
}
# How long the nasal zero takes to move at the edges of M, N and NG. The soft palate moves quickly, and the
# abrupt change in sound is part of what makes a nasal recognizable.
NASAL_RAMP_MS = 20
# How long the hiss takes to fade in or out at the edges of a fricative. Longer than VOICING_RAMP_MS, so
# the voicing of a neighboring vowel and the hiss overlap slightly instead of leaving a gap.
NOISE_RAMP_MS = 20
# How long the noise takes to start or stop at a stop's release: the pop of a burst, and the hiss of CH and
# JH, start suddenly, and that suddenness is part of what's heard (CH vs SH). Just long enough not to click.
RELEASE_RAMP_MS = 1
# Breath noise level after P T K, relative to HH (1.0). The formants are wide and moving at the release, which
# lets less of the noise through, so it needs a boost to come out about as loud as HH (about -18 dB vs AA).
STOP_ASPIRATION_LEVEL = 2.0
# Pitch used when no segment has pitch targets (a hand-built segment list, or only pauses).
DEFAULT_F0 = 120.0
# Formants used when no segment has formant targets (only pauses). Unheard, since voicing is 0 throughout,
# but the resonators still need valid values.
NEUTRAL_VOWEL = "AH"
# Frication bumps used when no segment is a fricative. Unheard, since the noise is 0 throughout.
NEUTRAL_FRICATIVE = "S"


@dataclass
class ParameterTracks:
    """Every synthesizer control as one value per sample.

    formant_frequencies and formant_bandwidths have shape (n_samples, n_formants).
    """

    f0: np.ndarray
    formant_frequencies: np.ndarray
    formant_bandwidths: np.ndarray
    voicing_amplitude: np.ndarray  # how much glottal source to use (0 for silence)
    nasal_zero_frequency: np.ndarray  # NASAL_POLE_HZ (no effect) except during nasals
    noise_amplitude: np.ndarray  # how much hiss to use (1 during fricatives, 0 elsewhere)
    aspiration_amplitude: np.ndarray  # how much breath noise to send through the formants (HH, after P T K)
    # The parallel bank's bumps for the hiss (FRICATION), each of shape (n_samples, n_bumps); gains linear
    frication_frequencies: np.ndarray
    frication_bandwidths: np.ndarray
    frication_gains: np.ndarray


# A keyframe pins a parameter to a value at one sample: (sample_position, values). Between keyframes, the
# value is linearly interpolated, and before the first / after the last it holds steady. That one rule
# covers everything this module needs:
#   - hold a target:      two keyframes with the same values (start and end of a phoneme's steady part)
#   - transition:         the gap between one phoneme's last keyframe and the next one's first
#   - diphthong:          a phoneme whose first and last keyframes have different values
#   - pause:              no formant keyframes at all, so formants glide straight across it (unheard,
#                         since voicing is 0 there)
Keyframe = tuple[float, list[float]]

def flatten(formants: list[tuple[float, float]]) -> list[float]:
    """[(F1, B1), (F2, B2), (F3, B3)] -> [F1, F2, F3, B1, B2, B3]."""
    return [frequency for frequency, _ in formants] + [bandwidth for _, bandwidth in formants]

def segment_bounds(
    segments: list[Segment], sample_rate: int = SAMPLE_RATE
) -> list[tuple[int, int]]:
    """(start_sample, end_sample) of each segment, back to back from 0.

    Each end is rounded from the running total in milliseconds, not by adding up
    separately rounded durations, so rounding errors can't build up over a sentence.
    """
    bounds = []
    start = 0
    elapsed_ms = 0.0
    for seg in segments:
        elapsed_ms += seg.duration_ms
        end = round(elapsed_ms / 1000 * sample_rate)
        bounds.append((start, end))
        start = end
    return bounds


def formant_targets(
    phoneme: str,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]] | None:
    """The (frequency, bandwidth) list a phoneme starts at and the one it ends at,
    or None for a pause.

    Monophthongs and the consonants in CONSONANT_FORMANTS (W Y L R, the nasals
    and the fricatives except HH) start and end at the same targets.
    Diphthongs start at one vowel's targets and end at another's
    (DIPHTHONG_ENDPOINTS). HH has none of its own; see borrowed_targets.
    """
    if phoneme == "":
        return None
    if phoneme in VOWEL_FORMANTS:
        return (VOWEL_FORMANTS[phoneme], VOWEL_FORMANTS[phoneme])
    if phoneme in CONSONANT_FORMANTS:
        return (CONSONANT_FORMANTS[phoneme], CONSONANT_FORMANTS[phoneme])
    if phoneme in DIPHTHONG_ENDPOINTS:
        first, last = DIPHTHONG_ENDPOINTS[phoneme]
        return (VOWEL_FORMANTS[first], VOWEL_FORMANTS[last])
    raise ValueError(f"No formant targets for {phoneme!r} yet")


def borrowed_targets(phonemes: list[str], i: int) -> list[tuple[float, float]]:
    """The formants an aspirate (HH) at position i holds: where the next
    phoneme starts, since the mouth is already shaped for it ("hat" is a
    whispered start of AE). With a pause or the end next, it's where the
    previous phoneme ended instead (a breathy fade out), and with neither, the
    neutral vowel.
    """
    def has_targets(j):
        return (
            0 <= j < len(phonemes)
            and phonemes[j] != ""
            and phonemes[j] not in ASPIRATES
            and not is_release(phonemes[j])
        )

    if has_targets(i + 1):
        return formant_targets(phonemes[i + 1])[0]
    if has_targets(i - 1):
        return formant_targets(phonemes[i - 1])[1]
    return VOWEL_FORMANTS[NEUTRAL_VOWEL]


def formant_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[Keyframe]:
    """Two keyframes per non-pause segment: its start targets just after the
    transition into it, and its end targets just before the transition out.

    Values are flattened [F1, F2, F3, B1, B2, B3] so frequencies and bandwidths
    are interpolated together.

    A boundary's transition is TRANSITION_MS, or longer if either neighbor is in
    SLOW_TRANSITIONS_MS. Half of it sits on each side, but never more than half
    of a segment, so a short segment's keyframes meet in its middle instead of
    overlapping.

    A closure (stops and affricates; see stops.py) holds its targets right up to
    its edges instead, so the formants reach the stop's place as the mouth
    closes and leave it as it opens, while the sound is on. The burst and
    aspiration after it get no keyframes, so the formants glide through them
    into the next phoneme.

    Worked example, AA (200 ms) then IY (200 ms) at 16 kHz, 40 ms transition:
        AA spans samples 0-3200, IY spans 3200-6400, half = 320
        keyframes: (320, AA) (2880, AA) (3520, IY) (6080, IY)
        0-320 holds AA (before the first keyframe), 320-2880 holds AA,
        2880-3520 glides AA -> IY across the boundary, 3520-6400 holds IY.
    """
    def half_transition(a, b):
        """Half the transition between phonemes a and b, in samples (None: no neighbor)."""
        ms = max(SLOW_TRANSITIONS_MS.get(p, TRANSITION_MS) for p in (a, b) if p is not None)
        return ms / 2 / 1000 * sample_rate

    phonemes = [segment.phoneme for segment in segments]
    keyframes = []
    for i, (phoneme, (start, end)) in enumerate(zip(phonemes, bounds)):
        if is_release(phoneme):
            continue
        if phoneme in ASPIRATES:
            first = last = borrowed_targets(phonemes, i)
        else:
            targets = formant_targets(phoneme)
            if targets is None: continue
            first, last = targets
        previous = phonemes[i - 1] if i > 0 else None
        following = phonemes[i + 1] if i + 1 < len(phonemes) else None
        if phoneme in STOPS or phoneme in AFFRICATES:
            start_inset = end_inset = 0
        else:
            start_inset = min(half_transition(previous, phoneme), (end - start) / 2)
            end_inset = min(half_transition(phoneme, following), (end - start) / 2)
        keyframes.append((start + start_inset, flatten(first)))
        keyframes.append((end - end_inset, flatten(last)))
    if not keyframes:
        keyframes = [(0, flatten(VOWEL_FORMANTS[NEUTRAL_VOWEL]))]
    return keyframes


def edge_insets(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    ramp_ms,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """How far inside each segment's start and end (in samples) its keyframes
    sit: half the ramp at that boundary, but never more than half the segment.

    ramp_ms is one length for every boundary, or a function giving each
    phoneme's ramp; then a boundary uses the shorter of its two neighbors'
    ramps, so a sudden event (a burst) stays sudden next to anything.
    """
    ramp_of = ramp_ms if callable(ramp_ms) else (lambda _: ramp_ms)

    def half_ramp(a, b):
        return min(ramp_of(p) for p in (a, b) if p is not None) / 2 / 1000 * sample_rate

    phonemes = [segment.phoneme for segment in segments]
    insets = []
    for i, (start, end) in enumerate(bounds):
        previous = phonemes[i - 1] if i > 0 else None
        following = phonemes[i + 1] if i + 1 < len(phonemes) else None
        half = (end - start) / 2
        insets.append((min(half_ramp(previous, phonemes[i]), half), min(half_ramp(phonemes[i], following), half)))
    return insets


def level_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    level_of,
    ramp_ms,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """A value that's constant within each segment (level_of(segment)) and
    ramps over ramp_ms where it changes (see edge_insets).

    Neighbors with the same level give the same value, so nothing changes
    between them; only a change of level produces a ramp.
    """
    keyframes = []
    insets = edge_insets(segments, bounds, ramp_ms, sample_rate)
    for segment, (start, end), (start_inset, end_inset) in zip(segments, bounds, insets):
        level = level_of(segment)
        keyframes.append((start + start_inset, level))
        keyframes.append((end - end_inset, level))
    return keyframes


def noise_ramp_ms(phoneme: str) -> float:
    """How fast the noise (hiss, bursts, aspiration) can change at this
    phoneme's edges: RELEASE_RAMP_MS for closures and bursts, so a release
    starts suddenly, and NOISE_RAMP_MS for everything else."""
    if phoneme in STOPS or phoneme in AFFRICATES or burst_stop(phoneme) is not None:
        return RELEASE_RAMP_MS
    return NOISE_RAMP_MS


def voicing_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Voicing is 0 inside pauses and unvoiced consonants (S, SH, the closure
    of P T K...), CONSONANT_VOICING inside the voiced consonants, and 1 inside
    vowels, ramping over VOICING_RAMP_MS where it changes.

    A burst keeps its stop's voicing (a faint buzz for B D G); aspiration has
    none, since it's the breath before voicing starts. Each level is scaled by
    the segment's amplitude (quieter for unstressed vowels).
    """

    def level_of(segment):
        phoneme = segment.phoneme
        stop = burst_stop(phoneme)
        if stop is not None:
            phoneme = stop
        if phoneme in ("", ASPIRATION) or phoneme in UNVOICED:
            return 0.0
        return CONSONANT_VOICING.get(phoneme, 1.0) * segment.amplitude

    return level_keyframes(segments, bounds, level_of, VOICING_RAMP_MS, sample_rate)


def nasal_zero_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """The nasal zero sits on the nasal pole (cancelling it) except during M, N
    and NG, when it moves up to NASAL_ZERO_HZ, ramping over NASAL_RAMP_MS."""
    return level_keyframes(
        segments,
        bounds,
        lambda s: NASAL_ZERO_HZ if s.phoneme in NASALS else NASAL_POLE_HZ,
        NASAL_RAMP_MS,
        sample_rate,
    )


def noise_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """The hiss is on (1) during fricatives and bursts and off (0) elsewhere,
    fading where it changes (noise_ramp_ms)."""
    return level_keyframes(
        segments,
        bounds,
        lambda s: 1.0 if s.phoneme in FRICATION or burst_stop(s.phoneme) is not None else 0.0,
        noise_ramp_ms,
        sample_rate,
    )


def aspiration_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Breath noise is on during HH (1) and the aspiration of P T K
    (STOP_ASPIRATION_LEVEL), and off (0) elsewhere, fading where it changes (noise_ramp_ms: aspiration starts
    suddenly after a burst, and fades into the vowel)."""
    return level_keyframes(
        segments,
        bounds,
        lambda s: 1.0 if s.phoneme in ASPIRATES else STOP_ASPIRATION_LEVEL if s.phoneme == ASPIRATION else 0.0,
        noise_ramp_ms,
        sample_rate,
    )


def frication_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[Keyframe]:
    """Each fricative's or burst's bumps (FRICATION, BURSTS), held through the
    segment. Values are flattened [frequencies..., bandwidths..., gains...],
    with gains converted from dB to linear.

    Like formant_keyframes, other segments get no keyframes, so the bumps glide
    straight across them, unheard since the noise is off there. Keyframes sit
    where the noise ramp at each edge is half done (edge_insets), so two
    fricatives in a row (S SH) change over while the noise is ramping, never on
    the same sample, and a sudden release has its own bumps from the start.
    """
    keyframes = []
    insets = edge_insets(segments, bounds, noise_ramp_ms, sample_rate)
    for segment, (start, end), (start_inset, end_inset) in zip(segments, bounds, insets):
        if segment.phoneme not in FRICATION and burst_stop(segment.phoneme) is None:
            continue
        values = frication_values(segment.phoneme)
        keyframes.append((start + start_inset, values))
        keyframes.append((end - end_inset, values))
    if not keyframes:
        keyframes = [(0, frication_values(NEUTRAL_FRICATIVE))]
    return keyframes


def frication_values(phoneme: str) -> list[float]:
    """FRICATION[phoneme], or BURSTS[stop] for a burst, flattened to
    [frequencies..., bandwidths..., linear gains...]."""
    stop = burst_stop(phoneme)
    bumps = BURSTS[stop] if stop is not None else FRICATION[phoneme]
    return (
        [frequency for frequency, _, _ in bumps]
        + [bandwidth for _, bandwidth, _ in bumps]
        + [10 ** (gain_db / 20) for _, _, gain_db in bumps]
    )


def pitch_keyframes(
    segments: list[Segment],
    bounds: list[tuple[int, int]],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[float, float]]:
    """Each segment's pitch_targets moved from segment-relative milliseconds
    to absolute samples.

    Pauses and unvoiced segments have no targets, so pitch glides across them,
    which is roughly what real pitch does.
    """
    keyframes = []
    for segment, (start, _) in zip(segments, bounds):
        for time_ms, f0 in segment.pitch_targets:
            keyframes.append((start + time_ms / 1000 * sample_rate, f0))
    if not keyframes:
        keyframes = [(0, DEFAULT_F0)]
    return keyframes


def interpolate(keyframes: list[Keyframe], n_samples: int) -> np.ndarray:
    """Keyframes -> one row per sample, shape (n_samples, n_values).

    np.interp(x, xp, fp) does the work: given keyframe positions xp and values fp,
    it returns the linearly interpolated value at every x, holding the first and
    last values beyond the ends. It handles one value at a time, so call it once
    per column.

    The single-value keyframes from voicing_keyframes and pitch_keyframes can use
    this too: wrap each value in a list, then take column 0 of the result.
    """
    positions = [sample for sample, _ in keyframes]
    values = np.array([v for _, v in keyframes])
    samples = np.arange(n_samples)
    return np.column_stack([np.interp(samples, positions, values[:, k]) for k in range(values.shape[1])])


def build_tracks(
    segments: list[Segment], sample_rate: int = SAMPLE_RATE
) -> ParameterTracks:
    """Look up each segment's targets, hold them through the middle of the
    segment, and interpolate between neighbors across each boundary.

    This is where speech becomes intelligible: listeners recognize consonants
    mostly from how the formants move into and out of them, not from the steady
    parts.

    Stops and affricates are first split into closure, burst and aspiration
    (stops.expand_stops), and each part is treated as a segment of its own.
    """
    segments = expand_stops(segments)
    if not segments:
        empty = np.zeros(0)
        no_bumps = np.zeros((0, len(FRICATION[NEUTRAL_FRICATIVE])))
        return ParameterTracks(
            f0=empty,
            formant_frequencies=np.zeros((0, 3)),
            formant_bandwidths=np.zeros((0, 3)),
            voicing_amplitude=empty,
            nasal_zero_frequency=empty,
            noise_amplitude=empty,
            aspiration_amplitude=empty,
            frication_frequencies=no_bumps,
            frication_bandwidths=no_bumps,
            frication_gains=no_bumps,
        )
    bounds = segment_bounds(segments=segments, sample_rate=sample_rate)
    n_samples = bounds[-1][1]
    formants = interpolate(formant_keyframes(segments=segments, bounds=bounds), n_samples=n_samples)
    n = formants.shape[1] // 2

    pitch = [(pos, [f0]) for pos, f0 in pitch_keyframes(segments, bounds, sample_rate)]
    voicing = [(pos, [level]) for pos, level in voicing_keyframes(segments, bounds, sample_rate)]
    nasal_zero = [(pos, [hz]) for pos, hz in nasal_zero_keyframes(segments, bounds, sample_rate)]
    noise = [(pos, [level]) for pos, level in noise_keyframes(segments, bounds, sample_rate)]
    aspiration = [(pos, [level]) for pos, level in aspiration_keyframes(segments, bounds, sample_rate)]
    frication = interpolate(frication_keyframes(segments, bounds, sample_rate), n_samples)
    n_bumps = frication.shape[1] // 3

    return ParameterTracks(
        f0=interpolate(pitch, n_samples)[:,0],
        formant_frequencies=formants[:, :n],
        formant_bandwidths=formants[:, n:],
        voicing_amplitude=interpolate(voicing, n_samples)[:, 0],
        nasal_zero_frequency=interpolate(nasal_zero, n_samples)[:, 0],
        noise_amplitude=interpolate(noise, n_samples)[:, 0],
        aspiration_amplitude=interpolate(aspiration, n_samples)[:, 0],
        frication_frequencies=frication[:, :n_bumps],
        frication_bandwidths=frication[:, n_bumps : 2 * n_bumps],
        frication_gains=frication[:, 2 * n_bumps :],
    )