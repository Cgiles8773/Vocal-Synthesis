"""Source-filter synthesis: a glottal source (the buzz of the vocal folds)
shaped by a cascade of formant resonators (the vocal tract). See PLAN.md for
the theory behind each function."""

import numpy as np

from .phoneme_targets import VOWEL_FORMANTS

# 16 kHz covers everything up to 8 kHz (the Nyquist frequency), which holds nearly all the information in
# speech. Klatt (1980) used 10 kHz; 16 kHz leaves room for S and SH, whose energy sits around 4-8 kHz.
SAMPLE_RATE = 16_000

# F4 and F5 barely change from phoneme to phoneme, so they're fixed rather than looked up. They add the
# high frequency "brightness" a voice has. Klatt's (1980) defaults for a male voice.
FIXED_FORMANTS = [(3300, 250), (3750, 200)]

# Klatt's (1980) nasal pole-zero pair. The nasal pole (a resonance) stays here; the nasal zero sits on it,
# cancelling it exactly, except during nasals, when it moves up (NASAL_ZERO_HZ in phoneme_targets.py).
NASAL_POLE_HZ = 270
NASAL_BANDWIDTH = 100

# The noise for fricatives comes from a random number generator. A fixed seed means the same input always
# gives exactly the same audio, which keeps tests and listening comparisons repeatable.
NOISE_SEED = 0
# Scales the noise to roughly the vowels' level: a 0 dB frication bump 1200 Hz wide comes out about as loud
# as AA. To make one fricative louder or quieter, change its gains in FRICATION (phoneme_targets.py).
NOISE_LEVEL = 0.06
# Scales the breath noise of HH, which goes through the formants (the cascade) like the voice does, rather
# than through the parallel bank.
ASPIRATION_LEVEL = 0.002
# In voiced fricatives (Z ZH V DH), the hiss drops by this fraction while the vocal folds are closed, since
# there's less air flowing to make it. That pulsing at the pitch is what makes the buzz and the hiss sound
# like one sound rather than two at once (Klatt 1980 uses 50%).
VOICED_NOISE_DIP = 0.5

# The fraction of each pitch period the vocal folds are open (see glottal_source).
OPEN_QUOTIENT = 0.6

# Fade in/out length. Starting or stopping a waveform abruptly makes an audible click.
FADE_SECONDS = 0.01


def glottal_phase(
    f0: float | np.ndarray, n_samples: int, sample_rate: int = SAMPLE_RATE
) -> np.ndarray:
    """Where each sample falls within its pitch period, running 0 -> 1 over each one.

    Accumulating the phase (rather than computing n * f0 / sr) keeps the pulses
    evenly spaced when f0 changes over time.
    """
    f0 = np.broadcast_to(np.asarray(f0, dtype=float), (n_samples,))
    return np.cumsum(f0 / sample_rate) % 1.0


def glottal_source(
    f0: float | np.ndarray,
    n_samples: int,
    sample_rate: int = SAMPLE_RATE,
    open_quotient: float = OPEN_QUOTIENT,
    speed_quotient: float = 2.0,
) -> np.ndarray:
    """Voiced excitation: a train of Rosenberg glottal pulses at pitch f0 (Hz),
    differentiated to model radiation from the lips.

    f0 can be a single value or one value per sample, so pitch contours work later
    without changing this function. Each period is split into:
      - opening: airflow rises smoothly as the vocal folds part
      - closing: airflow falls, faster than it rose (speed_quotient = rise / fall)
      - closed:  no airflow for the rest of the period (open_quotient = open / period)
    """
    phase = glottal_phase(f0, n_samples, sample_rate)

    rise = open_quotient * speed_quotient / (1 + speed_quotient)
    fall = open_quotient - rise
    flow = np.zeros(n_samples)
    opening = phase < rise
    flow[opening] = 0.5 * (1 - np.cos(np.pi * phase[opening] / rise))
    closing = (phase >= rise) & (phase < open_quotient)
    flow[closing] = np.cos(0.5 * np.pi * (phase[closing] - rise) / fall)

    # Sound radiating from the lips boosts high frequencies by about 6 dB per octave, which is
    # approximately a derivative. The first difference is the discrete version.
    return np.diff(flow, prepend=0.0)


def resonator(
    signal: np.ndarray,
    frequency: float | np.ndarray,
    bandwidth: float | np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Klatt's (1980) second-order digital resonator: passes energy near
    `frequency` and attenuates the rest. `bandwidth` sets how sharp the peak is.

        y[n] = A*x[n] + B*y[n-1] + C*y[n-2]

    frequency and bandwidth can be single values or one value per sample, so a
    formant can glide from one phoneme's target to the next. One call filters
    one formant; synthesize_vowel loops over the formants.
    """
    n_samples = len(signal)
    frequency = np.broadcast_to(np.asarray(frequency, dtype=float), (n_samples,))
    bandwidth = np.broadcast_to(np.asarray(bandwidth, dtype=float), (n_samples,))

    # T converts Hz to per-sample units. Each sample, the ringing advances by the angle
    # 2*pi*frequency*T and shrinks by r = exp(-pi*bandwidth*T).
    T = 1 / sample_rate
    C = -np.exp(-2 * np.pi * bandwidth * T)  # -r^2: damping, set by bandwidth alone
    B = (
        2 * np.exp(-np.pi * bandwidth * T) * np.cos(2 * np.pi * frequency * T)
    )  # 2r*cos: where it rings
    A = (
        1 - B - C
    )  # unity gain at 0 Hz, so chaining resonators doesn't blow up the level

    out = np.empty(n_samples)
    # y1 and y2 carry straight through any change in frequency or bandwidth. Resetting them at a phoneme
    # boundary would make a click.
    y1 = y2 = 0.0
    # Each output depends on the previous two, so this can't be vectorized with numpy; only the
    # coefficients above can. Plain Python floats are much faster to index than numpy arrays here.
    for n, (x, a, b, c) in enumerate(
        zip(signal.tolist(), A.tolist(), B.tolist(), C.tolist())
    ):
        y = a * x + b * y1 + c * y2
        out[n] = y
        y2, y1 = y1, y
    return out


def antiresonator(
    signal: np.ndarray,
    frequency: float | np.ndarray,
    bandwidth: float | np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Klatt's (1980) antiresonator: the opposite of resonator(). It makes a dip
    in the spectrum at `frequency`, the way the nasal cavity soaks up energy
    when the soft palate lowers during M, N and NG.

    It undoes a resonator with the same frequency and bandwidth exactly: solving
    the resonator equation y = A*x + B*y1 + C*y2 for x gives

        y[n] = (x[n] - B*x[n-1] - C*x[n-2]) / A

    Each output depends only on inputs, never on earlier outputs, so unlike the
    resonator this can be computed for every sample at once.
    """
    n_samples = len(signal)
    frequency = np.broadcast_to(np.asarray(frequency, dtype=float), (n_samples,))
    bandwidth = np.broadcast_to(np.asarray(bandwidth, dtype=float), (n_samples,))

    # The same coefficients as resonator().
    T = 1 / sample_rate
    C = -np.exp(-2 * np.pi * bandwidth * T)
    B = 2 * np.exp(-np.pi * bandwidth * T) * np.cos(2 * np.pi * frequency * T)
    A = 1 - B - C

    x1 = np.concatenate([[0.0], signal[:-1]])  # x[n-1]
    x2 = np.concatenate([[0.0, 0.0], signal[:-2]])[:n_samples]  # x[n-2]
    return (signal - B * x1 - C * x2) / A


def peak_gain(
    frequency: float | np.ndarray,
    bandwidth: float | np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> float | np.ndarray:
    """How much resonator() amplifies its own frequency.

    resonator() is scaled to pass 0 Hz unchanged, so its peak height depends on
    where the peak is and how narrow it is. Dividing by this makes the peak 1
    instead, so a gain in a table means the same thing for every bump. (A wide
    resonator close to 8 kHz peaks slightly off its frequency; this is the gain
    at the frequency itself.)
    """
    T = 1 / sample_rate
    C = -np.exp(-2 * np.pi * np.asarray(bandwidth) * T)
    B = 2 * np.exp(-np.pi * np.asarray(bandwidth) * T) * np.cos(2 * np.pi * np.asarray(frequency) * T)
    A = 1 - B - C
    # The resonator's response at `frequency`: the equation in resonator() with every y[n-k] replaced by
    # y[n] * z^k, where z is one sample's turn of a sine wave at that frequency.
    z = np.exp(-2j * np.pi * np.asarray(frequency) * T)
    return np.abs(A / (1 - B * z - C * z * z))


def parallel_bank(
    signal: np.ndarray,
    frequencies: np.ndarray,
    bandwidths: np.ndarray,
    gains: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Klatt's (1980) parallel branch: run `signal` through several resonators
    side by side and add the results, each scaled by its own gain.

    The cascade (one resonator after another) suits vowels, whose formant
    levels follow automatically from their frequencies. Fricatives are a few
    broad bumps of hiss whose levels have to be set independently, which is
    what separate gains allow.

    All arguments after `signal` have shape (n_samples, n_resonators); gains are
    linear, with 1 meaning the resonator's peak passes at its input level.
    Following Klatt, the input is differentiated first (cutting low
    frequencies, which hiss doesn't have), and every other resonator's sign is
    flipped: neighboring resonators are out of step with each other between
    their peaks, and flipping the sign keeps them from cancelling out there.
    """
    signal = np.diff(signal, prepend=0.0)
    out = np.zeros(len(signal))
    for k in range(frequencies.shape[1]):
        sign = (-1) ** k
        scale = sign * gains[:, k] / peak_gain(frequencies[:, k], bandwidths[:, k], sample_rate)
        out += scale * resonator(signal, frequencies[:, k], bandwidths[:, k], sample_rate)
    return out


def fade(signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Ramp the first and last FADE_SECONDS in and out to avoid clicks."""
    n = min(int(FADE_SECONDS * sample_rate), len(signal) // 2)
    envelope = np.ones(len(signal))
    ramp = np.linspace(0.0, 1.0, n)
    envelope[:n] = ramp
    envelope[len(signal) - n :] = ramp[::-1]
    return signal * envelope


def normalize(signal: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """Scale so the loudest sample is `peak`. Samples outside [-1, 1] clip when
    converted to 16 bit audio, so this leaves some headroom."""
    loudest = np.max(np.abs(signal), initial=0.0)  # initial: an empty signal counts as silent
    return signal * (peak / loudest) if loudest > 0 else signal


def synthesize_vowel(
    phoneme: str,
    duration: float = 1.0,
    f0: float = 120.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """A sustained vowel at a constant pitch: source -> F1..F5 resonators in
    cascade. Returns float samples in [-1, 1]."""
    if phoneme not in VOWEL_FORMANTS:
        raise ValueError(
            f"No formant targets for {phoneme!r} yet; add them to VOWEL_FORMANTS"
        )

    signal = glottal_source(f0, int(duration * sample_rate), sample_rate)
    for frequency, bandwidth in VOWEL_FORMANTS[phoneme] + FIXED_FORMANTS:
        signal = resonator(signal, frequency, bandwidth, sample_rate)
    return normalize(fade(signal, sample_rate))

def synthesize_tracks(tracks, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize from parameter tracks: like synthesize_vowel, but every control can change from sample to sample.

    Two paths, each through its own filters, added at the end:
      - cascade:  glottal pulses (vowels, nasals, liquids, glides, voiced fricatives) plus breath noise
                  (HH) -> nasal pole-zero pair -> formants
      - parallel: hiss (fricatives) -> parallel bank
    Both kinds of noise come from one seeded noise source.
    """
    n_samples = len(tracks.f0)
    # Only generated when some noise is used; otherwise it would all be multiplied by 0.
    uses_noise = tracks.noise_amplitude.any() or tracks.aspiration_amplitude.any()
    noise = np.random.default_rng(NOISE_SEED).standard_normal(n_samples) if uses_noise else np.zeros(n_samples)

    signal = glottal_source(tracks.f0, n_samples, sample_rate) * tracks.voicing_amplitude
    signal = signal + noise * ASPIRATION_LEVEL * tracks.aspiration_amplitude
    # The nasal pole-zero pair: no effect except during nasals, when the zero moves away from the pole.
    signal = resonator(signal, NASAL_POLE_HZ, NASAL_BANDWIDTH, sample_rate)
    signal = antiresonator(signal, tracks.nasal_zero_frequency, NASAL_BANDWIDTH, sample_rate)
    for k in range(tracks.formant_frequencies.shape[1]):
        signal = resonator(signal, tracks.formant_frequencies[:, k],
                           tracks.formant_bandwidths[:, k], sample_rate)
    for frequency, bandwidth in FIXED_FORMANTS:
        signal = resonator(signal, frequency, bandwidth, sample_rate)

    # Skipped when nothing is a fricative: the resonator loop is slow, and the result would be silence.
    if tracks.noise_amplitude.any():
        hiss = noise * NOISE_LEVEL * tracks.noise_amplitude * voiced_noise_envelope(tracks, sample_rate)
        signal = signal + parallel_bank(hiss, tracks.frication_frequencies,
                                        tracks.frication_bandwidths, tracks.frication_gains, sample_rate)
    return normalize(fade(signal, sample_rate))


def voiced_noise_envelope(tracks, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Multiplies the hiss: 1 - VOICED_NOISE_DIP while the vocal folds are
    closed during voicing, 1 otherwise. Unvoiced fricatives have no voicing,
    so their hiss is untouched.
    """
    closed = glottal_phase(tracks.f0, len(tracks.f0), sample_rate) >= OPEN_QUOTIENT
    return np.where(closed & (tracks.voicing_amplitude > 0), 1 - VOICED_NOISE_DIP, 1.0)