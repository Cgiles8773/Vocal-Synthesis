"""Parameter tracks (milestone 3): per-phoneme targets -> smooth,
sample-by-sample values the synthesizer can follow."""

from dataclasses import dataclass

import numpy as np

from .prosody import Segment


@dataclass
class ParameterTracks:
    """Every synthesizer control as one value per sample.

    formant_frequencies and formant_bandwidths have shape (n_samples, n_formants).
    """

    f0: np.ndarray
    formant_frequencies: np.ndarray
    formant_bandwidths: np.ndarray
    voicing_amplitude: np.ndarray  # how much glottal source to use (0 for silence)
    # TODO (milestone 6): noise_amplitude for fricatives and aspiration


def build_tracks(segments: list[Segment]) -> ParameterTracks:
    """Look up each segment's targets, hold them through the middle of the
    segment, and interpolate between neighbors across each boundary.

    TODO (milestone 3): this is where speech becomes intelligible. Listeners
      recognize consonants mostly from how the formants move into and out of
      them, not from the steady parts.
    """
    raise NotImplementedError("Parameter tracks are milestone 3 in PLAN.md")
