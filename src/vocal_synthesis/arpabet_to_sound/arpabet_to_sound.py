import numpy as np

from .parameters import build_tracks
from .prosody import assign_prosody


def arpabet_to_sound(arpabet: list[str]) -> np.ndarray:
    """The full pipeline: ARPAbet -> timed segments -> parameter tracks ->
    samples. The first two stages are still stubs; see PLAN.md."""
    segments = assign_prosody(arpabet)
    tracks = build_tracks(segments)  # noqa: F841 (used once milestone 3 synthesizes from it)
    # TODO (milestone 3): synthesize from tracks once the resonators accept per-sample values
    raise NotImplementedError("Synthesizing from tracks is milestone 3 in PLAN.md")
