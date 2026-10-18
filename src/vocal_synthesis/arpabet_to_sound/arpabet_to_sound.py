import numpy as np

from .parameters import build_tracks
from .prosody import assign_prosody
from .synthesizer import synthesize_tracks


def arpabet_to_sound(arpabet: list[str]) -> np.ndarray:
    """The full pipeline: ARPAbet -> timed segments -> parameter tracks -> samples."""
    segments = assign_prosody(arpabet)
    tracks = build_tracks(segments)
    return synthesize_tracks(tracks)
