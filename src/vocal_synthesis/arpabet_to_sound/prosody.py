"""Prosody (milestone 4): decide how long each phoneme lasts and what pitch
the voice is at, turning a flat ARPAbet list into timed segments."""

from dataclasses import dataclass, field


@dataclass
class Segment:
    """One phoneme (or pause) with its timing.

    pitch_targets are (time_ms, f0_hz) points within the segment; the pitch is
    interpolated between them. An empty list means unvoiced or silent.
    """

    phoneme: str  # ARPAbet, or "" for a pause
    duration_ms: float
    pitch_targets: list[tuple[float, float]] = field(default_factory=list)


def assign_prosody(arpabet: list[str]) -> list[Segment]:
    """ARPAbet from text_to_arpabet -> timed segments.

    TODO (milestone 4):
      - Durations from a per-phoneme lookup table (PLAN.md has starting values)
      - Punctuation -> pause segments: "," shorter than "."
      - WORD_BOUNDARY ("|") -> no segment (zero duration)
      - Pitch: start around 130 Hz and fall over the sentence (declination),
        rising at the end for "?"
    """
    raise NotImplementedError("Prosody is milestone 4 in PLAN.md")
