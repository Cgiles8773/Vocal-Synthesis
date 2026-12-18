"""Stops and affricates (milestone 7): split each one into the short events
it's made of, so the parameter tracks can treat each event like a segment.

A stop isn't one steady sound but a sequence:
  1. closure: the lips or tongue seal the mouth. Silence for P T K; for B D G
     the vocal folds keep buzzing faintly behind the seal (a "voice bar")
  2. burst:   the seal opens, and the trapped air pops out as a few ms of noise
  3. aspiration (P T K before a vowel): breath noise while the vocal folds
     get going, heard through the formants as they glide into the vowel.
     This puff is what you feel on your hand saying "pie" but not "spy"

An affricate is a closure released straight into a fricative: CH is a closure
then SH, JH a closure then ZH. What makes CH not SH is the silence before it
and how suddenly the hiss starts.

The closure keeps the stop's own name ("T"), so it uses the stop's formant
targets and voicing. The other events get labels of their own: burst_label("T")
is "T:burst", and every aspiration is ASPIRATION.
"""

from .phoneme_targets import (
    AFFRICATE_RELEASES,
    AFFRICATES,
    GLIDES,
    LIQUIDS,
    STOPS,
    VOICED_STOPS,
)
from .prosody import VOWELS, Segment

# How long the pop of the release lasts.
BURST_MS = 5
# How long the breath after P T K lasts before voicing starts (in phonetics, the voice onset time). English
# P T K before a stressed vowel have about 50-70 ms including the burst. Tune by ear.
ASPIRATION_MS = 45
# Before an unstressed vowel (a 0 marker), the puff is much weaker and shorter: the second P in "pepper"
# barely has one.
UNSTRESSED_ASPIRATION_MS = 15
# P T K are aspirated only when voicing starts right after them: before a vowel, or a liquid or glide
# ("play", "true", "twin", where the L, R or W comes out partly whispered).
ASPIRATED_BEFORE = VOWELS | LIQUIDS | GLIDES
# After S, P T K aren't aspirated ("spy" vs "pie").
UNASPIRATED_AFTER = {"S"}
# The share of an affricate's duration spent on the fricative after the closure.
AFFRICATE_FRICATION = 0.5

ASPIRATION = "aspiration"
_BURST = ":burst"


def burst_label(stop: str) -> str:
    """The label of a stop's burst: "T" -> "T:burst"."""
    return stop + _BURST


def burst_stop(label: str) -> str | None:
    """The stop a burst label belongs to ("T:burst" -> "T"), or None if label isn't a burst."""
    return label[: -len(_BURST)] if label.endswith(_BURST) else None


def is_release(label: str) -> bool:
    """True for the events after a closure that have no formant targets of their
    own (bursts and aspiration): the formants glide straight across them."""
    return label == ASPIRATION or burst_stop(label) is not None


def expand_stops(segments: list[Segment]) -> list[Segment]:
    """Replace each stop with closure, burst and (when aspirated) aspiration
    segments, and each affricate with closure and fricative segments. Other
    segments pass through unchanged.

    Each stop or affricate keeps its total duration, so the timing prosody
    chose doesn't change. Its pitch targets go to whichever part they fall in.
    """
    expanded = []
    for i, segment in enumerate(segments):
        phoneme, duration = segment.phoneme, segment.duration_ms
        if phoneme in STOPS:
            previous = segments[i - 1].phoneme if i > 0 else None
            following = segments[i + 1].phoneme if i + 1 < len(segments) else None
            aspirated = (
                phoneme not in VOICED_STOPS
                and following in ASPIRATED_BEFORE
                and previous not in UNASPIRATED_AFTER
            )
            unstressed = aspirated and following_vowel_stress(segments, i) == 0
            full = UNSTRESSED_ASPIRATION_MS if unstressed else ASPIRATION_MS
            # Short stops (hand-built, or from future duration rules) keep at least a quarter of their time closed.
            aspiration = min(full, duration / 2) if aspirated else 0.0
            burst = min(BURST_MS, duration / 4)
            parts = [(phoneme, duration - burst - aspiration), (burst_label(phoneme), burst)]
            if aspiration:
                parts.append((ASPIRATION, aspiration))
        elif phoneme in AFFRICATES:
            frication = duration * AFFRICATE_FRICATION
            parts = [(phoneme, duration - frication), (AFFRICATE_RELEASES[phoneme], frication)]
        else:
            expanded.append(segment)
            continue
        expanded.extend(split_segment(segment, parts))
    return expanded


def following_vowel_stress(segments: list[Segment], i: int) -> int | None:
    """The stress of the vowel the stop at i releases into: the next segment,
    or the one after a liquid or glide ("play", "twin"). None when there's no
    such vowel, or it has no marker.
    """
    for j in (i + 1, i + 2):
        if j >= len(segments):
            return None
        if segments[j].phoneme in VOWELS:
            return segments[j].stress
        if segments[j].phoneme not in LIQUIDS | GLIDES:
            return None
    return None


def split_segment(segment: Segment, parts: list[tuple[str, float]]) -> list[Segment]:
    """One segment -> consecutive segments with the given (label, duration_ms),
    which add up to the original duration. Each pitch target moves to the part
    it falls in, keeping its time relative to that part's start.
    """
    pieces = []
    start = 0.0
    for index, (label, duration) in enumerate(parts):
        end = start + duration
        last = index == len(parts) - 1
        targets = [
            (time - start, f0)
            for time, f0 in segment.pitch_targets
            if start <= time < end or (last and time >= end)
        ]
        pieces.append(Segment(label, duration, targets, amplitude=segment.amplitude))
        start = end
    return pieces
