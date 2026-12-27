"""Prosody (milestones 4 and 8): decide how long each phoneme lasts, what
pitch the voice is at and how loud each vowel is, turning a flat ARPAbet list
into timed segments.

Each sentence goes through two passes, because pitch depends on timing:
  1. durations: each token -> a Segment with a duration (punctuation -> pause).
                Unstressed vowels ("ER0") are shorter and quieter
  2. pitch:     voiced segments get pitch targets that drift down over the
                sentence, rising at the end of a question. Vowels with primary
                stress ("EH1") sit above that line, so the stressed syllable of
                each word stands out
"""

from dataclasses import dataclass, field

from .phoneme_targets import (
    DIPHTHONGS,
    FRICATIVES,
    GLIDES,
    LIQUIDS,
    MONOPHTHONGS,
    NASALS,
    STOPS,
    VOICED_FRICATIVES,
    VOICED_STOPS,
)


@dataclass
class Segment:
    """One phoneme (or pause) with its timing.

    pitch_targets are (time_ms, f0_hz) points within the segment; the pitch is
    interpolated between them. An empty list means unvoiced or silent.
    """

    phoneme: str  # ARPAbet without a stress marker ("AH", not "AH0"), or "" for a pause
    duration_ms: float
    pitch_targets: list[tuple[float, float]] = field(default_factory=list)
    stress: int | None = None  # a vowel's 0/1/2 marker; None for consonants, pauses and unmarked vowels
    amplitude: float = 1.0  # loudness relative to the phoneme's usual level (lower when unstressed)


# Matches WORD_BOUNDARY in vocal_synthesis.__main__ (not imported from there, since importing it loads
# CMUdict and both HMMs). Words run together in speech, so it gets no segment.
WORD_BOUNDARY = "|"

# Punctuation -> pause length. Sentence ends get a longer pause than breaks within a sentence.
PAUSE_MS = {",": 200, ";": 250, ":": 250, ".": 500, "!": 500, "?": 500}
SENTENCE_END = {".", "!", "?"}

# Base durations by phoneme class, from the ranges in PLAN.md (milestone 4). The short vowels are the lax
# vowels, which English keeps shorter than the others.
SHORT_VOWELS = {"IH", "EH", "AH", "UH"}
CLASS_DURATION_MS = [
    (SHORT_VOWELS, 100),
    (MONOPHTHONGS - SHORT_VOWELS, 160),
    (DIPHTHONGS, 190),
    (NASALS, 70),
    (LIQUIDS, 70),
    (GLIDES, 60),  # a quick glide into the next vowel
    (FRICATIVES - VOICED_FRICATIVES, 90),
    (VOICED_FRICATIVES, 70),  # the voiced ones are shorter, as in real speech
    # Each stop or affricate's total; stops.py splits it into closure, burst and aspiration. P T K's include
    # about 50 ms of release before the vowel, which is why they're longer.
    (STOPS - VOICED_STOPS, 100),
    (VOICED_STOPS, 75),
    ({"CH"}, 100),
    ({"JH"}, 80),
]
DURATION_MS = {phoneme: ms for phonemes, ms in CLASS_DURATION_MS for phoneme in phonemes}

# Klatt's clause-final lengthening: the last vowel before a pause is held longer. It's one of the strongest
# cues that a phrase has ended.
PRE_PAUSE_LENGTHENING = 1.4

# Pitch declines over each sentence, then resets for the next one (declination). Questions rise at the end
# instead of falling.
SENTENCE_START_F0 = 130.0
SENTENCE_END_F0 = 100.0
QUESTION_END_F0 = 160.0

# How stress changes a vowel, by its marker: 1 primary, 2 secondary, 0 unstressed. A vowel with no marker
# (typed by hand, e.g. --arpabet "AA S AA") counts as primary, so it sounds just as it did before stress.
# Unstressed vowels are shorter (Klatt's duration rules shorten them to about 0.5-0.7) and quieter (about
# 4 dB at 0.6). Tune by ear.
STRESS_DURATION = {1: 1.0, 2: 0.85, 0: 0.7}
STRESS_AMPLITUDE = {1: 1.0, 2: 0.85, 0: 0.6}
# How far above the falling sentence line a vowel with primary stress sits (a "pitch accent"). It's what
# makes the stressed syllable of each word stand out ("PEP-per"). Vowels without a marker get none, since
# nothing says which of them should stand out. Too high and speech sounds sing-song; tune by ear.
ACCENT_HZ = 15.0

# At the start of a word (which includes after a pause), DH is said as a quick stop with the tongue against
# the teeth, much like D: "the" is nearly "duh". Synthesized as the soft fricative there, it sounded like L
# ("luh", "lat"). In the middle of a word ("other") it stays a fricative.
WORD_INITIAL_STOPS = {"DH": "D"}

VOWELS = MONOPHTHONGS | DIPHTHONGS
# The vocal folds don't vibrate for these, so they get no pitch targets and pitch glides across them.
UNVOICED = {"P", "T", "K", "F", "TH", "S", "SH", "HH", "CH"}


def assign_prosody(arpabet: list[str]) -> list[Segment]:
    """ARPAbet from text_to_arpabet -> timed segments with pitch targets.

    ["AY", "|", "OW", "|", "Y", "UW", "."] -> AY, OW, Y, UW and a 500 ms pause,
    with UW lengthened (the last vowel before the pause) and the pitch falling
    from 130 to 100 Hz.
    """
    segments = []
    for sentence in split_sentences(arpabet):
        sentence_segments = assign_durations(sentence)
        assign_pitch(sentence_segments, question=sentence[-1] == "?")
        segments.extend(sentence_segments)
    return segments


def split_sentences(arpabet: list[str]) -> list[list[str]]:
    """Split after each . ! ?, keeping the punctuation with its sentence. Text
    after the last one (input without final punctuation) is its own sentence.

    Splitting happens on tokens rather than segments because a pause segment
    doesn't record whether a ? made it.
    """
    sentences = [[]]
    for token in arpabet:
        sentences[-1].append(token)
        if token in SENTENCE_END:
            sentences.append([])
    return [sentence for sentence in sentences if sentence]


def parse_token(token: str) -> tuple[str, int | None]:
    """Split a stress marker off a vowel: "AH0" -> ("AH", 0), "AH" -> ("AH", None),
    "S" -> ("S", None). Only vowels can be stressed.
    """
    if token[-1:] in ("0", "1", "2"):
        phoneme = token[:-1]
        if phoneme not in VOWELS:
            raise ValueError(f"Only vowels carry stress, not {token!r}")
        return phoneme, int(token[-1])
    return token, None


def assign_durations(arpabet: list[str]) -> list[Segment]:
    """Tokens -> segments with base durations (shortened for unstressed vowels),
    then clause-final lengthening.

    The end of the list counts as a pause even without punctuation, since
    nothing follows it.

    A DH that starts a word becomes D (WORD_INITIAL_STOPS).
    """
    segments = []
    word_start = True
    for token in arpabet:
        if token == WORD_BOUNDARY:
            word_start = True
            continue
        if token in PAUSE_MS:
            segments.append(Segment("", PAUSE_MS[token]))
            word_start = True
        else:
            phoneme, stress = parse_token(token)
            if word_start:
                phoneme = WORD_INITIAL_STOPS.get(phoneme, phoneme)
            word_start = False
            if phoneme not in DURATION_MS:
                raise ValueError(f"Unknown ARPAbet token {token!r}")
            level = 1 if stress is None else stress
            segments.append(Segment(
                phoneme,
                DURATION_MS[phoneme] * STRESS_DURATION[level],
                stress=stress,
                amplitude=STRESS_AMPLITUDE[level],
            ))

    # Walking backwards, the first vowel after each pause (or the end) is the last one before it.
    before_pause = True
    for segment in reversed(segments):
        if segment.phoneme == "":
            before_pause = True
        elif before_pause and segment.phoneme in VOWELS:
            segment.duration_ms *= PRE_PAUSE_LENGTHENING
            before_pause = False
    return segments


def assign_pitch(segments: list[Segment], question: bool = False) -> None:
    """Give each voiced segment in one sentence a pitch target at its middle,
    falling in a straight line over time from SENTENCE_START_F0 at the first
    voiced segment's middle to SENTENCE_END_F0 at the last one's.

    Vowels with primary stress sit ACCENT_HZ above that line.

    In a question, the last voiced segment rises to QUESTION_END_F0 instead.
    It gets two targets, early and late, so the rise happens within it.

    One target per segment (not one at each end) keeps two targets from ever
    landing on the same sample where segments meet.
    """
    # Middle of each voiced segment, in ms from the start of the sentence.
    voiced = []
    elapsed = 0.0
    for segment in segments:
        if segment.phoneme != "" and segment.phoneme not in UNVOICED:
            voiced.append((segment, elapsed + segment.duration_ms / 2))
        elapsed += segment.duration_ms
    if not voiced:
        return

    end_f0 = QUESTION_END_F0 if question else SENTENCE_END_F0
    if len(voiced) == 1:
        # Nothing to decline across, so the fall (or rise) happens within the one segment.
        segment = voiced[0][0]
        segment.pitch_targets = _glide(segment, SENTENCE_START_F0, end_f0)
        return

    first, last = voiced[0][1], voiced[-1][1]
    for segment, middle in voiced:
        progress = (middle - first) / (last - first)
        f0 = SENTENCE_START_F0 + progress * (SENTENCE_END_F0 - SENTENCE_START_F0)
        if segment.stress == 1:
            f0 += ACCENT_HZ
        segment.pitch_targets = [(segment.duration_ms / 2, f0)]

    if question:
        # The decline still reaches its low point in the last segment, then rises: the fall-then-rise of a
        # yes/no question.
        segment = voiced[-1][0]
        segment.pitch_targets = _glide(segment, SENTENCE_END_F0, QUESTION_END_F0)


def _glide(segment: Segment, start_f0: float, end_f0: float) -> list[tuple[float, float]]:
    """Two pitch targets that move from start_f0 to end_f0 within one segment."""
    return [(segment.duration_ms * 0.2, start_f0), (segment.duration_ms * 0.9, end_f0)]
