"""Acoustic targets for each ARPAbet phoneme: the formant frequencies and
bandwidths the vocal tract aims for while producing it. See PLAN.md for what
formants are and where the numbers come from."""

# The 39 CMUdict phonemes, grouped by how they're synthesized. Each group is a milestone in PLAN.md.
MONOPHTHONGS = {"AA", "AE", "AH", "AO", "EH", "ER", "IH", "IY", "UH", "UW"}
DIPHTHONGS = {"AW", "AY", "EY", "OW", "OY"}
NASALS = {"M", "N", "NG"}
LIQUIDS = {"L", "R"}
GLIDES = {"W", "Y"}
FRICATIVES = {"DH", "F", "HH", "S", "SH", "TH", "V", "Z", "ZH"}
STOPS = {"B", "D", "G", "K", "P", "T"}
AFFRICATES = {"CH", "JH"}

# (frequency_hz, bandwidth_hz) for F1, F2 and F3.
# F1 jaw (up = open), F2 tongue (up = forward), F3 drops for R and ER
# Frequencies are adult male averages from Hillenbrand et al. (1995). Bandwidths are the same for every
# vowel (B1 60, B2 90, B3 150), widening with each formant: vowel identity depends on where the formants
# are, not how wide they are, so per-vowel bandwidths are a later refinement.
VOWEL_FORMANTS: dict[str, list[tuple[float, float]]] = {
    #Arpabet: [F1: (frequency, bandwidth), ...]
    # freq: Where that formants peak sits
    # bandwidth: how wide the peak is
    "AA": [(768, 60), (1333, 90), (2522, 150)], #balm, bot
    "AE": [(588, 60), (1952, 90), (2601, 150)],  # bat
    "AH": [(623, 60), (1200, 90), (2550, 150)],  # buck
    "AO": [(652, 60), (997, 90), (2538, 150)],  # caught, story
    "EH": [(580, 60), (1799, 90), (2605, 150)],  # bet
    "ER": [(474, 60), (1379, 90), (1710, 150)],  # bird, forword
    "IH": [(427, 60), (2034, 90), (2684, 150)],  # bit
    "IY": [(342, 60), (2322, 90), (3000, 150)],  # beat
    "UH": [(469, 60), (1122, 90), (2434, 150)],  # book
    "UW": [(378, 60), (997, 90), (2343, 150)]    # boot
}

# Each diphthong glides from one monophthong's targets to another's, e.g. AY ("eye") starts near AA
# and ends near IY. Endpoints are approximations, since real diphthongs rarely reach the second vowel.
DIPHTHONG_ENDPOINTS: dict[str, tuple[str, str]] = {
    "AY": ("AA", "IY"),  # bite
    "AW": ("AA", "UW"),  # bout
    "OY": ("AO", "IY"),  # boy
    "EY": ("EH", "IY"),  # bait
    "OW": ("AH", "UW"),  # boat
}

# Targets for the voiced, vowel-like consonants, in the same format as VOWEL_FORMANTS. Values are
# approximately Klatt's (1980) parameter tables for a male voice; NG's are an estimate (the back of the
# tongue brings F2 and F3 close together). Each is held briefly, so the glides into and out of it carry most
# of the information:
#   - W and Y are quick versions of UW and IY, with an even lower F1 (the mouth is more closed)
#   - L and R share F1 and F2; R's very low F3 (about 1400 Hz) is what makes it sound like R
#   - M, N and NG have nearly the same murmur; they're told apart by their F2 (lips M, tongue tip N,
#     tongue back NG), which the neighboring vowels glide toward
CONSONANT_FORMANTS: dict[str, list[tuple[float, float]]] = {
    "W": [(290, 50), (610, 80), (2150, 60)],  # we
    "Y": [(260, 40), (2070, 250), (3020, 500)],  # you
    "L": [(310, 50), (1050, 100), (2880, 280)],  # let
    "R": [(310, 70), (1060, 100), (1380, 120)],  # red
    "M": [(480, 40), (1270, 200), (2130, 200)],  # me
    "N": [(480, 40), (1340, 300), (2470, 300)],  # no
    "NG": [(480, 40), (1900, 300), (2400, 300)],  # sing
}

# Where the nasal zero (an antiresonance: a dip in the spectrum, see synthesizer.antiresonator) moves during
# M, N and NG. The rest of the time it sits on the nasal pole and cancels it out.
NASAL_ZERO_HZ = 450
