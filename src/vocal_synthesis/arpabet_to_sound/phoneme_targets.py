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

# W and Y are vowels said quickly on the way into the next one, so for now they borrow a vowel's targets
# and get their speed from a short duration in prosody.py. Milestone 5 may give them their own.
GLIDE_VOWELS: dict[str, str] = {
    "W": "UW",  # we
    "Y": "IY",  # you
}
