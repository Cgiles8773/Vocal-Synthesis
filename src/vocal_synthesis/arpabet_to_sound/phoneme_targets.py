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
# The vocal folds vibrate during these while the hiss plays: Z is a voiced S, ZH a voiced SH, V a voiced F,
# DH a voiced TH.
VOICED_FRICATIVES = {"DH", "V", "Z", "ZH"}
# HH is breath through an open mouth that's already shaped for whatever comes next: a whispered start of the
# next vowel. It has no formant targets of its own; it takes the next phoneme's.
ASPIRATES = {"HH"}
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

# Targets for the consonants, in the same format as VOWEL_FORMANTS. Values are
# approximately Klatt's (1980) parameter tables for a male voice; NG's are an estimate (the back of the
# tongue brings F2 and F3 close together). Each is held briefly, so the glides into and out of it carry most
# of the information:
#   - W and Y are quick versions of UW and IY, with an even lower F1 (the mouth is more closed)
#   - L and R share F1 and F2; R's very low F3 (about 1400 Hz) is what makes it sound like R
#   - M, N and NG have nearly the same murmur; they're told apart by their F2 (lips M, tongue tip N,
#     tongue back NG), which the neighboring vowels glide toward
#   - the fricatives' formants are barely heard during the hiss itself (not at all for the unvoiced ones).
#     They're where the mouth is shaped, though, so the neighboring vowels glide toward them. For F/TH and
#     V/DH, whose hiss is nearly the same, that glide is most of the difference: F2 rises less into F and V
#     (lips) than into TH and DH (tongue between the teeth). The voiced ones have a narrower B1, since the
#     glottis is mostly closed
CONSONANT_FORMANTS: dict[str, list[tuple[float, float]]] = {
    "W": [(290, 50), (610, 80), (2150, 60)],  # we
    "Y": [(260, 40), (2070, 250), (3020, 500)],  # you
    "L": [(310, 50), (1050, 100), (2880, 280)],  # let
    "R": [(310, 70), (1060, 100), (1380, 120)],  # red
    "M": [(480, 40), (1270, 200), (2130, 200)],  # me
    "N": [(480, 40), (1340, 300), (2470, 300)],  # no
    "NG": [(480, 40), (1900, 300), (2400, 300)],  # sing
    "S": [(320, 200), (1390, 80), (2530, 200)],  # see
    "SH": [(300, 200), (1840, 100), (2750, 300)],  # she
    "Z": [(240, 70), (1390, 60), (2530, 180)],  # zoo
    "ZH": [(300, 60), (1840, 100), (2750, 300)],  # measure
    "F": [(340, 200), (1100, 120), (2080, 150)],  # fee
    "V": [(220, 60), (1100, 90), (2080, 120)],  # vee
    "TH": [(320, 200), (1290, 90), (2540, 200)],  # thin
    "DH": [(270, 60), (1290, 80), (2540, 170)],  # the
}

# The hiss of each fricative: noise shaped by a few broad bumps, as (frequency_hz, bandwidth_hz, gain_db).
# Gains set both the shape of the hiss and how loud it is: as set, S is about 10 dB quieter than AA and SH
# about 7 dB quieter (SH is louder than S in real speech too). A bump's loudness also grows with its
# bandwidth, since a wider bump lets through more noise. The bumps are added together (synthesizer.parallel_bank) rather than chained like the vowel formants.
# Every fricative has the same number of bumps, so they fit in one parameter track; a bump can be turned
# down to nothing with a very low gain. Tune by ear:
#   - S: the tongue tip makes a narrow gap near the teeth, so the hiss is high, from about 4.5 kHz up
#   - SH: the gap is further back, behind a larger space, so the hiss is lower (2.5-4 kHz) and louder
FRICATION: dict[str, list[tuple[float, float, float]]] = {
    "S": [(5000, 1200, -13), (6800, 1500, -11)],
    "SH": [(2700, 600, -1), (4200, 1500, -9)],
    "Z": [(5000, 1200, -19), (6800, 1500, -17)],
    "ZH": [(2700, 600, -7), (4200, 1500, -15)],
    "F": [(3000, 3000, -25), (6000, 3000, -25)],
    "TH": [(3500, 3000, -27), (6500, 3000, -25)],
    "V": [(3000, 3000, -31), (6000, 3000, -31)],
    "DH": [(3500, 3000, -33), (6500, 3000, -31)],
}

# Where the nasal zero (an antiresonance: a dip in the spectrum, see synthesizer.antiresonator) moves during
# M, N and NG. The rest of the time it sits on the nasal pole and cancels it out.
NASAL_ZERO_HZ = 450
