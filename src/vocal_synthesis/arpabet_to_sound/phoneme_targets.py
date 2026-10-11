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
# Frequencies are adult male averages from Hillenbrand et al. (1995). Bandwidths are typical values in the
# range Klatt (1980) uses: F1 narrowest, widening with each formant.
# TODO (milestone 2): fill in the other monophthongs from Hillenbrand's table.
VOWEL_FORMANTS: dict[str, list[tuple[float, float]]] = {
    "AA": [(768, 90), (1333, 110), (2522, 170)],
}
