"""Stress markers on ARPAbet vowels.

CMUdict marks every vowel with how strongly it's stressed: 1 primary ("PEP" in
"pepper", EH1), 2 secondary, 0 unstressed (ER0). The synthesizer uses them to
make stressed syllables longer, higher and louder.

The letter to ARPAbet HMM is trained on unmarked phonemes, so the words it
generates need stress added by a rule instead.
"""

# The 15 ARPAbet vowels: the only phonemes that carry a stress marker.
VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}


def add_default_stress(pron: list[str]) -> list[str]:
    """Mark the first vowel stressed (1) and every other vowel unstressed (0).

    A rule of thumb: most English words of two syllables, and many longer ones,
    are stressed on the first syllable ("PEPper", "TAble", "HAPpy"). It's wrong
    for words like "aBOUT" or "toDAY", but better than stressing nothing.
    ["P", "EH", "P", "ER"] -> ["P", "EH1", "P", "ER0"]
    """
    marked = []
    stressed = False
    for phoneme in pron:
        if phoneme in VOWELS:
            marked.append(phoneme + ("0" if stressed else "1"))
            stressed = True
        else:
            marked.append(phoneme)
    return marked
