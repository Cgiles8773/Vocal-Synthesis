"""
Tests for stress markers: the rule for generated words, and stress surviving
text_to_arpabet.

Run with: python -m pytest tests/test_stress.py -v
"""

from vocal_synthesis.stress import VOWELS, add_default_stress


def test_first_vowel_is_stressed_and_the_rest_are_not():
    assert add_default_stress(["P", "EH", "P", "ER"]) == ["P", "EH1", "P", "ER0"]
    assert add_default_stress(["AH", "B", "AW", "T"]) == ["AH1", "B", "AW0", "T"]  # wrong for "about": a rule of thumb


def test_one_vowel_and_no_vowels():
    assert add_default_stress(["K", "AE", "T"]) == ["K", "AE1", "T"]
    assert add_default_stress(["HH", "M"]) == ["HH", "M"]
    assert add_default_stress([]) == []


def test_every_arpabet_vowel_is_known():
    assert len(VOWELS) == 15 and "ER" in VOWELS and "HH" not in VOWELS


def test_text_to_arpabet_keeps_stress():
    # Loads CMUdict and both HMMs (about a second).
    from vocal_synthesis.__main__ import lookup_cmudict, text_to_arpabet

    # The heteronym the POS tag now decides: the noun is stressed on IN, the verb on SULT.
    assert lookup_cmudict("insult", "NN") == ["IH1", "N", "S", "AH2", "L", "T"]
    assert lookup_cmudict("insult", "VB") == ["IH0", "N", "S", "AH1", "L", "T"]
    assert text_to_arpabet("Pepper.") == ["P", "EH1", "P", "ER0", "."]
