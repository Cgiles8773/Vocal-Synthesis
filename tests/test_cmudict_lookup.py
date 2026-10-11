"""
Tests for cmudict_lookup.py.

Run with: python -m pytest src/testing/test_cmudict_lookup.py -v
(from the project root; pyproject.toml puts src/ on the import path)
"""

import pytest
from nltk.corpus import cmudict

from vocal_synthesis import cmudict_lookup as cl

DICTIONARY = cmudict.dict()


def pron(word, tag):
    idx = cl.resolve_heteronym_index(word, tag)
    return " ".join(DICTIONARY[word][idx])


# --- table integrity ---


@pytest.mark.parametrize("word", sorted(cl.HETERONYM_POS_MAP))
def test_indices_in_range(word):
    n = len(DICTIONARY.get(word, []))
    for cls, idx in cl.HETERONYM_POS_MAP[word].items():
        assert 0 <= idx < n, f"{word}[{cls}] = {idx}, cmudict has {n} entries"


@pytest.mark.parametrize("word", sorted(cl.HETERONYM_POS_MAP))
def test_every_entry_has_default(word):
    assert "default" in cl.HETERONYM_POS_MAP[word]


def test_mapped_words_are_heteronyms():
    assert set(cl.HETERONYM_POS_MAP) <= set(cl.HETERONYM)


def test_every_multi_pronunciation_heteronym_is_mapped():
    missing = [
        w
        for w in cl.HETERONYM
        if len(DICTIONARY.get(w, [])) >= 2 and w not in cl.HETERONYM_POS_MAP
    ]
    assert missing == []


def test_single_entry_heteronyms_are_not_mapped():
    # These must fall back to cmudict's one entry rather than be mapped.
    for word in ("house", "mouth", "affect", "row", "export"):
        assert word not in cl.HETERONYM_POS_MAP
        assert cl.resolve_heteronym_index(word, "VB") is None


# --- tag classes ---


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("NN", "noun"),
        ("NNS", "noun"),
        ("NNP", "proper"),
        ("NNPS", "proper"),
        ("VBD", "verb_past"),
        ("VBN", "verb_past"),
        ("VB", "verb"),
        ("VBP", "verb"),
        ("VBZ", "verb"),
        ("VBG", "verb"),
        ("JJ", "adj"),
        ("JJS", "adj"),
        ("RB", "adv"),
        ("DT", "other"),
        (None, "other"),
    ],
)
def test_penn_to_class(tag, expected):
    assert cl.penn_to_class(tag) == expected


# --- behaviour ---


@pytest.mark.parametrize(
    "word, tag, expected",
    [
        ("read", "VBD", "R EH1 D"),
        ("read", "VBN", "R EH1 D"),
        ("read", "VB", "R IY1 D"),
        ("read", "VBP", "R IY1 D"),
        ("record", "NN", "R EH1 K ER0 D"),
        ("record", "VB", "R AH0 K AO1 R D"),
        ("record", "VBD", "R AH0 K AO1 R D"),  # verb_past falls back to verb
        ("live", "JJ", "L AY1 V"),
        ("live", "VBP", "L IH1 V"),
        ("polish", "NNP", "P OW1 L IH0 SH"),
        ("polish", "NN", "P AA1 L IH0 SH"),
        ("polish", "VB", "P AA1 L IH0 SH"),
        ("object", "NNP", "AA1 B JH EH0 K T"),  # proper falls back to noun/default
        ("use", "NN", "Y UW1 S"),
        ("use", "VB", "Y UW1 Z"),
        ("wound", "VBD", "W AW1 N D"),
        ("wound", "NN", "W UW1 N D"),
    ],
)
def test_resolves_pronunciation(word, tag, expected):
    assert pron(word, tag) == expected


def test_unmapped_tag_uses_default():
    entry = cl.HETERONYM_POS_MAP["record"]
    assert cl.resolve_heteronym_index("record", "DT") == entry["default"]
    assert cl.resolve_heteronym_index("record", None) == entry["default"]


def test_non_heteronym_returns_none():
    assert cl.resolve_heteronym_index("cat", "NN") is None
