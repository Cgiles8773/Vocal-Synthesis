"""
Tests for pos_tagger_training.py.

Run with: python -m pytest src/testing/test_pos_tagger_training.py -v
(from the project root; pyproject.toml puts src/ on the import path)

These use small, hand-built tagged_sents fixtures rather than the full
treebank corpus, so failures point at the POS-specific preprocessing
(vocabulary, lowercasing, <UNK> folding) rather than requiring you to
reason about NLTK's data. The counting/normalization math itself is
covered by test_hidden_markov_model.py.
"""

import numpy as np
import pytest

import vocal_synthesis.pos_tagger.pos_tagger_training as pt

# A tiny hand-built corpus, shaped exactly like corpus.tagged_sents():
# a list of sentences, each a list of (word, tag) tuples.
# Word frequencies (lowercased) with this fixture, relevant to vocab tests:
#   the: 3, dog: 2, cat: 1, ran: 1, sat: 1, saw: 1
TINY_CORPUS = [
    [("The", "DT"), ("dog", "NN"), ("ran", "VBD")],
    [("The", "DT"), ("cat", "NN"), ("sat", "VBD")],
    [("The", "DT"), ("dog", "NN"), ("saw", "VBD")],
]


@pytest.fixture
def vocabulary():
    return pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)


@pytest.fixture
def known_words(vocabulary):
    return set(vocabulary)


@pytest.fixture
def hmm():
    return pt.train_pos_tagger(TINY_CORPUS, min_word_freq=2)


def test_all_pos_tags_are_unique():
    # Guards against a typo introducing a duplicate tag in POS_TAGS,
    # which would silently merge two tags' counts together.
    assert len(pt.POS_TAGS) == len(set(pt.POS_TAGS))


def test_unk_is_not_a_state():
    # <UNK> is a vocabulary token, not a tag; no training word is ever labeled with it.
    assert pt.UNKNOWN_WORD not in pt.POS_TAGS


@pytest.mark.parametrize("tag", [".", ",", ":", "``", "''", "-LRB-", "-RRB-", "#", "$"])
def test_punctuation_tags_are_states(tag):
    assert tag in pt.POS_TAGS


class TestBuildVocabulary:
    def test_frequent_words_are_included(self, vocabulary):
        # "the" (3x) and "dog" (2x) meet the threshold.
        assert "the" in vocabulary
        assert "dog" in vocabulary

    @pytest.mark.parametrize("rare_word", ["cat", "ran", "sat", "saw"])
    def test_rare_words_are_excluded(self, vocabulary, rare_word):
        # Each of these occurs once -> below threshold.
        assert rare_word not in vocabulary

    def test_words_are_lowercased(self, vocabulary):
        assert "the" in vocabulary
        assert "The" not in vocabulary

    def test_unk_is_in_vocabulary(self, vocabulary):
        # <UNK> needs its own column in B, so it must be a real vocabulary entry.
        assert pt.UNKNOWN_WORD in vocabulary

    def test_no_duplicates(self, vocabulary):
        assert len(vocabulary) == len(set(vocabulary))


class TestWordToToken:
    def test_known_word_maps_to_itself(self, known_words):
        assert pt.word_to_token("dog", known_words) == "dog"

    def test_unknown_word_falls_back_to_unk(self, known_words):
        assert pt.word_to_token("nonexistentword", known_words) == pt.UNKNOWN_WORD

    def test_rare_training_word_falls_back_to_unk(self, known_words):
        # "cat" appeared in training but below min_word_freq, so it was
        # never given its own vocabulary slot -- it should resolve to UNK.
        assert pt.word_to_token("cat", known_words) == pt.UNKNOWN_WORD

    def test_lookup_is_case_insensitive(self, known_words):
        assert pt.word_to_token("DOG", known_words) == "dog"


class TestTrainPosTagger:
    def test_states_are_pos_tags(self, hmm):
        assert hmm.states == list(pt.POS_TAGS)

    def test_observations_are_vocabulary(self, hmm, vocabulary):
        assert hmm.observations == vocabulary

    def test_shapes(self, hmm):
        n, v = len(pt.POS_TAGS), len(hmm.observations)
        assert hmm.pi.shape == (n,)
        assert hmm.A.shape == (n, n)
        assert hmm.B.shape == (n, v)

    def test_rare_words_feed_unk_column(self, hmm):
        # REGRESSION: rare words used to index one column past the end of B.
        # "ran", "sat", "saw" are rare and all tagged VBD, so VBD's most
        # likely emission should be <UNK>.
        vbd = hmm.state_index["VBD"]
        unk = hmm.obs_index[pt.UNKNOWN_WORD]
        assert int(np.argmax(hmm.B[vbd])) == unk

    def test_capitalized_words_count_toward_lowercase_entry(self, hmm):
        # "The" appears only capitalized, but DT should emit "the" most.
        dt = hmm.state_index["DT"]
        assert int(np.argmax(hmm.B[dt])) == hmm.obs_index["the"]

    def test_ignores_non_treebank_tags_without_crashing(self):
        corpus = [[("a", "DT"), ("x", "XX"), ("b", "NN")], [("a", "DT"), ("b", "NN")]]
        hmm = pt.train_pos_tagger(corpus, min_word_freq=1)
        dt, nn = hmm.state_index["DT"], hmm.state_index["NN"]
        # Only the second sentence contributes a DT -> NN transition.
        assert hmm.A[dt, nn] == pytest.approx(1.0, abs=1e-10)

    def test_empty_elements_are_stripped(self):
        corpus = [[("a", "DT"), ("*-1", "-NONE-"), ("b", "NN")]] * 2
        hmm = pt.train_pos_tagger(corpus, min_word_freq=1)
        dt, nn = hmm.state_index["DT"], hmm.state_index["NN"]
        # The trace takes no vocabulary slot, and DT -> NN is counted across it.
        assert "*-1" not in hmm.obs_index
        assert hmm.A[dt, nn] == pytest.approx(1.0, abs=1e-10)
