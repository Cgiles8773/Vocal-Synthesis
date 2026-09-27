"""
Tests for pos_tagger_training.py.

Run with: python3 -m pytest test_pos_tagger_training.py -v
(or: python3 test_pos_tagger_training.py, which runs everything via
unittest's built-in runner without needing pytest installed)

These use small, hand-built tagged_sents fixtures rather than the full
treebank corpus, so failures point at the POS-specific preprocessing
(vocabulary, lowercasing, <UNK> folding) rather than requiring you to
reason about NLTK's data. The counting/normalization math itself is
covered by test_hidden_markov_model.py.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import POS_tagger_training as pt

# A tiny hand-built corpus, shaped exactly like corpus.tagged_sents():
# a list of sentences, each a list of (word, tag) tuples.
# Word frequencies (lowercased) with this fixture, relevant to vocab tests:
#   the: 3, dog: 2, cat: 1, ran: 1, sat: 1, saw: 1
TINY_CORPUS = [
    [("The", "DT"), ("dog", "NN"), ("ran", "VBD")],
    [("The", "DT"), ("cat", "NN"), ("sat", "VBD")],
    [("The", "DT"), ("dog", "NN"), ("saw", "VBD")],
]


class TestPosTags(unittest.TestCase):
    def test_all_pos_tags_are_unique(self):
        # Guards against a typo introducing a duplicate tag in POS_TAGS,
        # which would silently merge two tags' counts together.
        self.assertEqual(len(pt.POS_TAGS), len(set(pt.POS_TAGS)))


class TestBuildVocabulary(unittest.TestCase):
    def setUp(self):
        self.vocabulary = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)

    def test_frequent_words_are_included(self):
        # "the" (3x) and "dog" (2x) meet the threshold.
        self.assertIn("the", self.vocabulary)
        self.assertIn("dog", self.vocabulary)

    def test_rare_words_are_excluded(self):
        # "cat", "ran", "sat", "saw" each occur once -> below threshold.
        for rare_word in ("cat", "ran", "sat", "saw"):
            self.assertNotIn(rare_word, self.vocabulary)

    def test_words_are_lowercased(self):
        self.assertIn("the", self.vocabulary)
        self.assertNotIn("The", self.vocabulary)

    def test_unk_is_in_vocabulary(self):
        # <UNK> needs its own column in B, so it must be a real vocabulary entry.
        self.assertIn(pt.UNKNOWN_WORD, self.vocabulary)

    def test_no_duplicates(self):
        self.assertEqual(len(self.vocabulary), len(set(self.vocabulary)))


class TestWordToToken(unittest.TestCase):
    def setUp(self):
        self.known_words = set(pt.build_vocabulary(TINY_CORPUS, min_word_freq=2))

    def test_known_word_maps_to_itself(self):
        self.assertEqual(pt.word_to_token("dog", self.known_words), "dog")

    def test_unknown_word_falls_back_to_unk(self):
        self.assertEqual(pt.word_to_token("nonexistentword", self.known_words), pt.UNKNOWN_WORD)

    def test_rare_training_word_falls_back_to_unk(self):
        # "cat" appeared in training but below min_word_freq, so it was
        # never given its own vocabulary slot -- it should resolve to UNK.
        self.assertEqual(pt.word_to_token("cat", self.known_words), pt.UNKNOWN_WORD)

    def test_lookup_is_case_insensitive(self):
        self.assertEqual(pt.word_to_token("DOG", self.known_words), "dog")


class TestTrainPosTagger(unittest.TestCase):
    def setUp(self):
        self.hmm = pt.train_pos_tagger(TINY_CORPUS, min_word_freq=2)

    def test_states_are_pos_tags(self):
        self.assertEqual(self.hmm.states, list(pt.POS_TAGS))

    def test_observations_are_vocabulary(self):
        self.assertEqual(self.hmm.observations, pt.build_vocabulary(TINY_CORPUS, min_word_freq=2))

    def test_shapes(self):
        n, v = len(pt.POS_TAGS), len(self.hmm.observations)
        self.assertEqual(self.hmm.pi.shape, (n,))
        self.assertEqual(self.hmm.A.shape, (n, n))
        self.assertEqual(self.hmm.B.shape, (n, v))

    def test_rare_words_feed_unk_column(self):
        # REGRESSION: rare words used to index one column past the end of B.
        # "ran", "sat", "saw" are rare and all tagged VBD, so VBD's most
        # likely emission should be <UNK>.
        vbd = self.hmm.state_index["VBD"]
        unk = self.hmm.obs_index[pt.UNKNOWN_WORD]
        self.assertEqual(int(np.argmax(self.hmm.B[vbd])), unk)

    def test_capitalized_words_count_toward_lowercase_entry(self):
        # "The" appears only capitalized, but DT should emit "the" most.
        dt = self.hmm.state_index["DT"]
        self.assertEqual(int(np.argmax(self.hmm.B[dt])), self.hmm.obs_index["the"])

    def test_ignores_non_treebank_tags_without_crashing(self):
        corpus = [[("a", "DT"), (",", ","), ("b", "NN")], [("a", "DT"), ("b", "NN")]]
        hmm = pt.train_pos_tagger(corpus, min_word_freq=1)
        dt, nn = hmm.state_index["DT"], hmm.state_index["NN"]
        # Only the second sentence contributes a DT -> NN transition.
        self.assertAlmostEqual(hmm.A[dt, nn], 1.0, places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
