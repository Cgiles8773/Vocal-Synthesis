"""
Tests for pos_tagger_training.py.

Run with: python3 -m pytest test_pos_tagger_training.py -v
(or: python3 test_pos_tagger_training.py, which runs everything via
unittest's built-in runner without needing pytest installed)

These use small, hand-built tagged_sents fixtures rather than the full
treebank corpus, so failures point at the counting/normalization logic
itself rather than requiring you to reason about NLTK's data.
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


class TestTagIndexHelpers(unittest.TestCase):
    def test_is_treebank_tag_true_for_known_tag(self):
        self.assertTrue(pt.is_treebank_tag("NN"))

    def test_is_treebank_tag_false_for_unknown_tag(self):
        self.assertFalse(pt.is_treebank_tag("NOT_A_TAG"))

    def test_tag_to_index_returns_consistent_index(self):
        # Index should match POS_TAGS' position, and round-trip.
        idx = pt.tag_to_index("NN")
        self.assertEqual(pt.POS_TAGS[idx], "NN")

    def test_tag_to_index_raises_on_unknown_tag(self):
        with self.assertRaises(ValueError):
            pt.tag_to_index("XYZ")

    def test_all_pos_tags_have_unique_indices(self):
        # Guards against a typo introducing a duplicate tag in POS_TAGS,
        # which would silently merge two tags' counts together.
        indices = [pt.TAG_TO_INDEX[tag] for tag in pt.POS_TAGS]
        self.assertEqual(len(indices), len(set(indices)))


class TestBuildVocabulary(unittest.TestCase):
    def test_frequent_words_are_included(self):
        vocabulary, _vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)
        # "the" (3x) and "dog" (2x) meet the threshold.
        self.assertIn("the", vocabulary)
        self.assertIn("dog", vocabulary)

    def test_rare_words_are_excluded_from_vocabulary_list(self):
        vocabulary, _ = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)
        # "cat", "ran", "sat", "saw" each occur once -> below threshold.
        for rare_word in ("cat", "ran", "sat", "saw"):
            self.assertNotIn(rare_word, vocabulary)

    def test_words_are_lowercased(self):
        vocabulary, _vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)
        self.assertIn("the", vocabulary)
        self.assertNotIn("The", vocabulary)

    def test_unk_has_a_real_column_in_vocabulary(self):
        # <UNK> must be a real entry in `vocabulary`, not just `vocab_index`:
        # gen_emission_matrix sizes B's columns off len(vocabulary), so if
        # UNK were only in vocab_index (at index len(vocabulary)), its
        # fallback index would point one column past the end of B -- see
        # the emission-matrix regression test below.
        vocabulary, vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)
        self.assertIn(pt.UNKNOWN_WORD, vocab_index)
        self.assertIn(pt.UNKNOWN_WORD, vocabulary)

    def test_vocab_index_is_dense_0_to_n_minus_1(self):
        # word_to_index results are used directly as numpy column indices,
        # so the index values must be exactly {0, ..., len-1} with no gaps.
        _, vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)
        self.assertEqual(sorted(vocab_index.values()), list(range(len(vocab_index))))


class TestWordToIndex(unittest.TestCase):
    def setUp(self):
        self.vocabulary, self.vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)

    def test_known_word_returns_its_own_index(self):
        idx = pt.word_to_index("dog", self.vocab_index)
        self.assertEqual(idx, self.vocab_index["dog"])

    def test_unknown_word_falls_back_to_unk(self):
        idx = pt.word_to_index("nonexistentword", self.vocab_index)
        self.assertEqual(idx, self.vocab_index[pt.UNKNOWN_WORD])

    def test_rare_training_word_falls_back_to_unk(self):
        # "cat" appeared in training but below min_word_freq, so it was
        # never given its own vocabulary slot -- it should resolve to UNK,
        # not raise a KeyError.
        idx = pt.word_to_index("cat", self.vocab_index)
        self.assertEqual(idx, self.vocab_index[pt.UNKNOWN_WORD])

    def test_lookup_is_case_insensitive(self):
        idx_lower = pt.word_to_index("dog", self.vocab_index)
        idx_upper = pt.word_to_index("DOG", self.vocab_index)
        self.assertEqual(idx_lower, idx_upper)


class TestInitialDistribution(unittest.TestCase):
    def test_sums_to_one(self):
        pi = pt.gen_init_dist(TINY_CORPUS)
        self.assertAlmostEqual(pi.sum(), 1.0, places=10)

    def test_shape_matches_num_tags(self):
        pi = pt.gen_init_dist(TINY_CORPUS)
        self.assertEqual(pi.shape, (len(pt.POS_TAGS),))

    def test_counts_first_tag_of_every_sentence_only(self):
        # All three TINY_CORPUS sentences start with DT ("The"), and DT
        # never appears mid-sentence in this fixture, so pi should place
        # all mass on DT and none elsewhere.
        pi = pt.gen_init_dist(TINY_CORPUS)
        dt_idx = pt.tag_to_index("DT")
        self.assertAlmostEqual(pi[dt_idx], 1.0, places=10)
        non_dt_mass = pi.sum() - pi[dt_idx]
        self.assertAlmostEqual(non_dt_mass, 0.0, places=10)

    def test_ignores_sentences_with_unrecognized_first_tag(self):
        corpus_with_bad_tag = [[("Foo", "NOT_A_TAG")], [("The", "DT")]]
        # Should not raise, and should only count the valid sentence.
        pi = pt.gen_init_dist(corpus_with_bad_tag)
        self.assertAlmostEqual(pi[pt.tag_to_index("DT")], 1.0, places=10)


class TestTransitionMatrix(unittest.TestCase):
    def test_shape(self):
        A = pt.gen_transition_matrix(TINY_CORPUS)
        n = len(pt.POS_TAGS)
        self.assertEqual(A.shape, (n, n))

    def test_rows_sum_to_one_or_zero(self):
        # A row sums to 0 only for a tag that never appeared as a
        # "current tag" with a following token (e.g. never seen at all,
        # or only ever seen as the last word of a sentence).
        A = pt.gen_transition_matrix(TINY_CORPUS)
        for row in A:
            total = row.sum()
            self.assertTrue(
                np.isclose(total, 1.0) or np.isclose(total, 0.0),
                f"row sum was {total}, expected ~0 or ~1",
            )

    def test_expected_transition_counts(self):
        # DT -> NN happens 3 times (every sentence), NN -> VBD happens
        # 3 times, so both rows should be entirely concentrated on that
        # single transition.
        A = pt.gen_transition_matrix(TINY_CORPUS)
        dt_idx, nn_idx, vbd_idx = (
            pt.tag_to_index("DT"),
            pt.tag_to_index("NN"),
            pt.tag_to_index("VBD"),
        )
        self.assertAlmostEqual(A[dt_idx, nn_idx], 1.0, places=10)
        self.assertAlmostEqual(A[nn_idx, vbd_idx], 1.0, places=10)

    def test_ignores_unrecognized_tags_without_crashing(self):
        corpus_with_bad_tag = [[("a", "DT"), ("b", "NOT_A_TAG"), ("c", "NN")]]
        # Should not raise; the (DT -> NOT_A_TAG) and (NOT_A_TAG -> NN)
        # pairs are silently skipped.
        A = pt.gen_transition_matrix(corpus_with_bad_tag)
        self.assertEqual(A.shape, (len(pt.POS_TAGS), len(pt.POS_TAGS)))


class TestEmissionMatrix(unittest.TestCase):
    def setUp(self):
        self.vocabulary, self.vocab_index = pt.build_vocabulary(TINY_CORPUS, min_word_freq=2)

    def test_shape(self):
        B = pt.gen_emission_matrix(TINY_CORPUS, self.vocabulary, self.vocab_index)
        self.assertEqual(B.shape, (len(pt.POS_TAGS), len(self.vocabulary)))

    def test_rows_sum_to_one(self):
        # Every row must sum to 1 even for tags with zero observed
        # words, since add-k smoothing spreads a uniform baseline
        # across the whole row regardless of raw counts.
        B = pt.gen_emission_matrix(TINY_CORPUS, self.vocabulary, self.vocab_index)
        for row in B:
            self.assertAlmostEqual(row.sum(), 1.0, places=8)

    def test_no_zero_cells_after_smoothing(self):
        # The entire point of add-k smoothing: no cell should be exactly
        # zero, even for tag/word pairs never observed together.
        B = pt.gen_emission_matrix(TINY_CORPUS, self.vocabulary, self.vocab_index)
        self.assertTrue(np.all(B > 0))

    def test_frequent_pairing_has_higher_probability_than_rare(self):
        # "dog" only ever appears tagged NN in training, never as e.g. VBD.
        B = pt.gen_emission_matrix(TINY_CORPUS, self.vocabulary, self.vocab_index)
        nn_idx, vbd_idx = pt.tag_to_index("NN"), pt.tag_to_index("VBD")
        dog_col = self.vocab_index["dog"]
        self.assertGreater(B[nn_idx, dog_col], B[vbd_idx, dog_col])

    def test_rare_training_word_does_not_crash_and_feeds_unk(self):
        # THIS IS A REGRESSION TEST FOR A REAL BUG:
        # "cat" occurs once in TINY_CORPUS (below min_word_freq=2), so
        # build_vocabulary excludes it from `vocabulary` but still maps
        # it (via word_to_index's fallback) to vocab_index[UNK], which
        # equals len(vocabulary) -- one column PAST the last valid
        # column of B, whose width is len(vocabulary). Left unfixed,
        # this raises IndexError instead of accumulating into the UNK
        # column, on literally the first rare word encountered.
        try:
            _B = pt.gen_emission_matrix(TINY_CORPUS, self.vocabulary, self.vocab_index)
        except IndexError as e:
            self.fail(
                "gen_emission_matrix raised IndexError on a rare/OOV word "
                f"instead of folding it into <UNK>'s column: {e}\n"
                "Fix: give <UNK> a real column in `vocabulary`/B's width, "
                "e.g. append UNKNOWN_WORD to `vocabulary` itself in "
                "build_vocabulary (and drop the separate len(vocab_index) "
                "assignment), so word_to_index's fallback index is always "
                "in range."
            )


class TestPiATagIndexAgreement(unittest.TestCase):
    """
    Sanity checks that pi, A, and B all agree on what index means what
    tag -- i.e. they were built against the same POS_TAGS ordering.
    Mostly useful as a regression guard if POS_TAGS is ever reordered
    or split into a separate config later.
    """

    def test_pi_and_A_row_use_same_tag_ordering(self):
        pi = pt.gen_init_dist(TINY_CORPUS)
        A = pt.gen_transition_matrix(TINY_CORPUS)
        dt_idx = pt.tag_to_index("DT")
        # DT starts every sentence AND transitions to NN every time --
        # both matrices should agree DT is "active" at the same index.
        self.assertGreater(pi[dt_idx], 0)
        self.assertGreater(A[dt_idx].sum(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
