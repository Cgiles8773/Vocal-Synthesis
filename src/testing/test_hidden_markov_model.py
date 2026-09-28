"""
Tests for hidden_markov_models/hidden_markov_model.py.

Run with: python -m pytest src/testing/test_hidden_markov_model.py -v
(from the project root; pyproject.toml puts src/ on the import path)

These use small, hand-built labeled sequences so failures point at the
counting/normalization logic itself, independent of any corpus.
"""

import numpy as np
import pytest

from hidden_markov_models.hidden_markov_model import HiddenMarkovModel

STATES = ("DT", "NN", "VBD", "JJ")
OBSERVATIONS = ("the", "dog", "cat", "ran", "sat")

# Each sequence is a list of (observation, state) pairs.
# JJ never appears, so it exercises the "state with no data" paths.
TINY_SEQUENCES = [
    [("the", "DT"), ("dog", "NN"), ("ran", "VBD")],
    [("the", "DT"), ("cat", "NN"), ("sat", "VBD")],
    [("the", "DT"), ("dog", "NN"), ("sat", "VBD")],
]


def trained(sequences=TINY_SEQUENCES, k=0.1):
    return HiddenMarkovModel(STATES, OBSERVATIONS).train_supervised(sequences, k=k)


class TestConstruction:
    def test_indices_match_positions(self):
        hmm = HiddenMarkovModel(STATES, OBSERVATIONS)
        for i, state in enumerate(STATES):
            assert hmm.state_index[state] == i
        for i, obs in enumerate(OBSERVATIONS):
            assert hmm.obs_index[obs] == i

    def test_duplicate_states_raise(self):
        with pytest.raises(ValueError):
            HiddenMarkovModel(("DT", "NN", "DT"), OBSERVATIONS)

    def test_duplicate_observations_raise(self):
        with pytest.raises(ValueError):
            HiddenMarkovModel(STATES, ("the", "the"))

    def test_untrained_model_has_no_parameters(self):
        hmm = HiddenMarkovModel(STATES, OBSERVATIONS)
        assert hmm.pi is None
        assert hmm.A is None
        assert hmm.B is None


class TestTrainSupervised:
    def test_returns_self(self):
        hmm = HiddenMarkovModel(STATES, OBSERVATIONS)
        assert hmm.train_supervised(TINY_SEQUENCES) is hmm

    def test_accepts_one_shot_generator(self):
        # train_supervised only walks its input once.
        from_list = trained()
        from_gen = trained(seq for seq in TINY_SEQUENCES)
        np.testing.assert_array_equal(from_list.B, from_gen.B)

    def test_empty_sequences_are_skipped(self):
        np.testing.assert_array_equal(trained(TINY_SEQUENCES + [[]]).pi, trained().pi)

    def test_unknown_observation_raises(self):
        with pytest.raises(KeyError):
            trained([[("zebra", "NN")]])


class TestInitialDistribution:
    def test_shape_and_sum(self):
        pi = trained().pi
        assert pi.shape == (len(STATES),)
        assert pi.sum() == pytest.approx(1.0, abs=1e-10)

    def test_counts_first_state_only(self):
        # Every sequence starts with DT, so pi puts all its mass there.
        hmm = trained()
        assert hmm.pi[hmm.state_index["DT"]] == pytest.approx(1.0, abs=1e-10)

    def test_ignores_sequences_with_unknown_first_state(self):
        hmm = trained([[("dog", "NOT_A_STATE")], [("the", "DT")]])
        assert hmm.pi[hmm.state_index["DT"]] == pytest.approx(1.0, abs=1e-10)


class TestTransitionMatrix:
    def test_shape(self):
        n = len(STATES)
        assert trained().A.shape == (n, n)

    def test_rows_sum_to_one_or_zero(self):
        # A row sums to 0 only for a state never followed by another state
        # (JJ never appears; VBD only ever ends a sequence).
        for row in trained().A:
            total = row.sum()
            assert np.isclose(total, 1.0) or np.isclose(total, 0.0), f"row sum was {total}, expected ~0 or ~1"

    def test_expected_transitions(self):
        hmm = trained()
        dt, nn, vbd = (hmm.state_index[s] for s in ("DT", "NN", "VBD"))
        assert hmm.A[dt, nn] == pytest.approx(1.0, abs=1e-10)
        assert hmm.A[nn, vbd] == pytest.approx(1.0, abs=1e-10)

    def test_skips_transitions_touching_unknown_states(self):
        # DT -> ? and ? -> NN are both dropped, so DT -> NN is NOT counted.
        hmm = trained([[("the", "DT"), ("dog", "NOT_A_STATE"), ("cat", "NN")]])
        assert hmm.A.sum() == 0.0


class TestEmissionMatrix:
    def test_shape(self):
        assert trained().B.shape == (len(STATES), len(OBSERVATIONS))

    def test_rows_sum_to_one(self):
        # Holds even for JJ, which has no data: smoothing makes its row uniform.
        for row in trained().B:
            assert row.sum() == pytest.approx(1.0, abs=1e-8)

    def test_no_zero_cells_after_smoothing(self):
        assert np.all(trained().B > 0)

    def test_add_k_formula(self):
        # NN emits dog 2x, cat 1x: B(NN, dog) = (2 + k) / (3 + k*M)
        k = 0.5
        hmm = trained(k=k)
        expected = (2 + k) / (3 + k * len(OBSERVATIONS))
        assert hmm.B[hmm.state_index["NN"], hmm.obs_index["dog"]] == pytest.approx(expected, abs=1e-10)

    def test_observed_pair_beats_unobserved(self):
        hmm = trained()
        dog = hmm.obs_index["dog"]
        assert hmm.B[hmm.state_index["NN"], dog] > hmm.B[hmm.state_index["VBD"], dog]

    def test_skips_pairs_with_unknown_states(self):
        # Only smoothing mass anywhere: every row is uniform.
        hmm = trained([[("dog", "NOT_A_STATE")]])
        np.testing.assert_allclose(hmm.B, 1 / len(OBSERVATIONS))
