"""
Tests for hidden_markov_models/hidden_markov_model.py.

Run with: python -m pytest src/testing/test_hidden_markov_model.py -v
(from the project root; pyproject.toml puts src/ on the import path)

These use small, hand-built labeled sequences so failures point at the
counting/normalization logic itself, independent of any corpus.
"""

from itertools import product

import numpy as np
import pytest

from vocal_synthesis.hidden_markov_models.hidden_markov_model import HiddenMarkovModel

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

    def test_accepts_one_shot_iterables(self):
        # states/observations are materialized, so generators work and indices still line up.
        hmm = HiddenMarkovModel((s for s in STATES), (o for o in OBSERVATIONS))
        assert hmm.states == list(STATES)
        assert hmm.observations == list(OBSERVATIONS)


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

    def test_no_training_data(self):
        # Nothing to count: pi and A stay all-zero (no NaN from 0/0) and B is pure smoothing.
        hmm = trained([])
        np.testing.assert_array_equal(hmm.pi, 0.0)
        np.testing.assert_array_equal(hmm.A, 0.0)
        np.testing.assert_allclose(hmm.B, 1 / len(OBSERVATIONS))

    def test_retraining_replaces_parameters(self):
        # A second call starts from fresh counts rather than accumulating onto the first.
        hmm = trained()
        hmm.train_supervised([[("the", "JJ")]])
        assert hmm.pi[hmm.state_index["JJ"]] == pytest.approx(1.0, abs=1e-10)
        assert hmm.pi[hmm.state_index["DT"]] == 0.0


class TestInitialDistribution:
    def test_shape_and_sum(self):
        pi = trained().pi
        assert pi.shape == (len(STATES),)
        assert pi.sum() == pytest.approx(1.0, abs=1e-10)

    def test_counts_first_state_only(self):
        # Every sequence starts with DT, so pi puts all its mass there.
        hmm = trained()
        assert hmm.pi[hmm.state_index["DT"]] == pytest.approx(1.0, abs=1e-10)

    def test_proportional_to_first_state_counts(self):
        hmm = trained(TINY_SEQUENCES + [[("dog", "NN")]])
        assert hmm.pi[hmm.state_index["DT"]] == pytest.approx(3 / 4, abs=1e-10)
        assert hmm.pi[hmm.state_index["NN"]] == pytest.approx(1 / 4, abs=1e-10)

    def test_stays_zero_when_no_first_state_is_known(self):
        pi = trained([[("dog", "NOT_A_STATE"), ("the", "DT")]]).pi
        assert not np.isnan(pi).any()
        np.testing.assert_array_equal(pi, 0.0)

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
            assert np.isclose(total, 1.0) or np.isclose(total, 0.0), (
                f"row sum was {total}, expected ~0 or ~1"
            )

    def test_expected_transitions(self):
        hmm = trained()
        dt, nn, vbd = (hmm.state_index[s] for s in ("DT", "NN", "VBD"))
        assert hmm.A[dt, nn] == pytest.approx(1.0, abs=1e-10)
        assert hmm.A[nn, vbd] == pytest.approx(1.0, abs=1e-10)

    def test_rows_normalized_by_outgoing_count(self):
        # NN -> NN once, NN -> VBD three times.
        hmm = trained(TINY_SEQUENCES + [[("dog", "NN"), ("cat", "NN")]])
        nn, vbd = hmm.state_index["NN"], hmm.state_index["VBD"]
        assert hmm.A[nn, nn] == pytest.approx(1 / 4, abs=1e-10)
        assert hmm.A[nn, vbd] == pytest.approx(3 / 4, abs=1e-10)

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
        assert hmm.B[hmm.state_index["NN"], hmm.obs_index["dog"]] == pytest.approx(
            expected, abs=1e-10
        )

    def test_zero_k_is_unsmoothed_mle(self):
        # Without smoothing, a state with no data (JJ) divides 0/0, so its row is NaN.
        with pytest.warns(RuntimeWarning):
            hmm = trained(k=0)
        nn = hmm.state_index["NN"]
        assert hmm.B[nn, hmm.obs_index["dog"]] == pytest.approx(2 / 3, abs=1e-10)
        assert hmm.B[nn, hmm.obs_index["the"]] == 0.0
        assert np.isnan(hmm.B[hmm.state_index["JJ"]]).all()

    def test_observed_pair_beats_unobserved(self):
        hmm = trained()
        dog = hmm.obs_index["dog"]
        assert hmm.B[hmm.state_index["NN"], dog] > hmm.B[hmm.state_index["VBD"], dog]

    def test_skips_pairs_with_unknown_states(self):
        # Only smoothing mass anywhere: every row is uniform.
        hmm = trained([[("dog", "NOT_A_STATE")]])
        np.testing.assert_allclose(hmm.B, 1 / len(OBSERVATIONS))


def random_model(rng, n_states, n_obs):
    # Random row-stochastic pi, A, B. Continuous values make ties between paths vanishingly unlikely.
    def stochastic(*shape):
        m = rng.random(shape)
        return m / m.sum(axis=-1, keepdims=True)

    hmm = HiddenMarkovModel(range(n_states), range(n_obs))
    hmm.pi, hmm.A, hmm.B = (
        stochastic(n_states),
        stochastic(n_states, n_states),
        stochastic(n_states, n_obs),
    )
    return hmm


def path_probability(hmm, path, obs_ids):
    p = hmm.pi[path[0]] * hmm.B[path[0], obs_ids[0]]
    for t in range(1, len(path)):
        p *= hmm.A[path[t - 1], path[t]] * hmm.B[path[t], obs_ids[t]]
    return p


def brute_force_decode(hmm, observations):
    # Score every one of the N^T state paths and keep the best.
    obs_ids = [hmm.obs_index[o] for o in observations]
    paths = product(range(len(hmm.states)), repeat=len(obs_ids))
    best = max(paths, key=lambda path: path_probability(hmm, path, obs_ids))
    return list(best), path_probability(hmm, best, obs_ids)


class TestDecode:
    @pytest.mark.parametrize("seed", range(20))
    def test_matches_brute_force(self, seed):
        rng = np.random.default_rng(seed)
        n_states, n_obs, length = (
            rng.integers(2, 5),
            rng.integers(2, 5),
            rng.integers(1, 7),
        )
        hmm = random_model(rng, n_states, n_obs)
        observations = [int(o) for o in rng.integers(0, n_obs, size=length)]

        path, prob = hmm.decode(observations)
        expected_path, expected_prob = brute_force_decode(hmm, observations)

        assert path == expected_path
        assert prob == pytest.approx(expected_prob, rel=1e-9)

    def test_returned_probability_is_the_paths_probability(self):
        hmm = random_model(np.random.default_rng(0), 3, 4)
        observations = [0, 3, 1, 1, 2]
        path, prob = hmm.decode(observations)
        assert prob == pytest.approx(
            path_probability(hmm, path, observations), rel=1e-9
        )

    def test_path_has_one_int_state_per_observation(self):
        path, _ = trained().decode(["the", "dog", "sat"])
        assert len(path) == 3
        assert all(type(s) is int for s in path)

    def test_single_observation_picks_best_start(self):
        # T = 1: no transitions, so the answer is argmax over pi[s] * B[s, o].
        hmm = random_model(np.random.default_rng(1), 4, 3)
        path, prob = hmm.decode([2])
        scores = hmm.pi * hmm.B[:, 2]
        assert path == [int(scores.argmax())]
        assert prob == pytest.approx(scores.max(), rel=1e-9)

    def test_tags_trained_sentence(self):
        hmm = trained()
        path, _ = hmm.decode(["the", "cat", "ran"])
        assert [hmm.states[i] for i in path] == ["DT", "NN", "VBD"]

    def test_follows_backpointers_not_greedy_choice(self):
        # Greedy per-step picks state 0 at t=0 (0.6 > 0.4), but 0 can only go to 0,
        # which never emits "b". The best full path starts in state 1.
        hmm = HiddenMarkovModel([0, 1], ["a", "b"])
        hmm.pi = np.array([0.6, 0.4])
        hmm.A = np.array([[1.0, 0.0], [0.0, 1.0]])
        hmm.B = np.array([[1.0, 0.0], [0.5, 0.5]])
        path, prob = hmm.decode(["a", "b"])
        assert path == [1, 1]
        assert prob == pytest.approx(0.4 * 0.5 * 0.5)

    def test_empty_observations_raise(self):
        with pytest.raises(ValueError):
            trained().decode([])

    def test_unknown_observation_raises(self):
        with pytest.raises(KeyError):
            trained().decode(["the", "zebra"])


class TestSaveLoad:
    def test_round_trip(self, tmp_path):
        hmm = trained()
        path = tmp_path / "model.npz"
        hmm.save(path)
        loaded = HiddenMarkovModel.load(path)
        assert loaded.states == list(STATES)
        assert loaded.observations == list(OBSERVATIONS)
        np.testing.assert_array_equal(loaded.pi, hmm.pi)
        np.testing.assert_array_equal(loaded.A, hmm.A)
        np.testing.assert_array_equal(loaded.B, hmm.B)
        assert loaded.decode(["the", "cat", "ran"]) == hmm.decode(["the", "cat", "ran"])

    def test_creates_missing_directories(self, tmp_path):
        path = tmp_path / "nested" / "dir" / "model.npz"
        trained().save(path)
        assert path.exists()

    def test_untrained_model_raises(self, tmp_path):
        with pytest.raises(ValueError):
            HiddenMarkovModel(STATES, OBSERVATIONS).save(tmp_path / "model.npz")

    def test_non_string_states_raise(self, tmp_path):
        hmm = HiddenMarkovModel([0, 1], ["a", "b"])
        hmm.pi = np.array([0.5, 0.5])
        hmm.A = np.full((2, 2), 0.5)
        hmm.B = np.full((2, 2), 0.5)
        with pytest.raises(TypeError):
            hmm.save(tmp_path / "model.npz")
