# Hidden Markov model

# Components:
#   $Q = q_1, q_2, \dots, q_N$

from itertools import pairwise
from pathlib import Path

from numpy import array, ndarray, savez, zeros
from numpy import load as load_npz


class HiddenMarkovModel:
    """A discrete HMM, lambda = (A, B, pi). See hmm_structure.md for the math.

    pi[i]   = P(q_1 = i)
    A[i, j] = P(q_t = j | q_{t-1} = i)
    B[j, o] = P(o_t = o | q_t = j)
    """

    def __init__(self, states, observations):
        self.states = list(states)
        self.observations = list(observations)
        self.state_index = {state: i for i, state in enumerate(self.states)}
        self.obs_index = {obs: i for i, obs in enumerate(self.observations)}
        # A duplicate would silently merge two states'/observations' counts into one index.
        if len(self.state_index) != len(self.states):
            raise ValueError("states contains duplicates")
        if len(self.obs_index) != len(self.observations):
            raise ValueError("observations contains duplicates")

        self.pi: ndarray | None = None
        self.A: ndarray | None = None
        self.B: ndarray | None = None

    # Supervised (maximum likelihood) training: the hidden state of every observation is known, so
    # pi, A, and B are just normalized counts.
    # labeled_sequences is an iterable of sequences, each a sequence of (observation, state) pairs.
    # Pairs whose state isn't in self.states are skipped, along with any transition into or out of them.
    # Every observation must be in self.observations; mapping unseen observations to an unknown token is the caller's job.
    # k: add-k smoothing for B, so unseen state/observation pairs keep a small nonzero probability.
    def train_supervised(
        self, labeled_sequences, k: float = 0.1
    ) -> "HiddenMarkovModel":
        N, M = len(self.states), len(self.observations)
        pi = zeros((N,))
        A = zeros((N, N))
        B = zeros((N, M))

        for sequence in labeled_sequences:
            sequence = list(sequence)
            if not sequence:
                continue
            state_ids = [self.state_index.get(state) for _, state in sequence]

            # Initial distribution: count the first state of each sequence
            if state_ids[0] is not None:
                pi[state_ids[0]] += 1

            # Transitions: count every adjacent state pair
            for prev_id, curr_id in pairwise(state_ids):
                if prev_id is not None and curr_id is not None:
                    A[prev_id, curr_id] += 1

            # Emissions: count every state/observation pair
            for (observation, _), state_id in zip(sequence, state_ids):
                if state_id is not None:
                    B[state_id, self.obs_index[observation]] += 1

        if pi.sum() > 0:
            pi /= pi.sum()

        # Normalize each row of A to sum to 1. States never seen mid-sequence keep an all-zero row.
        for row in A:
            total = row.sum()
            if total > 0:
                row /= total

        # Add-k smoothing: B(j, o) = (count(j, o) + k) / (count(j) + k*M)
        B = (B + k) / (B.sum(axis=1, keepdims=True) + k * M)

        self.pi, self.A, self.B = pi, A, B
        return self

    # Saves a trained model to a .npz file: pi, A, B, plus the state and observation lists, since their
    # order defines the rows and columns of A and B. Missing parent directories are created.
    # States and observations must be strings (true for both the POS tagger and letter to ARPAbet).
    def save(self, path) -> None:
        if self.pi is None or self.A is None or self.B is None:
            raise ValueError("model must be trained before it can be saved")
        # Stored as a string array, so anything else (e.g. int states) would silently come back as strings.
        if not all(isinstance(x, str) for x in self.states + self.observations):
            raise TypeError("only models with string states and observations can be saved")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        savez(
            path,
            pi=self.pi,
            A=self.A,
            B=self.B,
            states=array(self.states, dtype=str),
            observations=array(self.observations, dtype=str),
        )

    # Loads a model written by save(). States and observations are stored as plain strings, so no pickling is needed.
    @classmethod
    def load(cls, path) -> "HiddenMarkovModel":
        with load_npz(path) as data:
            hmm = cls(data["states"].tolist(), data["observations"].tolist())
            hmm.pi, hmm.A, hmm.B = data["pi"], data["A"], data["B"]
        return hmm

    # Viterbi's algorithm
    def decode(self, observations) -> tuple[list[int], float]:
        if len(observations) == 0:
            raise ValueError
        # Initialization step
        T = len(observations)
        S = len(self.states)
        viterbi = zeros(
            (S, T)
        )  # viterbi[s,t] = compound probability of the most likely path leading to s at t
        backpointers = zeros(
            (S, T), dtype=int
        )  # backpointers[s,t] = prior state in the best path leading to s at t
        ob_ids = [self.obs_index[o] for o in observations]
        # No prior state at t = 0
        backpointers[:, 0] = -1

        for s in range(S):
            viterbi[s, 0] = self.pi[s] * self.B[s, ob_ids[0]]  # P(s | start) * P(o | s)

        # Recursive step
        for t in range(1, T):
            for s in range(S):
                scores = self.A[:, s] * viterbi[:, t - 1]
                viterbi[s, t] = scores.max() * self.B[s, ob_ids[t]]
                backpointers[s, t] = scores.argmax()

        # Termination step
        best_path_prob = viterbi[:, T - 1].max()
        state = viterbi[:, T - 1].argmax()
        best_path = [state]
        for t in range(T - 1, 0, -1):
            state = backpointers[state, t]
            best_path.append(state)
        best_path.reverse()
        return [int(s) for s in best_path], float(best_path_prob)
