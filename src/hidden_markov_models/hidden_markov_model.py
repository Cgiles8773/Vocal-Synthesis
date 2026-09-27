# Hidden Markov model

# Components:
#   $Q = q_1, q_2, \dots, q_N$

from itertools import pairwise

from numpy import ndarray, zeros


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
    def train_supervised(self, labeled_sequences, k: float = 0.1) -> "HiddenMarkovModel":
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
