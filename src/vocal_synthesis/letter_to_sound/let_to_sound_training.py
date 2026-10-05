
# Use CMUdict to train HMM
# Check against NETtalk dataset, or hold some part of CMUdict for testing.

# Limitations: Stress markers are stripped, and only the first pronunciation is ever chosen.
# At testing time, count the pronunciation correct if it matches ANY of the CMUdict entries (For words with more than one)

# Structure of the letter to sound HMM
# States (Q) = Arpabet
# Observations (O) = Letters

# A = P( q_(n+1) | q_n )
# B = P( o_t | q_i )
# pi = starting probabilities
import numpy as np

from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel


ARPABET = (
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
)

# Silent letter: the letter is aligned to no phoneme (the "k" in "knight", the second "t" in "butter").
EPSILON = "_"

# Which states each letter is allowed to align to. This only constrains the alignment search;
# the actual probabilities are learned by EM. Two-phoneme states (e.g. "K_S") cover single letters
# that produce two sounds, and are split back apart on output.
# Conventions for multi-letter spellings, so EM doesn't have to pick between equivalent alignments:
#   - Digraphs put the phoneme on the first letter and EPSILON on the second: th -> TH _, sh -> SH _,
#     ch -> CH _, ph -> F _, ng -> NG _, gh -> F _ (laugh) or _ _ (though).
#   - Double letters put the phoneme on the first letter: butter -> B AH T _ ER _.
#   - "-le"/"-m" endings put the extra vowel on the consonant: able -> EY B AH_L _, chasm -> ... AH_M.
ALLOWED_MAPPINGS = {
    "a": ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "UW", EPSILON),
    "b": ("B", EPSILON),
    "c": ("K", "S", "CH", "SH", "K_S", "T_S", "AH", "AH_K", "AE_K", EPSILON),
    "d": ("D", "T", "JH", EPSILON),
    "e": ("AA", "AE", "AH", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UW", "Y", "Y_UW", EPSILON),
    "f": ("F", "V", EPSILON),
    "g": ("G", "K", "JH", "ZH", "F", EPSILON),
    "h": ("HH", EPSILON),
    "i": ("AA", "AH", "AY", "ER", "IH", "IY", "Y", EPSILON),
    "j": ("JH", "Y", "HH", "ZH", EPSILON),
    "k": ("K", EPSILON),
    "l": ("L", "AH_L", EPSILON),
    "m": ("M", "AH_M", EPSILON),
    "n": ("N", "NG", "AH_N", "N_Y", EPSILON),
    "o": ("AA", "AH", "AO", "AW", "ER", "IH", "OW", "OY", "UH", "UW", "W", "W_AH", EPSILON),
    "p": ("P", "F", EPSILON),
    "q": ("K", "K_W"),
    "r": ("R", "ER", EPSILON),
    "s": ("S", "Z", "SH", "ZH", EPSILON),
    "t": ("T", "TH", "DH", "CH", "SH", "ZH", EPSILON),
    "u": ("AH", "AO", "EH", "ER", "IH", "UH", "UW", "W", "AH_W", "UW_W", "Y_AH", "Y_ER", "Y_UH", "Y_UW", EPSILON),
    "v": ("V", "F", EPSILON),
    "w": ("W", "V", "F", EPSILON),
    "x": ("K_S", "G_Z", "K_SH", "G_ZH", "Z", "HH", EPSILON),
    "y": ("Y", "AH", "AY", "IH", "IY", EPSILON),
    "z": ("Z", "S", "T", "ZH", "T_S", EPSILON),
    "'": ("AH", "IH", EPSILON),
}

# Every multi-phoneme state used in ALLOWED_MAPPINGS. These, plus ARPABET and EPSILON, make up Q.
COMPOUND_PHONEMES = tuple(
    sorted({
        state
        for states in ALLOWED_MAPPINGS.values()
        for state in states
        if state != EPSILON and state not in ARPABET
    })
)

UNKNOWN_CHAR = "<UNK>"
# Training phonemes seen fewer than this many times are folded into <UNK> instead of getting their own vocabulary slot.
MIN_WORD_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.1 

def align_word(word: str, phonemes: list, probs: dict) -> list | None:
    n = len(word)
    m = len(phonemes)
    best = np.full((n+1, m+1), -np.inf)
    best[0][0] = 0
    back = [[None] * (m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        letter = word[i-1]
        for j in range(m+1):
            candidates = []
            # Silent letter
            if EPSILON in ALLOWED_MAPPINGS[letter]:
                candidates.append((best[i-1][j] + np.log(probs[letter][EPSILON]), EPSILON, j))
            if j >= 1 and (phonemes[j-1] in ALLOWED_MAPPINGS[letter]):
                candidates.append((best[i-1][j-1] + np.log(probs[letter][phonemes[j-1]]), phonemes[j-1], j-1))
            if j >= 2:
                compound = f"{phonemes[j-2]}_{phonemes[j-1]}"
                if (compound in ALLOWED_MAPPINGS[letter]):
                    candidates.append((best[i-1][j-2] + np.log(probs[letter][compound]), compound, j-2))
            if candidates:
                score, state, prev_j = max(candidates)
                best[i][j] = score
                back[i][j] = (state, prev_j)
    if best[n][m] == -np.inf:
        return None
    i = n
    j = m
    states = []
    while i > 0:
        state, prev_j = back[i][j]
        states.append(state)
        i -= 1
        j = prev_j
    states.reverse()
    return states

def remove_digits(s: str) -> str:
    return "".join(ch for ch in s if not ch.isdigit())

# 1. Data prep
def load_entries(cmu: dict) -> list:
    entries = []
    for word, prons in cmu.items():
        if any(char not in ALLOWED_MAPPINGS for char in word):
            continue
        pronunciation = [remove_digits(p) for p in prons[0]]
        entries.append((word, pronunciation))
    return entries

# 2. Starting point
def uniform_probs() -> dict:
    probs = { letter: {state: 1 / len(states) for state in states} 
             for letter, states in ALLOWED_MAPPINGS.items()}
    return probs

# 3. E-step: align everything with the current probs
def align_all(entries, probs) -> tuple[list, list]:
    # entries: [("box", ["B", "AA", "K", "S"]), ...]
    alignments = []
    failures = []
    for word, phonemes in entries:
        result = align_word(word=word, phonemes=phonemes, probs=probs) # align_word returns a list of states
        if result is not None:
            alignments.append((word, result))
        else:
            failures.append((word, phonemes))
    return (alignments, failures)

# 4. M-step: count and renormalize
def estimate_probs(alignments, floor: float) -> dict:
    counts = { letter: {state: floor for state in states}
                 for letter, states in ALLOWED_MAPPINGS.items()}
    for word, states in alignments:
        for letter, state in zip(word, states):
            counts[letter][state] += 1
    probs = {}
    for letter, state_counts in counts.items():
        total = sum(state_counts.values())
        probs[letter] = {state: c / total for state, c in state_counts.items()}
    return probs

# Driver
def train_alignments(entries, max_iters=10, floor=0.01) -> tuple[list, list]:
    probs = uniform_probs()
    previous = None
    for iteration in range(max_iters):
        alignments, failures = align_all(entries, probs)
        # print iteration, len(alignments), len(failures), how many alignments changed
        # ---------------------- #
        changed = len(alignments) if previous is None else sum(a != b for a, b in zip(alignments, previous))
        print(iteration, len(alignments), len(failures), changed)
        # ---------------------- #
        if alignments == previous:
            break
        probs = estimate_probs(alignments, floor)
        previous = alignments
    return alignments, failures


# 5. HMM vocabularies (the POS tagger's equivalents are POS_TAGS and build_vocabulary)
# Q: every state align_word can produce. The order must be fixed, because it becomes the row index of A and B.
def build_states() -> list:
    ...
    # ARPABET + COMPOUND_PHONEMES + (EPSILON,)
    # No <UNK> state: every alignment only uses states from ALLOWED_MAPPINGS


# O: every letter the HMM can observe. Unlike the POS vocabulary, this is fixed, so no frequency cutoff is needed.
def build_observations() -> list:
    ...
    # sorted(ALLOWED_MAPPINGS) + [UNKNOWN_CHAR]
    # <UNK> never appears in training (load_entries drops those words), but add-k smoothing
    # still gives it a small B probability, so decode won't crash on a digit or hyphen at runtime


# Maps a raw character to the token the HMM observes (the POS tagger's equivalent is word_to_token).
# known_chars should be a set, e.g. set(hmm.observations).
def char_to_token(char: str, known_chars: set) -> str:
    ...
    # lowercase it; return it if it's in known_chars, otherwise UNKNOWN_CHAR


# 6. Train/test split (the POS tagger doesn't have one yet)
# Hold out part of the entries so accuracy is measured on words the model never saw.
def split_entries(entries, test_fraction: float = 0.1, seed: int = 0) -> tuple[list, list]:
    ...
    # copy entries, shuffle it with random.Random(seed) so the split is reproducible
    # (needs `import random` at the top)
    # cut at int(len(entries) * (1 - test_fraction)) -> (train_entries, test_entries)
    # Split before train_alignments, so the test words don't affect the alignment probabilities either


# 7. Alignments -> HiddenMarkovModel.train_supervised input
def to_labeled_sequences(alignments):
    ...
    # alignments: [("box", ["B", "AA", "K_S"]), ...]
    # -> one sequence per word: [("b", "B"), ("o", "AA"), ("x", "K_S")]
    # train_supervised expects (observation, state) pairs: letter first, then state


# 8. Full training pipeline (the POS tagger's equivalent is train_pos_tagger)
def train_letter_to_sound(entries, k: float = K, max_iters: int = 10, floor: float = 0.01) -> HiddenMarkovModel:
    ...
    # alignments, failures = train_alignments(entries, max_iters, floor)
    # labeled_sequences = to_labeled_sequences(alignments)
    # return HiddenMarkovModel(build_states(), build_observations()).train_supervised(labeled_sequences, k=k)
    # Words in `failures` are simply left out of training


# 9. Decoded states -> phonemes
# Reverses the conventions in ALLOWED_MAPPINGS: ["B", "AA", "K_S", "_"] -> ["B", "AA", "K", "S"]
def states_to_phonemes(states: list) -> list:
    ...
    # skip EPSILON
    # split compound states on "_" ("K_S" -> "K", "S"); a single phoneme just splits into itself
    # Note: EPSILON is also "_", so check for it before splitting


# Pronounces one word with a trained model. This is what letter_to_sound.py will call at runtime,
# like PosTagger.get_tags calls hmm.decode.
def predict_phonemes(hmm: HiddenMarkovModel, word: str, known_chars: set) -> list:
    ...
    # tokens = [char_to_token(c, known_chars) for c in word]
    # state_ids, _ = hmm.decode(tokens)
    # return states_to_phonemes([hmm.states[i] for i in state_ids])


# 10. Evaluation
# Scored against cmu, not test_entries, so a word counts as correct if it matches ANY of its pronunciations.
def evaluate(hmm: HiddenMarkovModel, test_entries, cmu: dict) -> float:
    ...
    # known_chars = set(hmm.observations)
    # for each (word, _) in test_entries:
    #     predicted = predict_phonemes(hmm, word, known_chars)
    #     correct if predicted equals [remove_digits(p) for p in pron] for any pron in cmu[word]
    # return word accuracy = correct / len(test_entries)
    # Optional extra metric: phoneme error rate (edit distance / reference length), which gives
    # partial credit when one sound is wrong. Word accuracy alone will look low for an HMM like this.


# if __name__ == "__main__":  (the POS tagger has the same block)
#     from nltk.corpus import cmudict
#     cmu = cmudict.dict()
#     train_entries, test_entries = split_entries(load_entries(cmu))
#     hmm = train_letter_to_sound(train_entries)
#     print shapes of hmm.pi, hmm.A, hmm.B, then evaluate(hmm, test_entries, cmu)
