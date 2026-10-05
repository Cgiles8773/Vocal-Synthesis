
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
    "c": ("K", "S", "CH", "SH", "K_S", EPSILON),
    "d": ("D", "T", "JH", EPSILON),
    "e": ("AA", "AE", "AH", "EH", "ER", "EY", "IH", "IY", "OW", "UW", "Y", "Y_UW", EPSILON),
    "f": ("F", "V", EPSILON),
    "g": ("G", "JH", "ZH", "F", EPSILON),
    "h": ("HH", EPSILON),
    "i": ("AH", "AY", "ER", "IH", "IY", "Y", EPSILON),
    "j": ("JH", "Y", "HH", "ZH", EPSILON),
    "k": ("K", EPSILON),
    "l": ("L", "AH_L", EPSILON),
    "m": ("M", "AH_M", EPSILON),
    "n": ("N", "NG", EPSILON),
    "o": ("AA", "AH", "AO", "AW", "ER", "IH", "OW", "OY", "UH", "UW", "W", "W_AH", EPSILON),
    "p": ("P", "F", EPSILON),
    "q": ("K", "K_W"),
    "r": ("R", "ER", EPSILON),
    "s": ("S", "Z", "SH", "ZH", EPSILON),
    "t": ("T", "TH", "DH", "CH", "SH", "ZH", EPSILON),
    "u": ("AH", "EH", "ER", "IH", "UH", "UW", "W", "Y_AH", "Y_UH", "Y_UW", EPSILON),
    "v": ("V", "F", EPSILON),
    "w": ("W", "V", EPSILON),
    "x": ("K_S", "G_Z", "K_SH", "G_ZH", "Z", "HH", EPSILON),
    "y": ("Y", "AH", "AY", "IH", "IY", EPSILON),
    "z": ("Z", "S", "T", "ZH", "T_S", EPSILON),
    "'": (EPSILON,),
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
    # -> {letter: {state: 1 / len(allowed)}} for every letter in ALLOWED_MAPPINGS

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
    # -> (alignments, failures)
    # alignments: [(word, states), ...] for words where align_word succeeded
    # failures:   [(word, phonemes), ...] where it returned None

# 4. M-step: count and renormalize
def estimate_probs(alignments, floor: float) -> dict:
    ...
    # counts[letter][state] = floor for every allowed pair   <-
    # for each (word, states): counts[letter][state] += 1
    # divide each letter's counts by that letter's total

# Driver
def train_alignments(entries, max_iters=10, floor=0.01) -> tuple[list, list]:
    probs = uniform_probs()
    previous = None
    for iteration in range(max_iters):
        alignments, failures = align_all(entries, probs)
        # print iteration, len(alignments), len(failures), how many alignments changed
        if alignments == previous:
            break
        probs = estimate_probs(alignments, floor)
        previous = alignments
    return alignments, failures

def build_vocabulary(tagged_sents, min_word_freq: int = MIN_WORD_FREQ) -> list:
    word_counts = Counter(
        word.lower() for sentence in tagged_sents for word, _ in sentence
    )
    vocabulary = sorted(
        word for word, count in word_counts.items() if count >= min_word_freq
    )
    vocabulary.append(UNKNOWN_WORD)
    return vocabulary