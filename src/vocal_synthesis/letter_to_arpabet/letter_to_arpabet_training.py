# Use CMUdict to train HMM
# Check against NETtalk dataset, or hold some part of CMUdict for testing.

# Limitations: Stress markers are stripped, and only the first pronunciation is ever chosen.
# At testing time, count the pronunciation correct if it matches ANY of the CMUdict entries (For words with more than one)

# Structure of the letter to ARPAbet HMM
# States (Q) = Arpabet
# Observations (O) = Letter windows: each letter with its neighbors ("kni" for the "n" in "knight")

# A = P( q_(n+1) | q_n )
# B = P( o_t | q_i )
# pi = starting probabilities

# Current results (full CMUdict, 10% held out, K = 0.001): 34.7% word accuracy, 17.3% phoneme error rate.
# Vowels are 77% of errors (34% vowel error rate vs 6% for consonants), spread across many vowel pairs.
# Single-letter observations scored 12.2% / 31.8%, so the letter windows were the big win.
#
# Next steps, roughly in order:
#   1. Wider windows with backoff: try a 5-letter window, fall back to 3 letters, then <UNK:x>.
#      Aims at vowels decided by letters two away ("hope" -> HH AA P misses the silent e) and vowel
#      teams (ea, oa, ough). window_to_token is the only place the fallback logic needs to live.
#   2. Tune K and MIN_WINDOW_FREQ on a validation split carved out of train_entries (not test_entries).
#      Alignment doesn't depend on either, so run train_alignments once and reuse it for the sweep.
#   3. Second-order HMM: states become (previous, current) phoneme pairs (~3,500 states, slower Viterbi).
#      Aims at phonotactic errors like plural S -> Z, where voicing depends on the phoneme before.
#   4. Clean up ER/R: both "e" and "r" may align to ER, and CMUdict itself varies (AY ER vs AY R).
#      Some of the ~650 ER <-> R errors are near-equivalent pronunciations, not real mistakes.
#   5. Beyond an HMM: a linear-chain CRF can use overlapping features (letter, 3- and 5-letter
#      windows, suffixes like -tion) without a backoff scheme, with the same Viterbi decoding.
# Known ceiling: unstressed vowels reduce to schwa (AH), and spelling doesn't mark stress, so part
# of the vowel error is out of reach for any spelling-only model.
import random
from collections import Counter

import numpy as np

from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel

ARPABET = (
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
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
    "a": (
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "UW",
        EPSILON,
    ),
    "b": ("B", EPSILON),
    "c": ("K", "S", "CH", "SH", "K_S", "T_S", "AH", "AH_K", "AE_K", EPSILON),
    "d": ("D", "T", "JH", EPSILON),
    "e": (
        "AA",
        "AE",
        "AH",
        "EH",
        "ER",
        "EY",
        "IH",
        "IY",
        "OW",
        "OY",
        "UW",
        "Y",
        "Y_UW",
        EPSILON,
    ),
    "f": ("F", "V", EPSILON),
    "g": ("G", "K", "JH", "ZH", "F", EPSILON),
    "h": ("HH", EPSILON),
    "i": ("AA", "AH", "AY", "ER", "IH", "IY", "Y", EPSILON),
    "j": ("JH", "Y", "HH", "ZH", EPSILON),
    "k": ("K", EPSILON),
    "l": ("L", "AH_L", EPSILON),
    "m": ("M", "AH_M", EPSILON),
    "n": ("N", "NG", "AH_N", "N_Y", EPSILON),
    "o": (
        "AA",
        "AH",
        "AO",
        "AW",
        "ER",
        "IH",
        "OW",
        "OY",
        "UH",
        "UW",
        "W",
        "W_AH",
        EPSILON,
    ),
    "p": ("P", "F", EPSILON),
    "q": ("K", "K_W"),
    "r": ("R", "ER", EPSILON),
    "s": ("S", "Z", "SH", "ZH", EPSILON),
    "t": ("T", "TH", "DH", "CH", "SH", "ZH", EPSILON),
    "u": (
        "AH",
        "AO",
        "EH",
        "ER",
        "IH",
        "UH",
        "UW",
        "W",
        "AH_W",
        "UW_W",
        "Y_AH",
        "Y_ER",
        "Y_UH",
        "Y_UW",
        EPSILON,
    ),
    "v": ("V", "F", EPSILON),
    "w": ("W", "V", "F", EPSILON),
    "x": ("K_S", "G_Z", "K_SH", "G_ZH", "Z", "HH", EPSILON),
    "y": ("Y", "AH", "AY", "IH", "IY", EPSILON),
    "z": ("Z", "S", "T", "ZH", "T_S", EPSILON),
    "'": ("AH", "IH", EPSILON),
}

# Every multi-phoneme state used in ALLOWED_MAPPINGS. These, plus ARPABET and EPSILON, make up Q.
COMPOUND_PHONEMES = tuple(
    sorted(
        {
            state
            for states in ALLOWED_MAPPINGS.values()
            for state in states
            if state != EPSILON and state not in ARPABET
        }
    )
)

UNKNOWN_CHAR = "<UNK>"
# Pads both ends of a word so the first and last letters get full windows: "box" -> "#bo", "box", "ox#".
BOUNDARY = "#"
# Training windows seen fewer than this many times are folded into their center letter's <UNK:x> class
# instead of getting their own vocabulary slot.
MIN_WINDOW_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.001


def align_word(word: str, phonemes: list, probs: dict) -> list | None:
    n = len(word)
    m = len(phonemes)
    best = np.full((n + 1, m + 1), -np.inf)
    best[0][0] = 0
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        letter = word[i - 1]
        for j in range(m + 1):
            candidates = []
            # Silent letter
            if EPSILON in ALLOWED_MAPPINGS[letter]:
                candidates.append(
                    (best[i - 1][j] + np.log(probs[letter][EPSILON]), EPSILON, j)
                )
            if j >= 1 and (phonemes[j - 1] in ALLOWED_MAPPINGS[letter]):
                candidates.append(
                    (
                        best[i - 1][j - 1] + np.log(probs[letter][phonemes[j - 1]]),
                        phonemes[j - 1],
                        j - 1,
                    )
                )
            if j >= 2:
                compound = f"{phonemes[j - 2]}_{phonemes[j - 1]}"
                if compound in ALLOWED_MAPPINGS[letter]:
                    candidates.append(
                        (
                            best[i - 1][j - 2] + np.log(probs[letter][compound]),
                            compound,
                            j - 2,
                        )
                    )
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
    probs = {
        letter: {state: 1 / len(states) for state in states}
        for letter, states in ALLOWED_MAPPINGS.items()
    }
    return probs


# 3. E-step: align everything with the current probs
def align_all(entries, probs) -> tuple[list, list]:
    # entries: [("box", ["B", "AA", "K", "S"]), ...]
    alignments = []
    failures = []
    for word, phonemes in entries:
        result = align_word(
            word=word, phonemes=phonemes, probs=probs
        )  # align_word returns a list of states
        if result is not None:
            alignments.append((word, result))
        else:
            failures.append((word, phonemes))
    return (alignments, failures)


# 4. M-step: count and renormalize
def estimate_probs(alignments, floor: float) -> dict:
    counts = {
        letter: {state: floor for state in states}
        for letter, states in ALLOWED_MAPPINGS.items()
    }
    for word, states in alignments:
        for letter, state in zip(word, states):
            counts[letter][state] += 1
    probs = {}
    for letter, state_counts in counts.items():
        total = sum(state_counts.values())
        probs[letter] = {state: c / total for state, c in state_counts.items()}
    return probs


# Driver
# verbose prints one line per iteration: iteration, aligned words, failed words, alignments changed.
def train_alignments(
    entries, max_iters=10, floor=0.01, verbose: bool = False
) -> tuple[list, list]:
    probs = uniform_probs()
    previous = None
    for iteration in range(max_iters):
        alignments, failures = align_all(entries, probs)
        # print iteration, len(alignments), len(failures), how many alignments changed
        # ---------------------- #
        changed = (
            len(alignments)
            if previous is None
            else sum(a != b for a, b in zip(alignments, previous))
        )
        if verbose:
            print(iteration, len(alignments), len(failures), changed)
        # ---------------------- #
        if alignments == previous:
            break
        probs = estimate_probs(alignments, floor)
        previous = alignments
    return alignments, failures


# HMM vocabularies
# Q: every state align_word can produce. The order must be fixed, because it becomes the row index of A and B.
def build_states() -> list:
    return list(ARPABET + COMPOUND_PHONEMES + (EPSILON,))
    # No <UNK> state: every alignment only uses states from ALLOWED_MAPPINGS


# Each letter with its neighbors, one window per letter: "knight" -> ["#kn", "kni", "nig", "igh", "ght", "ht#"]
def letter_windows(word: str) -> list[str]:
    padded = BOUNDARY + word.lower() + BOUNDARY
    return [padded[i - 1 : i + 2] for i in range(1, len(padded) - 1)]


# Unknown class for a window's center letter, so an unseen window still tells the HMM which letter it is.
def unknown_token(letter: str) -> str:
    return f"<UNK:{letter}>" if letter in ALLOWED_MAPPINGS else UNKNOWN_CHAR


# O: every window seen at least min_freq times in training, plus one unknown class per letter.
# Built from the training alignments, like the POS tagger's build_vocabulary.
def build_observations(alignments, min_freq: int = MIN_WINDOW_FREQ) -> list:
    window_counts = Counter(
        window for word, _ in alignments for window in letter_windows(word)
    )
    observations = sorted(
        window for window, count in window_counts.items() if count >= min_freq
    )
    observations.extend(unknown_token(letter) for letter in sorted(ALLOWED_MAPPINGS))
    observations.append(UNKNOWN_CHAR)
    return observations
    # <UNK> never appears in training (load_entries drops those words), but add-k smoothing
    # still gives it a small B probability, so decode won't crash on a digit or hyphen at runtime


# Maps a window to the token the HMM observes. Used in training too, so rare windows give the
# <UNK:x> classes real counts instead of only smoothing.
# known_windows should be a set, e.g. set(hmm.observations).
def window_to_token(window: str, known_windows: set) -> str:
    if window in known_windows:
        return window
    return unknown_token(window[1])


# 6. Train/test split
# Hold out part of the entries so accuracy is measured on words the model never saw.
def split_entries(
    entries, test_fraction: float = 0.1, seed: int = 0
) -> tuple[list, list]:
    # Shuffle a copy with a seeded RNG so the split is reproducible and the caller's list is untouched.
    # Split before train_alignments, so the test words don't affect the alignment probabilities either.
    shuffled = list(entries)
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_fraction))
    return shuffled[:cut], shuffled[cut:]


# 7. Alignments -> HiddenMarkovModel.train_supervised input
def to_labeled_sequences(alignments, known_windows: set) -> list:
    return [
        list(
            zip(
                [window_to_token(w, known_windows) for w in letter_windows(word)],
                states,
            )
        )
        for word, states in alignments
    ]
    # alignments: [("box", ["B", "AA", "K_S"]), ...]
    # -> one sequence per word: [("#bo", "B"), ("box", "AA"), ("ox#", "K_S")]
    # train_supervised expects (observation, state) pairs: window first, then state


# 8. Full training pipeline
def train_letter_to_arpabet(
    entries,
    k: float = K,
    max_iters: int = 10,
    floor: float = 0.01,
    verbose: bool = False,
) -> HiddenMarkovModel:
    alignments, _failures = train_alignments(
        entries=entries, max_iters=max_iters, floor=floor, verbose=verbose
    )
    observations = build_observations(alignments)
    labeled_sequences = to_labeled_sequences(alignments, set(observations))
    hmm = HiddenMarkovModel(build_states(), observations)
    return hmm.train_supervised(labeled_sequences=labeled_sequences, k=k)
    # Words in `failures` are simply left out of training


# 9. Decoded states -> phonemes
# Reverses the conventions in ALLOWED_MAPPINGS: ["B", "AA", "K_S", "_"] -> ["B", "AA", "K", "S"]
def states_to_phonemes(states: list[str]) -> list:
    result = []
    for state in states:
        if state == EPSILON:
            continue
        result.extend(state.split(EPSILON))
    return result


# Pronounces one word with a trained model. This is what letter_to_arpabet.py will call at runtime,
def predict_phonemes(hmm: HiddenMarkovModel, word: str, known_windows: set) -> list:
    if not word:
        return []
    tokens = [window_to_token(w, known_windows) for w in letter_windows(word)]
    state_ids, _ = hmm.decode(tokens)
    return states_to_phonemes([hmm.states[i] for i in state_ids])


# 10. Evaluation
# Scored against cmu, not test_entries, so a word counts as correct if it matches ANY of its pronunciations.
def evaluate(hmm: HiddenMarkovModel, test_entries, cmu: dict) -> float:
    correct = 0
    known_windows = set(hmm.observations)
    for word, _ in test_entries:
        predicted = predict_phonemes(hmm=hmm, word=word, known_windows=known_windows)
        if any(predicted == [remove_digits(p) for p in pron] for pron in cmu[word]):
            correct += 1
    return correct / len(test_entries)


# Levenshtein table between two phoneme lists: dist[i][j] = the fewest substitutions, insertions and
# deletions that turn predicted[:i] into reference[:j]. Same DP shape as align_word, but every step costs 1.
def edit_table(predicted: list, reference: list) -> np.ndarray:
    n = len(predicted)
    m = len(reference)
    dist = np.zeros((n + 1, m + 1), dtype=int)
    dist[:, 0] = np.arange(n + 1)  # delete everything
    dist[0, :] = np.arange(m + 1)  # insert everything
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            substitution = 0 if predicted[i - 1] == reference[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j] + 1,  # deletion
                dist[i][j - 1] + 1,  # insertion
                dist[i - 1][j - 1] + substitution,  # match or substitution
            )
    return dist


def edit_distance(predicted: list, reference: list) -> int:
    return int(edit_table(predicted, reference)[-1][-1])


# Walks the edit table back from the corner to recover which phonemes were paired up.
# Returns (predicted, reference) pairs; None marks a gap:
#   ("AH", "AH") match, ("AH", "EH") substitution, ("AH", None) extra predicted phoneme,
#   (None, "T") missed reference phoneme.
def edit_ops(predicted: list, reference: list) -> list:
    dist = edit_table(predicted, reference)
    i = len(predicted)
    j = len(reference)
    ops = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            substitution = 0 if predicted[i - 1] == reference[j - 1] else 1
            if dist[i][j] == dist[i - 1][j - 1] + substitution:
                ops.append((predicted[i - 1], reference[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            ops.append((predicted[i - 1], None))
            i -= 1
        else:
            ops.append((None, reference[j - 1]))
            j -= 1
    ops.reverse()
    return ops


# Partial-credit metric: total edits / total reference phonemes across the test set (lower is better).
# For words with several pronunciations, the closest one is used as the reference.
def phoneme_error_rate(hmm: HiddenMarkovModel, test_entries, cmu: dict) -> float:
    total_edits = 0
    total_length = 0
    known_windows = set(hmm.observations)
    for word, _ in test_entries:
        predicted = predict_phonemes(hmm=hmm, word=word, known_windows=known_windows)
        references = [[remove_digits(p) for p in pron] for pron in cmu[word]]
        edits, reference = min(
            (edit_distance(predicted, ref), ref) for ref in references
        )
        total_edits += edits
        total_length += len(reference)
    return total_edits / total_length


# ER counts as a vowel: it's the r-colored vowel in "bird", not the consonant R.
VOWELS = frozenset(
    ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
)

# Word-length buckets (in letters) for the breakdown: (label, shortest, longest).
LENGTH_BUCKETS = (("1-3", 1, 3), ("4-5", 4, 5), ("6-7", 6, 7), ("8-9", 8, 9), ("10+", 10, None))


def phoneme_class(phoneme: str) -> str:
    return "vowel" if phoneme in VOWELS else "consonant"


def length_bucket(word: str) -> str:
    for label, shortest, longest in LENGTH_BUCKETS:
        if len(word) >= shortest and (longest is None or len(word) <= longest):
            return label
    return LENGTH_BUCKETS[-1][0]


# Detailed error breakdown in one pass over the test set. Like phoneme_error_rate, each word is compared
# against its closest CMUdict pronunciation, so a word is correct exactly when that distance is 0.
# Errors are charged to the reference phoneme (substitutions, misses) or, for an extra predicted
# phoneme, to the predicted one. Class and per-phoneme rates are errors / reference phonemes.
def error_breakdown(hmm: HiddenMarkovModel, test_entries, cmu: dict) -> dict:
    known_windows = set(hmm.observations)
    confusions = Counter()  # (reference, predicted) -> count; None on either side is a gap
    phoneme_errors = Counter()
    phoneme_totals = Counter()
    class_errors = Counter()
    class_totals = Counter()
    bucket_words = Counter()
    bucket_correct = Counter()
    bucket_edits = Counter()
    bucket_length = Counter()
    correct = 0
    total_edits = 0
    total_length = 0

    for word, _ in test_entries:
        predicted = predict_phonemes(hmm=hmm, word=word, known_windows=known_windows)
        references = [[remove_digits(p) for p in pron] for pron in cmu[word]]
        edits, reference = min(
            (edit_distance(predicted, ref), ref) for ref in references
        )

        bucket = length_bucket(word)
        bucket_words[bucket] += 1
        bucket_edits[bucket] += edits
        bucket_length[bucket] += len(reference)
        total_edits += edits
        total_length += len(reference)
        if edits == 0:
            correct += 1
            bucket_correct[bucket] += 1

        for phoneme in reference:
            phoneme_totals[phoneme] += 1
            class_totals[phoneme_class(phoneme)] += 1
        for pred, ref in edit_ops(predicted, reference):
            if pred == ref:
                continue
            confusions[(ref, pred)] += 1
            charged = ref if ref is not None else pred
            class_errors[phoneme_class(charged)] += 1
            if ref is not None:
                phoneme_errors[ref] += 1

    return {
        "words": len(test_entries),
        "word_accuracy": correct / len(test_entries),
        "phoneme_error_rate": total_edits / total_length,
        "confusions": confusions,
        "phoneme_errors": phoneme_errors,
        "phoneme_totals": phoneme_totals,
        "class_errors": class_errors,
        "class_totals": class_totals,
        "buckets": {
            label: {
                "words": bucket_words[label],
                "word_accuracy": bucket_correct[label] / bucket_words[label],
                "phoneme_error_rate": bucket_edits[label] / bucket_length[label],
            }
            for label, _, _ in LENGTH_BUCKETS
            if bucket_words[label]
        },
    }


def print_breakdown(results: dict, top_n: int = 15, min_count: int = 50) -> None:
    total_errors = sum(results["confusions"].values())
    print(
        f"Word accuracy: {results['word_accuracy']:.2%} ({results['words']} words)\n"
        f"Phoneme error rate: {results['phoneme_error_rate']:.2%} ({total_errors} errors)"
    )

    print("\nBy phoneme class (errors / reference phonemes, share of all errors):")
    for cls in ("vowel", "consonant"):
        errors = results["class_errors"][cls]
        print(
            f"  {cls:<10} {errors / results['class_totals'][cls]:7.2%}"
            f"   {errors / total_errors:6.1%} of errors"
        )

    print("\nBy word length (letters):")
    for label, stats in results["buckets"].items():
        print(
            f"  {label:<4} {stats['words']:6d} words   word acc {stats['word_accuracy']:7.2%}"
            f"   PER {stats['phoneme_error_rate']:7.2%}"
        )

    print(f"\nTop {top_n} confusions (reference -> predicted, '-' = nothing):")
    for (ref, pred), count in results["confusions"].most_common(top_n):
        print(
            f"  {ref or '-':>4} -> {pred or '-':<4} {count:6d}   {count / total_errors:5.1%} of errors"
        )

    print(f"\nWorst phonemes (error rate, at least {min_count} occurrences):")
    rates = [
        (results["phoneme_errors"][p] / total, p, total)
        for p, total in results["phoneme_totals"].items()
        if total >= min_count
    ]
    for rate, phoneme, total in sorted(rates, reverse=True)[:top_n]:
        print(f"  {phoneme:<4} {rate:7.2%}   ({total} occurrences)")


if __name__ == "__main__":
    from nltk.corpus import cmudict

    cmu = cmudict.dict()
    train_entries, test_entries = split_entries(load_entries(cmu))
    hmm = train_letter_to_arpabet(train_entries, verbose=True)

    print(
        f"pi: {hmm.pi.shape}, A: {hmm.A.shape}, B: {hmm.B.shape}, |Q|: {len(hmm.states)}, |O|: {len(hmm.observations)}"
    )
    # error_breakdown also computes word accuracy and PER, so the test set is only decoded once.
    print_breakdown(error_breakdown(hmm, test_entries, cmu))
