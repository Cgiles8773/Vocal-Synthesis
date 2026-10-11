import random
from collections import Counter

from .. import cmudict_lookup as cl
from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel

POS_TAGS = (
    "CC",
    "CD",
    "DT",
    "EX",
    "FW",
    "IN",
    "JJ",
    "JJR",
    "JJS",
    "LS",
    "MD",
    "NN",
    "NNS",
    "NNP",
    "NNPS",
    "PDT",
    "POS",
    "PRP",
    "PRP$",
    "RB",
    "RBR",
    "RBS",
    "RP",
    "SYM",
    "TO",
    "UH",
    "VB",
    "VBD",
    "VBG",
    "VBN",
    "VBP",
    "VBZ",
    "WDT",
    "WP",
    "WP$",
    "WRB",
    # Punctuation and symbol tags, so the model learns e.g. that "." ends a sentence
    "#",
    "$",
    ",",
    ".",
    ":",
    "``",
    "''",
    "-LRB-",
    "-RRB-",
)

UNKNOWN_WORD = "<UNK>"

# Unknown words are mapped to one of these classes by their spelling, so B can learn e.g. that an
# unknown "-ing" word is probably VBG. Checked in order, so longer suffixes must come before
# shorter ones they end with ("ness" before "s").
UNKNOWN_SUFFIXES = (
    "ing",
    "ed",
    "ly",
    "tion",
    "ness",
    "ment",
    "able",
    "ous",
    "ive",
    "al",
    "s",
)
UNKNOWN_NUMBER = "<UNK-NUM>"
UNKNOWN_CAPITALIZED = "<UNK-CAP>"
UNKNOWN_HYPHENATED = "<UNK-HYPHEN>"
UNKNOWN_CLASSES = (
    UNKNOWN_NUMBER,
    UNKNOWN_CAPITALIZED,
    *(f"<UNK-{suffix}>" for suffix in UNKNOWN_SUFFIXES),
    UNKNOWN_HYPHENATED,
    UNKNOWN_WORD,
)
# Training words seen fewer than this many times are folded into <UNK> instead of getting their own vocabulary slot.
MIN_WORD_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.1

# Treebank's tag for empty elements (traces like "*-1", "*T*-2", "0") that aren't spoken words.
EMPTY_ELEMENT_TAG = "-NONE-"


# Picks the unknown-word class for a word outside the vocabulary.
# is_first: the first word of a sentence is capitalized anyway, so it doesn't count as a capitalized word.
def unknown_class(word: str, is_first: bool = False) -> str:
    if any(ch.isdigit() for ch in word):
        return UNKNOWN_NUMBER
    # Checked on the raw word, before lowercasing
    if word[:1].isupper() and not is_first:
        return UNKNOWN_CAPITALIZED
    lower = word.lower()
    for suffix in UNKNOWN_SUFFIXES:
        if lower.endswith(suffix):
            return f"<UNK-{suffix}>"
    if "-" in word:
        return UNKNOWN_HYPHENATED
    return UNKNOWN_WORD


# Maps a raw word to the token the HMM observes: its lowercased form if it's in the vocabulary,
# otherwise its unknown-word class. known_words should be a set for fast lookups, e.g. set(hmm.observations).
def word_to_token(word: str, known_words: set, is_first: bool = False) -> str:
    lower = word.lower()
    return lower if lower in known_words else unknown_class(word, is_first)


# Maps a whole sentence of raw words to HMM tokens.
def sentence_to_tokens(words, known_words: set) -> list:
    return [word_to_token(word, known_words, i == 0) for i, word in enumerate(words)]


# Drops empty elements so they don't take vocabulary slots or break the transition counts around them.
def strip_empty_elements(sentence) -> list:
    return [(word, tag) for word, tag in sentence if tag != EMPTY_ELEMENT_TAG]


# Builds the emission-matrix vocabulary from a corpus.tagged_sents()-shaped iterable, i.e. an
# iterable of sentences, each sentence a list/sequence of (word, tag) pairs. tagged_sents gets
# walked twice over a full training run (once here, again in train_pos_tagger), so it needs
# to be re-iterable -- a list, or an NLTK corpus view like corpus.tagged_sents() -- not a
# one-shot generator.
def build_vocabulary(tagged_sents, min_word_freq: int = MIN_WORD_FREQ) -> list:
    word_counts = Counter(
        word.lower() for sentence in tagged_sents for word, _ in sentence
    )
    vocabulary = sorted(
        word for word, count in word_counts.items() if count >= min_word_freq
    )
    vocabulary.extend(UNKNOWN_CLASSES)
    return vocabulary


# Trains an HMM whose states are Treebank POS tags and whose observations are vocabulary words.
# Empty elements (-NONE-) are stripped first; any other tag outside POS_TAGS is skipped by train_supervised.
# NOTE: In the future, changing matrix B into a sparse matrix (via scipy.sparse) may be worthwhile if memory becomes an issue.
def train_pos_tagger(
    tagged_sents, min_word_freq: int = MIN_WORD_FREQ, k: float = K
) -> HiddenMarkovModel:
    tagged_sents = [strip_empty_elements(sentence) for sentence in tagged_sents]
    vocabulary = build_vocabulary(tagged_sents, min_word_freq)
    known_words = set(vocabulary)
    # Rare training words are mapped to their unknown-word class here, which is how B learns the
    # class probabilities: words seen once in training stand in for unknown words at test time.
    labeled_sequences = (
        list(
            zip(
                sentence_to_tokens([word for word, _ in sentence], known_words),
                [tag for _, tag in sentence],
            )
        )
        for sentence in tagged_sents
    )
    return HiddenMarkovModel(POS_TAGS, vocabulary).train_supervised(
        labeled_sequences, k=k
    )


# Holds out part of the sentences so accuracy is measured on text the model never saw.
# Split before train_pos_tagger, so the vocabulary is built from training sentences only and
# words that only appear in the test set really are unknown to the model.
def split_sentences(
    tagged_sents, test_fraction: float = 0.1, seed: int = 0
) -> tuple[list, list]:
    sentences = list(tagged_sents)
    # Seeded shuffle, so the split is reproducible
    random.Random(seed).shuffle(sentences)
    cut = int(len(sentences) * (1 - test_fraction))
    return sentences[:cut], sentences[cut:]


# Tags every test sentence and compares against the gold tags.
# Returns token accuracy (the standard POS metric), accuracy on words outside the vocabulary,
# and the fraction of sentences tagged entirely correctly.
def evaluate(hmm: HiddenMarkovModel, test_sents) -> dict:
    known_words = set(hmm.observations)
    tokens = correct = 0
    unknown_tokens = unknown_correct = 0
    sentences = correct_sentences = 0

    for sentence in test_sents:
        sentence = strip_empty_elements(sentence)
        if not sentence:
            continue
        words, gold_tags = zip(*sentence)
        observed = sentence_to_tokens(words, known_words)
        state_ids, _ = hmm.decode(observed)
        predicted_tags = [hmm.states[i] for i in state_ids]

        sentence_correct = True
        for token, gold, predicted in zip(observed, gold_tags, predicted_tags):
            hit = gold == predicted
            tokens += 1
            correct += hit
            if token in UNKNOWN_CLASSES:
                unknown_tokens += 1
                unknown_correct += hit
            sentence_correct &= hit
        sentences += 1
        correct_sentences += sentence_correct

    return {
        "accuracy": correct / tokens if tokens else 0.0,
        "unknown_accuracy": unknown_correct / unknown_tokens if unknown_tokens else 0.0,
        "sentence_accuracy": correct_sentences / sentences if sentences else 0.0,
        "tokens": tokens,
        "unknown_tokens": unknown_tokens,
    }


# Detailed error breakdown in one pass over the test set: everything evaluate() reports, plus which
# tags get confused, per-tag error rates, accuracy per unknown-word class, and heteronym accuracy.
# Heteronyms are scored two ways: exact tag, and whether the predicted tag picks the same cmudict
# pronunciation as the gold tag (resolve_heteronym_index). The second is what matters for speech:
# tagging "record" as NNS instead of NN is a tag error, but still picks the noun reading.
# Only heteronyms in HETERONYM_POS_MAP count, since the tag has no effect on the others.
def error_breakdown(hmm: HiddenMarkovModel, test_sents) -> dict:
    known_words = set(hmm.observations)
    confusions = Counter()  # (gold, predicted) -> count, errors only
    tag_errors = Counter()
    tag_totals = Counter()
    class_correct = Counter()  # observed token class: "known" or an unknown-word class
    class_totals = Counter()
    heteronym_tags = heteronym_readings = heteronym_totals = 0
    tokens = correct = 0
    sentences = correct_sentences = 0

    for sentence in test_sents:
        sentence = strip_empty_elements(sentence)
        if not sentence:
            continue
        words, gold_tags = zip(*sentence)
        observed = sentence_to_tokens(words, known_words)
        state_ids, _ = hmm.decode(observed)
        predicted_tags = [hmm.states[i] for i in state_ids]

        sentence_correct = True
        for word, token, gold, predicted in zip(
            words, observed, gold_tags, predicted_tags
        ):
            hit = gold == predicted
            tokens += 1
            correct += hit
            sentence_correct &= hit
            tag_totals[gold] += 1
            if not hit:
                tag_errors[gold] += 1
                confusions[(gold, predicted)] += 1

            token_class = token if token in UNKNOWN_CLASSES else "known"
            class_totals[token_class] += 1
            class_correct[token_class] += hit

            lower = word.lower()
            if lower in cl.HETERONYM_POS_MAP:
                heteronym_totals += 1
                heteronym_tags += hit
                heteronym_readings += cl.resolve_heteronym_index(
                    lower, predicted
                ) == cl.resolve_heteronym_index(lower, gold)
        sentences += 1
        correct_sentences += sentence_correct

    unknown_totals = sum(class_totals[c] for c in UNKNOWN_CLASSES)
    unknown_correct = sum(class_correct[c] for c in UNKNOWN_CLASSES)
    return {
        "tokens": tokens,
        "accuracy": correct / tokens if tokens else 0.0,
        "unknown_tokens": unknown_totals,
        "unknown_accuracy": unknown_correct / unknown_totals if unknown_totals else 0.0,
        "sentence_accuracy": correct_sentences / sentences if sentences else 0.0,
        "confusions": confusions,
        "tag_errors": tag_errors,
        "tag_totals": tag_totals,
        "class_correct": class_correct,
        "class_totals": class_totals,
        "heteronym_tokens": heteronym_totals,
        "heteronym_tag_accuracy": (
            heteronym_tags / heteronym_totals if heteronym_totals else 0.0
        ),
        "heteronym_reading_accuracy": (
            heteronym_readings / heteronym_totals if heteronym_totals else 0.0
        ),
    }


def print_breakdown(results: dict, top_n: int = 15, min_count: int = 20) -> None:
    total_errors = sum(results["confusions"].values())
    print(
        f"Token accuracy: {results['accuracy']:.2%} ({results['tokens']} tokens, {total_errors} errors)\n"
        f"Unknown-word accuracy: {results['unknown_accuracy']:.2%} ({results['unknown_tokens']} tokens)\n"
        f"Sentence accuracy: {results['sentence_accuracy']:.2%}"
    )

    print("\nHeteronyms whose reading depends on the tag:")
    if results["heteronym_tokens"]:
        print(
            f"  {results['heteronym_tokens']} tokens   exact tag {results['heteronym_tag_accuracy']:7.2%}"
            f"   correct pronunciation {results['heteronym_reading_accuracy']:7.2%}"
        )
    else:
        print("  none in the test set")

    print("\nBy token class (accuracy, share of all errors):")
    for token_class in ("known", *UNKNOWN_CLASSES):
        total = results["class_totals"][token_class]
        if not total:
            continue
        hits = results["class_correct"][token_class]
        print(
            f"  {token_class:<13} {total:6d} tokens   {hits / total:7.2%}"
            f"   {(total - hits) / total_errors:6.1%} of errors"
        )

    print(f"\nTop {top_n} confusions (gold -> predicted):")
    for (gold, predicted), count in results["confusions"].most_common(top_n):
        print(
            f"  {gold:>5} -> {predicted:<5} {count:5d}   {count / total_errors:5.1%} of errors"
        )

    print(f"\nWorst tags (error rate, at least {min_count} occurrences):")
    rates = [
        (results["tag_errors"][tag] / total, tag, total)
        for tag, total in results["tag_totals"].items()
        if total >= min_count
    ]
    for rate, tag, total in sorted(rates, reverse=True)[:top_n]:
        print(f"  {tag:<5} {rate:7.2%}   ({total} occurrences)")


if __name__ == "__main__":
    from nltk.corpus import treebank

    train_sents, test_sents = split_sentences(treebank.tagged_sents())
    hmm = train_pos_tagger(train_sents)

    print(
        f"pi: {hmm.pi.shape}, A: {hmm.A.shape}, B: {hmm.B.shape}, |V|: {len(hmm.observations)}"
    )

    # error_breakdown also computes everything evaluate() reports, so the test set is only decoded once.
    print_breakdown(error_breakdown(hmm, test_sents))
