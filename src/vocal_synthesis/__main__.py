from nltk.corpus import cmudict

from . import cmudict_lookup as cl
from . import text_normalization as tn
from .letter_to_arpabet import LetterToArpabet
from .pos_tagger import PosTagger

HETERONYM = cl.HETERONYM
# Punctuation tokens that survive normalization. They pass through the pipeline unchanged, so
# phoneme_to_sound can turn them into pauses.
PUNCTUATION = {",", ";", ":", ".", "!", "?"}
SENTENCE_END = {".", "!", "?"}
# Goes between two adjacent words. Unlike punctuation it isn't a pause (words run together in speech),
# so phoneme_to_sound should give it zero duration by default. Punctuation already marks a boundary,
# so this never appears next to it.
WORD_BOUNDARY = "|"

dictionary = cmudict.dict()
tagger = PosTagger()
lta = LetterToArpabet()


# TODO: Replace with a GUI later on
def read_input() -> str | None:
    """Prompt for a line of text. None when the user quits (blank line,
    Ctrl+D / Ctrl+Z, or Ctrl+C)."""
    try:
        text = input("Enter text to synthesize (blank line to quit): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return text or None


def split_sentences(words: list[str]) -> list[list[str]]:
    """Split normalized tokens into sentences, keeping each terminator
    with its sentence. Runs like "?!" or "..." stay together."""
    sentences = []
    current = []
    for i, word in enumerate(words):
        current.append(word)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if word in SENTENCE_END and nxt not in SENTENCE_END:
            sentences.append(current)
            current = []
    if current:  # trailing text with no terminator
        sentences.append(current)
    return sentences


def pos_tag(sentence: list[str]) -> list[str]:
    return tagger.get_tags(sentence)


# Pronunciations are unstressed throughout, to match the letter to ARPAbet model, which is trained on
# stress-stripped CMUdict entries: "EH1" -> "EH".
# TODO: Keep stress markers. Stress decides which syllable is emphasized (and longer/louder) in
#   synthesis, and it's the only difference between some heteronyms: "insult" the noun (IH1 N S AH2 L T)
#   and the verb (IH0 N S AH1 L T) are identical once stripped, so the POS tag currently has no effect
#   on them. Doing this would mean predicting stress for generated words too, either as a separate
#   pass or by training letter to ARPAbet on stressed phonemes (which roughly triples the vowel states).
def strip_stress(pron: list[str]) -> list[str]:
    return [phoneme.rstrip("012") for phoneme in pron]


def lookup_heteronym_with_pos(word: str, tag: str | None) -> list[str] | None:
    """Pick the cmudict pronunciation matching a Penn Treebank tag. Words
    cmudict only has one reading for use that reading; words cmudict lacks
    return None so they can be generated instead."""
    prons = dictionary.get(word)
    if prons is None:
        return None
    idx = cl.resolve_heteronym_index(word, tag)
    return prons[idx if idx is not None else 0]


def lookup_cmudict(word: str, tag: str | None = None) -> list[str] | None:
    """Unstressed cmudict pronunciation of a lowercase word, or None if cmudict
    doesn't have it. Heteronyms use the tag to pick a reading; any other word
    with several readings uses the first."""
    if word in HETERONYM:
        pron = lookup_heteronym_with_pos(word, tag)
    else:
        prons = dictionary.get(word)
        pron = prons[0] if prons else None
    return strip_stress(pron) if pron is not None else None


def generate_pronounciation(word: str) -> list[str]:
    # Words CMUdict doesn't have are pronounced by the letter to ARPAbet HMM
    return lta.get_phonemes(word)


def lookup_pronounciation(sentence: list[str]) -> list[str]:
    """ARPAbet for one normalized sentence. Punctuation passes through unchanged,
    so phoneme_to_sound can turn it into a pause, and WORD_BOUNDARY separates
    adjacent words."""
    # The tagger was never trained on punctuation, so tag the words alone.
    words = [token for token in sentence if token not in PUNCTUATION]
    tags = iter(pos_tag(words)) if words else iter(())

    phonemes = []
    previous_was_word = False
    for token in sentence:
        if token in PUNCTUATION:
            phonemes.append(token)
            previous_was_word = False
            continue
        if previous_was_word:
            phonemes.append(WORD_BOUNDARY)
        tag = next(tags)
        pron = lookup_cmudict(token, tag)
        if pron is None:
            pron = generate_pronounciation(token)
        phonemes.extend(pron)
        previous_was_word = True
    return phonemes


def text_to_arpabet(text: str) -> list[str]:
    """Raw text -> one flat list of unstressed ARPAbet phonemes, with punctuation
    tokens left in place for pauses and WORD_BOUNDARY between adjacent words:
    "Hi, Bob Smith." -> [HH, AY, ",", B, AA, B, "|", S, M, IH, TH, "."]"""
    # No boundary is needed between sentences: split_sentences only ends a sentence at a terminator,
    # so every sentence but the last already ends in punctuation.
    arpabet = []
    for sentence in split_sentences(tn.normalize_as_list(text)):
        arpabet.extend(lookup_pronounciation(sentence))
    return arpabet


def main() -> None:
    while (text := read_input()) is not None:
        arpabet = text_to_arpabet(text)
        print(" ".join(arpabet))
        # TODO: phoneme_to_sound: generate audio from arpabet (punctuation -> pauses)
        # TODO: play the audio


if __name__ == "__main__":
    main()
