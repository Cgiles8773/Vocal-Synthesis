from nltk.corpus import cmudict

from . import cmudict_lookup as cl
from . import text_normalization as tn
from .pos_tagger import PosTagger

HETERONYM = cl.HETERONYM
dictionary = cmudict.dict()
tagger = PosTagger()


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


# What will this return, a sound? Phenomes? Arpabet?
# TODO: Look into shape of data
def lookup_pronounciation(words: list[str]) -> list[...]:
    prons = []
    for word in words:
        # pos_tag(sentence)
        pos_tag(...)
        nxt_prons = lookup_cmudict(word, ...)
        if nxt_prons is not None:
            prons.append(nxt_prons)
        else:
            prons.append(generate_pronounciation(word))
    return prons


SENTENCE_END = {".", "!", "?"}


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
    if word in HETERONYM:
        return lookup_heteronym_with_pos(word, tag)
    prons = dictionary.get(word)
    return prons[0] if prons else None

    # if len(result) > 1, default to first (no if needed in this case.)

    # cmudict.dict(lowercase word) -> list[list[str]]
    #   for heteronyms: (A heteronym would be in the list described by wordids.tsv )
    #   cmudict.dict().get("lead") -> [['L', 'EH1', 'D'], ['L', 'IY1', 'D']]
    #   for missing words:
    #   no result <class 'NoneType'>
    #   don't (apostrophe needed)


def generate_pronounciation(word: str) -> list[None]:
    # Generate pronounciation via text_to_arpabet HMM
    ...


def text_to_speech(): ...


def main() -> None:
    while (text := read_input()) is not None:
        # normalize for parsing
        # plaintext = tn.normalize_as_list(text)
        # plaintext = tn.normalize(text)
        # print(plaintext)
        words = tn.normalize_as_list(text)
        for sentence in split_sentences(words):
            print(sentence, pos_tag(sentence))

        # TODO: look up words
        # lookup_pronounciation()
        # cmudict.dict(lowercase word) -> list[list[str]]
        #   for heteronyms: (A heteronym would be in the list described by wordids.tsv )
        #   cmudict.dict().get("lead") -> [['L', 'EH1', 'D'], ['L', 'IY1', 'D']]
        #   for missing words:
        #   no result <class 'NoneType'>
        #   don't (apostrophe needed)

        # TODO: when we hit an ambiguous word
        #   try POS tagging
        #   else try constructing pronunciation
        # TODO: generate sound
        # TODO: play


if __name__ == "__main__":
    main()
