from nltk.corpus import cmudict

from . import cmudict_lookup as cl
from . import text_normalization as tn
from .pos_tagger import PosTagger

HETERONYM = cl.HETERONYM
dictionary = cmudict.dict()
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

def is_heteronym(word: str) -> bool:
    return word in HETERONYM

# What will this return, a sound? Phenomes? Arpabet?
# TODO: Look into shape of data
def lookup_pronounciation(words: list[str]) -> list[None]:
    ...

def pos_tag(sentence: list[str]) -> list[str]:
    pt = PosTagger()
    pt.get_tags(sentence)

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
    if is_heteronym(word):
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
    ...

def text_to_speech():
    ...

def main() -> None:
    while (text := read_input()) is not None:
        # normalize for parsing
        #plaintext = tn.normalize_as_list(text)
        plaintext = tn.normalize(text)
        print(plaintext)

        # TODO: look up words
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
