from src import text_normalization as tn


def read_input() -> str | None:
    """Prompt for a line of text. None when the user quits (blank line,
    Ctrl+D / Ctrl+Z, or Ctrl+C)."""
    try:
        text = input("Enter text to synthesize (blank line to quit): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    return text or None

def lookup_pronounciation(word: str) -> str | None:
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
        #   for heteronyms:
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
