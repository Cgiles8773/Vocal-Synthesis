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


def main() -> None:
    while (text := read_input()) is not None:
        # normalize for parsing
        plaintext = tn.normalize(text)
        print(plaintext)

        # TODO: look up words
        # TODO: when we hit an ambiguous word
        #   try POS tagging
        #   else try constructing pronunciation
        # TODO: generate sound
        # TODO: play


if __name__ == "__main__":
    main()
