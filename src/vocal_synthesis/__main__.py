"""Command line demo: type a sentence, hear it. The pipeline itself is in
pipeline.py (text -> ARPAbet) and arpabet_to_sound (ARPAbet -> sound)."""

from .arpabet_to_sound.arpabet_to_sound import arpabet_to_sound
from .arpabet_to_sound.audio import play
from .pipeline import text_to_arpabet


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
        arpabet = text_to_arpabet(text)
        print(" ".join(arpabet))
        samples = arpabet_to_sound(arpabet)
        if samples.any():  # nothing to say for punctuation alone
            play(samples)


if __name__ == "__main__":
    main()
