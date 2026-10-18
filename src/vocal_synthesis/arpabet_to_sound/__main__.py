"""Listen to the synthesizer.

python -m vocal_synthesis.arpabet_to_sound                     # sustained AA, 1 second, 120 Hz
python -m vocal_synthesis.arpabet_to_sound IY --f0 200 --duration 2 --no-play
python -m vocal_synthesis.arpabet_to_sound --arpabet "AY | OW | Y UW ."
python -m vocal_synthesis.arpabet_to_sound --text "I owe you?"
"""

import argparse

from .arpabet_to_sound import arpabet_to_sound
from .audio import play, write_wav
from .synthesizer import synthesize_vowel


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize a sustained vowel, ARPAbet, or text")
    parser.add_argument(
        "phoneme", nargs="?", default="AA", help="ARPAbet vowel to sustain (default AA)"
    )
    parser.add_argument(
        "--duration", type=float, default=1.0, help="sustained vowel: seconds (default 1.0)"
    )
    parser.add_argument(
        "--f0", type=float, default=120.0, help="sustained vowel: pitch in Hz (default 120)"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--arpabet", help='space-separated ARPAbet with punctuation and |, e.g. "AY | OW | Y UW ."'
    )
    source.add_argument(
        "--text", help="text to run through text_to_arpabet first (slow: loads CMUdict and both HMMs)"
    )
    parser.add_argument("--out", help="WAV path (default <phoneme>.wav, or speech.wav)")
    parser.add_argument("--no-play", action="store_true", help="only write the WAV")
    args = parser.parse_args()

    if args.text is not None:
        # Imported here so the other modes don't pay for loading the models.
        from vocal_synthesis.__main__ import text_to_arpabet

        arpabet = text_to_arpabet(args.text)
        print(" ".join(arpabet))
    elif args.arpabet is not None:
        arpabet = args.arpabet.upper().split()
    else:
        arpabet = None

    if arpabet is None:
        phoneme = args.phoneme.upper()
        samples = synthesize_vowel(phoneme, args.duration, args.f0)
        out = args.out or f"{phoneme.lower()}.wav"
    else:
        samples = arpabet_to_sound(arpabet)
        out = args.out or "speech.wav"

    write_wav(out, samples)
    print(f"Wrote {out}")
    if not args.no_play:
        play(samples)


if __name__ == "__main__":
    main()
