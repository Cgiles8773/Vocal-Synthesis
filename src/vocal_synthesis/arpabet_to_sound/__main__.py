"""Milestone 1: synthesize and play a sustained vowel.

python -m vocal_synthesis.arpabet_to_sound              # AA, 1 second, 120 Hz
python -m vocal_synthesis.arpabet_to_sound --f0 200 --duration 2 --no-play
"""

import argparse

from .audio import play, write_wav
from .synthesizer import synthesize_vowel


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize a sustained vowel")
    parser.add_argument(
        "phoneme", nargs="?", default="AA", help="ARPAbet vowel (default AA)"
    )
    parser.add_argument(
        "--duration", type=float, default=1.0, help="seconds (default 1.0)"
    )
    parser.add_argument(
        "--f0", type=float, default=120.0, help="pitch in Hz (default 120)"
    )
    parser.add_argument("--out", help="WAV path (default <phoneme>.wav)")
    parser.add_argument("--no-play", action="store_true", help="only write the WAV")
    args = parser.parse_args()

    phoneme = args.phoneme.upper()
    samples = synthesize_vowel(phoneme, args.duration, args.f0)
    out = args.out or f"{phoneme.lower()}.wav"
    write_wav(out, samples)
    print(f"Wrote {out}")
    if not args.no_play:
        play(samples)


if __name__ == "__main__":
    main()
