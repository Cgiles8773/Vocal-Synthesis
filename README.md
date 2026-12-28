# Vocal Synthesis

A text-to-speech engine built from first principles: text normalization, a hidden Markov model POS tagger and letter-to-sound model, and a formant synthesizer. No recordings and no neural networks.

## Try it

- **Online:** the web demo is linked from https://collin-giles-portfolio.vercel.app/
- **On Windows:** download `Vocal Synthesis.exe` from this repo's Releases page and run it. Nothing else to install; everything runs on your computer. (Windows may warn that the app is from an unknown publisher, since it isn't code-signed: choose "More info", then "Run anyway".)
- **From source** (Python 3.12+, Node.js 20+):
  ```
  python -m pip install -e ".[desktop]"
  cd web && npm ci && npm run build && cd ..
  python -m vocal_synthesis.desktop          # the app window
  python -m vocal_synthesis                  # or type sentences in the terminal
  ```
- **Build the .exe yourself:** `python -m pip install -e ".[build]"`, then `python scripts/build_exe.py`. It's written to `dist/`.

The web demo's development setup: `python -m vocal_synthesis.server` (the synthesizer on port 8000) and `npm run dev` in `web/`. On Vercel, `api/speak.py` serves the same code (see `vercel.json`).

## Notes

Ordering of pronounciation lookup

CMUdict
    If ambiguous/multiple pronounciations -> POS tagging
if not in CMUdict -> letter_to_arpabet hmm