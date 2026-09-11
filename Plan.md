Design Summary
    Hidden states: Phonemes (Pronunciation units)
    Observations: Letters (Plaintext)
    Inference: Viterbi decoding gives the most likely phoneme sequence for input text
    Sound generation: Each phoneme is a parametric target (Formant frequencies, noise shape, etc.), not a recorded waveform - a source-filter synthesizer renders it, with formant interpolation across phoneme boundaries to aovid choppy, monophone-style discontinuities
    Units: Monophone-sized unit set, diphone-quality transitions (Via interpolation, not recording)

Phase 0:
    