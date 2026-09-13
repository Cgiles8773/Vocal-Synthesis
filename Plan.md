Text -> Normalization -> POS tagging (HMM #1)
     -> Per-word phoneme lookup (CMUdict + POS for heteronyms,
        OR letter-to-sound HMM #2 for unknown words)
     -> Duration assignment (lookup table)
     -> Formant/source-filter synthesis (deterministic DSP)
     -> Concatenation with boundary interpolation
     -> Audio output

Two HMMs doing two distinct jobs
HMM no. 1 - Part of speech tagging
HMM no. 2 - Letter to sound

