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

# Challenges
Text normalization
   Abbreviations, contractions, digits, etc
Heteronyms
   Had to create pos_tagger HMM
Words outside of CMUdict
   Had to create letter to sound HMM
Alignment
   letters and phonemes don't line up one-to-one. This is a problem for my letter to sound HMM