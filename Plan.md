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
Letter to sound HMM
   Once implemented, it had poor accuracy ~12% total words correct, and ~69% phoneme accuracy.
   Fix: Train on letter windows instead of individual characters i.e. instead of k,n,i,g,h,t -> #kn, kni, nig, igh, ght, gh#


   Make improvements to the tagger