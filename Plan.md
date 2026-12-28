# Plan and notes

## Pipeline
```
Text -> Normalization -> POS tagging (HMM #1)
     -> Per-word phoneme lookup (CMUdict + POS for heteronyms,
        OR letter-to-sound HMM #2 for unknown words)
     -> Duration assignment (lookup table)
     -> Formant/source-filter synthesis (deterministic DSP)
     -> Concatenation with boundary interpolation
     -> Audio output
```

Two HMMs doing two distinct jobs:
- HMM no. 1 - Part of speech tagging
- HMM no. 2 - Letter to sound

## Challenges
- **Text normalization**
  - Abbreviations, contractions, digits, etc
- **Heteronyms**
  - Had to create pos_tagger HMM
- **Words outside of CMUdict**
  - Had to create letter to sound HMM
- **Alignment**
  - letters and phonemes don't line up one-to-one. This is a problem for my letter to sound HMM
- **Letter to sound HMM**
  - Once implemented, it had poor accuracy ~12% total words correct, and ~69% phoneme accuracy.
  - Fix: Train on letter windows instead of individual characters i.e. instead of k,n,i,g,h,t -> #kn, kni, nig, igh, ght, gh#

## To do
- Make improvements to the tagger

## Arpabet_to_sound
### Depth of understanding/workflow
Claude was neither helping me understand the code in plain terms, or letting me reason through the code myself - I was meat proxying. This took me a second to recognize that the main flaw in the workflow wasn't my knowledge gap, but the way I was using my tools. I asked claude to reassess how it was reporting changes and next steps, in order to have it align with my goals for arpabet to sound. (Not writing everything by hand, since sound formation isn't my concern, but rather the process from text to sound).
