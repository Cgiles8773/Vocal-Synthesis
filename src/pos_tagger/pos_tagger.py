# Goal: given a sentence, tag each word's part of speech well enough to
# correctly pick between multiple CMUdict pronunciations when they exist.

# TODO: Hook this up!

from pos_tagger.pos_tagger_training import train_pos_tagger

pos_tagger = train_pos_tagger()
# TODO: The viterbi algo isnt implemented. BRAINFART
