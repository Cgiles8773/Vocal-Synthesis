# Goal: given a sentence, tag each word's part of speech well enough to
# correctly pick between multiple CMUdict pronunciations when they exist.

# TODO: Hook this up!

from nltk.corpus import treebank, cmudict

from pos_tagger.pos_tagger_training import train_pos_tagger

pos_tagger = train_pos_tagger(treebank.tagged_sents())

def cmudict_lookup(word, tag):
    prons = by_word_tag.get((word, tag))
    if prons:
        return prons[0] # Heteronym w POS-specific pronounciation
    prons = d.get(word)
    return prons[0] if prons else None # Ordinary word, pos doesn't matter