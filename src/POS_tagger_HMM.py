# Goal: given a sentence, tag each word's part of speech well enough to 
# correctly pick between multiple CMUdict pronunciations when they exist.

from nltk.corpus import treebank as corpus

"""
Penn Treebank Part of Speech Tags: 
    https://www.ling.upenn.edu/courses/Fall_2003/ling001/penn_treebank_pos.html
    ---------------------------------------------------------------------------
Tag - Definition - Example
CC - Coordinating conjunction: and, but, or, nor, so — "cats and dogs"
CD - Cardinal number: one, two, 42 — "I have three cats"
DT - Determiner: the, a, this, those — "the dog"
EX - Existential there: the specific construction "There is a cat" (not locative "there" as in "put it there")
FW - Foreign word: "she has a certain je ne sais quoi"
IN - Preposition or subordinating conjunction: in, on, of, because, although — "the cat on the mat"; "because it rained"
JJ - Adjective: big, red, happy — "a big cat"
JJR - Adjective, comparative: bigger, better — "a bigger cat"
JJS - Adjective, superlative: biggest, best — "the biggest cat"
LS - List item marker: "1. First point" or "a) the reason"
MD - Modal: can, could, will, would, must, should — "you should go"
NN - Noun, singular or mass: dog, water, happiness — "the dog barked"
NNS - Noun, plural: dogs, cars — "the dogs barked"
NNP - Proper noun, singular: John, London, Microsoft — "John left"
NNPS - Proper noun, plural: Americans, Kennedys — "the Kennedys arrived"
PDT - Predeterminer: all, both, such (before a determiner) — "all the students"; "such a mess"
POS - Possessive ending: the 's itself — "John**'s** book" (the "'s" is tagged POS)
PRP - Personal pronoun: I, you, he, she, it, we, they — "she left"
PRP$ - Possessive pronoun: my, your, his, her, its, our, their — "her book"
RB - Adverb: quickly, very, not — "she ran quickly"
RBR - Adverb, comparative: faster, more quickly — "she ran faster"
RBS - Adverb, superlative: fastest, most — "she ran fastest"
RP - Particle: up, out, off in phrasal verbs — "she gave up"; "turn it off"
SYM - Symbol: %, $, +, = — "50**%**"
TO - to: the word "to" as infinitive marker or preposition — "I want to leave"; "go to school"
UH - Interjection: oh, wow, uh, hey — "Wow, that's great"
VB - Verb, base form: go, eat, be — "I want to go"
VBD - Verb, past tense: went, ate — "she went home"
VBG - Verb, gerund/present participle: going, eating — "she is eating"; "Eating is fun"
VBN - Verb, past participle: gone, eaten — "she has eaten"; "the broken vase"
VBP - Verb, non-3rd person singular present: go, eat (with I/you/we/they) — "I go home"
VBZ - Verb, 3rd person singular present: goes, eats — "she goes home"
WDT - Wh-determiner: which, that (relative) — "the book which I read"
WP - Wh-pronoun: who, what, whom — "who did it?"
WP$ - Possessive wh-pronoun: whose — "whose book is this?"
WRB - Wh-adverb: where, when, why, how — "where did you go?"
"""

POS_TAGS = {
    "CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS", "LS", "MD",
    "NN", "NNS", "NNP", "NNPS", "PDT", "POS", "PRP", "PRP$", "RB", "RBR",
    "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP",
    "VBZ", "WDT", "WP", "WP$", "WRB",
}

print(sorted(POS_TAGS))
TAG_TO_INDEX = {tag: i for i, tag in enumerate(POS_TAGS)}
print(TAG_TO_INDEX)
print(type(TAG_TO_INDEX))

# Initial probability distribution
# For the first tag in each sentece, count how often each tag appears as the first tag across all sentences in
# a corpus, divided by the total number of sentences in the corpus

# Transition probability matrix
# Walk through every tagged sentence, count every adjacent tag pair, and normalize each row so it sums to 1

# Observation/Emission likelihood matrix
# P(Word | Tag) for every tag-word pair seen in training. Count how often each word appears tagged with each tag,
# normalized by how often that tag appears at all

# Any word not seen during training, or any tag-word pair not seen will want a small nonzero probability instead of zero.


# TODO: Hook this up!