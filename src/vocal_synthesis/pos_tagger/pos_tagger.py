from nltk.corpus import treebank

from .pos_tagger_training import train_pos_tagger, word_to_token
from .pos_tagger_training import train_pos_tagger, word_to_token


class PosTagger:
    def __init__(self):
        self.model = train_pos_tagger(treebank.tagged_sents())
        self.known_words = set(self.model.observations)
        self.known_words = set(self.model.observations)

    def get_tags(self, sentence: list[str]) -> list[str]:
        # The HMM only knows its training vocabulary, so map each word to its lowercased form or <UNK> first.
        tokens = [word_to_token(word, self.known_words) for word in sentence]
        state_ids, _ = self.model.decode(tokens)
        return [self.model.states[i] for i in state_ids]
