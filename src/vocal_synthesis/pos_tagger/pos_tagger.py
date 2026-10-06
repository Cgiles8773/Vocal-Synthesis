from nltk.corpus import treebank

from .pos_tagger_training import sentence_to_tokens, train_pos_tagger


class PosTagger:
    def __init__(self):
        self.model = train_pos_tagger(treebank.tagged_sents())
        self.known_words = set(self.model.observations)

    def get_tags(self, sentence: list[str]) -> list[str]:
        # The HMM only knows its training vocabulary, so map each word to its lowercased form or its unknown-word class first.
        tokens = sentence_to_tokens(sentence, self.known_words)
        state_ids, _ = self.model.decode(tokens)
        return [self.model.states[i] for i in state_ids]
