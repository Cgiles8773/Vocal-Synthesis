from nltk.corpus import treebank

from pos_tagger.pos_tagger_training import train_pos_tagger


class PosTagger:
    def __init__(self):
        self.model = train_pos_tagger(treebank.tagged_sents())

    def get_tags(self, sentence: list[str]) -> list[str]:
        return self.model.decode(sentence)