from pathlib import Path

from nltk.corpus import treebank

from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel
from .pos_tagger_training import sentence_to_tokens, train_pos_tagger

# The trained model is cached here, so the Treebank sample is only trained on once.
MODEL_PATH = Path(__file__).parent / "data" / "pos_tagger_model.npz"


class PosTagger:
    # Loads the cached model if there is one, otherwise trains on the Treebank sample and caches the result.
    # Pass retrain=True (or delete the file) after changing anything in pos_tagger_training.py,
    # since a cached model won't pick up the change.
    def __init__(self, model_path: Path = MODEL_PATH, retrain: bool = False):
        model_path = Path(model_path)
        if model_path.exists() and not retrain:
            self.model = HiddenMarkovModel.load(model_path)
        else:
            self.model = train_pos_tagger(treebank.tagged_sents())
            self.model.save(model_path)
        self.known_words = set(self.model.observations)

    def get_tags(self, sentence: list[str]) -> list[str]:
        # The HMM only knows its training vocabulary, so map each word to its lowercased form or its unknown-word class first.
        tokens = sentence_to_tokens(sentence, self.known_words)
        state_ids, _ = self.model.decode(tokens)
        return [self.model.states[i] for i in state_ids]
