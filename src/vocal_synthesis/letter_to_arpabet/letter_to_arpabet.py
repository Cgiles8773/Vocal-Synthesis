from pathlib import Path

from nltk.corpus import cmudict

from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel
from .letter_to_arpabet_training import (
    load_entries,
    predict_phonemes,
    train_letter_to_arpabet,
)

# Training takes a few minutes, so the model is trained once and cached here.
MODEL_PATH = Path(__file__).parent / "data" / "letter_to_arpabet_model.npz"


class LetterToArpabet:
    # Loads the cached model if there is one, otherwise trains on all of CMUdict and caches the result.
    # Pass retrain=True (or delete the file) after changing anything in letter_to_arpabet_training.py,
    # since a cached model won't pick up the change.
    def __init__(self, model_path: Path = MODEL_PATH, retrain: bool = False):
        model_path = Path(model_path)
        if model_path.exists() and not retrain:
            self.model = HiddenMarkovModel.load(model_path)
        else:
            self.model = train_letter_to_arpabet(load_entries(cmudict.dict()))
            self.model.save(model_path)
        self.known_windows = set(self.model.observations)

    def get_phonemes(self, word: str) -> list[str]:
        return predict_phonemes(self.model, word, self.known_windows)
