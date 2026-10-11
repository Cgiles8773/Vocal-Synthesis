import csv
import re
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

from nltk.corpus import cmudict

d = cmudict.dict()  # word -> list of pronunciations (lists of ARPAbet phones)


def stress_pattern(pron):
    return tuple(int(p[-1]) for p in pron if p[-1].isdigit())


def primary_stress_idx(pron):
    return stress_pattern(pron).index(1) if 1 in stress_pattern(pron) else None


def strip_stress(pron):
    return tuple(re.sub(r"\d", "", p) for p in pron)


# 1. Every word with more than one distinct pronunciation (the superset)
multi = {w: ps for w, ps in d.items() if len({tuple(p) for p in ps}) > 1}

# 2. Stress-shift heteronyms (record, present, object, conduct, permit...):
#    the pronunciations put primary stress on different syllables
stress_shift = {
    w: ps for w, ps in multi.items() if len({primary_stress_idx(p) for p in ps}) > 1
}

# 3. Vowel-change heteronyms (lead, wind, tear, bass, live, wound, bow...):
#    same number of syllables and same stress, but the phones differ
vowel_change = {
    w: ps
    for w, ps in multi.items()
    if w not in stress_shift
    and len({stress_pattern(p) for p in ps}) == 1
    and len({strip_stress(p) for p in ps}) > 1
}

# 4. Heteronyms listed in Google's WikipediaHomographData, which ties each
#    pronunciation (in IPA) to a sense. Each CMUdict row for those words is
#    matched to its closest sense and tagged with the Penn Treebank POS tags
#    that select it.
WIKI_HOMOGRAPH_URL = (
    "https://raw.githubusercontent.com/google-research-datasets/"
    "WikipediaHomographData/master/data/wordids.tsv"
)
WIKI_HOMOGRAPH_PATH = Path(__file__).parent / "data" / "wordids.tsv"

NOUN_TAGS = {"NN", "NNS"}
PROPER_NOUN_TAGS = {"NNP", "NNPS"}
VERB_TAGS = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
ADJ_TAGS = {"JJ", "JJR", "JJS"}

ARPABET_TO_IPA = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ə",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɚ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    "B": "b",
    "CH": "ʧ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "ɡ",
    "HH": "h",
    "JH": "ʤ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}
IPA_VOWELS = set("aeiouæɑɒɔəɛɜɚɝɪʊʌ")


def penn_tags(wordid, label):
    """Penn Treebank tags for a WikipediaHomographData sense, from the POS
    codes in its wordid (e.g. "abuse_vrb") and its label (e.g. "past tense").
    Senses that differ only in meaning (bass: music / animal) get no tags."""
    codes = set(wordid.split("_", 1)[1].split("-")) if "_" in wordid else set()
    label = label.lower()
    tags = set()
    if "past" in codes or "past tense" in label:
        tags |= {"VBD", "VBN"}
    elif "present participle" in label:
        tags |= {"VBG"}
    elif "present" in codes or "present tense" in label:
        tags |= {"VB", "VBP", "VBZ"}
    elif "vrb" in codes or "verb" in label:
        tags |= VERB_TAGS
    if "nou" in codes or "noun" in label:
        tags |= NOUN_TAGS
    if "adj" in codes or "adjective" in label:
        tags |= ADJ_TAGS
    if codes & {"nam", "geo", "bible"} or "name" in label or "city" in label:
        tags |= PROPER_NOUN_TAGS
    return frozenset(tags)


def load_wiki_homographs(path=WIKI_HOMOGRAPH_PATH):
    """word -> list of senses, each a dict with wordid, label, ipa, pos_tags."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WIKI_HOMOGRAPH_URL, path)
    senses = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            senses.setdefault(row["homograph"].lower(), []).append(
                {
                    "wordid": row["wordid"],
                    "label": row["label"],
                    "ipa": row["pronunciation"],
                    "pos_tags": penn_tags(row["wordid"], row["label"]),
                }
            )
    return senses


def _ipa_segments(ipa):
    """Strip stress and length marks so ARPAbet-derived and dataset IPA compare."""
    return re.sub(r"['ˌː0-9]", "", ipa).replace("ʌ", "ə").replace("ɝ", "ɚ")


def _ipa_primary_stress_idx(ipa):
    if "'" not in ipa:
        return None
    before = re.sub(r"[ˌː0-9]", "", ipa[: ipa.index("'")])
    nuclei = re.findall(f"[{''.join(IPA_VOWELS)}]+", before)
    return len(nuclei)


def _arpabet_primary_stress_idx(phones):
    stresses = [p[-1] for p in phones if p[-1].isdigit()]
    return stresses.index("1") if "1" in stresses else None


def _arpabet_to_ipa(phones):
    # CMUdict writes many reduced vowels as IH0 where the dataset writes ə
    return "".join(
        "ə" if p in ("AH0", "IH0") else ARPABET_TO_IPA[re.sub(r"\d", "", p)]
        for p in phones
    )


def match_sense(phones, senses):
    """The sense whose IPA best matches an ARPAbet pronunciation: closest
    segments, with a same-primary-stress bonus that decides pairs differing
    only in stress and vowel reduction (permit, abstract, escort)."""
    ipa = _arpabet_to_ipa(phones)
    stress = _arpabet_primary_stress_idx(phones)
    return max(
        senses,
        key=lambda sense: (
            SequenceMatcher(None, ipa, _ipa_segments(sense["ipa"])).ratio()
            + 0.2 * (_ipa_primary_stress_idx(sense["ipa"]) == stress)
        ),
    )


def wiki_heteronym_rows():
    """CMUdict rows for WikipediaHomographData words, each linked to its sense:
    (word, phones, wordid, pos_tags)."""
    senses = load_wiki_homographs()
    rows = []
    for w, phones in cmudict.entries():
        if w in senses:
            sense = match_sense(phones, senses[w])
            rows.append((w, phones, sense["wordid"], sense["pos_tags"]))
    return rows


wiki_rows = wiki_heteronym_rows()

print(len(multi), len(stress_shift), len(vowel_change), len(wiki_rows))
for w in ["record", "present", "lead", "wind", "either"]:
    print(w, d.get(w))
