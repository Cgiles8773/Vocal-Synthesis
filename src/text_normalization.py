"""
Tokenizer + pattern-matching pass for the text normalization front-end.

Goal of this stage: split raw text into tokens, and for each "special"
token (numbers, dates, abbreviations, etc.) attach a list of CANDIDATE
semantic categories it might belong to. Ambiguous tokens (like "3/4",
which could be a fraction, a ratio, or part of a date) get multiple
candidates here — disambiguation using surrounding context happens in
a later pass, not in this one.

Ordering matters: patterns are tried in order of specificity, most
specific first. Python's re alternation returns the FIRST alternative
that matches at a given position, not the longest one — so a more
specific pattern (e.g. a full date) must be listed before a more
general pattern that would otherwise swallow part of it (e.g. a bare
fraction) whenever they could both start matching at the same spot.
"""

import re
from dataclasses import dataclass, field


@dataclass
class Token:
    text: str
    start: int
    end: int
    pattern_name: str
    # Possible semantic categories this token could resolve to.
    # Length 1 = unambiguous, already resolved.
    # Length > 1 = needs the context-based disambiguation pass.
    candidates: list[str] = field(default_factory=list)


# Known abbreviations that always expand the same way regardless of context.
UNAMBIGUOUS_ABBREVIATIONS = {
    "Mr.", "Mrs.", "Ms.", "Dr.", "Jr.", "Sr.", "Prof.", "vs.", "etc.",
}

# Abbreviations whose expansion depends on context (handled by the
# disambiguation pass later — here we just flag them as ambiguous).
AMBIGUOUS_ABBREVIATIONS = {
    "St.": ["street", "saint"],
}

# (pattern_name, regex, candidate_categories)
# candidate_categories is fixed here only for unambiguous patterns;
# for ambiguous ones we fill it in dynamically inside the tokenizer.
TOKEN_SPECS = [
    # --- Dates (checked before fraction/ratio, since "3/4/2024" must
    #     not be chopped into "3/4" + "/2024") ---
    ("DATE_SLASH", r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", ["date"]),
    ("DATE_ISO", r"\b\d{4}-\d{2}-\d{2}\b", ["date"]),

    # --- Time ---
    ("TIME", r"\b\d{1,2}:\d{2}(:\d{2})?(?:\s?(AM|PM|am|pm))?\b", ["time"]),

    # --- Currency (before plain decimal/number so "$5.50" isn't split) ---
    ("CURRENCY", r"[$€£]\d[\d,]*(\.\d+)?(?:\s?[MBKmbk])?\b", ["currency"]),

    # --- Percent (before plain decimal/number) ---
    ("PERCENT", r"\b\d+(\.\d+)?%", ["percent"]),

    # --- Phone numbers (before plain number; simple US-style pattern) ---
    ("PHONE", r"\b\d{3}-\d{3}-\d{4}\b|\b\d{3}-\d{4}\b", ["phone_number"]),

    # --- Decimal (before plain number, and before fraction so "3.14"
    #     isn't mistaken for anything slash-related) ---
    ("DECIMAL", r"\b\d+\.\d+\b", ["decimal"]),

    # --- Slash-number: genuinely ambiguous between fraction / ratio.
    #     (Date-with-year cases are already consumed by DATE_SLASH above,
    #     so anything reaching here is a bare "3/4" style token.) ---
    ("SLASH_NUMBER", r"\b\d+/\d+\b", ["fraction", "ratio"]),

    # --- Ordinal ---
    ("ORDINAL", r"\b\d+(st|nd|rd|th)\b", ["ordinal"]),

    # --- Roman numerals (simple heuristic: 2+ letters from I V X L C M,
    #     word-bounded, so we don't catch stray single "I" or "V").
    #     NOTE: this will still have false positives (e.g. "MIX", "LIVID"
    #     read as tokens) — worth revisiting once we reach that
    #     disambiguation pass; flagged here, not solved here. ---
    ("ROMAN_NUMERAL", r"\b(?=[IVXLCM]{2,}\b)[IVXLCM]+\b", ["roman_numeral"]),

    # --- Plain integer / large number (before plain word) ---
    ("NUMBER", r"\b\d[\d,]*\b", ["cardinal_number"]),

    # --- Initialism / acronym candidate: 2-6 consecutive capital letters.
    #     Whether it's read as a word (NASA) or spelled out (FBI) is a
    #     lookup-list decision made in the disambiguation pass, not here. ---
    ("CAPS_WORD", r"\b[A-Z]{2,6}\b", ["acronym", "initialism"]),

    # --- Plain word (catch-all, after all numeric/symbolic patterns) ---
    ("WORD", r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", ["word"]),

    # --- Punctuation (kept as its own token so downstream stages can
    #     use it for pause/prosody decisions later) ---
    ("PUNCT", r"[.,!?;:]", ["punctuation"]),
]


def _resolve_abbreviation(word: str) -> tuple[str, list[str]] | None:
    """Special-case abbreviations, since they don't fit a clean regex
    class by themselves (they're a closed vocabulary list, not a pattern)."""
    if word in UNAMBIGUOUS_ABBREVIATIONS:
        return "UNAMBIGUOUS_ABBREVIATION", [word.rstrip(".")]
    if word in AMBIGUOUS_ABBREVIATIONS:
        # Copy, since callers get their own Token and may mutate
        # candidates during disambiguation; the dict entry must stay
        # untouched for every other occurrence of this abbreviation.
        return "ambiguous_abbreviation", list(AMBIGUOUS_ABBREVIATIONS[word])
    return None


def tokenize(text: str) -> list[Token]:
    # Build one combined regex out of all specs, each as a named group,
    # tried in the order given above (specificity order).
    combined_pattern = "|".join(
        f"(?P<{name}>{pattern})" for name, pattern, _ in TOKEN_SPECS
    )
    compiled = re.compile(combined_pattern)
    candidates_by_name = {name: candidates for name, _, candidates in TOKEN_SPECS}

    tokens: list[Token] = []
    for match in compiled.finditer(text):
        matched_name = match.lastgroup
        matched_text = match.group()

        # Abbreviations require a vocabulary check, since "St." matching
        # the WORD+PUNCT pattern doesn't by itself tell us it's special.
        # We special-case this by peeking at WORD tokens immediately
        # followed by a period in the raw text.
        candidates = candidates_by_name[matched_name]

        tokens.append(
            Token(
                text=matched_text,
                start=match.start(),
                end=match.end(),
                pattern_name=matched_name,
                candidates=list(candidates),
            )
        )

    # Post-process: merge WORD + "." into abbreviation tokens where
    # applicable. Doing this as a cleanup pass is simpler than trying to
    # shoehorn a closed vocabulary list into the regex alternation above.
    tokens = _merge_abbreviations(text, tokens)

    # Disambiguation pass: narrow every multi-candidate token down to
    # one reading using its neighbors. `disambiguate` is defined further
    # down (after the per-category functions it dispatches to), which
    # is fine -- it's only looked up by name once tokenize() is called,
    # by which point the whole module has finished loading.
    tokens = disambiguate(tokens)
    return tokens


def _merge_abbreviations(text: str, tokens: list[Token]) -> list[Token]:
    merged: list[Token] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if (
            tok.pattern_name == "WORD"
            and i + 1 < len(tokens)
            and tokens[i + 1].pattern_name == "PUNCT"
            and tokens[i + 1].text == "."
            and tok.end == tokens[i + 1].start
        ):
            candidate_word = text[tok.start : tokens[i + 1].end]  # e.g. "Dr."
            result = _resolve_abbreviation(candidate_word)
            if result is not None:
                pattern_name, candidates = result
                merged.append(
                    Token(
                        text=candidate_word,
                        start=tok.start,
                        end=tokens[i + 1].end,
                        pattern_name=pattern_name,
                        candidates=candidates,
                    )
                )
                i += 2
                continue
        merged.append(tok)
        i += 1
    return merged


# --- Disambiguation pass (Phase 2) ---
#
# Each ambiguous token from tokenize() carries multiple candidate
# categories; these per-category functions narrow that down to one.
# All of them follow the same order of strategies, cheapest first:
#   1. Neighboring-word lookup against small keyword lists -- covers
#      most real cases for the least work.
#   2. Structural context (sentence position, adjacency to other
#      tokens, grammatical agreement).
#   3. POS tag of neighbors -- reserved for the harder cases. TODO:
#      wire this in once the Phase 2 POS tagger exists; until then
#      this step is a documented no-op.
#   4. Fallback to the single most probable reading.
#
# Each function takes the full token list plus the index of the token
# being resolved, rather than just the token in isolation, since step
# 1 needs to inspect the text of neighboring tokens.


def _prev_word(tokens: list[Token], index: int) -> str | None:
    """Text of the nearest token before `index`, skipping punctuation.
    None if there isn't one (start of sentence)."""
    for i in range(index - 1, -1, -1):
        if tokens[i].pattern_name != "PUNCT":
            return tokens[i].text
    return None


def _next_word(tokens: list[Token], index: int) -> str | None:
    """Text of the nearest token after `index`, skipping punctuation.
    None if there isn't one (end of sentence)."""
    for i in range(index + 1, len(tokens)):
        if tokens[i].pattern_name != "PUNCT":
            return tokens[i].text
    return None


# Step 1 keyword lists for SLASH_NUMBER: words that, found immediately
# next to a bare "3/4"-style token, strongly suggest which reading is
# meant.
FRACTION_CONTEXT_WORDS = {
    "cup", "cups", "teaspoon", "teaspoons", "tsp", "tablespoon",
    "tablespoons", "tbsp", "pound", "pounds", "lb", "lbs", "ounce",
    "ounces", "oz", "inch", "inches", "mile", "miles", "gallon",
    "gallons", "pint", "pints", "quart", "quarts",
}
RATIO_CONTEXT_WORDS = {
    "odds", "ratio", "score", "chance", "chances", "vote", "votes",
    "favor", "against",
}


def disambiguate_slash_number(tokens: list[Token], index: int) -> Token:
    """Resolve a SLASH_NUMBER token (e.g. "3/4") to "fraction" or
    "ratio"."""
    token = tokens[index]
    if len(token.candidates) <= 1:
        return token

    prev_word = _prev_word(tokens, index)
    next_word = _next_word(tokens, index)
    neighbor_words = {w.lower() for w in (prev_word, next_word) if w}

    # 1. Neighboring-word lookup.
    if neighbor_words & FRACTION_CONTEXT_WORDS:
        token.candidates = ["fraction"]
        return token
    if neighbor_words & RATIO_CONTEXT_WORDS:
        token.candidates = ["ratio"]
        return token

    # 2. Structural context: a slash-number sitting directly next to
    # another numeric-ish token (part of a run of stats/scores) reads
    # more like a ratio than a fraction.
    for neighbor_index in (index - 1, index + 1):
        if 0 <= neighbor_index < len(tokens):
            neighbor = tokens[neighbor_index]
            if neighbor.pattern_name in ("NUMBER", "DECIMAL", "ORDINAL", "PERCENT"):
                token.candidates = ["ratio"]
                return token

    # 3. POS tag of neighbors -- TODO once the Phase 2 tagger exists.
    # Would help distinguish e.g. "went 3/4" (verb before -> sports/
    # ratio usage) from "3/4 of them" (preposition after -> fraction).

    # 4. Fallback: bare slash-numbers are read as fractions far more
    # often than as ratios in general text.
    token.candidates = ["fraction"]
    return token


# Step 1 keyword lists for the "St." abbreviation.
# Words after "St." that read as recognizable "Saint <Place>" names.
KNOWN_SAINT_PLACE_NAMES = {
    "louis", "paul", "petersburg", "francisco", "francis", "augustine",
    "helena", "thomas", "john", "george", "james", "andrews", "louise",
}
# Words before "St." that are common street-name modifiers.
STREET_NAME_PRECEDING_WORDS = {
    "main", "elm", "oak", "park", "market", "church", "high", "king",
    "queen", "first", "second", "third", "fourth", "fifth", "north",
    "south", "east", "west",
}


def disambiguate_ambiguous_abbreviation(tokens: list[Token], index: int) -> Token:
    """Resolve an ambiguous abbreviation token, e.g. "St." -> "street"
    or "saint"."""
    token = tokens[index]
    if len(token.candidates) <= 1:
        return token

    prev_word = _prev_word(tokens, index)
    next_word = _next_word(tokens, index)

    # 1. Neighboring-word lookup.
    if next_word and next_word.lower() in KNOWN_SAINT_PLACE_NAMES:
        token.candidates = ["saint"]
        return token
    if prev_word and prev_word.lower() in STREET_NAME_PRECEDING_WORDS:
        token.candidates = ["street"]
        return token

    # 2. Structural context: "Saint" needs a following name, so "St."
    # with nothing (or only punctuation) after it is almost always the
    # "street" reading.
    if next_word is None:
        token.candidates = ["street"]
        return token

    # 3. POS tag of neighbors -- TODO once the Phase 2 tagger exists.
    # A following proper noun vs. common noun would help confirm
    # "Saint <Name>" vs. "<Name> Street" beyond the fixed word lists.

    # 4. Fallback: "street" is the far more common expansion of "St."
    # in general text.
    token.candidates = ["street"]
    return token


# Step 1 lookup for CAPS_WORD: unlike the other two categories, the
# useful "keyword list" here is the token's own text, not its
# neighbors -- pronunciation is a property of the word itself, and a
# closed vocabulary list is the cheapest way to cover the common cases
# (this mirrors the note on CAPS_WORD in TOKEN_SPECS above).
KNOWN_ACRONYMS = {"NASA", "NATO", "UNESCO", "UNICEF", "LASER", "RADAR", "SCUBA"}
KNOWN_INITIALISMS = {"FBI", "CIA", "USA", "NBA", "NFL", "CEO", "ATM", "DNA", "FYI"}

# Consonants whose spoken letter-name starts with a vowel sound (e.g.
# "F" -> "eff"). Used for step 2's a/an check: only decisive for these
# letters, since a true vowel (A, E, I, O, U) starts with a vowel
# sound either way the acronym is read.
VOWEL_SOUND_CONSONANTS = set("FHLMNRSX")


def disambiguate_caps_word(tokens: list[Token], index: int) -> Token:
    """Resolve a CAPS_WORD token to "acronym" (read as a word, e.g.
    NASA) or "initialism" (spelled out letter by letter, e.g. FBI)."""
    token = tokens[index]
    if len(token.candidates) <= 1:
        return token

    word = token.text

    # 1. Keyword (vocabulary) lookup.
    if word in KNOWN_ACRONYMS:
        token.candidates = ["acronym"]
        return token
    if word in KNOWN_INITIALISMS:
        token.candidates = ["initialism"]
        return token

    # 2. Structural context: "a"/"an" agreement with the preceding
    # article reveals how the speaker intends the acronym to sound,
    # without needing a full POS tagger.
    prev_word = _prev_word(tokens, index)
    first_letter = word[0] if word else ""
    if prev_word is not None and first_letter in VOWEL_SOUND_CONSONANTS:
        article = prev_word.lower()
        if article == "an":
            token.candidates = ["initialism"]
            return token
        if article == "a":
            token.candidates = ["acronym"]
            return token

    # 3. POS tag of neighbors -- TODO once the Phase 2 tagger exists.
    # Flagged here as the "harder case" this step is reserved for, but
    # note pronounceability isn't really a syntactic property, so a
    # tagger alone may not resolve it either -- likely needs a
    # phonotactic model on top.

    # 4. Fallback: an unrecognized all-caps sequence is more often
    # read out letter-by-letter than guessed at as a pronounceable
    # word.
    token.candidates = ["initialism"]
    return token


# Maps a token's pattern_name to the disambiguator responsible for it.
# Every category that can come out of tokenize() with more than one
# candidate needs an entry here; anything else is already unambiguous
# and disambiguate() leaves it alone.
DISAMBIGUATORS = {
    "SLASH_NUMBER": disambiguate_slash_number,
    "ambiguous_abbreviation": disambiguate_ambiguous_abbreviation,
    "CAPS_WORD": disambiguate_caps_word,
}


def disambiguate(tokens: list[Token]) -> list[Token]:
    """Resolve every ambiguous token in place using its own per-category
    disambiguator, dispatched by pattern_name. Tokens that are already
    unambiguous (a single candidate) are left untouched."""
    for index, token in enumerate(tokens):
        if len(token.candidates) <= 1:
            continue
        disambiguator = DISAMBIGUATORS.get(token.pattern_name)
        if disambiguator is not None:
            disambiguator(tokens, index)
    return tokens


if __name__ == "__main__":
    test_sentences = [
        "Add 3/4 cup of flour.",
        "The meeting is on 3/4/2024 at 3:00 PM.",
        "Dr. Smith lives on Main St. near St. Louis.",
        "The score was 3/4 after the first round.",
        "NASA and the FBI released a statement.",
        "That will be $5.50, or about 50% off.",
        "Henry IV ruled in the 14th century.",
        "Call me at 555-1234, it's urgent!",
        "This is a test. No. Yes. Dr. Hello!."
    ]

    for sentence in test_sentences:
        print(f"\n{sentence}")
        for tok in tokenize(sentence):
            flag = " <-- AMBIGUOUS" if len(tok.candidates) > 1 else ""
            print(f"  {tok.pattern_name:12s} {tok.text!r:20s} candidates={tok.candidates}{flag}")