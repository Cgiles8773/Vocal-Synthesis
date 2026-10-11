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
import unicodedata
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


MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]

# Known abbreviations that always expand the same way regardless of
# context, mapped to how they're read aloud. Keys are lowercase; lookup
# is case-insensitive so "dr." and "DR." match like "Dr." does.
UNAMBIGUOUS_ABBREVIATIONS = {
    "mr.": "mister",
    "mrs.": "missus",
    "ms.": "miz",
    "jr.": "junior",
    "sr.": "senior",
    "prof.": "professor",
    "mt.": "mount",
    "ave.": "avenue",
    "rd.": "road",
    "blvd.": "boulevard",
    "ln.": "lane",
    "approx.": "approximately",
    "vs.": "versus",
    "etc.": "et cetera",
    "sept.": "september",
    # "Jan." -> "january", ... ("May" is never abbreviated.)
    **{month[:3] + ".": month for month in MONTHS if month != "may"},
}

# Abbreviations whose expansion depends on context (handled by the
# disambiguation pass later — here we just flag them as ambiguous).
AMBIGUOUS_ABBREVIATIONS = {
    "st.": ["street", "saint"],
    "dr.": ["doctor", "drive"],
}

# Titles that are also commonly written without a period ("Dr Smith").
# Only merged when a capitalized name follows, since e.g. "ms" alone
# could be anything.
PERIODLESS_TITLES = {"mr": "Mr.", "mrs": "Mrs.", "ms": "Ms.", "dr": "Dr."}

# Readings that always have more of the sentence after them (titles
# come before a name, "versus" before its other side), so a period
# after them is always the abbreviation's own, never a sentence end.
NON_FINAL_READINGS = {
    "mister",
    "missus",
    "miz",
    "doctor",
    "professor",
    "saint",
    "mount",
    "versus",
    "approximately",
    "for example",
    "that is",
}

# Multi-period abbreviations with a set reading; any other one
# ("U.S.", "a.m.") is spelled out letter by letter.
DOTTED_ABBREVIATIONS = {
    "e.g.": "for example",
    "i.e.": "that is",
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
    # --- Dotted abbreviation: "e.g.", "U.S.", "a.m.", "Ph.D." (before
    #     ROMAN_NUMERAL/CAPS_WORD/WORD, which would take just the first
    #     letters and leave each "." looking like a sentence end) ---
    ("DOTTED_ABBREVIATION", r"\b[A-Za-z]{1,2}\.(?:[A-Za-z]\.)+", ["word"]),
    # --- Roman numerals (simple heuristic: 2+ letters from I V X L C M,
    #     word-bounded, so we don't catch stray single "I" or "V").
    #     NOTE: this will still have false positives (e.g. "MIX", "LIVID"
    #     read as tokens) — worth revisiting once we reach that
    #     disambiguation pass; flagged here, not solved here. ---
    ("ROMAN_NUMERAL", r"\b(?=[IVXLCM]{2,}\b)[IVXLCM]+\b", ["roman_numeral"]),
    # --- Decade: "1990s", "90s" (before plain number, which can't
    #     match "1990s" anyway since there's no word boundary before "s") ---
    ("DECADE", r"\b(?:\d{2})?\d0s\b", ["decade"]),
    # --- Mixed letter/digit word: "3D", "MP3", "10am", "3.5GHz", "v2.0".
    #     After ORDINAL/DECADE (which it would otherwise swallow: "21st",
    #     "1990s"), and before NUMBER so "3.5GHz" isn't cut into "3" +
    #     "." + "5GHz", with the "." mistaken for a sentence end. ---
    (
        "MIXED_WORD",
        r"\b(?=[\w.]*\d)(?=[\w.]*[^\W\d_])[^\W_]+(?:\.\d+[^\W_]*)*\b",
        ["word"],
    ),
    # --- Plain integer / large number (before plain word) ---
    ("NUMBER", r"\b\d[\d,]*\b", ["cardinal_number"]),
    # --- Initialism / acronym candidate: 2-6 consecutive capital letters.
    #     Whether it's read as a word (NASA) or spelled out (FBI) is a
    #     lookup-list decision made in the disambiguation pass, not here. ---
    ("CAPS_WORD", r"\b[A-Z]{2,6}\b", ["acronym", "initialism"]),
    # --- Plain word (catch-all, after all numeric/symbolic patterns) ---
    ("WORD", r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", ["word"]),
    # --- Ampersand (read aloud as "and") ---
    ("AMPERSAND", r"&", ["and"]),
    # --- Punctuation (kept as its own token so downstream stages can
    #     use it for pause/prosody decisions later) ---
    ("PUNCT", r"[.,!?;:]", ["punctuation"]),
]

# Text that no spec above matches isn't dropped: tokenize() fills the
# gaps with these: each run of letters/digits (e.g. "café", "3D") is
# kept as a word, and each run of symbols (hyphens, quotes, brackets)
# is kept as a token but left out of the plaintext by normalize().
OTHER_WORD = "OTHER_WORD"
SYMBOL = "SYMBOL"

# Curly quotes -> straight, so "don’t" matches WORD like "don't" does.
# Same length, so token offsets still line up with the caller's text.
QUOTE_TRANSLATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})

# Contractions typed without their apostrophe ("dont") -> the spelling
# the pronouncing dictionary knows ("don't"). Only forms that aren't
# words in their own right: "ill", "id", "its", "were", "wont", "cant",
# "well", "wed", "shed", "shell", "hell" and "lets" are real words, so
# they're left alone rather than guessed at (telling "its" from "it's"
# needs context -- a job for the POS tagging stage). "im", "arent" and "whats"
# are listed despite having dictionary entries, since those entries
# are the wrong pronunciation for the contraction ("im" -> IH1 M).
MISSING_APOSTROPHE = {
    contraction.replace("'", ""): contraction
    for contraction in [
        "i'm",
        "i've",
        "you're",
        "you've",
        "you'll",
        "you'd",
        "he's",
        "he'd",
        "she's",
        "it'll",
        "it'd",
        "we've",
        "they're",
        "they've",
        "they'll",
        "they'd",
        "that's",
        "that'll",
        "there's",
        "there'll",
        "here's",
        "what's",
        "what'll",
        "what're",
        "where's",
        "where'd",
        "who's",
        "who'd",
        "who'll",
        "how's",
        "how'd",
        "why'd",
        "don't",
        "doesn't",
        "didn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "haven't",
        "hasn't",
        "hadn't",
        "couldn't",
        "shouldn't",
        "wouldn't",
        "mustn't",
        "needn't",
        "mightn't",
        "ain't",
        "y'all",
        "could've",
        "should've",
        "would've",
        "might've",
        "must've",
    ]
}


def _resolve_abbreviation(word: str) -> tuple[str, list[str]] | None:
    """Special-case abbreviations, since they don't fit a clean regex
    class by themselves (they're a closed vocabulary list, not a pattern)."""
    key = word.lower()
    if key in UNAMBIGUOUS_ABBREVIATIONS:
        return "UNAMBIGUOUS_ABBREVIATION", [UNAMBIGUOUS_ABBREVIATIONS[key]]
    if key in AMBIGUOUS_ABBREVIATIONS:
        # Copy, since callers get their own Token and may mutate
        # candidates during disambiguation; the dict entry must stay
        # untouched for every other occurrence of this abbreviation.
        return "AMBIGUOUS_ABBREVIATION", list(AMBIGUOUS_ABBREVIATIONS[key])
    return None


def tokenize(text: str) -> list[Token]:
    # Build one combined regex out of all specs, each as a named group,
    # tried in the order given above (specificity order).
    combined_pattern = "|".join(
        f"(?P<{name}>{pattern})" for name, pattern, _ in TOKEN_SPECS
    )
    compiled = re.compile(combined_pattern)
    candidates_by_name = {name: candidates for name, _, candidates in TOKEN_SPECS}

    text = text.translate(QUOTE_TRANSLATION)
    tokens: list[Token] = []
    last_end = 0
    for match in compiled.finditer(text):
        tokens.extend(_gap_tokens(text, last_end, match.start()))
        last_end = match.end()
        matched_name = match.lastgroup
        matched_text = match.group()

        # Abbreviations require a vocabulary check, since "St." matching
        # the WORD+PUNCT pattern doesn't by itself tell us it's special.
        # We special-case this by peeking at WORD tokens immediately
        # followed by a period in the raw text.
        candidates = candidates_by_name[matched_name]
        # A bare 4-digit number might be a year ("in 1999") -- leave
        # that for disambiguate_number() to decide from context.
        if matched_name == "NUMBER" and re.fullmatch(r"\d{4}", matched_text):
            candidates = ["cardinal_number", "year"]

        tokens.append(
            Token(
                text=matched_text,
                start=match.start(),
                end=match.end(),
                pattern_name=matched_name,
                candidates=list(candidates),
            )
        )

    tokens.extend(_gap_tokens(text, last_end, len(text)))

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
    tokens = resolve_symbols(tokens)
    return tokens


def _gap_tokens(text: str, start: int, end: int) -> list[Token]:
    """Tokens for the unmatched text in text[start:end], so nothing the
    user typed silently disappears."""
    tokens = []
    for run in re.finditer(r"\w+|[^\w\s]+", text[start:end]):
        is_word = run.group()[0].isalnum() or run.group()[0] == "_"
        tokens.append(
            Token(
                text=run.group(),
                start=start + run.start(),
                end=start + run.end(),
                pattern_name=OTHER_WORD if is_word else SYMBOL,
                candidates=["word"] if is_word else ["symbol"],
            )
        )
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
        # Period-less title right before a capitalized name: "Dr Smith".
        if (
            tok.pattern_name == "WORD"
            and tok.text.lower() in PERIODLESS_TITLES
            and i + 1 < len(tokens)
            and tokens[i + 1].pattern_name == "WORD"
            and tokens[i + 1].text[0].isupper()
        ):
            pattern_name, candidates = _resolve_abbreviation(
                PERIODLESS_TITLES[tok.text.lower()]
            )
            merged.append(
                Token(
                    text=tok.text,
                    start=tok.start,
                    end=tok.end,
                    pattern_name=pattern_name,
                    candidates=candidates,
                )
            )
            i += 1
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
    """Text of the nearest token before `index`, skipping punctuation
    and symbols. None if there isn't one (start of sentence)."""
    for i in range(index - 1, -1, -1):
        if tokens[i].pattern_name not in ("PUNCT", SYMBOL):
            return tokens[i].text
    return None


def _next_word(tokens: list[Token], index: int) -> str | None:
    """Text of the nearest token after `index`, skipping punctuation
    and symbols. None if there isn't one (end of sentence)."""
    for i in range(index + 1, len(tokens)):
        if tokens[i].pattern_name not in ("PUNCT", SYMBOL):
            return tokens[i].text
    return None


# Step 1 keyword lists for SLASH_NUMBER: words that, found immediately
# next to a bare "3/4"-style token, strongly suggest which reading is
# meant.
FRACTION_CONTEXT_WORDS = {
    "cup",
    "cups",
    "teaspoon",
    "teaspoons",
    "tsp",
    "tablespoon",
    "tablespoons",
    "tbsp",
    "pound",
    "pounds",
    "lb",
    "lbs",
    "ounce",
    "ounces",
    "oz",
    "inch",
    "inches",
    "mile",
    "miles",
    "gallon",
    "gallons",
    "pint",
    "pints",
    "quart",
    "quarts",
}
RATIO_CONTEXT_WORDS = {
    "odds",
    "ratio",
    "score",
    "chance",
    "chances",
    "vote",
    "votes",
    "favor",
    "against",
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
    "louis",
    "paul",
    "petersburg",
    "francisco",
    "francis",
    "augustine",
    "helena",
    "thomas",
    "john",
    "george",
    "james",
    "andrews",
    "louise",
}
# Words before "St." that are common street-name modifiers.
STREET_NAME_PRECEDING_WORDS = {
    "main",
    "elm",
    "oak",
    "park",
    "market",
    "church",
    "high",
    "king",
    "queen",
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "north",
    "south",
    "east",
    "west",
}


# Every ambiguous abbreviation is a title (read before a name) vs. a
# street type (read after one):
# abbreviation -> (title reading, street reading, fallback reading).
# Fallbacks are whichever reading is more common in general text.
AMBIGUOUS_ABBREVIATION_READINGS = {
    "st.": ("saint", "street", "street"),
    "dr.": ("doctor", "drive", "doctor"),
}


def disambiguate_ambiguous_abbreviation(tokens: list[Token], index: int) -> Token:
    """Resolve an ambiguous abbreviation token, e.g. "St." -> "street"
    or "saint", "Dr." -> "drive" or "doctor"."""
    token = tokens[index]
    if len(token.candidates) <= 1:
        return token

    # "Dr" (period-less, merged by _merge_abbreviations) shares "Dr."'s entry.
    key = token.text.lower().rstrip(".") + "."
    title, street, fallback = AMBIGUOUS_ABBREVIATION_READINGS[key]
    prev_word = _prev_word(tokens, index)
    next_word = _next_word(tokens, index)

    # 1. Neighboring-word lookup.
    if key == "st." and next_word and next_word.lower() in KNOWN_SAINT_PLACE_NAMES:
        token.candidates = [title]
        return token
    if prev_word and prev_word.lower() in STREET_NAME_PRECEDING_WORDS:
        token.candidates = [street]
        return token

    # 2. Structural context: a title needs a following (capitalized)
    # name, so with nothing after it, or a lowercase word ("Maple Dr.
    # is closed"), it's almost always the street reading. Case is only
    # evidence if the writer is using it at all ("dr. smith" isn't).
    uses_case = token.text[0].isupper()
    if next_word is None or (uses_case and next_word[0].islower()):
        token.candidates = [street]
        return token

    # 3. POS tag of neighbors -- TODO once the Phase 2 tagger exists.
    # A following proper noun vs. common noun would help confirm
    # "Saint <Name>" vs. "<Name> Street" beyond the fixed word lists.

    # 4. Fallback: the more common reading in general text.
    token.candidates = [fallback]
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


# Step 1 keyword lists for a bare 4-digit NUMBER: words next to it that
# mark it as a year ("in 1999", "May 1999", "1999 AD").
YEAR_PRECEDING_WORDS = {
    "in",
    "since",
    "by",
    "from",
    "until",
    "till",
    "through",
    "during",
    "circa",
    "year",
    "early",
    "late",
    "mid",
    "spring",
    "summer",
    "fall",
    "autumn",
    "winter",
    *MONTHS,
}
YEAR_FOLLOWING_WORDS = {"ad", "bc", "bce", "ce"}


def disambiguate_number(tokens: list[Token], index: int) -> Token:
    """Resolve a 4-digit NUMBER token to "year" (read "nineteen ninety
    nine") or "cardinal_number" (read "one thousand nine hundred ...")."""
    token = tokens[index]
    if len(token.candidates) <= 1:
        return token

    prev_word = _prev_word(tokens, index)
    next_word = _next_word(tokens, index)

    # 1. Neighboring-word lookup.
    if prev_word and prev_word.lower() in YEAR_PRECEDING_WORDS:
        token.candidates = ["year"]
        return token
    if next_word and next_word.lower().rstrip(".") in YEAR_FOLLOWING_WORDS:
        token.candidates = ["year"]
        return token

    # 2. Structural context: only 1000-2099 is plausibly a year in
    # everyday text; anything else is a plain count.
    if not 1000 <= int(token.text) <= 2099:
        token.candidates = ["cardinal_number"]
        return token

    # 3. POS tag of neighbors -- TODO once the Phase 2 tagger exists.
    # A following plural noun ("1500 people") points to a count; a
    # following verb ("1999 was") points to a year.

    # 4. Fallback: without a year cue, read it as a count.
    token.candidates = ["cardinal_number"]
    return token


# Maps a token's pattern_name to the disambiguator responsible for it.
# Every category that can come out of tokenize() with more than one
# candidate needs an entry here; anything else is already unambiguous
# and disambiguate() leaves it alone.
DISAMBIGUATORS = {
    "SLASH_NUMBER": disambiguate_slash_number,
    "AMBIGUOUS_ABBREVIATION": disambiguate_ambiguous_abbreviation,
    "CAPS_WORD": disambiguate_caps_word,
    "NUMBER": disambiguate_number,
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


# --- Number expansion ---
#
# Spell numeric tokens out as words so the lookup stage only ever sees
# dictionary words. Compound numbers are space-separated ("twenty one",
# not "twenty-one") so each piece is its own CMUdict lookup. Each
# expander returns None for input it can't make sense of (e.g. month
# 13), and the token is then read digit by digit instead.

ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]
SCALES = [
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (1000, "thousand"),
]
IRREGULAR_ORDINALS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
MAGNITUDE_SUFFIXES = {"k": "thousand", "m": "million", "b": "billion"}
# symbol -> (unit, units, subunit, subunits)
CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
}


def _digits(text: str) -> str:
    """Read every digit on its own: "4567" -> "four five six seven"."""
    return " ".join(ONES[int(ch)] for ch in text if ch.isdigit())


def _under_thousand(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    parts = [f"{ONES[hundreds]} hundred"] if hundreds else []
    if rest >= 20:
        tens, ones = divmod(rest, 10)
        parts.append(TENS[tens] + (f" {ONES[ones]}" if ones else ""))
    elif rest:
        parts.append(ONES[rest])
    return " ".join(parts)


def cardinal_words(n: int) -> str:
    """12345 -> "twelve thousand three hundred forty five"."""
    if n == 0:
        return "zero"
    if n >= 10**15:
        return _digits(str(n))
    parts = []
    for value, name in SCALES:
        if n >= value:
            count, n = divmod(n, value)
            parts.append(f"{_under_thousand(count)} {name}")
    if n:
        parts.append(_under_thousand(n))
    return " ".join(parts)


def ordinal_words(n: int) -> str:
    """21 -> "twenty first"."""
    *head, last = cardinal_words(n).split()
    if last in IRREGULAR_ORDINALS:
        last = IRREGULAR_ORDINALS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return " ".join([*head, last])


def year_words(n: int) -> str:
    """1999 -> "nineteen ninety nine", 1905 -> "nineteen oh five",
    1900 -> "nineteen hundred", 2005 -> "two thousand five"."""
    if not 1000 <= n <= 9999 or 2000 <= n <= 2009 or n % 1000 == 0:
        return cardinal_words(n)
    century, rest = divmod(n, 100)
    if rest == 0:
        return f"{cardinal_words(century)} hundred"
    if rest < 10:
        return f"{cardinal_words(century)} oh {ONES[rest]}"
    return f"{cardinal_words(century)} {cardinal_words(rest)}"


def decimal_words(text: str) -> str:
    """ "3.14" -> "three point one four"."""
    whole, _, frac = text.replace(",", "").partition(".")
    words = cardinal_words(int(whole or "0"))
    return f"{words} point {_digits(frac)}" if frac else words


def fraction_words(numerator: int, denominator: int) -> str:
    """3/4 -> "three quarters", 1/2 -> "one half", 5/8 -> "five eighths"."""
    if denominator <= 1:
        return f"{cardinal_words(numerator)} over {cardinal_words(denominator)}"
    if denominator == 2:
        unit = "half" if numerator == 1 else "halves"
    elif denominator == 4:
        unit = "quarter" if numerator == 1 else "quarters"
    else:
        unit = ordinal_words(denominator) + ("" if numerator == 1 else "s")
    return f"{cardinal_words(numerator)} {unit}"


def _short_year_words(text: str) -> str:
    """Year as written in a date: "2024" -> "twenty twenty four",
    "24" -> "twenty four", "05" -> "oh five"."""
    n = int(text)
    if len(text) == 2:
        return f"oh {ONES[n]}" if n < 10 else cardinal_words(n)
    return year_words(n)


def date_words(month: int, day: int, year: str) -> str | None:
    """(3, 4, "2024") -> "march fourth twenty twenty four"."""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{MONTHS[month - 1]} {ordinal_words(day)} {_short_year_words(year)}"


def _expand_number(token: Token) -> str | None:
    text = token.text.replace(",", "")
    if len(text) > 1 and text.startswith("0"):
        return _digits(text)  # "007" -> "zero zero seven"
    if token.candidates == ["year"]:
        return year_words(int(text))
    return cardinal_words(int(text))


def _expand_decimal(token: Token) -> str | None:
    return decimal_words(token.text)


def _expand_ordinal(token: Token) -> str | None:
    return ordinal_words(int(token.text[:-2]))


def _expand_slash_number(token: Token) -> str | None:
    numerator, denominator = (int(part) for part in token.text.split("/"))
    if token.candidates == ["ratio"]:
        return f"{cardinal_words(numerator)} to {cardinal_words(denominator)}"
    return fraction_words(numerator, denominator)


def _expand_percent(token: Token) -> str | None:
    return f"{decimal_words(token.text.rstrip('%'))} percent"


def _expand_currency(token: Token) -> str | None:
    match = re.fullmatch(r"(.)([\d,]+)(?:\.(\d+))?\s?([MBKmbk])?", token.text)
    if match is None:
        return None
    symbol, whole, frac, magnitude = match.groups()
    unit, units, subunit, subunits = CURRENCIES[symbol]
    whole = int(whole.replace(",", ""))

    # "$1.5M" -> "one point five million dollars"
    if magnitude:
        amount = decimal_words(f"{whole}.{frac}" if frac else str(whole))
        return f"{amount} {MAGNITUDE_SUFFIXES[magnitude.lower()]} {units}"

    # "$5.50" -> "five dollars and fifty cents"
    cents = int((frac or "0").ljust(2, "0")[:2])
    parts = []
    if whole or not cents:
        parts.append(f"{cardinal_words(whole)} {unit if whole == 1 else units}")
    if cents:
        parts.append(f"{cardinal_words(cents)} {subunit if cents == 1 else subunits}")
    return " and ".join(parts)


def _expand_time(token: Token) -> str | None:
    """ "5:30 PM" -> "five thirty p m", "5:00" -> "five o'clock",
    "14:00" -> "fourteen hundred", "9:05" -> "nine oh five"."""
    match = re.fullmatch(
        r"(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s?([AaPp])[Mm])?", token.text
    )
    if match is None:
        return None
    hour, minute, second, meridiem = match.groups()
    hour, minute = int(hour), int(minute)
    if hour > 23 or minute > 59:
        return None

    parts = [cardinal_words(hour)]
    if minute == 0:
        if not meridiem:
            parts.append("hundred" if hour > 12 or hour == 0 else "o'clock")
    elif minute < 10:
        parts.append(f"oh {ONES[minute]}")
    else:
        parts.append(cardinal_words(minute))
    if meridiem:
        parts.append(f"{meridiem.lower()} m")
    if second and int(second):
        parts.append(f"and {cardinal_words(int(second))} seconds")
    return " ".join(parts)


def _expand_date_slash(token: Token) -> str | None:
    """US order (month/day/year); swapped if the first part can only be
    a day ("25/12/2024")."""
    first, second, year = token.text.split("/")
    month, day = int(first), int(second)
    if month > 12 and day <= 12:
        month, day = day, month
    return date_words(month, day, year)


def _expand_date_iso(token: Token) -> str | None:
    year, month, day = token.text.split("-")
    return date_words(int(month), int(day), year)


def _expand_decade(token: Token) -> str | None:
    """ "1990s" -> "nineteen nineties", "90s" -> "nineties"."""
    n = int(token.text[:-1])
    *head, last = (year_words(n) if n >= 1000 else cardinal_words(n)).split()
    last = last[:-1] + "ies" if last.endswith("y") else last + "s"
    return " ".join([*head, last])


def _letter_run_words(run: str) -> str:
    """Letters from a mixed letter/digit word: spelled out when they
    can't be read as a word ("D", "MP", "kg", "GPS"), else kept whole
    ("iphone", "covid")."""
    lowered = run.lower()
    has_vowel = any(ch in "aeiouy" for ch in lowered)
    if len(run) <= 2 or not has_vowel or (run.isupper() and len(run) <= 3):
        return " ".join(lowered)
    return lowered


def _expand_other_word(token: Token) -> str | None:
    """Unmatched words that contain digits get their numbers spelled
    out, so nothing downstream ever sees a digit: "3D" -> "three d",
    "MP3" -> "m p three", "24x7" -> "twenty four x seven", "10am" ->
    "ten a m". Words without digits ("café") pass through lowercased."""
    if not any(ch.isdigit() for ch in token.text):
        return token.text.lower()
    parts = []
    prev_was_number = False
    for run in re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", token.text):
        if "." in run:
            parts.append(decimal_words(run))
            prev_was_number = True
            continue
        if run.isdigit():
            parts.append(
                _digits(run)
                if len(run) > 1 and run[0] == "0"
                else cardinal_words(int(run))
            )
            prev_was_number = True
            continue
        if prev_was_number and run.lower() in ("am", "pm"):
            parts.append(f"{run[0].lower()} m")
        elif prev_was_number and run == "s":
            # plural of the number itself: "MP3s" -> "m p threes"
            last = parts[-1]
            parts[-1] = (
                last[:-1] + "ies"
                if last.endswith("y")
                else last + ("es" if last.endswith("x") else "s")
            )
        else:
            parts.append(_letter_run_words(run))
        prev_was_number = False
    return " ".join(parts)


def _expand_phone(token: Token) -> str | None:
    return _digits(token.text)


def _expand_dotted_abbreviation(token: Token) -> str | None:
    """ "e.g." -> "for example", "U.S." -> "u s", "p.m." -> "p m"."""
    key = token.text.lower()
    if key in DOTTED_ABBREVIATIONS:
        return DOTTED_ABBREVIATIONS[key]
    return " ".join(ch for ch in key if ch.isalpha())


# --- Symbols ---
#
# Symbols read aloud the same way wherever they appear. Anything not
# listed here (hyphens, quotes, brackets) is just a word break.
SYMBOL_WORDS = {
    "@": "at",
    "+": "plus",
    "=": "equals",
    "%": "percent",
    "°": "degrees",
}
NUMERIC_PATTERNS = {"NUMBER", "DECIMAL", "CURRENCY", "PERCENT", "ORDINAL"}


def resolve_symbols(tokens: list[Token]) -> list[Token]:
    """Give "-", "#" and "." a spoken reading where their neighbors call
    for one: "5-10" -> "to", "-5" -> "minus", "#1" -> "number",
    "example.com" -> "dot". Only an immediately adjacent number counts
    ("5 - 3" and "COVID-19" are left alone)."""
    for index, token in enumerate(tokens):
        prev = tokens[index - 1] if index > 0 else None
        nxt = tokens[index + 1] if index + 1 < len(tokens) else None
        # A "." wedged between two words with no spaces ("example.com")
        # is a spoken "dot", not a sentence end.
        if (
            token.pattern_name == "PUNCT"
            and token.text == "."
            and prev is not None
            and nxt is not None
            and prev.end == token.start
            and nxt.start == token.end
            and prev.pattern_name in ("WORD", OTHER_WORD)
            and nxt.pattern_name in ("WORD", OTHER_WORD)
            and nxt.text[0].islower()
        ):
            token.pattern_name = SYMBOL
            token.candidates = ["dot"]
            continue
        if token.pattern_name != SYMBOL or token.text not in ("-", "#"):
            continue
        if (
            nxt is None
            or nxt.start != token.end
            or nxt.pattern_name not in NUMERIC_PATTERNS
        ):
            continue
        prev_attached = prev is not None and prev.end == token.start
        if token.text == "#":
            token.candidates = ["number"]
        elif prev_attached and prev.pattern_name in NUMERIC_PATTERNS:
            token.candidates = ["to"]
        elif not prev_attached:
            token.candidates = ["minus"]
    return tokens


def _render_symbol(token: Token) -> str:
    if token.candidates != ["symbol"]:
        return token.candidates[0]  # resolved by resolve_symbols()
    # A run like "++" or "(@" keeps whatever characters have a reading.
    return " ".join(SYMBOL_WORDS[ch] for ch in token.text if ch in SYMBOL_WORDS)


def _strip_accents(text: str) -> str:
    """ "café" -> "cafe", so words match the (ASCII) pronouncing
    dictionary."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


EXPANDERS = {
    "NUMBER": _expand_number,
    "DECIMAL": _expand_decimal,
    "ORDINAL": _expand_ordinal,
    "SLASH_NUMBER": _expand_slash_number,
    "PERCENT": _expand_percent,
    "CURRENCY": _expand_currency,
    "TIME": _expand_time,
    "DATE_SLASH": _expand_date_slash,
    "DATE_ISO": _expand_date_iso,
    "PHONE": _expand_phone,
    "DECADE": _expand_decade,
    "DOTTED_ABBREVIATION": _expand_dotted_abbreviation,
    "MIXED_WORD": _expand_other_word,
    OTHER_WORD: _expand_other_word,
}


# --- Plaintext rendering ---
#
# Turns the resolved tokens back into one clean, lowercase string for
# the word-lookup stage. Tokens keep their original case (the
# detection patterns above depend on it); lowercasing happens only
# here, on the way out.


def _render(token: Token) -> str:
    return _strip_accents(_render_accented(token))


def _render_accented(token: Token) -> str:
    if token.pattern_name in ("AMBIGUOUS_ABBREVIATION", "UNAMBIGUOUS_ABBREVIATION"):
        return token.candidates[0]  # already resolved: "doctor", "street"
    if token.pattern_name == "AMPERSAND":
        return "and"
    if token.pattern_name == SYMBOL:
        return _render_symbol(token)
    expander = EXPANDERS.get(token.pattern_name)
    if expander is not None:
        words = expander(token)
        # Unreadable as its category (e.g. month 13): read the digits.
        return words if words is not None else _digits(token.text)
    word = token.text.lower()
    return MISSING_APOSTROPHE.get(word, word)


def _ends_sentence(tokens: list[Token], index: int, reading: str) -> bool:
    """Whether the abbreviation at `index` (read aloud as `reading`)
    also absorbed a sentence's final period during merging ("... on
    Main St. Then we left")."""
    token = tokens[index]
    if not token.text.endswith("."):
        return False
    next_tokens = [t for t in tokens[index + 1 :] if t.pattern_name != SYMBOL]
    if not next_tokens:
        return True  # "... Main St." at the very end
    if next_tokens[0].pattern_name == "PUNCT":
        return False  # "Elm Dr., then" -- the text supplies its own
    # A title never ends a sentence; anything else does if a capitalized
    # word follows.
    return reading not in NON_FINAL_READINGS and next_tokens[0].text[0].isupper()


# Every character the PUNCT spec in TOKEN_SPECS can produce.
PUNCTUATION = set(".,!?;:")


def to_words(tokens: list[Token]) -> list[str]:
    """One entry per spoken word or punctuation mark, for word-by-word
    dictionary lookup and POS tagging. Multi-word readings are split
    ("21" -> "twenty", "one"); symbols (hyphens, quotes, brackets) are
    dropped, so "well-known" -> "well", "known". Each punctuation mark
    (see PUNCTUATION) is its own entry, including a sentence-ending
    period an abbreviation absorbed ("... Main St." -> "street", ".")."""
    words: list[str] = []
    for index, token in enumerate(tokens):
        piece = _render(token)
        if token.pattern_name == "PUNCT":
            words.append(piece)
            continue
        words.extend(piece.split())
        if token.pattern_name.endswith("_ABBREVIATION") and _ends_sentence(
            tokens, index, piece
        ):
            words.append(".")
    return words


def to_plaintext(tokens: list[Token]) -> str:
    """Join tokens with single spaces, punctuation attached to the word
    before it. Symbols (hyphens, quotes, brackets) become word breaks,
    so "well-known" -> "well known"."""
    out = ""
    for word in to_words(tokens):
        if word in PUNCTUATION or not out:
            out += word
        else:
            out += " " + word
    return out


def normalize(text: str) -> str:
    """Raw user text -> fully normalized, lowercase plaintext."""
    return to_plaintext(tokenize(text))


def normalize_as_list(text: str) -> list[str]:
    """Raw user text -> normalized lowercase words and punctuation marks,
    one per entry: "Dr. Smith paid $5." -> ["doctor", "smith", "paid",
    "five", "dollars", "."]. Entries in PUNCTUATION are the marks."""
    return to_words(tokenize(text))
