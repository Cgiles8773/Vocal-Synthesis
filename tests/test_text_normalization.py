"""
Tests for text_normalization.py.

Run with: python -m pytest src/testing/test_text_normalization.py -v
(from the project root; pyproject.toml puts src/ on the import path)

Covers the tokenizer's individual pattern specs, the pattern-ordering
guarantees the module's docstring calls out explicitly (specific patterns
must win over general ones that could otherwise swallow part of a match),
the abbreviation-merge cleanup pass, and each disambiguation strategy on
its own terms -- most disambiguator tests build small hand-crafted token
lists directly rather than going through the regex tokenizer, so a
failure points at the counting/lookup logic itself rather than requiring
you to first rule out a regex problem.
"""

import pytest

from vocal_synthesis import text_normalization as tn


def test_token_candidates_default_is_independent_per_instance():
    # Regression guard: candidates must come from field(default_factory=list),
    # not a bare mutable class-level default -- otherwise every Token would
    # share one list object and mutating one token's candidates during
    # disambiguation would silently corrupt every other token.
    a = tn.Token(text="x", start=0, end=1, pattern_name="WORD")
    b = tn.Token(text="y", start=1, end=2, pattern_name="WORD")
    a.candidates.append("word")
    assert a.candidates == ["word"]
    assert b.candidates == []


class TestResolveAbbreviation:
    def test_unambiguous_abbreviation_resolves_to_its_spoken_form(self):
        assert tn._resolve_abbreviation("Mr.") == (
            "UNAMBIGUOUS_ABBREVIATION",
            ["mister"],
        )

    def test_lookup_is_case_insensitive(self):
        assert tn._resolve_abbreviation("mr.") == (
            "UNAMBIGUOUS_ABBREVIATION",
            ["mister"],
        )
        assert tn._resolve_abbreviation("MR.") == (
            "UNAMBIGUOUS_ABBREVIATION",
            ["mister"],
        )

    def test_dr_is_ambiguous_between_doctor_and_drive(self):
        assert tn._resolve_abbreviation("Dr.") == (
            "AMBIGUOUS_ABBREVIATION",
            ["doctor", "drive"],
        )

    def test_ambiguous_abbreviation_returns_both_candidates(self):
        assert tn._resolve_abbreviation("St.") == (
            "AMBIGUOUS_ABBREVIATION",
            ["street", "saint"],
        )

    def test_ambiguous_abbreviation_returns_a_copy_not_the_shared_list(self):
        # _resolve_abbreviation's own comment says callers get their own list
        # since disambiguation mutates it in place -- the module-level
        # AMBIGUOUS_ABBREVIATIONS entry must survive that mutation untouched,
        # or every future "St." token would inherit whatever a previous one
        # was narrowed down to.
        _, candidates = tn._resolve_abbreviation("St.")
        candidates.append("mutated")
        assert tn.AMBIGUOUS_ABBREVIATIONS["st."] == ["street", "saint"]

    def test_unknown_word_returns_none(self):
        assert tn._resolve_abbreviation("Xyz.") is None


class TestPrevNextWord:
    @pytest.fixture
    def tokens(self):
        return [
            tn.Token(
                text="Hello", start=0, end=5, pattern_name="WORD", candidates=["word"]
            ),
            tn.Token(
                text=",",
                start=5,
                end=6,
                pattern_name="PUNCT",
                candidates=["punctuation"],
            ),
            tn.Token(
                text="world", start=7, end=12, pattern_name="WORD", candidates=["word"]
            ),
        ]

    def test_prev_word_skips_punctuation(self, tokens):
        assert tn._prev_word(tokens, 2) == "Hello"

    def test_next_word_skips_punctuation(self, tokens):
        assert tn._next_word(tokens, 0) == "world"

    def test_prev_word_none_at_start(self, tokens):
        assert tn._prev_word(tokens, 0) is None

    def test_next_word_none_at_end(self, tokens):
        assert tn._next_word(tokens, 2) is None


class TestMergeAbbreviations:
    def test_merges_adjacent_word_and_period_into_abbreviation(self):
        text = "Mr. Smith"
        word = tn.Token(
            text="Mr", start=0, end=2, pattern_name="WORD", candidates=["word"]
        )
        punct = tn.Token(
            text=".", start=2, end=3, pattern_name="PUNCT", candidates=["punctuation"]
        )
        merged = tn._merge_abbreviations(text, [word, punct])
        assert len(merged) == 1
        assert merged[0].pattern_name == "UNAMBIGUOUS_ABBREVIATION"
        assert merged[0].text == "Mr."
        assert (merged[0].start, merged[0].end) == (0, 3)

    def test_does_not_merge_when_word_and_period_are_not_adjacent(self):
        text = "Dr ."
        word = tn.Token(
            text="Dr", start=0, end=2, pattern_name="WORD", candidates=["word"]
        )
        punct = tn.Token(
            text=".", start=3, end=4, pattern_name="PUNCT", candidates=["punctuation"]
        )
        merged = tn._merge_abbreviations(text, [word, punct])
        assert len(merged) == 2

    def test_does_not_merge_a_word_outside_the_abbreviation_vocabulary(self):
        text = "cat."
        word = tn.Token(
            text="cat", start=0, end=3, pattern_name="WORD", candidates=["word"]
        )
        punct = tn.Token(
            text=".", start=3, end=4, pattern_name="PUNCT", candidates=["punctuation"]
        )
        merged = tn._merge_abbreviations(text, [word, punct])
        assert len(merged) == 2
        assert merged[0].pattern_name == "WORD"


# One case per TOKEN_SPECS entry, on inputs simple enough that only
# that one pattern should ever be in play.
@pytest.mark.parametrize(
    "text, pattern_name",
    [
        pytest.param("3/4/2024", "DATE_SLASH", id="date_slash"),
        pytest.param("2024-03-04", "DATE_ISO", id="date_iso"),
        pytest.param("14:30", "TIME", id="time_without_meridiem"),
        pytest.param("3:00 PM", "TIME", id="time_with_meridiem"),
        pytest.param("$5.50", "CURRENCY", id="currency_plain"),
        pytest.param("$5M", "CURRENCY", id="currency_with_magnitude_suffix"),
        pytest.param("50%", "PERCENT", id="percent"),
        pytest.param("555-1234", "PHONE", id="phone_seven_digit"),
        pytest.param("555-123-4567", "PHONE", id="phone_ten_digit"),
        pytest.param("3.14", "DECIMAL", id="decimal"),
        pytest.param("1st", "ORDINAL", id="ordinal"),
        pytest.param("XIV", "ROMAN_NUMERAL", id="roman_numeral"),
        pytest.param("12,345", "NUMBER", id="number_with_comma_grouping"),
        pytest.param("don't", "WORD", id="word_with_contraction"),
        pytest.param("!", "PUNCT", id="punct"),
    ],
)
def test_tokenize_pattern(text, pattern_name):
    tokens = tn.tokenize(text)
    assert len(tokens) == 1, f"expected exactly one token from {text!r}, got {tokens}"
    assert tokens[0].pattern_name == pattern_name
    assert tokens[0].text == text


# Regression tests for the specificity ordering TOKEN_SPECS documents:
# a more specific pattern must win over a more general one that could
# otherwise swallow part of the same match.
@pytest.mark.parametrize(
    "text, pattern_name",
    [
        pytest.param(
            "3/4/2024",
            "DATE_SLASH",
            id="full_date_is_not_split_into_fraction_plus_year",
        ),
        pytest.param(
            "$5.50", "CURRENCY", id="currency_is_not_split_by_the_decimal_pattern"
        ),
        pytest.param("50%", "PERCENT", id="percent_is_not_read_as_a_plain_number"),
        pytest.param(
            "555-1234", "PHONE", id="phone_number_is_not_split_into_separate_numbers"
        ),
        pytest.param("3.14", "DECIMAL", id="decimal_is_not_split_around_the_dot"),
    ],
)
def test_tokenize_ordering_precedence(text, pattern_name):
    assert [t.pattern_name for t in tn.tokenize(text)] == [pattern_name]


class TestTokenizeAbbreviations:
    def test_unambiguous_abbreviation_resolves_to_its_spoken_form(self):
        mr_token = tn.tokenize("Mr. Smith")[0]
        assert mr_token.pattern_name == "UNAMBIGUOUS_ABBREVIATION"
        assert mr_token.candidates == ["mister"]

    def test_periodless_title_before_a_name_is_merged(self):
        dr_token = tn.tokenize("Dr Smith")[0]
        assert dr_token.pattern_name == "AMBIGUOUS_ABBREVIATION"
        assert dr_token.candidates == ["doctor"]

    def test_periodless_title_without_a_following_name_stays_a_word(self):
        assert tn.tokenize("ms word")[0].pattern_name == "WORD"

    @pytest.mark.parametrize(
        "text, index, expected",
        [
            pytest.param("Dr. Smith", 0, "doctor", id="before_name"),
            pytest.param("dr. smith", 0, "doctor", id="lowercase_input"),
            pytest.param("Elm Dr.", -1, "drive", id="after_street_word"),
            pytest.param("Maple Dr. is closed", 1, "drive", id="lowercase_word_after"),
            pytest.param("on Maple Dr.", -1, "drive", id="end_of_text"),
        ],
    )
    def test_dr_resolves_to_doctor_or_drive(self, text, index, expected):
        assert tn.tokenize(text)[index].candidates == [expected]

    def test_st_before_known_saint_place_name_resolves_to_saint(self):
        st_token = tn.tokenize("St. Louis")[0]
        assert st_token.pattern_name == "AMBIGUOUS_ABBREVIATION"
        assert st_token.candidates == ["saint"]

    def test_st_after_street_modifier_resolves_to_street(self):
        st_token = tn.tokenize("Main St.")[-1]
        assert st_token.pattern_name == "AMBIGUOUS_ABBREVIATION"
        assert st_token.candidates == ["street"]


class TestDisambiguateSlashNumber:
    @pytest.fixture
    def slash(self):
        return tn.Token(
            text="3/4",
            start=0,
            end=3,
            pattern_name="SLASH_NUMBER",
            candidates=["fraction", "ratio"],
        )

    def test_fraction_context_word_resolves_to_fraction(self, slash):
        cup = tn.Token(
            text="cup", start=4, end=7, pattern_name="WORD", candidates=["word"]
        )
        result = tn.disambiguate_slash_number([slash, cup], 0)
        assert result.candidates == ["fraction"]

    def test_ratio_context_word_resolves_to_ratio(self):
        odds = tn.Token(
            text="odds", start=0, end=4, pattern_name="WORD", candidates=["word"]
        )
        slash = tn.Token(
            text="3/4",
            start=5,
            end=8,
            pattern_name="SLASH_NUMBER",
            candidates=["fraction", "ratio"],
        )
        result = tn.disambiguate_slash_number([odds, slash], 1)
        assert result.candidates == ["ratio"]

    def test_adjacent_numeric_token_resolves_to_ratio(self, slash):
        number = tn.Token(
            text="2",
            start=4,
            end=5,
            pattern_name="NUMBER",
            candidates=["cardinal_number"],
        )
        result = tn.disambiguate_slash_number([slash, number], 0)
        assert result.candidates == ["ratio"]

    def test_no_context_falls_back_to_fraction(self, slash):
        result = tn.disambiguate_slash_number([slash], 0)
        assert result.candidates == ["fraction"]

    def test_already_resolved_token_is_left_untouched(self):
        slash = tn.Token(
            text="3/4",
            start=0,
            end=3,
            pattern_name="SLASH_NUMBER",
            candidates=["ratio"],
        )
        result = tn.disambiguate_slash_number([slash], 0)
        assert result.candidates == ["ratio"]


class TestDisambiguateAmbiguousAbbreviation:
    @pytest.fixture
    def st(self):
        return tn.Token(
            text="St.",
            start=0,
            end=3,
            pattern_name="AMBIGUOUS_ABBREVIATION",
            candidates=["street", "saint"],
        )

    def test_known_saint_place_name_after_resolves_to_saint(self, st):
        louis = tn.Token(
            text="Louis", start=4, end=9, pattern_name="WORD", candidates=["word"]
        )
        result = tn.disambiguate_ambiguous_abbreviation([st, louis], 0)
        assert result.candidates == ["saint"]

    def test_street_modifier_before_resolves_to_street(self):
        main = tn.Token(
            text="Main", start=0, end=4, pattern_name="WORD", candidates=["word"]
        )
        st = tn.Token(
            text="St.",
            start=5,
            end=8,
            pattern_name="AMBIGUOUS_ABBREVIATION",
            candidates=["street", "saint"],
        )
        result = tn.disambiguate_ambiguous_abbreviation([main, st], 1)
        assert result.candidates == ["street"]

    def test_end_of_sentence_resolves_to_street(self, st):
        result = tn.disambiguate_ambiguous_abbreviation([st], 0)
        assert result.candidates == ["street"]

    def test_no_signal_falls_back_to_street(self, st):
        stranger = tn.Token(
            text="Xylophone", start=4, end=13, pattern_name="WORD", candidates=["word"]
        )
        result = tn.disambiguate_ambiguous_abbreviation([st, stranger], 0)
        assert result.candidates == ["street"]


class TestDisambiguateCapsWord:
    def test_known_acronym_resolves_to_acronym(self):
        tok = tn.Token(
            text="NASA",
            start=0,
            end=4,
            pattern_name="CAPS_WORD",
            candidates=["acronym", "initialism"],
        )
        result = tn.disambiguate_caps_word([tok], 0)
        assert result.candidates == ["acronym"]

    def test_known_initialism_resolves_to_initialism(self):
        tok = tn.Token(
            text="FBI",
            start=0,
            end=3,
            pattern_name="CAPS_WORD",
            candidates=["acronym", "initialism"],
        )
        result = tn.disambiguate_caps_word([tok], 0)
        assert result.candidates == ["initialism"]

    def test_an_article_before_vowel_sound_consonant_resolves_to_initialism(self):
        # "X" is one of VOWEL_SOUND_CONSONANTS (spoken "ex" -- a vowel-sound
        # start), and "XYZ" isn't in either known-word vocabulary, so this
        # exercises the a/an structural-context step rather than step 1.
        an = tn.Token(
            text="an", start=0, end=2, pattern_name="WORD", candidates=["word"]
        )
        tok = tn.Token(
            text="XYZ",
            start=3,
            end=6,
            pattern_name="CAPS_WORD",
            candidates=["acronym", "initialism"],
        )
        result = tn.disambiguate_caps_word([an, tok], 1)
        assert result.candidates == ["initialism"]

    def test_a_article_before_vowel_sound_consonant_resolves_to_acronym(self):
        a = tn.Token(text="a", start=0, end=1, pattern_name="WORD", candidates=["word"])
        tok = tn.Token(
            text="XYZ",
            start=2,
            end=5,
            pattern_name="CAPS_WORD",
            candidates=["acronym", "initialism"],
        )
        result = tn.disambiguate_caps_word([a, tok], 1)
        assert result.candidates == ["acronym"]

    def test_no_signal_falls_back_to_initialism(self):
        tok = tn.Token(
            text="XYZ",
            start=0,
            end=3,
            pattern_name="CAPS_WORD",
            candidates=["acronym", "initialism"],
        )
        result = tn.disambiguate_caps_word([tok], 0)
        assert result.candidates == ["initialism"]


class TestDisambiguate:
    """The dispatcher in disambiguate() itself, as distinct from the
    per-category logic each disambiguator implements."""

    def test_unambiguous_tokens_are_left_untouched(self):
        tok = tn.Token(
            text="cat", start=0, end=3, pattern_name="WORD", candidates=["word"]
        )
        result = tn.disambiguate([tok])
        assert result[0].candidates == ["word"]

    def test_dispatches_to_the_registered_disambiguator(self):
        tok = tn.Token(
            text="3/4",
            start=0,
            end=3,
            pattern_name="SLASH_NUMBER",
            candidates=["fraction", "ratio"],
        )
        result = tn.disambiguate([tok])
        # No context at all -> disambiguate_slash_number's documented fallback.
        assert result[0].candidates == ["fraction"]

    def test_pattern_without_a_registered_disambiguator_is_left_as_is(self):
        # Defensive case: a hypothetical multi-candidate token whose
        # pattern_name isn't in DISAMBIGUATORS shouldn't raise -- it's just
        # left ambiguous rather than crashing the whole pipeline.
        tok = tn.Token(
            text="??", start=0, end=2, pattern_name="MYSTERY", candidates=["a", "b"]
        )
        result = tn.disambiguate([tok])
        assert result[0].candidates == ["a", "b"]


class TestTokenizeEndToEnd:
    def test_empty_string_returns_no_tokens(self):
        assert tn.tokenize("") == []

    def test_realistic_sentence_produces_expected_pattern_sequence(self):
        tokens = tn.tokenize("Dr. Smith lives on Main St.")
        assert [t.pattern_name for t in tokens] == [
            "AMBIGUOUS_ABBREVIATION",  # Dr.
            "WORD",  # Smith
            "WORD",  # lives
            "WORD",  # on
            "WORD",  # Main
            "AMBIGUOUS_ABBREVIATION",  # St.
        ]
        assert tokens[-1].candidates == ["street"]

    def test_every_token_ends_up_with_exactly_one_candidate(self):
        # Whatever candidates a token starts with, the full pipeline
        # (tokenize -> merge -> disambiguate) must leave every token
        # resolved to exactly one reading -- downstream stages shouldn't
        # ever see an unresolved token.
        for tok in tn.tokenize("NASA released a statement on 3/4 of the votes."):
            assert len(tok.candidates) == 1, (
                f"{tok.pattern_name} token {tok.text!r} was left with "
                f"{tok.candidates!r} after disambiguation"
            )


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param("0", "zero", id="zero"),
        pytest.param("21", "twenty one", id="two_digit"),
        pytest.param(
            "12,345", "twelve thousand three hundred forty five", id="comma_grouped"
        ),
        pytest.param("1000000", "one million", id="million"),
        pytest.param("007", "zero zero seven", id="leading_zero_read_as_digits"),
        pytest.param(
            "1500 people", "one thousand five hundred people", id="four_digits_as_count"
        ),
        pytest.param("in 1999", "in nineteen ninety nine", id="year_after_in"),
        pytest.param("May 1905", "may nineteen oh five", id="year_after_month"),
        pytest.param("by 2005", "by two thousand five", id="year_2000s"),
        pytest.param("since 1900", "since nineteen hundred", id="year_round_century"),
        pytest.param("the 1990s", "the nineteen nineties", id="decade"),
        pytest.param("the 80s", "the eighties", id="short_decade"),
        pytest.param("3.14", "three point one four", id="decimal"),
        pytest.param("21st", "twenty first", id="ordinal_irregular"),
        pytest.param("112th", "one hundred twelfth", id="ordinal_teen"),
        pytest.param("5/8 cup", "five eighths cup", id="fraction"),
        pytest.param("1/2", "one half", id="fraction_half"),
        pytest.param("odds 3/4", "odds three to four", id="ratio"),
        pytest.param("12.5%", "twelve point five percent", id="percent"),
        pytest.param("$5.50", "five dollars and fifty cents", id="currency"),
        pytest.param("$1", "one dollar", id="currency_singular"),
        pytest.param("$0.99", "ninety nine cents", id="currency_cents_only"),
        pytest.param(
            "$1.5M", "one point five million dollars", id="currency_magnitude"
        ),
        pytest.param("5:30 PM", "five thirty p m", id="time_meridiem"),
        pytest.param("5:00", "five o'clock", id="time_on_the_hour"),
        pytest.param("9:05", "nine oh five", id="time_single_digit_minute"),
        pytest.param("14:00", "fourteen hundred", id="time_24_hour"),
        pytest.param("3/4/2024", "march fourth twenty twenty four", id="date_slash"),
        pytest.param(
            "25/12/1999",
            "december twenty fifth nineteen ninety nine",
            id="date_day_first",
        ),
        pytest.param("2024-03-04", "march fourth twenty twenty four", id="date_iso"),
        pytest.param(
            "13/13/2020",
            "one three one three two zero two zero",
            id="invalid_date_as_digits",
        ),
        pytest.param("555-1234", "five five five one two three four", id="phone"),
        pytest.param("3D", "three d", id="mixed_digit_then_letter"),
        pytest.param("MP3", "m p three", id="mixed_letters_spelled_out"),
        pytest.param(
            "iPhone13", "iphone thirteen", id="mixed_pronounceable_letters_kept"
        ),
        pytest.param("24x7", "twenty four x seven", id="mixed_digits_both_sides"),
        pytest.param("10am", "ten a m", id="mixed_meridiem"),
        pytest.param(
            "3.5GHz.",
            "three point five g h z.",
            id="mixed_decimal_keeps_sentence_period",
        ),
        pytest.param("v2.0", "v two point zero", id="mixed_version"),
        pytest.param("MP3s", "m p threes", id="mixed_plural_number"),
    ],
)
def test_normalize_expands_numbers_times_and_dates(text, expected):
    assert tn.normalize(text) == expected


class TestNormalizePlaintext:
    def test_lowercases_and_expands_abbreviations(self):
        assert tn.normalize("Dr. Smith on Main St.") == "doctor smith on main street."

    def test_ampersand_becomes_and(self):
        assert tn.normalize("Smith & Jones") == "smith and jones"

    def test_unmatched_text_is_kept_and_symbols_become_word_breaks(self):
        assert (
            tn.normalize('The well-known café (in "3D")')
            == "the well known cafe in three d"
        )

    def test_no_digits_survive_normalization(self):
        text = (
            "In 1999, 3 of 12,345 users paid $5.50 at 5:30 PM on 3/4/2024 "
            "for 3D MP3s, 21st-century 4K TVs, and 10am 3.5GHz v2.0 chips (x86_64)."
        )
        plaintext = tn.normalize(text)
        assert not any(ch.isdigit() for ch in plaintext), plaintext

    def test_curly_apostrophe_is_treated_like_a_straight_one(self):
        assert tn.normalize("don’t") == "don't"


@pytest.mark.parametrize(
    "text, expected",
    [
        pytest.param("Mr. and Mrs. Jones", "mister and missus jones", id="titles"),
        pytest.param(
            "Prof. Lee vs. Dr. Kim",
            "professor lee versus doctor kim",
            id="versus_no_false_period",
        ),
        pytest.param(
            "apples, pears, etc.",
            "apples, pears, et cetera.",
            id="etc_keeps_final_period",
        ),
        pytest.param("Jan. 5", "january five", id="month"),
        pytest.param("e.g. this", "for example this", id="dotted_known"),
        pytest.param("the U.S. border", "the u s border", id="dotted_spelled_out"),
        pytest.param("at 5 p.m. today", "at five p m today", id="dotted_meridiem"),
        pytest.param("in the U.S.", "in the u s.", id="dotted_keeps_final_period"),
        pytest.param(
            "on Main St. Then we left",
            "on main street. then we left",
            id="restores_sentence_period",
        ),
        pytest.param(
            "on Elm Dr., then", "on elm drive, then", id="no_double_period_before_comma"
        ),
        pytest.param("Dr. Smith", "doctor smith", id="no_period_after_title"),
        pytest.param("naïve café", "naive cafe", id="accents_stripped"),
        pytest.param("pages 5-10", "pages five to ten", id="numeric_range"),
        pytest.param("temps of -5", "temps of minus five", id="negative_number"),
        pytest.param("COVID-19", "covid nineteen", id="hyphen_after_word_is_a_break"),
        pytest.param("#1 fan", "number one fan", id="number_sign"),
        pytest.param("3 + 4 = 7", "three plus four equals seven", id="math_symbols"),
        pytest.param("C++", "c plus plus", id="symbol_run"),
        pytest.param("me@example.com", "me at example dot com", id="email"),
        pytest.param("90°", "ninety degrees", id="degrees"),
    ],
)
def test_normalize_abbreviations_and_symbols(text, expected):
    assert tn.normalize(text) == expected


class TestNormalizeAsList:
    def test_splits_multi_word_readings_and_keeps_punctuation(self):
        assert tn.normalize_as_list("Dr. Smith paid $5.50, e.g. today.") == [
            "doctor",
            "smith",
            "paid",
            "five",
            "dollars",
            "and",
            "fifty",
            "cents",
            ",",
            "for",
            "example",
            "today",
            ".",
        ]

    def test_each_punctuation_mark_is_its_own_entry(self):
        assert tn.normalize_as_list("Hi, Dr. Smith! Wait... why?") == [
            "hi",
            ",",
            "doctor",
            "smith",
            "!",
            "wait",
            ".",
            ".",
            ".",
            "why",
            "?",
        ]

    def test_restores_absorbed_sentence_period(self):
        assert tn.normalize_as_list("on Main St. Then") == [
            "on",
            "main",
            "street",
            ".",
            "then",
        ]

    def test_abbreviation_period_is_not_a_punctuation_entry(self):
        assert tn.normalize_as_list("Dr. Smith") == ["doctor", "smith"]

    def test_symbols_are_word_breaks_or_spoken(self):
        assert tn.normalize_as_list('well-known (a+b) "3D"') == [
            "well",
            "known",
            "a",
            "plus",
            "b",
            "three",
            "d",
        ]

    def test_empty_text_gives_no_words(self):
        assert tn.normalize_as_list("") == []

    @pytest.mark.parametrize(
        "text",
        [
            "Dr. Smith lives at 12 Elm Dr., e.g. near the U.S. border...",
            "On 3/4/2024, 12.5% of 1,000 users paid $1.5M at 5:30 PM!",
            "apples, pears, etc. Then vs. Main St.",
        ],
    )
    def test_matches_normalize(self, text):
        # Same pipeline: rejoining the list (punctuation attached to the
        # word before it) gives back exactly the plaintext.
        out = ""
        for word in tn.normalize_as_list(text):
            out += word if word in tn.PUNCTUATION or not out else " " + word
        assert out == tn.normalize(text)


class TestMissingApostrophe:
    @pytest.mark.parametrize(
        "text, expected",
        [
            pytest.param("dont", "don't", id="nt"),
            pytest.param("Theyre", "they're", id="capitalized"),
            pytest.param("im", "i'm", id="im_despite_dictionary_entry"),
            pytest.param("youll", "you'll", id="ll"),
            pytest.param("shouldve", "should've", id="ve"),
            pytest.param("yall", "y'all", id="yall"),
        ],
    )
    def test_contraction_gets_its_apostrophe_back(self, text, expected):
        assert tn.normalize_as_list(text) == [expected]

    @pytest.mark.parametrize(
        "word", ["ill", "id", "its", "were", "wont", "cant", "well", "shed", "lets"]
    )
    def test_real_words_are_left_alone(self, word):
        assert tn.normalize_as_list(word) == [word]

    def test_contraction_that_already_has_its_apostrophe_is_unchanged(self):
        assert tn.normalize_as_list("I don’t") == ["i", "don't"]
