"""
Tests for text_normalization.py.

Run with: python -m unittest src.testing.test_text_normalization -v
(from the project root; pytest isn't a dependency here, so unittest's
built-in runner is the path that's guaranteed to work)

Covers the tokenizer's individual pattern specs, the pattern-ordering
guarantees the module's docstring calls out explicitly (specific patterns
must win over general ones that could otherwise swallow part of a match),
the abbreviation-merge cleanup pass, and each disambiguation strategy on
its own terms -- most disambiguator tests build small hand-crafted token
lists directly rather than going through the regex tokenizer, so a
failure points at the counting/lookup logic itself rather than requiring
you to first rule out a regex problem.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import text_normalization as tn


class TestToken(unittest.TestCase):
    def test_candidates_default_is_independent_per_instance(self):
        # Regression guard: candidates must come from field(default_factory=list),
        # not a bare mutable class-level default -- otherwise every Token would
        # share one list object and mutating one token's candidates during
        # disambiguation would silently corrupt every other token.
        a = tn.Token(text="x", start=0, end=1, pattern_name="WORD")
        b = tn.Token(text="y", start=1, end=2, pattern_name="WORD")
        a.candidates.append("word")
        self.assertEqual(a.candidates, ["word"])
        self.assertEqual(b.candidates, [])


class TestResolveAbbreviation(unittest.TestCase):
    def test_unambiguous_abbreviation_strips_period(self):
        result = tn._resolve_abbreviation("Dr.")
        self.assertEqual(result, ("UNAMBIGUOUS_ABBREVIATION", ["Dr"]))

    def test_ambiguous_abbreviation_returns_both_candidates(self):
        result = tn._resolve_abbreviation("St.")
        self.assertEqual(result, ("AMBIGUOUS_ABBREVIATION", ["street", "saint"]))

    def test_ambiguous_abbreviation_returns_a_copy_not_the_shared_list(self):
        # _resolve_abbreviation's own comment says callers get their own list
        # since disambiguation mutates it in place -- the module-level
        # AMBIGUOUS_ABBREVIATIONS entry must survive that mutation untouched,
        # or every future "St." token would inherit whatever a previous one
        # was narrowed down to.
        _, candidates = tn._resolve_abbreviation("St.")
        candidates.append("mutated")
        self.assertEqual(tn.AMBIGUOUS_ABBREVIATIONS["St."], ["street", "saint"])

    def test_unknown_word_returns_none(self):
        self.assertIsNone(tn._resolve_abbreviation("Xyz."))


class TestPrevNextWord(unittest.TestCase):
    def _tokens(self):
        return [
            tn.Token(text="Hello", start=0, end=5, pattern_name="WORD", candidates=["word"]),
            tn.Token(text=",", start=5, end=6, pattern_name="PUNCT", candidates=["punctuation"]),
            tn.Token(text="world", start=7, end=12, pattern_name="WORD", candidates=["word"]),
        ]

    def test_prev_word_skips_punctuation(self):
        tokens = self._tokens()
        self.assertEqual(tn._prev_word(tokens, 2), "Hello")

    def test_next_word_skips_punctuation(self):
        tokens = self._tokens()
        self.assertEqual(tn._next_word(tokens, 0), "world")

    def test_prev_word_none_at_start(self):
        tokens = self._tokens()
        self.assertIsNone(tn._prev_word(tokens, 0))

    def test_next_word_none_at_end(self):
        tokens = self._tokens()
        self.assertIsNone(tn._next_word(tokens, 2))


class TestMergeAbbreviations(unittest.TestCase):
    def test_merges_adjacent_word_and_period_into_abbreviation(self):
        text = "Dr. Smith"
        word = tn.Token(text="Dr", start=0, end=2, pattern_name="WORD", candidates=["word"])
        punct = tn.Token(text=".", start=2, end=3, pattern_name="PUNCT", candidates=["punctuation"])
        merged = tn._merge_abbreviations(text, [word, punct])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].pattern_name, "UNAMBIGUOUS_ABBREVIATION")
        self.assertEqual(merged[0].text, "Dr.")
        self.assertEqual((merged[0].start, merged[0].end), (0, 3))

    def test_does_not_merge_when_word_and_period_are_not_adjacent(self):
        text = "Dr ."
        word = tn.Token(text="Dr", start=0, end=2, pattern_name="WORD", candidates=["word"])
        punct = tn.Token(text=".", start=3, end=4, pattern_name="PUNCT", candidates=["punctuation"])
        merged = tn._merge_abbreviations(text, [word, punct])
        self.assertEqual(len(merged), 2)

    def test_does_not_merge_a_word_outside_the_abbreviation_vocabulary(self):
        text = "cat."
        word = tn.Token(text="cat", start=0, end=3, pattern_name="WORD", candidates=["word"])
        punct = tn.Token(text=".", start=3, end=4, pattern_name="PUNCT", candidates=["punctuation"])
        merged = tn._merge_abbreviations(text, [word, punct])
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].pattern_name, "WORD")


class TestTokenizePatterns(unittest.TestCase):
    """One case per TOKEN_SPECS entry, on inputs simple enough that only
    that one pattern should ever be in play."""

    def _single(self, text):
        tokens = tn.tokenize(text)
        self.assertEqual(len(tokens), 1, f"expected exactly one token from {text!r}, got {tokens}")
        return tokens[0]

    def test_date_slash(self):
        self.assertEqual(self._single("3/4/2024").pattern_name, "DATE_SLASH")

    def test_date_iso(self):
        self.assertEqual(self._single("2024-03-04").pattern_name, "DATE_ISO")

    def test_time_without_meridiem(self):
        self.assertEqual(self._single("14:30").pattern_name, "TIME")

    def test_time_with_meridiem(self):
        tok = self._single("3:00 PM")
        self.assertEqual(tok.pattern_name, "TIME")
        self.assertEqual(tok.text, "3:00 PM")

    def test_currency_plain(self):
        self.assertEqual(self._single("$5.50").pattern_name, "CURRENCY")

    def test_currency_with_magnitude_suffix(self):
        self.assertEqual(self._single("$5M").pattern_name, "CURRENCY")

    def test_percent(self):
        self.assertEqual(self._single("50%").pattern_name, "PERCENT")

    def test_phone_seven_digit(self):
        self.assertEqual(self._single("555-1234").pattern_name, "PHONE")

    def test_phone_ten_digit(self):
        self.assertEqual(self._single("555-123-4567").pattern_name, "PHONE")

    def test_decimal(self):
        self.assertEqual(self._single("3.14").pattern_name, "DECIMAL")

    def test_ordinal(self):
        self.assertEqual(self._single("1st").pattern_name, "ORDINAL")

    def test_roman_numeral(self):
        self.assertEqual(self._single("XIV").pattern_name, "ROMAN_NUMERAL")

    def test_number_with_comma_grouping(self):
        self.assertEqual(self._single("12,345").pattern_name, "NUMBER")

    def test_word_with_contraction(self):
        tok = self._single("don't")
        self.assertEqual(tok.pattern_name, "WORD")
        self.assertEqual(tok.text, "don't")

    def test_punct(self):
        self.assertEqual(self._single("!").pattern_name, "PUNCT")


class TestTokenizeOrderingPrecedence(unittest.TestCase):
    """Regression tests for the specificity ordering TOKEN_SPECS documents:
    a more specific pattern must win over a more general one that could
    otherwise swallow part of the same match."""

    def test_full_date_is_not_split_into_fraction_plus_year(self):
        tokens = tn.tokenize("3/4/2024")
        self.assertEqual([t.pattern_name for t in tokens], ["DATE_SLASH"])

    def test_currency_is_not_split_by_the_decimal_pattern(self):
        tokens = tn.tokenize("$5.50")
        self.assertEqual([t.pattern_name for t in tokens], ["CURRENCY"])

    def test_percent_is_not_read_as_a_plain_number(self):
        tokens = tn.tokenize("50%")
        self.assertEqual([t.pattern_name for t in tokens], ["PERCENT"])

    def test_phone_number_is_not_split_into_separate_numbers(self):
        tokens = tn.tokenize("555-1234")
        self.assertEqual([t.pattern_name for t in tokens], ["PHONE"])

    def test_decimal_is_not_split_around_the_dot(self):
        tokens = tn.tokenize("3.14")
        self.assertEqual([t.pattern_name for t in tokens], ["DECIMAL"])


class TestTokenizeAbbreviations(unittest.TestCase):
    def test_unambiguous_abbreviation_resolves_without_the_period(self):
        tokens = tn.tokenize("Dr. Smith")
        dr_token = tokens[0]
        self.assertEqual(dr_token.pattern_name, "UNAMBIGUOUS_ABBREVIATION")
        self.assertEqual(dr_token.candidates, ["Dr"])

    def test_st_before_known_saint_place_name_resolves_to_saint(self):
        tokens = tn.tokenize("St. Louis")
        st_token = tokens[0]
        self.assertEqual(st_token.pattern_name, "AMBIGUOUS_ABBREVIATION")
        self.assertEqual(st_token.candidates, ["saint"])

    def test_st_after_street_modifier_resolves_to_street(self):
        tokens = tn.tokenize("Main St.")
        st_token = tokens[-1]
        self.assertEqual(st_token.pattern_name, "AMBIGUOUS_ABBREVIATION")
        self.assertEqual(st_token.candidates, ["street"])


class TestDisambiguateSlashNumber(unittest.TestCase):
    def _slash_token(self):
        return tn.Token(text="3/4", start=0, end=3, pattern_name="SLASH_NUMBER", candidates=["fraction", "ratio"])

    def test_fraction_context_word_resolves_to_fraction(self):
        slash = self._slash_token()
        cup = tn.Token(text="cup", start=4, end=7, pattern_name="WORD", candidates=["word"])
        result = tn.disambiguate_slash_number([slash, cup], 0)
        self.assertEqual(result.candidates, ["fraction"])

    def test_ratio_context_word_resolves_to_ratio(self):
        odds = tn.Token(text="odds", start=0, end=4, pattern_name="WORD", candidates=["word"])
        slash = tn.Token(text="3/4", start=5, end=8, pattern_name="SLASH_NUMBER", candidates=["fraction", "ratio"])
        result = tn.disambiguate_slash_number([odds, slash], 1)
        self.assertEqual(result.candidates, ["ratio"])

    def test_adjacent_numeric_token_resolves_to_ratio(self):
        slash = self._slash_token()
        number = tn.Token(text="2", start=4, end=5, pattern_name="NUMBER", candidates=["cardinal_number"])
        result = tn.disambiguate_slash_number([slash, number], 0)
        self.assertEqual(result.candidates, ["ratio"])

    def test_no_context_falls_back_to_fraction(self):
        slash = self._slash_token()
        result = tn.disambiguate_slash_number([slash], 0)
        self.assertEqual(result.candidates, ["fraction"])

    def test_already_resolved_token_is_left_untouched(self):
        slash = tn.Token(text="3/4", start=0, end=3, pattern_name="SLASH_NUMBER", candidates=["ratio"])
        result = tn.disambiguate_slash_number([slash], 0)
        self.assertEqual(result.candidates, ["ratio"])


class TestDisambiguateAmbiguousAbbreviation(unittest.TestCase):
    def _st_token(self):
        return tn.Token(
            text="St.", start=0, end=3, pattern_name="AMBIGUOUS_ABBREVIATION", candidates=["street", "saint"]
        )

    def test_known_saint_place_name_after_resolves_to_saint(self):
        st = self._st_token()
        louis = tn.Token(text="Louis", start=4, end=9, pattern_name="WORD", candidates=["word"])
        result = tn.disambiguate_ambiguous_abbreviation([st, louis], 0)
        self.assertEqual(result.candidates, ["saint"])

    def test_street_modifier_before_resolves_to_street(self):
        main = tn.Token(text="Main", start=0, end=4, pattern_name="WORD", candidates=["word"])
        st = tn.Token(
            text="St.", start=5, end=8, pattern_name="AMBIGUOUS_ABBREVIATION", candidates=["street", "saint"]
        )
        result = tn.disambiguate_ambiguous_abbreviation([main, st], 1)
        self.assertEqual(result.candidates, ["street"])

    def test_end_of_sentence_resolves_to_street(self):
        st = self._st_token()
        result = tn.disambiguate_ambiguous_abbreviation([st], 0)
        self.assertEqual(result.candidates, ["street"])

    def test_no_signal_falls_back_to_street(self):
        st = self._st_token()
        stranger = tn.Token(text="Xylophone", start=4, end=13, pattern_name="WORD", candidates=["word"])
        result = tn.disambiguate_ambiguous_abbreviation([st, stranger], 0)
        self.assertEqual(result.candidates, ["street"])


class TestDisambiguateCapsWord(unittest.TestCase):
    def test_known_acronym_resolves_to_acronym(self):
        tok = tn.Token(text="NASA", start=0, end=4, pattern_name="CAPS_WORD", candidates=["acronym", "initialism"])
        result = tn.disambiguate_caps_word([tok], 0)
        self.assertEqual(result.candidates, ["acronym"])

    def test_known_initialism_resolves_to_initialism(self):
        tok = tn.Token(text="FBI", start=0, end=3, pattern_name="CAPS_WORD", candidates=["acronym", "initialism"])
        result = tn.disambiguate_caps_word([tok], 0)
        self.assertEqual(result.candidates, ["initialism"])

    def test_an_article_before_vowel_sound_consonant_resolves_to_initialism(self):
        # "X" is one of VOWEL_SOUND_CONSONANTS (spoken "ex" -- a vowel-sound
        # start), and "XYZ" isn't in either known-word vocabulary, so this
        # exercises the a/an structural-context step rather than step 1.
        an = tn.Token(text="an", start=0, end=2, pattern_name="WORD", candidates=["word"])
        tok = tn.Token(text="XYZ", start=3, end=6, pattern_name="CAPS_WORD", candidates=["acronym", "initialism"])
        result = tn.disambiguate_caps_word([an, tok], 1)
        self.assertEqual(result.candidates, ["initialism"])

    def test_a_article_before_vowel_sound_consonant_resolves_to_acronym(self):
        a = tn.Token(text="a", start=0, end=1, pattern_name="WORD", candidates=["word"])
        tok = tn.Token(text="XYZ", start=2, end=5, pattern_name="CAPS_WORD", candidates=["acronym", "initialism"])
        result = tn.disambiguate_caps_word([a, tok], 1)
        self.assertEqual(result.candidates, ["acronym"])

    def test_no_signal_falls_back_to_initialism(self):
        tok = tn.Token(text="XYZ", start=0, end=3, pattern_name="CAPS_WORD", candidates=["acronym", "initialism"])
        result = tn.disambiguate_caps_word([tok], 0)
        self.assertEqual(result.candidates, ["initialism"])


class TestDisambiguate(unittest.TestCase):
    """The dispatcher in disambiguate() itself, as distinct from the
    per-category logic each disambiguator implements."""

    def test_unambiguous_tokens_are_left_untouched(self):
        tok = tn.Token(text="cat", start=0, end=3, pattern_name="WORD", candidates=["word"])
        result = tn.disambiguate([tok])
        self.assertEqual(result[0].candidates, ["word"])

    def test_dispatches_to_the_registered_disambiguator(self):
        tok = tn.Token(text="3/4", start=0, end=3, pattern_name="SLASH_NUMBER", candidates=["fraction", "ratio"])
        result = tn.disambiguate([tok])
        # No context at all -> disambiguate_slash_number's documented fallback.
        self.assertEqual(result[0].candidates, ["fraction"])

    def test_pattern_without_a_registered_disambiguator_is_left_as_is(self):
        # Defensive case: a hypothetical multi-candidate token whose
        # pattern_name isn't in DISAMBIGUATORS shouldn't raise -- it's just
        # left ambiguous rather than crashing the whole pipeline.
        tok = tn.Token(text="??", start=0, end=2, pattern_name="MYSTERY", candidates=["a", "b"])
        result = tn.disambiguate([tok])
        self.assertEqual(result[0].candidates, ["a", "b"])


class TestTokenizeEndToEnd(unittest.TestCase):
    def test_empty_string_returns_no_tokens(self):
        self.assertEqual(tn.tokenize(""), [])

    def test_realistic_sentence_produces_expected_pattern_sequence(self):
        tokens = tn.tokenize("Dr. Smith lives on Main St.")
        pattern_names = [t.pattern_name for t in tokens]
        self.assertEqual(
            pattern_names,
            [
                "UNAMBIGUOUS_ABBREVIATION",  # Dr.
                "WORD",                      # Smith
                "WORD",                      # lives
                "WORD",                      # on
                "WORD",                      # Main
                "AMBIGUOUS_ABBREVIATION",    # St.
            ],
        )
        self.assertEqual(tokens[-1].candidates, ["street"])

    def test_every_token_ends_up_with_exactly_one_candidate(self):
        # Whatever candidates a token starts with, the full pipeline
        # (tokenize -> merge -> disambiguate) must leave every token
        # resolved to exactly one reading -- downstream stages shouldn't
        # ever see an unresolved token.
        tokens = tn.tokenize("NASA released a statement on 3/4 of the votes.")
        for tok in tokens:
            self.assertEqual(
                len(tok.candidates),
                1,
                f"{tok.pattern_name} token {tok.text!r} was left with "
                f"{tok.candidates!r} after disambiguation",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
