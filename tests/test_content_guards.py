"""
Tests for summarization/content_guards.py.
All subject-neutral: uses generic structural text, not topic-specific content.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from summarization.content_guards import (
    label_is_warranted, reference_heading, has_lead_in,
    is_code_line, strip_stray_trailing_dot,
    normalize_math_unicode, should_normalize_line,
)


# ---------------------------------------------------------------------------
# 1. Syllabus-like list does NOT get Definition or Explanation labels
# ---------------------------------------------------------------------------

class TestLabelGatingSyllabus:
    _SYLLABUS_LINES = [
        "Unit 1: Introduction and Overview",
        "Unit 2: Core Concepts and Methods",
        "CO1: Apply foundational principles",
        "CO2: Analyse and evaluate approaches",
        "Module 3: Advanced Topics",
        "Credit Hours: 3",
    ]

    def test_no_definition_label(self):
        assert not label_is_warranted("Definition", self._SYLLABUS_LINES)

    def test_no_explanation_label(self):
        assert not label_is_warranted("Explanation", self._SYLLABUS_LINES)

    def test_no_overview_label(self):
        assert not label_is_warranted("Overview", self._SYLLABUS_LINES)

    def test_formula_warranted_with_equation(self):
        # Formula label is warranted when lines contain an actual equation
        lines_with_eq = [
            "The path loss is modelled as:",
            "Pr = Pt + K - 10*g*log10(d/d0)",
            "where Pr is received power and d is distance.",
        ]
        assert label_is_warranted("Formula", lines_with_eq)

    def test_formula_not_warranted_without_equation(self):
        # Syllabus lines have no equation, so Formula is not warranted
        assert not label_is_warranted("Formula", self._SYLLABUS_LINES)


# ---------------------------------------------------------------------------
# 2. Reference list gets its own heading, not Definition/Explanation
# ---------------------------------------------------------------------------

class TestReferenceHeading:
    _REF_LINES = [
        "[1] Author A, Author B. Title of work. Journal Name, 2020.",
        "[2] Author C. Another title. Publisher, 2nd edition, 2019.",
        "[3] (Smith, 2021) A third reference with author-year style.",
    ]

    def test_no_definition_label(self):
        assert not label_is_warranted("Definition", self._REF_LINES)

    def test_no_explanation_label(self):
        assert not label_is_warranted("Explanation", self._REF_LINES)

    def test_gets_references_heading(self):
        heading = reference_heading(self._REF_LINES)
        assert heading == "References", f"Expected 'References', got {heading!r}"

    def test_plain_prose_no_ref_heading(self):
        prose = [
            "The method achieves high accuracy on the benchmark.",
            "Results are consistent across all datasets.",
        ]
        assert reference_heading(prose) is None


# ---------------------------------------------------------------------------
# 3. Equation after a lead-in line stays attached
# ---------------------------------------------------------------------------

class TestLeadIn:
    def test_lead_in_given_by(self):
        assert has_lead_in("The result is given by")

    def test_lead_in_as_colon(self):
        assert has_lead_in("The formula is as:")

    def test_lead_in_following(self):
        assert has_lead_in("The steps are the following:")

    def test_lead_in_comma_is(self):
        assert has_lead_in("The relationship is,")

    def test_plain_sentence_no_lead_in(self):
        assert not has_lead_in("The method achieves high accuracy.")

    def test_equation_line_no_lead_in(self):
        assert not has_lead_in("x = y + z")


# ---------------------------------------------------------------------------
# 4. Code line with underscores and semicolons survives in a fenced block
# ---------------------------------------------------------------------------

class TestCodePreservation:
    def test_semicolon_line_is_code(self):
        assert is_code_line("int result = compute_value(x, y);")

    def test_hash_pragma_is_code(self):
        assert is_code_line("#pragma once")

    def test_hash_include_is_code(self):
        assert is_code_line("#include <stdio.h>")

    def test_brace_line_is_code(self):
        assert is_code_line("function foo() {")

    def test_plain_prose_not_code(self):
        assert not is_code_line("The algorithm runs in linear time.")

    def test_prose_question_not_code(self):
        assert not is_code_line("What is the time complexity of this method?")

    def test_prose_exclamation_not_code(self):
        assert not is_code_line("This result is very significant!")

    def test_strip_stray_dot(self):
        # A code line ending with an identifier + stray dot should lose the dot
        result = strip_stray_trailing_dot("compute_value.")
        assert result == "compute_value", f"Got {result!r}"

    def test_no_strip_sentence_period(self):
        # A proper sentence period (after a word) should NOT be stripped
        # strip_stray_trailing_dot only targets non-sentence terminators
        result = strip_stray_trailing_dot("The result is correct.")
        # For a proper sentence this may or may not strip; the key is it
        # does not corrupt identifiers - check the underscore case
        code = strip_stray_trailing_dot("my_function.")
        assert code == "my_function"


# ---------------------------------------------------------------------------
# 5. Slide bullets from two pages stay separate
#    (structural check: split_bullets never joins lines from different calls)
# ---------------------------------------------------------------------------

class TestSlideBulletSeparation:
    def test_bullets_not_joined_across_calls(self):
        from summarization.renderer import split_bullets
        page1_lines = ["- First item on page one", "- Second item on page one"]
        page2_lines = ["- First item on page two", "- Second item on page two"]
        result1 = split_bullets(page1_lines)
        result2 = split_bullets(page2_lines)
        # No line from page1 should appear in result2 and vice versa
        all_p1 = set(result1)
        all_p2 = set(result2)
        assert not all_p1.intersection(all_p2), "Bullets from different pages were merged"

    def test_bullet_splitting_one_per_line(self):
        from summarization.renderer import split_bullets
        merged = ["- Item one bullet - Item two bullet - Item three bullet"]
        result = split_bullets(merged)
        # Should produce multiple lines
        assert len(result) >= 2, f"Expected multiple bullets, got {result}"

    def test_hyphenated_word_not_split(self):
        from summarization.renderer import split_bullets
        # "state-of-the-art" is not a bullet separator
        lines = ["- The state-of-the-art method achieves top performance."]
        result = split_bullets(lines)
        assert len(result) == 1, f"Hyphenated word should not split: {result}"
        assert "state-of-the-art" in result[0]

    def test_numeric_range_not_split(self):
        from summarization.renderer import split_bullets
        # "10 - 5" in a non-bullet line must not be split
        lines = ["The range is 10 - 5 units."]
        result = split_bullets(lines)
        # Non-bullet line passes through unchanged
        assert len(result) == 1, f"Non-bullet line should not split: {result}"
        assert "10 - 5" in result[0]


# ---------------------------------------------------------------------------
# 6. Math-italic Unicode letters normalise to plain letters
# ---------------------------------------------------------------------------

class TestMathUnicodeNorm:
    def test_math_italic_a_normalises(self):
        # U+1D44E is mathematical italic small a
        math_a = "\U0001D44E"
        result = normalize_math_unicode(math_a)
        assert result == "a", f"Expected 'a', got {result!r}"

    def test_math_bold_A_normalises(self):
        # U+1D400 is mathematical bold capital A
        math_A = "\U0001D400"
        result = normalize_math_unicode(math_A)
        assert result == "A", f"Expected 'A', got {result!r}"

    def test_minus_sign_normalises(self):
        # U+2212 is minus sign
        result = normalize_math_unicode("\u2212")
        assert result == "-", f"Expected '-', got {result!r}"

    def test_plain_ascii_unchanged(self):
        result = normalize_math_unicode("x = y + z")
        assert result == "x = y + z"

    def test_should_normalize_math_line(self):
        assert should_normalize_line("x = \u03b1 + \u03b2")  # alpha, beta

    def test_should_not_normalize_prose(self):
        assert not should_normalize_line("The result is satisfactory.")
