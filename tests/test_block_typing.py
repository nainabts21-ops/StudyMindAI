"""
Block-typing tests — structure-based, subject-neutral.
Tests both positive detection and critical negative cases.
Never references any specific test document, topic, or domain.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from extraction.layout import (
    _is_equation_block, _is_code_block, _is_table_block,
    _is_caption_block, classify_block_with_layout,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blk(text, font="Arial", font_size=11.0, bold_ratio=0.0, bbox=None):
    return {
        "text": text,
        "font": font,
        "font_size": font_size,
        "bold_ratio": bold_ratio,
        "bbox": bbox or (50, 400, 500, 415),  # mid-page default
        "page_height": 842,
    }


BODY_SIZE = 11.0


# ---------------------------------------------------------------------------
# Caption detection
# ---------------------------------------------------------------------------

class TestCaptionBlock:
    def test_figure_caption(self):
        assert _is_caption_block("Figure 1: Architecture overview")
    def test_table_caption(self):
        assert _is_caption_block("Table 2. Comparison of results")
    def test_fig_dot_caption(self):
        assert _is_caption_block("Fig. 3 Input distribution")
    def test_algorithm_caption(self):
        assert _is_caption_block("Algorithm 1: Training procedure")
    def test_plain_prose_not_caption(self):
        assert not _is_caption_block("The results show a significant improvement.")
    def test_bold_label_not_caption(self):
        # A short bold label that is NOT a "Figure/Table N" prefix
        assert not _is_caption_block("Note: values are normalised")
    def test_inline_bold_not_caption(self):
        assert not _is_caption_block("Definition 1: a formal definition follows here")


# ---------------------------------------------------------------------------
# Equation detection
# ---------------------------------------------------------------------------

class TestEquationBlock:
    def _b(self, text):
        return _blk(text)

    def test_greek_operators(self):
        assert _is_equation_block("α = β + γ", self._b("α = β + γ"), BODY_SIZE)

    def test_summation(self):
        assert _is_equation_block("∑ x_i = n · μ", self._b("∑ x_i = n · μ"), BODY_SIZE)

    def test_inequality(self):
        assert _is_equation_block("x ≤ y ≥ z", self._b("x ≤ y ≥ z"), BODY_SIZE)

    # Negative: plain prose is NOT an equation
    def test_prose_not_equation(self):
        prose = "The method achieves higher accuracy than the baseline on all tasks."
        assert not _is_equation_block(prose, self._b(prose), BODY_SIZE)

    # Negative: a code block with = is NOT an equation
    def test_code_assignment_not_equation(self):
        code = "result = compute_value(x, y)"
        assert not _is_equation_block(code, _blk(code, font="Courier"), BODY_SIZE)

    # Negative: a single = with no math symbols
    def test_plain_assignment_not_equation(self):
        line = "name = value"
        assert not _is_equation_block(line, self._b(line), BODY_SIZE)

    # Negative: too long (paragraph of prose with one incidental symbol)
    def test_long_prose_not_equation(self):
        long_prose = "The α parameter controls convergence. " * 8
        assert not _is_equation_block(long_prose, self._b(long_prose), BODY_SIZE)


# ---------------------------------------------------------------------------
# Code block detection
# ---------------------------------------------------------------------------

class TestCodeBlock:
    def test_monospace_font(self):
        assert _is_code_block("x = compute(y)", _blk("x = compute(y)", font="Courier"))

    def test_statement_terminators(self):
        assert _is_code_block("for i in range(n): result += i;", _blk("x"))

    def test_braces(self):
        assert _is_code_block("function foo() { return bar; }", _blk("x"))

    def test_indented_lines(self):
        code = "def process():\n    x = 1\n    return x"
        assert _is_code_block(code, _blk(code))

    # Negative: a bold caption is NOT code
    def test_bold_caption_not_code(self):
        assert not _is_code_block("Results and Discussion", _blk("Results and Discussion", bold_ratio=1.0))

    # Negative: plain prose is NOT code
    def test_prose_not_code(self):
        prose = "The proposed approach outperforms the baseline method by a significant margin."
        assert not _is_code_block(prose, _blk(prose))

    # Negative: an equation with = is NOT code (no code keywords or braces)
    def test_equation_not_code(self):
        eq = "α = β + γ"
        assert not _is_code_block(eq, _blk(eq))


# ---------------------------------------------------------------------------
# Table detection
# ---------------------------------------------------------------------------

class TestTableBlock:
    def test_tab_separated_rows(self):
        text = "Col1\tCol2\tCol3\nVal1\tVal2\tVal3"
        assert _is_table_block(text, _blk(text))

    def test_space_separated_rows(self):
        text = "Name   Score   Rank\nAlice  95      1"
        assert _is_table_block(text, _blk(text))

    # Negative: single line is NOT a table
    def test_single_line_not_table(self):
        assert not _is_table_block("Col1\tCol2\tCol3", _blk("x"))

    # Negative: prose paragraph is NOT a table
    def test_prose_not_table(self):
        prose = "The results demonstrate that the proposed method is effective.\nIt generalises well."
        assert not _is_table_block(prose, _blk(prose))


# ---------------------------------------------------------------------------
# Full classify_block_with_layout: negative cases
# ---------------------------------------------------------------------------

class TestClassifyBlockNegatives:
    """Bold caption and inline prose must NOT become headings."""

    def test_bold_caption_not_heading(self):
        # A bold "Figure 2" caption — large bold text should be caption, not heading
        blk = _blk("Figure 2: Performance comparison", bold_ratio=0.9,
                    font_size=BODY_SIZE * 1.3)
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result == "caption", f"Expected caption, got {result}"

    def test_bold_inline_label_not_heading(self):
        # Inline bold label (definition term) — short but ends with colon
        blk = _blk("Note:", bold_ratio=1.0, font_size=BODY_SIZE * 1.2)
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        # Ends with ":" — heading rule rejects it; should be paragraph
        assert result != "heading", f"Should not be heading, got {result}"

    def test_long_bold_sentence_not_heading(self):
        # A sentence that is bold but long (≥6 words with period) → not a heading
        blk = _blk("This sentence is bold and long and ends with a period.",
                    bold_ratio=1.0, font_size=BODY_SIZE * 1.3)
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result != "heading", f"Should not be heading, got {result}"

    def test_prose_not_equation(self):
        blk = _blk("The model achieves superior performance across all benchmarks.")
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result not in ("equation", "formula"), f"Prose should not be equation, got {result}"

    def test_code_not_equation(self):
        blk = _blk("for i in range(n): total += values[i];")
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result not in ("equation", "formula"), f"Code should not be equation, got {result}"

    def test_bold_colon_label_not_heading(self):
        # Bold "Note:" at 1.2× — an inline label, not a section heading.
        blk = _blk("Note:", bold_ratio=1.0, font_size=BODY_SIZE * 1.2)
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result != "heading", f"Colon label should not be heading, got {result}"

    def test_colon_heading_flag_off_allows_heading(self):
        # When RULE_COLON_LABEL_NOT_HEADING is OFF, a stylistically consistent
        # colon-ending line can still be accepted as heading by the standalone rule.
        import os, importlib
        os.environ["STUDYMIND_RULE_COLON_LABEL_NOT_HEADING"] = "0"
        import config as _cfg_mod
        importlib.reload(_cfg_mod)
        import extraction.layout as _lay
        importlib.reload(_lay)
        try:
            blk = _blk("Methods:", bold_ratio=0.0, font_size=BODY_SIZE * 1.2)
            result, _ = _lay.classify_block_with_layout(blk, BODY_SIZE)
            # With flag OFF, the colon exclusion is gone; short 1.2× line may be heading
            assert result in ("heading", "paragraph"), f"Unexpected type: {result}"
        finally:
            os.environ["STUDYMIND_RULE_COLON_LABEL_NOT_HEADING"] = "1"
            importlib.reload(_cfg_mod)
            importlib.reload(_lay)


# ---------------------------------------------------------------------------
# Caption-vs-metadata boundary tests
# ---------------------------------------------------------------------------

class TestCaptionVsMetadata:
    def test_caption_near_top_of_page_is_caption(self):
        # A "Figure N" label that physically sits near the top of the page
        # must still be classified as caption, not metadata.
        blk = _blk("Figure 1: Overview of the architecture",
                    bold_ratio=0.0, font_size=BODY_SIZE,
                    bbox=(50, 80, 500, 93))   # bbox[3]=93, 93/842≈0.11 → top 15%
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result == "caption", f"Caption near top should be caption, got {result}"

    def test_email_near_top_of_page_is_metadata(self):
        blk = _blk("contact@example.org  |  University of Somewhere",
                    bold_ratio=0.0, font_size=BODY_SIZE,
                    bbox=(50, 80, 500, 93))   # top 15%
        result, _ = classify_block_with_layout(blk, BODY_SIZE)
        assert result == "metadata", f"Email near top should be metadata, got {result}"


# ---------------------------------------------------------------------------
# Subject invariance: identical structure, 3 different fields
# (All use same layout signals — only content words differ)
# ---------------------------------------------------------------------------

class TestBlockTypingInvariance:
    """Block type must be identical across different subject text with same structure."""

    def test_caption_invariant(self):
        texts = [
            "Figure 1: Diagram of the proposed architecture",
            "Figure 1: Diagram of the network topology",
            "Figure 1: Diagram of the cellular structure",
        ]
        results = [classify_block_with_layout(
            _blk(t, bold_ratio=0.0, font_size=BODY_SIZE), BODY_SIZE)[0]
            for t in texts]
        assert len(set(results)) == 1, f"Caption should be same type: {results}"

    def test_equation_invariant(self):
        texts = [
            "α = β + γ · δ",
            "λ = μ + ν · ξ",
            "σ = τ + υ · φ",
        ]
        blks = [_blk(t) for t in texts]
        results = [_is_equation_block(t, b, BODY_SIZE) for t, b in zip(texts, blks)]
        assert all(results), f"All should be equations: {results}"

    def test_code_invariant(self):
        texts = [
            "def compute(x, y):\n    return x + y",
            "def process(a, b):\n    return a * b",
            "def evaluate(p, q):\n    return p - q",
        ]
        blks = [_blk(t) for t in texts]
        results = [_is_code_block(t, b) for t, b in zip(texts, blks)]
        assert all(results), f"All should be code: {results}"
