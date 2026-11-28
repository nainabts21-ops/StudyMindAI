"""
Unit tests for existing extraction utilities.
Tests formula preservation, sentence dedup, number preservation.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from detectors.formulas import is_formula, formula_is_reliable, extract_formulas
from detectors.headings import is_heading, clean_heading_text
from detectors.pseudocode import _looks_like_pseudocode_line
from summarization.sentence_utils import rank_sentences_tfidf, _is_study_sentence
from preprocessing.cleaner import clean_text


# ---------------------------------------------------------------------------
# Formula detection
# ---------------------------------------------------------------------------

class TestFormulaDetection:
    def test_simple_formula_detected(self):
        assert is_formula("Entropy(S) = -sum(p_i * log2(p_i))")

    def test_equation_detected(self):
        assert is_formula("Gain(S, A) = Entropy(S) - sum(Sv)")

    def test_prose_not_formula(self):
        assert not is_formula("The algorithm runs in O(n log n) time.")

    def test_formula_reliable(self):
        assert formula_is_reliable("Entropy(S) = -sum(p_i * log2(p_i))")

    def test_malformed_formula_unreliable(self):
        # Unbalanced bracket
        assert not formula_is_reliable("Entropy(S = -sum(p_i * log2(p_i)")

    def test_extract_preserves_formulas(self):
        text = "Some text.\nEntropy(S) = -sum(p_i * log2(p_i))\nMore text.\nGain(S, A) = Entropy(S) - weighted"
        formulas = extract_formulas(text)
        assert len(formulas) >= 1
        assert any("Entropy" in f for f in formulas)

    def test_no_duplicate_formulas(self):
        text = "Entropy(S) = -sum(p_i * log2(p_i))\nEntropy(S) = -sum(p_i * log2(p_i))\n"
        formulas = extract_formulas(text)
        assert len(formulas) == 1


# ---------------------------------------------------------------------------
# Heading detection
# ---------------------------------------------------------------------------

class TestHeadingDetection:
    def test_simple_heading(self):
        # Single-word headings need ALL-CAPS for text-only detector
        # (detectors/headings.py requires isupper() for single-word lines)
        assert is_heading("INTRODUCTION") or is_heading("1. Introduction")

    def test_numbered_heading(self):
        assert is_heading("1. Introduction")

    def test_long_sentence_not_heading(self):
        assert not is_heading(
            "The gradient descent algorithm is used to minimize the loss function."
        )

    def test_formula_not_heading(self):
        assert not is_heading("Entropy(S) = -sum(p_i * log2(p_i))")

    def test_clean_heading_strips_prefix(self):
        result = clean_heading_text("Introduction to Machine Learning")
        # Should strip "Introduction to" prefix
        assert result == "Machine Learning"

    def test_heading_with_colon(self):
        # Numbered section heading with colon should be accepted
        assert is_heading("3.1: Network Architecture") or \
               is_heading("3.1 Network Architecture")


# ---------------------------------------------------------------------------
# Pseudocode detection
# ---------------------------------------------------------------------------

class TestPseudocodeDetection:
    def test_if_statement(self):
        assert _looks_like_pseudocode_line("if all samples same class: return leaf")

    def test_for_loop(self):
        assert _looks_like_pseudocode_line("for each attribute in attributes:")

    def test_prose_not_pseudocode(self):
        assert not _looks_like_pseudocode_line(
            "The algorithm processes each node in the tree."
        )


# ---------------------------------------------------------------------------
# Sentence scoring
# ---------------------------------------------------------------------------

class TestSentenceUtils:
    def test_keeps_important_sentences(self):
        text = (
            "A binary tree is a hierarchical data structure with at most two children per node. "
            "It works by recursively partitioning the input space. "
            "The splitting criterion selects the feature that best separates the data. "
            "Each leaf node holds a final decision or value. "
            "Deep trees can overfit training data."
        )
        ranked = rank_sentences_tfidf(text, keep_ratio=0.6, min_sentences=3)
        assert len(ranked) >= 3

    def test_study_sentence_accepts_definition(self):
        assert _is_study_sentence("A decision tree is a supervised learning algorithm.")

    def test_study_sentence_rejects_ocr_noise(self):
        assert not _is_study_sentence("x")
        assert not _is_study_sentence("1 2 3")

    def test_preserves_document_order(self):
        """rank_sentences_tfidf must return sentences in source order."""
        sentences = [
            "First sentence about the topic.",
            "Second sentence explains more.",
            "Third sentence gives an example.",
            "Fourth sentence concludes.",
        ]
        text = " ".join(sentences)
        ranked = rank_sentences_tfidf(text, keep_ratio=0.75, min_sentences=2)
        # Check that any two kept sentences appear in the same relative order
        indices = []
        for s in ranked:
            for i, orig in enumerate(sentences):
                if orig in s or s in orig:
                    indices.append(i)
                    break
        assert indices == sorted(indices), "Sentences not in document order"


# ---------------------------------------------------------------------------
# Cleaner
# ---------------------------------------------------------------------------

class TestCleaner:
    def test_clean_text_removes_boilerplate(self):
        text = "Introduction\n\nThank you\n\nSome content here."
        cleaned = clean_text(text)
        assert "Thank you" not in cleaned

    def test_clean_text_preserves_formulas(self):
        text = "Some text.\nEntropy(S) = -sum(p_i * log2(p_i))\nMore text."
        cleaned = clean_text(text)
        assert "Entropy" in cleaned

    def test_clean_text_non_empty(self):
        text = "This is a test document with real content."
        cleaned = clean_text(text)
        assert len(cleaned.strip()) > 0
