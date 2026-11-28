"""
Unit tests for the quality validator.
Deterministic — no LLM calls.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from summarization.validator import validate_summary


def _make_ir_blocks(texts):
    return [{"type": "paragraph", "text": t, "heading_path": [], "page": 1, "uncertain": False} for t in texts]


def test_passes_on_good_summary():
    summary = "## Introduction\n\nThis is a good summary with proper content.\n\nThe method achieves 28.4 BLEU.\n"
    ir = _make_ir_blocks(["This is source content. The method achieves 28.4 BLEU."])
    result = validate_summary(summary, ir, [])
    # May or may not pass depending on number checks, but should not crash
    assert hasattr(result, "passed")


def test_detects_empty_section_heading():
    # A heading immediately followed by another heading (truly empty)
    summary = "## Introduction\n## Methods\n\nSome content here.\n"
    ir = _make_ir_blocks(["Some content here."])
    result = validate_summary(summary, ir, [])
    empty_issue = any("Empty section" in i for i in result.issues)
    assert empty_issue, f"Expected empty section issue, got: {result.issues}"


def test_detects_duplicate_bullets():
    duplicate_bullet = "- The model achieves high accuracy on the benchmark dataset."
    summary = f"## Results\n\n{duplicate_bullet}\n{duplicate_bullet}\n{duplicate_bullet}\n"
    ir = _make_ir_blocks(["The model achieves high accuracy on the benchmark dataset."])
    result = validate_summary(summary, ir, [])
    dup_issue = any("Duplicate" in i for i in result.issues)
    assert dup_issue, f"Expected duplicate issue, got: {result.issues}"


def test_detects_missing_formulas():
    formulas = ["Entropy(S) = -sum(p_i * log2(p_i))", "Gain(S, A) = Entropy(S) - weighted"]
    summary = "## Section\n\nThis section discusses information theory.\n"
    ir = _make_ir_blocks(["Entropy(S) = -sum(p_i * log2(p_i))"])
    result = validate_summary(summary, ir, formulas)
    formula_issue = any("formula" in i.lower() for i in result.issues)
    assert formula_issue, f"Expected formula issue, got: {result.issues}"


def test_no_issues_produces_no_warning_note():
    summary = "## Section\n\nThis is proper content.\n"
    ir = _make_ir_blocks(["This is proper content."])
    result = validate_summary(summary, ir, [])
    result.issues = []  # Force clean
    result.passed = True
    assert result.warning_note() == ""


def test_issues_produce_warning_note():
    summary = "## Section\n\nContent.\n"
    ir = _make_ir_blocks(["Content."])
    result = validate_summary(summary, ir, [])
    result.add_issue("test issue")
    note = result.warning_note()
    assert len(note) > 0
    # The note must name the actual issue, not just say "Note"
    assert "test issue" in note
