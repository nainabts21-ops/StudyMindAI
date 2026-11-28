"""
Unit tests for the strategy registry.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from summarization.strategies import get_strategy, list_strategies
from classification.doc_classifier import DOCUMENT_TYPES


def test_all_types_have_strategy():
    for dtype in DOCUMENT_TYPES:
        s = get_strategy(dtype)
        assert s is not None, f"No strategy for type: {dtype}"
        assert s.doc_type == dtype or s.doc_type == "general"


def test_resume_no_revision():
    s = get_strategy("resume_cv")
    assert not s.show_revision


def test_lecture_notes_has_revision():
    s = get_strategy("lecture_notes")
    assert s.show_revision


def test_research_paper_no_revision():
    s = get_strategy("research_paper")
    assert not s.show_revision


def test_resume_title_not_study_notes():
    s = get_strategy("resume_cv")
    assert s.heading_title != "Study Notes"


def test_general_strategy_returned_for_unknown():
    s = get_strategy("nonexistent_type_xyz")
    assert s.doc_type == "general"


def test_strategy_has_heading_title():
    for dtype in DOCUMENT_TYPES:
        s = get_strategy(dtype)
        assert isinstance(s.heading_title, str)
        assert len(s.heading_title) > 0


def test_post_process_removes_duplicates():
    s = get_strategy("lecture_notes")
    notes = [
        ("Section A", "Some body content here."),
        ("Section B", "Different content here."),
        ("Section A", "Some body content here."),  # duplicate
    ]
    processed = s.post_process_notes(notes)
    # Duplicate should be removed
    assert len(processed) == 2


def test_should_emit_suppresses_tiny_sections():
    s = get_strategy("research_paper")
    assert not s.should_emit_section("Methods", ["x"])  # too short
    assert s.should_emit_section("Methods", ["This section describes the methodology. " * 5])


def test_list_strategies_returns_all():
    strategies = list_strategies()
    for dtype in DOCUMENT_TYPES:
        assert dtype in strategies
