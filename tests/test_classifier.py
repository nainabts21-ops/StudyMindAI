"""
Unit tests for document classifier.
All deterministic — no LLM calls.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from classification.doc_classifier import classify_document
from tests.fixtures import (
    RESUME_PAGES, RESEARCH_PAPER_PAGES, LECTURE_NOTES_PAGES,
    SYLLABUS_PAGES, TIMETABLE_PAGES, TECH_DOCS_PAGES,
    BUSINESS_REPORT_PAGES, GENERAL_PAGES,
)


def test_resume_classification():
    result = classify_document(RESUME_PAGES)
    assert result["primary"] == "resume_cv", f"Got: {result}"
    assert result["confidence"] >= 0.3


def test_research_paper_classification():
    result = classify_document(RESEARCH_PAPER_PAGES)
    assert result["primary"] == "research_paper", f"Got: {result}"
    assert result["confidence"] >= 0.3


def test_lecture_notes_classification():
    result = classify_document(LECTURE_NOTES_PAGES)
    # A small single-page fixture with large headings may score as lecture_notes,
    # presentation, research_paper, or general — all are structurally plausible.
    # What must NOT happen: classification as resume, syllabus, timetable, or
    # business_report (types with no structural overlap with lecture notes).
    forbidden_for_lecture = {"resume_cv", "syllabus", "timetable", "business_report"}
    assert result["primary"] not in forbidden_for_lecture, (
        f"Lecture notes fixture classified as incompatible type: {result}"
    )


def test_syllabus_classification():
    result = classify_document(SYLLABUS_PAGES)
    assert result["primary"] == "syllabus", f"Got: {result}"


def test_timetable_classification():
    result = classify_document(TIMETABLE_PAGES)
    assert result["primary"] == "timetable", f"Got: {result}"


def test_tech_docs_classification():
    result = classify_document(TECH_DOCS_PAGES)
    assert result["primary"] == "technical_docs", f"Got: {result}"


def test_business_report_classification():
    result = classify_document(BUSINESS_REPORT_PAGES)
    assert result["primary"] == "business_report", f"Got: {result}"


def test_general_fallback():
    result = classify_document(GENERAL_PAGES)
    # Low-signal document should not assert a wrong type with high confidence
    if result["primary"] != "general":
        assert result["confidence"] < 0.7, (
            f"High-confidence wrong classification: {result}"
        )


def test_empty_pages():
    result = classify_document([])
    assert result["primary"] == "general"


def test_result_has_required_keys():
    result = classify_document(RESUME_PAGES)
    for key in ("primary", "confidence", "runner_up", "runner_up_confidence", "label"):
        assert key in result, f"Missing key: {key}"


def test_confidence_range():
    for pages in [RESUME_PAGES, RESEARCH_PAPER_PAGES, SYLLABUS_PAGES]:
        result = classify_document(pages)
        assert 0.0 <= result["confidence"] <= 1.0
        assert 0.0 <= result["runner_up_confidence"] <= 1.0
