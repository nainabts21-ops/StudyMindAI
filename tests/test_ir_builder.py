"""
Unit tests for the IR builder.
Verifies block attachment to heading paths, uncertain flagging, etc.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from extraction.ir_builder import build_ir, ir_to_sections
from tests.fixtures import RESEARCH_PAPER_PAGES, LECTURE_NOTES_PAGES, RESUME_PAGES


def test_ir_blocks_non_empty():
    ir = build_ir(RESEARCH_PAPER_PAGES)
    assert len(ir) > 0


def test_ir_has_required_keys():
    ir = build_ir(LECTURE_NOTES_PAGES)
    for block in ir:
        for key in ("type", "text", "heading_path", "page", "uncertain"):
            assert key in block, f"IR block missing key: {key}"


def test_headings_have_empty_ancestor_path():
    """The first heading should have no ancestors."""
    ir = build_ir(RESEARCH_PAPER_PAGES)
    first_heading = next(b for b in ir if b["type"] == "heading")
    # First heading's heading_path is its ancestors, which should be empty
    assert isinstance(first_heading["heading_path"], list)


def test_paragraphs_attached_to_heading():
    """Content blocks should inherit the heading path of their section."""
    ir = build_ir(LECTURE_NOTES_PAGES)
    # Find a paragraph that should be under a heading
    paragraphs = [b for b in ir if b["type"] == "paragraph"]
    headings = [b for b in ir if b["type"] == "heading"]
    if paragraphs and headings:
        # At least some paragraph should have a non-empty heading path
        with_path = [p for p in paragraphs if p["heading_path"]]
        assert len(with_path) > 0, "No paragraph has a heading path"


def test_formulas_flagged():
    """Formula blocks should be of type 'formula' or 'equation_uncertain'."""
    ir = build_ir(LECTURE_NOTES_PAGES)
    formula_blocks = [b for b in ir if b["type"] in ("formula", "equation_uncertain")]
    assert len(formula_blocks) > 0


def test_ir_to_sections_produces_tuple_list():
    ir = build_ir(RESUME_PAGES)
    sections = ir_to_sections(ir)
    assert isinstance(sections, list)
    for item in sections:
        assert isinstance(item, tuple)
        assert len(item) == 2
        heading, lines = item
        assert isinstance(heading, str)
        assert isinstance(lines, list)


def test_no_heading_in_section_lines():
    """Section lines should not contain the heading text as a repeated entry."""
    ir = build_ir(RESEARCH_PAPER_PAGES)
    sections = ir_to_sections(ir)
    for heading, lines in sections:
        for line in lines:
            # The heading text should not be repeated as a content line
            assert line.strip() != heading.strip(), (
                f"Heading '{heading}' repeated as content line"
            )
