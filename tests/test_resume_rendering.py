"""
Resume rendering tests - Phase 1.
Synthetic resume text only; subject-neutral, structure-based.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from summarization.topic_explainer import format_preserved_section


def _lines(*args):
    return list(args)


# ---------------------------------------------------------------------------
# 1. Three consecutive short sections stay separate
# ---------------------------------------------------------------------------

class TestSectionSeparation:
    def test_three_sections_stay_separate(self):
        # Simulate three sections already split by the pipeline:
        # each section is rendered independently.
        sec_a = format_preserved_section(_lines("B.Tech Electronics, GPA 8.5, 2020-2024"))
        sec_b = format_preserved_section(_lines("Python, C++, SQL"))
        sec_c = format_preserved_section(_lines("Software Intern, Corp A, May-Aug 2023"))
        # Content from one section must not appear in another
        assert "Python" not in sec_a
        assert "GPA" not in sec_b
        assert "Electronics" not in sec_c


# ---------------------------------------------------------------------------
# 2. Heading on its own line (the pipeline emits ### heading separately;
#    format_preserved_section must not re-emit heading text in the body)
# ---------------------------------------------------------------------------

class TestHeadingLine:
    def test_label_line_stays_on_own_line(self):
        # "CGPA: 8.5" is a label:value line - must stay as a single line
        result = format_preserved_section(_lines("CGPA: 8.5"))
        assert "CGPA: 8.5" in result

    def test_labeled_lines_not_joined(self):
        lines = _lines("Duration: 2 months", "Location: Remote", "Role: Intern")
        result = format_preserved_section(lines)
        result_lines = [l for l in result.splitlines() if l.strip()]
        assert len(result_lines) >= 3, f"Labels should not merge: {result}"


# ---------------------------------------------------------------------------
# 3. "&" character survives in heading and body text
# ---------------------------------------------------------------------------

class TestAmpersandPreservation:
    def test_ampersand_in_body(self):
        result = format_preserved_section(
            _lines("Research & Development Intern")
        )
        assert "&" in result, f"& was removed: {result!r}"

    def test_ampersand_in_label(self):
        result = format_preserved_section(
            _lines("Skills & Certifications: Python, AWS")
        )
        assert "&" in result


# ---------------------------------------------------------------------------
# 4. U+02DC (small tilde) before digits becomes "~"
# ---------------------------------------------------------------------------

class TestTildeNormalization:
    def test_small_tilde_before_digit(self):
        result = format_preserved_section(
            _lines("\u02dc10 LPA expected salary")
        )
        assert "~10" in result, f"Expected ~10, got: {result!r}"

    def test_small_tilde_mid_text(self):
        result = format_preserved_section(
            _lines("Score: \u02dc95 percentile")
        )
        assert "~95" in result


# ---------------------------------------------------------------------------
# 5. Contact block appears as Details content (via pipeline integration)
#    Test format_preserved_section directly with contact-like lines.
# ---------------------------------------------------------------------------

class TestContactBlock:
    def test_contact_lines_preserved(self):
        contact_lines = _lines(
            "Alex Johnson",
            "alex.johnson@university.edu",
            "+1-555-0100",
            "linkedin.com/in/alexj",
        )
        result = format_preserved_section(contact_lines)
        assert "Alex Johnson" in result
        assert "alex.johnson@university.edu" in result
        assert "+1-555-0100" in result


# ---------------------------------------------------------------------------
# Phase 1 additional tests
# ---------------------------------------------------------------------------

class TestPhase1Additional:
    def test_single_word_heading_section_not_dropped(self):
        """A section whose heading is a single short word must not be dropped."""
        from summarization.strategies import get_strategy
        s = get_strategy("resume_cv")
        # Single-word body of 5 words still passes should_emit_section
        assert s.should_emit_section("Skills", ["Python C++ SQL React AWS"])

    def test_consecutive_entry_lines_stay_separate(self):
        """Two entry-title lines (dash-separated) must not merge into one."""
        lines = _lines(
            "ProjectAlpha \u2013 Python, Flask \u2013 Completed",
            "ProjectBeta \u2013 React, Node \u2013 Ongoing",
        )
        result = format_preserved_section(lines)
        result_lines = [l for l in result.splitlines() if l.strip()]
        assert len(result_lines) >= 2, f"Entry lines merged: {result}"

    def test_ampersand_survives_clean_text(self):
        """clean_text must not remove an ampersand from body text."""
        from preprocessing.cleaner import clean_text
        text = "Research & Development\nData Structures & Algorithms"
        cleaned = clean_text(text)
        assert "&" in cleaned, f"& was removed by clean_text: {cleaned!r}"

    def test_validator_named_missing_numbers(self):
        """validator warning_note must name actual issues, not a generic message."""
        from summarization.validator import ValidationResult
        r = ValidationResult()
        r.add_issue("Missing number: 94.2 (page 3)")
        note = r.warning_note()
        assert "94.2" in note, f"Issue text not in note: {note!r}"
        assert "Review sections" not in note, "Generic message still present"
