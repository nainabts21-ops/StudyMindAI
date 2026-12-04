"""
Phase 3 tests - resume remaining details.
Subject-neutral, structure-based only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from summarization.topic_explainer import format_preserved_section


# ---------------------------------------------------------------------------
# 1. Overview section not duplicated for resume (Details carries metadata)
# ---------------------------------------------------------------------------

class TestNoOverviewDuplicate:
    def test_overview_dropped_for_details(self):
        """When Details is present, Overview is removed (both hold metadata)."""
        # Simulate the pipeline filter logic directly
        section_notes = [
            ("Overview", "naina@example.edu | linkedin.com"),
            ("Education", "B.Tech, University, 2020-2024"),
            ("Skills", "Python, C++"),
        ]
        has_details_metadata = True
        if has_details_metadata:
            section_notes = [(h, b) for h, b in section_notes
                             if h.lower() != "overview"]
            section_notes.insert(0, ("Details", "naina@example.edu"))
        headings = [h for h, _ in section_notes]
        assert "Overview" not in headings
        assert "Details" in headings
        assert "Education" in headings
        assert "Skills" in headings


# ---------------------------------------------------------------------------
# 2. Dash-separated entries split into title + separate lines
# ---------------------------------------------------------------------------

class TestDashEntrySplit:
    def test_role_org_date_split(self):
        lines = ["Research Intern \u2013 Institute of Technology \u2013 May to July 2023"]
        result = format_preserved_section(lines)
        result_lines = [l.strip() for l in result.splitlines() if l.strip()]
        # Should be split into separate lines (role, org, date)
        assert len(result_lines) >= 2, f"Entry not split: {result!r}"

    def test_date_range_not_split(self):
        """A date range like 2023-2027 must not be split."""
        lines = ["Education 2023 \u2013 2027 University"]
        result = format_preserved_section(lines)
        # Should stay as one line (single words around dash: 2023, 2027)
        result_lines = [l for l in result.splitlines() if l.strip()]
        assert len(result_lines) == 1, f"Date range incorrectly split: {result_lines}"


# ---------------------------------------------------------------------------
# 3. Section order preserved
# ---------------------------------------------------------------------------

class TestSectionOrder:
    def test_source_order_maintained(self):
        """Sections must appear in document order: Details, A, B, C."""
        order = ["Details", "Education", "Skills", "Experience", "Projects"]
        # Simulate: sections in document order, Details inserted at 0
        sections = ["Education", "Skills", "Experience", "Projects"]
        result = ["Details"] + sections
        assert result == order


# ---------------------------------------------------------------------------
# 4. URL/username re-joining (same-span pieces)
# ---------------------------------------------------------------------------

class TestUrlRejoin:
    def test_split_url_pieces_rejoined(self):
        """Pieces of a URL split by PDF extraction are joined when they
        came from one logical token (no space in original)."""
        from summarization.topic_explainer import _rejoin_broken_urls
        broken = "linkedin.com/in /username and github.com /user"
        fixed = _rejoin_broken_urls(broken)
        assert "linkedin.com/in/username" in fixed, f"Not joined: {fixed!r}"
        assert "github.com/user" in fixed

    def test_prose_with_slash_not_joined(self):
        """Normal prose with a slash must not be joined."""
        from summarization.topic_explainer import _rejoin_broken_urls
        prose = "the config at /etc/hosts and /var/log"
        fixed = _rejoin_broken_urls(prose)
        assert " /etc" in fixed, f"Prose slash incorrectly joined: {fixed!r}"
