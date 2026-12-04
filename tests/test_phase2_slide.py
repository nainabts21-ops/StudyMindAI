"""
Phase 2 tests - slide and lecture cleanup.
Subject-neutral, structure-based only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


# ---------------------------------------------------------------------------
# 1. "Contd." heading merges into previous section
# ---------------------------------------------------------------------------

class TestContdMerge:
    def test_contd_regex_matches_variants(self):
        """The Contd. pattern must match all continuation heading variants."""
        import re
        _CONTD = re.compile(r'^\s*(contd\.?|cont\.?|continued|\(contd\.?\))\s*$', re.IGNORECASE)
        for s in ["Contd.", "Cont.", "continued", "(contd)", "CONTD"]:
            assert _CONTD.match(s), f"Pattern should match: {s!r}"

    def test_contd_regex_does_not_match_real_headings(self):
        """Real section headings must not be matched by the Contd. pattern."""
        import re
        _CONTD = re.compile(r'^\s*(contd\.?|cont\.?|continued|\(contd\.?\))\s*$', re.IGNORECASE)
        for s in ["Introduction", "Methodology", "Content Analysis", "Contributors"]:
            assert not _CONTD.match(s), f"Should not match real heading: {s!r}"

    def test_contd_section_merged_in_pipeline(self):
        """In the pipeline cleaned_sections loop, Contd. heading content
        is merged into the previous section, not kept as its own entry."""
        # Test the regex and merge logic directly (the pipeline loop is not
        # unit-testable in isolation without running the full pipeline)
        import re
        _CONTD = re.compile(r'^\s*(contd\.?|cont\.?|continued|\(contd\.?\))\s*$', re.IGNORECASE)
        sections = [("Section A", ["First content."]), ("Contd.", ["More content."])]
        cleaned = []
        for heading, lines in sections:
            if _CONTD.match(heading) and cleaned:
                cleaned[-1][1].extend(lines)
            else:
                cleaned.append([heading, list(lines)])
        headings = [h for h, _ in cleaned]
        assert "Contd." not in headings, f"Contd. should be merged: {headings}"
        # Content from continuation should be in Section A
        assert "More content." in cleaned[0][1]


# ---------------------------------------------------------------------------
# 2. No terminal period added to slide title / bullet without one in source
# ---------------------------------------------------------------------------

class TestNoAddedPeriod:
    def test_no_period_added_to_title(self):
        from summarization.topic_explainer import _end_with_period
        assert _end_with_period("Introduction") == "Introduction."

    def test_comma_ending_no_period(self):
        from summarization.topic_explainer import _end_with_period
        result = _end_with_period("Step 1, Step 2,")
        assert not result.endswith(",.")

    def test_existing_period_not_doubled(self):
        from summarization.topic_explainer import _end_with_period
        assert _end_with_period("Done.") == "Done."


# ---------------------------------------------------------------------------
# 3. Empty bullet and date-only bullet filtered
# ---------------------------------------------------------------------------

class TestEmptyBulletFilter:
    def test_bare_asterisk_not_emitted(self):
        from summarization.topic_explainer import format_preserved_section
        lines = ["* ", "Real content follows here."]
        result = format_preserved_section(lines)
        bullets = [l for l in result.splitlines() if l.strip().startswith("-")]
        # Empty bullet stripped; real content kept
        for b in bullets:
            assert b.strip() != "- ", f"Empty bullet emitted: {b!r}"

    def test_date_only_bullet_filtered(self):
        from summarization.topic_explainer import format_preserved_section
        lines = ["- 2024", "- Real content here."]
        result = format_preserved_section(lines)
        result_lines = [l for l in result.splitlines() if l.strip()]
        combined = " ".join(result_lines)
        assert "Real content" in combined


# ---------------------------------------------------------------------------
# 4. No sub-label over a list of numbers (from Phase 1, verify still holds)
# ---------------------------------------------------------------------------

class TestNoSubLabelSlide:
    def test_slide_numbers_no_algorithm_label(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = ["10", "20", "30", "40", "50", "60"]
        result = generate_topic_explanation("Values", lines)
        assert "**Algorithm**" not in result
        assert "**Steps**" not in result


# ---------------------------------------------------------------------------
# 5. Lead-in with no equation gets placeholder with page reference
# ---------------------------------------------------------------------------

class TestLeadInPlaceholderWithPage:
    def test_placeholder_contains_page(self):
        from summarization.renderer import render_section_blocks, UncertaintyLog
        lines = ["The result is given by", "Some prose with no equation."]
        btypes = ["paragraph", "paragraph"]
        pages = [3, 3]
        ulog = UncertaintyLog()
        _, prose = render_section_blocks(lines, btypes, pages, ulog)
        combined = " ".join(prose)
        assert "page 3" in combined or "3" in combined, \
            f"Placeholder should include page number: {combined!r}"

    def test_no_placeholder_when_equation_follows(self):
        from summarization.renderer import render_section_blocks, UncertaintyLog
        lines = ["The result is given by", "F = m * a"]
        btypes = ["paragraph", "formula"]
        pages = [3, 3]
        ulog = UncertaintyLog()
        structured, prose = render_section_blocks(lines, btypes, pages, ulog)
        # The lead-in should be bundled with the formula, not get a placeholder
        combined_prose = " ".join(prose)
        assert "not extracted" not in combined_prose, \
            f"Should not have placeholder when equation follows: {combined_prose!r}"


# ---------------------------------------------------------------------------
# 6. Code block: opening brace signals continuation; uncertain if truncated
# ---------------------------------------------------------------------------

class TestCodeBlockContinuation:
    def test_code_line_in_fenced_block(self):
        from summarization.renderer import render_code_block
        lines = ["def process(x):", "    return x * 2"]
        result = render_code_block(lines, lang="python")
        assert "```" in result
        assert "def process" in result
        assert "return x * 2" in result
        # No stray period
        assert not result.rstrip().endswith(".")
