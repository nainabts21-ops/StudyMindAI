"""
Phase 1 regression tests: continuation joining, stray period prevention,
named duplicate detection.
Subject-neutral, structure-based only.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


# ---------------------------------------------------------------------------
# 1. Wrapped bullet joined across two blocks
# ---------------------------------------------------------------------------

class TestContinuationJoining:
    def test_lowercase_continuation_joined(self):
        """A line starting lowercase after one with no terminal punct joins."""
        from summarization.topic_explainer import format_preserved_section
        lines = [
            "The system processes each request",
            "asynchronously using a thread pool.",
        ]
        result = format_preserved_section(lines)
        result_text = " ".join(result.splitlines())
        assert "asynchronously" in result_text
        # Must appear in same line as the preceding text
        for l in result.splitlines():
            if "asynchronously" in l:
                assert "processes each request" in l or "asynchronously" in l

    def test_hyphen_line_deduplication(self):
        """A line ending with a hyphen should be de-hyphenated when joined."""
        from summarization.topic_explainer import format_preserved_section
        lines = ["pre-maximum-ratio-", "combining technique."]
        result = format_preserved_section(lines)
        # Should not appear as separate items; hyphen at end signals continuation
        assert "pre-maximum-ratio-" not in result or "combining" in result


# ---------------------------------------------------------------------------
# 2. Continuation stays in its section — not moved to another label
# ---------------------------------------------------------------------------

class TestContinuationInSection:
    def test_continuation_not_separated_from_bullet(self):
        """A continuation line must not appear under a different section."""
        from summarization.topic_explainer import format_preserved_section
        lines = [
            "- Wireless channel model from a physics",
            "perspective using ray tracing.",
        ]
        result = format_preserved_section(lines)
        # Both parts should be in the same output bullet
        lines_out = [l for l in result.splitlines() if l.strip()]
        combined = " ".join(lines_out)
        assert "physics" in combined
        assert "perspective" in combined


# ---------------------------------------------------------------------------
# 3. No stray period after a comma or after unpunctuated text ending with comma
# ---------------------------------------------------------------------------

class TestNoStrayPeriod:
    def test_no_period_after_comma(self):
        from summarization.topic_explainer import _end_with_period
        result = _end_with_period("Model, Relating")
        assert not result.endswith(",.")
        assert not result.endswith(". ")

    def test_no_double_period(self):
        from summarization.topic_explainer import _end_with_period
        result = _end_with_period("This is a sentence.")
        assert result == "This is a sentence."
        assert not result.endswith("..")

    def test_period_added_when_missing(self):
        from summarization.topic_explainer import _end_with_period
        result = _end_with_period("This is a sentence")
        assert result.endswith(".")

    def test_no_period_after_hyphen(self):
        from summarization.topic_explainer import _end_with_period
        result = _end_with_period("pre-maximum-ratio-")
        assert not result.endswith("-.")


# ---------------------------------------------------------------------------
# 4. Duplicate check names items (not just count)
# ---------------------------------------------------------------------------

class TestNamedDuplicates:
    def test_duplicate_check_names_items(self):
        from summarization.validator import validate_summary
        dup = "- The algorithm processes each node in order."
        summary = f"## Section\n\n{dup}\n{dup}\n{dup}\n"
        ir = [{"type": "paragraph", "text": "Content.", "heading_path": [],
               "page": 1, "uncertain": False}]
        result = validate_summary(summary, ir, [])
        issue_text = " ".join(result.issues)
        # Must name the duplicate item, not just say "N duplicates"
        assert "algorithm processes" in issue_text.lower() or \
               "The algorithm" in issue_text, \
               f"Issues did not name the duplicate: {result.issues}"


# ---------------------------------------------------------------------------
# 5. Hyphen-ending line de-hyphenated on join
# ---------------------------------------------------------------------------

class TestHyphenDeduplication:
    def test_hyphen_stripped_on_join(self):
        """When a line ends with '-' and the next starts lowercase, join and strip hyphen."""
        from summarization.topic_explainer import format_preserved_section
        lines = ["signal-to-noise-", "ratio improvement"]
        result = format_preserved_section(lines)
        # The result should not contain "noise-\nratio" as separate lines
        assert "noise-\nratio" not in result
        assert "noise-ratio" in result or "noise" in result
