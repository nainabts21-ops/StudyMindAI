"""
Phase 1: block-boundary sentinel tests.
Synthetic blocks only - no PDF names or document-specific content.
Rules verified:
- Lines from different source blocks are never joined by clean_text
- Wrapped lines within one block still join
- The sentinel never appears in output
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from preprocessing.cleaner import clean_text


_SEP = "\x01BLOCK\x01"
_HDR = "\x01HEADING\x01"


def _join(*blocks):
    """Simulate pipeline flat_text: blocks separated by block-boundary sentinels."""
    return "\n".join("\n".join(lines) + "\n" + _SEP for lines in blocks)


class TestBlockBoundary:

    def test_different_blocks_not_joined(self):
        """Two blocks on different pages that don't end with punctuation
        must stay on separate lines after clean_text."""
        # Block 1: ends without terminal punctuation
        # Block 2: starts with a capital (would normally merge)
        flat = _join(
            ["The proposed method achieves higher accuracy"],
            ["Compared to prior work the improvement is significant"],
        )
        result = clean_text(flat)
        lines = [l for l in result.splitlines() if l.strip()]
        # Both lines must survive as separate entries
        assert any("proposed method" in l for l in lines), "Block 1 lost"
        assert any("Compared to prior" in l for l in lines), "Block 2 lost"
        # They must NOT be on the same line
        for l in lines:
            assert not ("proposed method" in l and "Compared to prior" in l), \
                f"Blocks merged across boundary: {l!r}"

    def test_wrapped_lines_within_block_still_join(self):
        """Wrapped lines inside a single block (no sentinel between them)
        still merge into one line when the first has no terminal punct."""
        flat = (
            "The algorithm processes each node\n"
            "in the graph using a queue structure.\n"
            + _SEP
        )
        result = clean_text(flat)
        lines = [l for l in result.splitlines() if l.strip()]
        assert any("processes each node in the graph" in l for l in lines), \
            f"Wrapped lines not joined: {lines}"

    def test_sentinel_never_in_output(self):
        """The block-boundary sentinel must never appear in clean_text output."""
        flat = _join(
            ["First block content here"],
            ["Second block content here"],
        )
        result = clean_text(flat)
        assert "\x01BLOCK\x01" not in result, "Sentinel leaked into output"
        assert "\x01" not in result, "Control character leaked into output"

    def test_block_sentinel_stripped_by_clean_text(self):
        """clean_text must consume BLOCK sentinels; they must not appear in output."""
        flat = (
            "First block line one\n"
            "first block line two\n"
            + _SEP + "\n"
            + "Second block line one\n"
            + _SEP + "\n"
        )
        result = clean_text(flat)
        assert "\x01BLOCK\x01" not in result, f"BLOCK sentinel in output: {result!r}"
        # Content must still be present
        assert "First block" in result
        assert "Second block" in result

    def test_heading_sentinel_removed_at_pipeline_level(self):
        """After generate_summary, neither sentinel appears in the final output."""
        from unittest.mock import patch
        from tests.fixtures import _page, _blk
        from extraction.layout import classify_document_blocks
        from pipeline import generate_summary

        pages = [_page(1, [
            _blk("Section One", "heading", font_size=14, bold_ratio=0.9),
            _blk("Body text for section one, enough words to pass filters."),
            _blk("Section Two", "heading", font_size=14, bold_ratio=0.9),
            _blk("Body text for section two, enough words to pass filters."),
        ])]
        pages = classify_document_blocks(pages)
        with patch("pipeline.load_models", return_value=None):
            with patch("pipeline.generate_topic_explanation",
                       side_effect=lambda h, lines, **kw: " ".join(lines[:2]) if lines else ""):
                result = generate_summary(pages)
        assert "\x01" not in result, f"Control character in output: {result!r}"
        assert "\x01HEADING\x01" not in result
        assert "\x01BLOCK\x01" not in result

    def test_three_blocks_all_separate(self):
        """Three consecutive blocks without terminal punctuation each stay separate."""
        flat = _join(
            ["First block no punct"],
            ["Second block no punct"],
            ["Third block no punct"],
        )
        result = clean_text(flat)
        lines = [l for l in result.splitlines() if l.strip()]
        assert len(lines) >= 3, f"Expected 3+ lines, got: {lines}"
