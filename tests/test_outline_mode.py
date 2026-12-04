"""
Outline-mode tests: verbatim bullet rendering for slide/lecture documents.
Synthetic text only. Subject-neutral, structure-based.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from summarization.topic_explainer import format_preserved_section


class TestOutlineMode:

    def test_bullets_unchanged_and_in_order(self):
        lines = [
            "- First bullet point content.",
            "- Second bullet point content.",
            "- Third bullet point content.",
        ]
        result = format_preserved_section(lines)
        result_lines = [l for l in result.splitlines() if l.strip()]
        assert "First bullet" in result_lines[0]
        assert "Second bullet" in result_lines[1]
        assert "Third bullet" in result_lines[2]

    def test_continuation_stays_with_bullet(self):
        lines = [
            "- The model processes each input",
            "in batches of fixed size.",
        ]
        result = format_preserved_section(lines)
        combined = " ".join(l for l in result.splitlines() if l.strip())
        assert "processes each input" in combined
        assert "batches" in combined
        # Both parts must be on the same output line (one bullet)
        for l in result.splitlines():
            if l.strip() and "batches" in l:
                assert "processes" in l, "Continuation separated from bullet"

    def test_no_period_added(self):
        lines = ["- Bullet without ending punctuation"]
        result = format_preserved_section(lines)
        # The source had no period — none should be added
        assert not result.rstrip().endswith("punctuation."), \
            f"Period added: {result!r}"

    def test_nothing_dropped(self):
        lines = [
            "- Item one.",
            "- Item two.",
            "- Item three.",
            "- Item four.",
            "- Item five.",
        ]
        result = format_preserved_section(lines)
        for item in ["Item one", "Item two", "Item three", "Item four", "Item five"]:
            assert item in result, f"{item} was dropped"

    def test_similar_bullets_both_survive(self):
        """Two bullets with identical first halves but different endings
        must both appear in the output."""
        lines = [
            "- The channel changes over time due to",
            "movement of the receiver.",
            "- The channel changes over time due to",
            "movement of the scatterers.",
        ]
        result = format_preserved_section(lines)
        assert "receiver" in result, "First variant dropped"
        assert "scatterers" in result, "Second variant dropped"

    def test_slide_title_not_merged_with_bullet(self):
        """A heading followed by a bullet must not merge them."""
        lines = [
            "Channel Impulse Response",
            "- Sum of multiple signal copies.",
            "- Constructive and destructive interference.",
        ]
        result = format_preserved_section(lines)
        bullets = [l for l in result.splitlines() if l.strip().startswith("-")]
        assert len(bullets) >= 2
        for b in bullets:
            assert "Impulse Response" not in b, "Title merged into bullet"
