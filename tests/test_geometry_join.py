"""
Geometry-based block continuation join tests.
Synthetic blocks only. Subject-neutral, structure-based.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from extraction.block_join import join_continuation_blocks


def _blk(text, bt="paragraph", x0=72.0, y0=100.0, y1=112.0,
         x1=500.0, fs=11.0):
    return {
        "type": "text",
        "text": text,
        "block_type": bt,
        "bbox": (x0, y0, x1, y1),
        "font_size": fs,
    }


class TestGeometryJoin:

    def test_lowercase_continuation_joins_different_x0(self):
        """B starts lowercase → joins even when x0 differs."""
        a = _blk("The result depends on the choice of", x0=72.0, y0=100.0, y1=112.0)
        b = _blk("threshold and the sampling rate.",    x0=120.0, y0=114.0, y1=126.0)
        result = join_continuation_blocks([a, b])
        assert len(result) == 1
        assert "threshold" in result[0]["text"]

    def test_same_x0_unfinished_line_joins(self):
        """A has no terminal punct + same x0 → join."""
        a = _blk("The method is based on a standard",  x0=72.0, y0=100.0, y1=112.0)
        b = _blk("Statistical framework for estimation.", x0=72.0, y0=114.0, y1=126.0)
        result = join_continuation_blocks([a, b])
        assert len(result) == 1
        assert "Statistical framework" in result[0]["text"]

    def test_separate_bullets_do_not_join(self):
        """Two bullet lines must not join."""
        a = _blk("- First item in the list.", x0=72.0, y0=100.0, y1=112.0)
        b = _blk("- Second item in the list.", x0=72.0, y0=114.0, y1=126.0)
        result = join_continuation_blocks([a, b])
        assert len(result) == 2

    def test_heading_then_capitalized_body_no_join(self):
        """Heading followed by body starting with capital must NOT join."""
        a = _blk("Section One", bt="heading", x0=72.0, y0=100.0, y1=116.0, fs=14.0)
        b = _blk("Body text begins here.", bt="paragraph", x0=72.0, y0=120.0, y1=132.0, fs=11.0)
        result = join_continuation_blocks([a, b])
        # Heading is a no-join type; must remain separate
        assert len(result) == 2

    def test_large_gap_no_join(self):
        """Large vertical gap (> 0.6 * line_height) → no join."""
        a = _blk("First block ends here.",   x0=72.0, y0=100.0, y1=112.0)
        b = _blk("second block starts here.", x0=72.0, y0=200.0, y1=212.0)
        result = join_continuation_blocks([a, b])
        assert len(result) == 2

    def test_arrow_definition_joins(self):
        """A line starting with an arrow symbol joins to the preceding definition."""
        a = _blk("Each component has three parameters", x0=72.0, y0=100.0, y1=112.0)
        b = _blk("\u2192 delay value",                  x0=72.0, y0=114.0, y1=126.0)
        result = join_continuation_blocks([a, b])
        assert len(result) == 1
        assert "delay value" in result[0]["text"]

    def test_different_pages_do_not_join(self):
        """Blocks on different pages are processed separately; never joined."""
        # Simulate two separate calls (one per page)
        page1_blocks = [_blk("The analysis continues", x0=72.0, y0=100.0, y1=112.0)]
        page2_blocks = [_blk("on the next page.",       x0=72.0, y0=50.0,  y1=62.0)]
        r1 = join_continuation_blocks(page1_blocks)
        r2 = join_continuation_blocks(page2_blocks)
        assert len(r1) == 1 and len(r2) == 1
        # Text from page 2 must not be in page 1 result
        assert "next page" not in r1[0]["text"]


class TestIRIntegration:
    """Joined blocks reach the IR as single blocks."""

    def test_wrapped_sentence_is_one_ir_block(self):
        from tests.fixtures import _page
        from extraction.ir_builder import build_ir
        from extraction.block_join import join_continuation_blocks
        import config as _cfg

        pages = [_page(1, [
            {"type": "text", "text": "The result depends on the choice of",
             "block_type": "paragraph", "type_confidence": 0.6,
             "font_size": 11.0, "bold_ratio": 0.0,
             "bbox": (72.0, 100.0, 500.0, 112.0), "reading_order": 0},
            {"type": "text", "text": "threshold and sampling strategy.",
             "block_type": "paragraph", "type_confidence": 0.6,
             "font_size": 11.0, "bold_ratio": 0.0,
             "bbox": (72.0, 114.0, 500.0, 126.0), "reading_order": 1},
        ])]
        if _cfg.RULE_GEOMETRY_JOIN:
            pages = [dict(p, blocks=join_continuation_blocks(p.get("blocks", [])))
                     for p in pages]
        ir = build_ir(pages)
        para_texts = [b["text"] for b in ir if b["type"] == "paragraph"]
        assert any("threshold" in t and "depends on" in t for t in para_texts), \
            f"Wrapped blocks not joined in IR: {para_texts}"

    def test_heading_body_not_joined_in_ir(self):
        from tests.fixtures import _page
        from extraction.ir_builder import build_ir
        from extraction.block_join import join_continuation_blocks
        import config as _cfg

        pages = [_page(1, [
            {"type": "text", "text": "Introduction",
             "block_type": "heading", "type_confidence": 0.85,
             "font_size": 14.0, "bold_ratio": 0.9,
             "bbox": (72.0, 100.0, 500.0, 116.0), "reading_order": 0},
            {"type": "text", "text": "This section describes the approach.",
             "block_type": "paragraph", "type_confidence": 0.6,
             "font_size": 11.0, "bold_ratio": 0.0,
             "bbox": (72.0, 120.0, 500.0, 132.0), "reading_order": 1},
        ])]
        if _cfg.RULE_GEOMETRY_JOIN:
            pages = [dict(p, blocks=join_continuation_blocks(p.get("blocks", [])))
                     for p in pages]
        ir = build_ir(pages)
        headings = [b for b in ir if b["type"] == "heading"]
        paras = [b for b in ir if b["type"] == "paragraph"]
        assert headings and paras
        assert not any("describes" in h["text"] for h in headings)
