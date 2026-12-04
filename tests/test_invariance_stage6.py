"""
Stage 6 invariance tests.
Synthetic documents with identical structure, 3 different subject fields
per document type. Asserts classification, strategy, section plan,
section boundaries, and block typing are identical across the 3 fields.

Reuses the variant builders defined in test_phase3_routing.py and
test_subject_invariance.py (structure-only helpers, no subject vocab
in production code).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from classification.doc_classifier import classify_document
from summarization.strategies import get_strategy
from extraction.ir_builder import ir_to_sections, build_ir, make_ir_block
from extraction.layout import classify_block_with_layout, estimate_body_font_size

# Reuse the 3-field variant builders (identical structure per type)
from tests.test_phase3_routing import (
    PAPER_VARIANTS, LECTURE_VARIANTS, REPORT_VARIANTS, SYLLABUS_VARIANTS,
)
from tests.test_subject_invariance import RESUME_VARIANTS


ALL_TYPES = [
    ("resume",          RESUME_VARIANTS),
    ("lecture notes",   LECTURE_VARIANTS),
    ("research paper",  PAPER_VARIANTS),
    ("report",          REPORT_VARIANTS),
    ("syllabus",        SYLLABUS_VARIANTS),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _classification(pages):
    return classify_document(pages)["primary"]


def _strategy_title(pages):
    return get_strategy(classify_document(pages)["primary"]).heading_title


def _section_plan(pages):
    return get_strategy(classify_document(pages)["primary"]).section_plan


def _section_headings(pages):
    """Section boundaries from the IR (heading-typed blocks are hard cuts)."""
    ir = build_ir(pages)
    return [h for h, _ in ir_to_sections(ir)]


def _block_type_sequence(pages):
    """Block typing for every text block, in document order."""
    body = estimate_body_font_size(pages)
    seq = []
    for page in pages:
        for block in page.get("blocks", []):
            if block.get("type") != "text":
                continue
            bt, _ = classify_block_with_layout(block, body)
            seq.append(bt)
    return seq


# ---------------------------------------------------------------------------
# Invariance across 3 subject fields, per document type
# ---------------------------------------------------------------------------

class TestInvarianceStage6:

    @pytest.mark.parametrize("type_label,variants", ALL_TYPES, ids=[t[0] for t in ALL_TYPES])
    def test_classification_identical(self, type_label, variants):
        types = [_classification(v) for v in variants]
        assert len(set(types)) == 1, \
            f"{type_label}: classification differs across subjects: {types}"

    @pytest.mark.parametrize("type_label,variants", ALL_TYPES, ids=[t[0] for t in ALL_TYPES])
    def test_strategy_identical(self, type_label, variants):
        titles = [_strategy_title(v) for v in variants]
        assert len(set(titles)) == 1, \
            f"{type_label}: strategy differs across subjects: {titles}"

    @pytest.mark.parametrize("type_label,variants", ALL_TYPES, ids=[t[0] for t in ALL_TYPES])
    def test_section_plan_identical(self, type_label, variants):
        plans = [tuple(_section_plan(v)) for v in variants]
        assert len(set(plans)) == 1, \
            f"{type_label}: section plan differs across subjects"

    @pytest.mark.parametrize("type_label,variants", ALL_TYPES, ids=[t[0] for t in ALL_TYPES])
    def test_block_typing_identical(self, type_label, variants):
        seqs = [tuple(_block_type_sequence(v)) for v in variants]
        assert len(set(seqs)) == 1, \
            f"{type_label}: block typing differs across subjects"

    def test_section_boundaries_identical(self):
        """Section boundary count must match across 3 research-paper fields."""
        counts = [len(_section_headings(v)) for v in PAPER_VARIANTS]
        assert len(set(counts)) == 1, \
            f"Section boundary counts differ: {counts}"

    def test_no_subject_leakage_between_fields(self):
        """A resume in one field must not classify as a paper in another."""
        from classification.doc_classifier import classify_document
        for v in RESUME_VARIANTS:
            r = classify_document(v)
            assert r["primary"] not in {"research_paper", "timetable", "syllabus"}, \
                f"Resume misclassified: {r['primary']}"
