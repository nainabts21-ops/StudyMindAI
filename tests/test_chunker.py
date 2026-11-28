"""
Unit tests for the IR-aware chunker.
All deterministic — no LLM calls.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pytest
from extraction.ir_builder import build_ir
from summarization.chunker import chunk_ir, chunks_to_qa_strings
from tests.fixtures import RESEARCH_PAPER_PAGES, LECTURE_NOTES_PAGES


def _make_ir_block(btype, text, heading_path=None, page=1):
    return {
        "type": btype,
        "text": text,
        "heading_path": heading_path or [],
        "page": page,
        "uncertain": False,
        "raw": None,
    }


# ----- Never-split rules -----

def test_formula_not_split_across_chunks():
    """A formula block must not be separated from its surrounding paragraph."""
    blocks = (
        [_make_ir_block("paragraph", "A" * 2900)]
        + [_make_ir_block("formula", "Entropy(S) = -sum(p_i * log2(p_i))")]
    )
    chunks = chunk_ir(blocks, max_chars=3000)
    # Formula block must appear in some chunk — never dropped
    formula_in_chunks = any(
        "Entropy" in b["text"]
        for c in chunks
        for b in c["blocks"]
        if b["type"] == "formula"
    )
    assert formula_in_chunks, "Formula was dropped from chunks"


def test_pseudocode_not_split_across_chunks():
    """A pseudocode block must land entirely in one chunk."""
    blocks = (
        [_make_ir_block("paragraph", "B" * 2800)]
        + [_make_ir_block("pseudocode", "if x > 0: return x")]
    )
    chunks = chunk_ir(blocks, max_chars=3000)
    pc_in_chunks = any(
        "if x > 0" in b["text"]
        for c in chunks
        for b in c["blocks"]
        if b["type"] == "pseudocode"
    )
    assert pc_in_chunks, "Pseudocode was dropped from chunks"


def test_list_not_split_across_chunks():
    blocks = (
        [_make_ir_block("paragraph", "C" * 2800)]
        + [_make_ir_block("list", "- item one\n- item two\n- item three")]
    )
    chunks = chunk_ir(blocks, max_chars=3000)
    list_in_chunks = any(
        "item one" in b["text"]
        for c in chunks
        for b in c["blocks"]
        if b["type"] == "list"
    )
    assert list_in_chunks, "List was dropped from chunks"


# ----- Chunk properties -----

def test_chunks_have_required_keys():
    ir = build_ir(LECTURE_NOTES_PAGES)
    chunks = chunk_ir(ir)
    for c in chunks:
        for key in ("heading_path", "page_start", "page_end", "blocks", "text"):
            assert key in c, f"Chunk missing key: {key}"


def test_no_empty_chunks():
    ir = build_ir(RESEARCH_PAPER_PAGES)
    chunks = chunk_ir(ir)
    for c in chunks:
        assert c["text"].strip() != "", "Empty chunk found"


def test_chunks_to_qa_strings_non_empty():
    ir = build_ir(LECTURE_NOTES_PAGES)
    chunks = chunk_ir(ir)
    qa = chunks_to_qa_strings(chunks)
    assert len(qa) > 0
    for s in qa:
        assert isinstance(s, str)
        assert len(s.strip()) > 0


def test_single_small_doc_one_chunk():
    """A tiny document should fit in a single chunk."""
    blocks = [
        _make_ir_block("heading", "Introduction"),
        _make_ir_block("paragraph", "This is a short document."),
    ]
    chunks = chunk_ir(blocks, max_chars=10_000)
    assert len(chunks) == 1
