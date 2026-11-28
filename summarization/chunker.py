"""
Section-boundary-aware chunker.

Rules:
  - Never split inside a formula, equation_uncertain, pseudocode,
    list block, or in the middle of a paragraph.
  - Each chunk carries its heading_path and page range.
  - Short documents (all blocks fit in one chunk) are returned as-is.
"""

from __future__ import annotations

_NEVER_SPLIT_TYPES = {"formula", "equation_uncertain", "pseudocode", "list"}
_ATOMIC_TYPES = _NEVER_SPLIT_TYPES | {"paragraph"}

DEFAULT_CHUNK_CHARS = 3000


def chunk_ir(ir_blocks: list[dict], max_chars: int = DEFAULT_CHUNK_CHARS) -> list[dict]:
    """
    Split IR blocks into chunks bounded by max_chars.

    Each chunk is:
    {
        "heading_path": list[str],
        "page_start":   int,
        "page_end":     int,
        "blocks":       list[dict],   # IR blocks
        "text":         str,          # concatenated text for LLM / TF-IDF
    }

    If the whole document fits in one chunk, one chunk is returned.
    """
    if not ir_blocks:
        return []

    chunks: list[dict] = []
    current_blocks: list[dict] = []
    current_chars = 0
    current_heading: list[str] = []
    current_page_start = ir_blocks[0].get("page", 1)

    def flush():
        nonlocal current_blocks, current_chars, current_page_start
        if not current_blocks:
            return
        text_parts = []
        for b in current_blocks:
            if b["type"] not in ("header", "footer", "image_ref"):
                text_parts.append(b["text"])
        chunks.append({
            "heading_path": list(current_heading),
            "page_start": current_page_start,
            "page_end": current_blocks[-1].get("page", current_page_start),
            "blocks": list(current_blocks),
            "text": "\n".join(text_parts),
        })
        current_blocks = []
        current_chars = 0
        # page_start for next chunk
        current_page_start = current_blocks[0].get("page", current_page_start) if current_blocks else current_page_start

    i = 0
    n = len(ir_blocks)
    while i < n:
        block = ir_blocks[i]
        btype = block["type"]
        text_len = len(block.get("text", ""))

        # Update the current heading path when we hit a heading block
        if btype == "heading":
            path = block.get("heading_path", []) + [block["text"]]
            current_heading = path
            current_blocks.append(block)
            current_chars += text_len
            i += 1
            continue

        # Collect atomic blocks that must NOT be split
        if btype in _NEVER_SPLIT_TYPES:
            # Flush current chunk if adding this would exceed the limit
            # BUT only if the current chunk already has content
            if current_chars + text_len > max_chars and current_chars > 0:
                flush()
                current_page_start = block.get("page", current_page_start)
            current_blocks.append(block)
            current_chars += text_len
            i += 1
            continue

        # Regular content
        if current_chars + text_len > max_chars and current_chars > 0:
            flush()
            current_page_start = block.get("page", current_page_start)

        current_blocks.append(block)
        current_chars += text_len
        i += 1

    flush()
    return chunks


def chunks_to_qa_strings(chunks: list[dict]) -> list[str]:
    """
    Convert chunk dicts to flat strings for TF-IDF QA retrieval.
    Format: "Heading > Sub\n\n<text>"
    """
    out = []
    for chunk in chunks:
        path = chunk.get("heading_path", [])
        header = " > ".join(path) if path else "Document"
        body = chunk.get("text", "").strip()
        if body:
            out.append(f"{header}\n\n{body}")
    return out
