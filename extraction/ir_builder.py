"""
Structured Intermediate Representation (IR) builder.

Runs after extract_document() + classify_document_blocks() and produces
a richer IR that every downstream stage reads instead of raw block dicts.

Each IR block carries:
  - type         : heading | paragraph | formula | pseudocode | list |
                   table_row | image_ref | equation_uncertain | footer | header
  - text         : cleaned text content
  - heading_path : list of ancestor headings e.g. ["Introduction", "Motivation"]
  - page         : 1-indexed page number
  - uncertain    : bool — if True, extraction confidence was low
  - raw          : original block dict (preserved for debug)

Structural guarantees:
  - Every content block stays attached to its governing heading path.
  - Blocks never move to a different section.
  - Uncertain blocks are flagged, not silently dropped.
  - Headers / footers are detected and excluded from body.
  - Multi-column reading order is preserved as PyMuPDF delivers it
    (left-column blocks come before right-column blocks by default
     when extracted with get_text("dict")).
"""

from __future__ import annotations
import re
import logging
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IR block constructor
# ---------------------------------------------------------------------------

def make_ir_block(
    block_type: str,
    text: str,
    heading_path: list[str],
    page: int,
    uncertain: bool = False,
    raw: Any = None,
) -> dict:
    return {
        "type": block_type,
        "text": text,
        "heading_path": list(heading_path),
        "page": page,
        "uncertain": uncertain,
        "raw": raw,
    }


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_ir(pages: list[dict]) -> list[dict]:
    """
    Convert classified page/block data into a flat list of IR blocks.

    Parameters
    ----------
    pages : list[dict]
        Output of extract_document() after classify_document_blocks().

    Returns
    -------
    list[dict]
        Flat list of IR blocks in document reading order.
    """
    ir: list[dict] = []
    heading_path: list[str] = []

    for page in pages:
        page_num = page.get("page", 0)

        for block in page.get("blocks", []):
            # Skip non-text types that carry no content
            btype_raw = block.get("type", "")
            if btype_raw in ("image", "other"):
                # Preserve image reference for caption matching
                ir.append(make_ir_block(
                    block_type="image_ref",
                    text="[Image]",
                    heading_path=heading_path,
                    page=page_num,
                    raw=block,
                ))
                continue

            classified = block.get("block_type", "paragraph")

            # Noise — already stripped by mark_repeated_page_noise
            if classified in ("running_header", "running_footer"):
                ir.append(make_ir_block(
                    block_type="header" if classified == "running_header" else "footer",
                    text=block.get("text", "").strip(),
                    heading_path=[],
                    page=page_num,
                    raw=block,
                ))
                continue

            text = block.get("text", "").strip()
            if not text:
                continue

            confidence = block.get("type_confidence", 0.6)
            uncertain = (confidence < 0.5)

            if classified == "heading":
                # Update heading path
                heading_text = _clean_heading(text)
                heading_level = _infer_heading_level(block, heading_path)
                # Pop headings at same or deeper level before pushing
                heading_path = _update_heading_path(heading_path, heading_level, heading_text)
                ir.append(make_ir_block(
                    block_type="heading",
                    text=heading_text,
                    heading_path=list(heading_path[:-1]),  # path = ancestors
                    page=page_num,
                    uncertain=uncertain,
                    raw=block,
                ))

            elif classified == "formula":
                # Flag low-confidence formula extractions
                from detectors.formulas import formula_is_reliable
                is_reliable = formula_is_reliable(text)
                ir.append(make_ir_block(
                    block_type="formula" if is_reliable else "equation_uncertain",
                    text=text,
                    heading_path=list(heading_path),
                    page=page_num,
                    uncertain=(not is_reliable),
                    raw=block,
                ))

            elif classified == "pseudocode":
                ir.append(make_ir_block(
                    block_type="pseudocode",
                    text=text,
                    heading_path=list(heading_path),
                    page=page_num,
                    raw=block,
                ))

            elif classified == "list":
                ir.append(make_ir_block(
                    block_type="list",
                    text=text,
                    heading_path=list(heading_path),
                    page=page_num,
                    uncertain=uncertain,
                    raw=block,
                ))

            elif classified in ("paragraph", "text"):
                ir.append(make_ir_block(
                    block_type="paragraph",
                    text=text,
                    heading_path=list(heading_path),
                    page=page_num,
                    uncertain=uncertain,
                    raw=block,
                ))

            else:
                # Unknown block type — treat as paragraph
                ir.append(make_ir_block(
                    block_type="paragraph",
                    text=text,
                    heading_path=list(heading_path),
                    page=page_num,
                    uncertain=uncertain,
                    raw=block,
                ))

    return ir


# ---------------------------------------------------------------------------
# IR → section list (heading, [lines]) conversion for existing pipeline
# ---------------------------------------------------------------------------

def ir_to_sections(ir: list[dict]) -> list[tuple[str, list[str]]]:
    """
    Convert an IR block list into the (heading, [lines]) format consumed
    by the existing pipeline so the two can coexist during the transition.

    Heading path is collapsed to the leaf heading.
    """
    from collections import OrderedDict
    sections: OrderedDict = OrderedDict()
    current_heading = "Overview"
    current_lines: list[str] = []

    for block in ir:
        btype = block["type"]
        text = block["text"]

        if btype == "heading":
            # Save previous
            if current_lines:
                sections[current_heading] = sections.get(current_heading, []) + current_lines
                current_lines = []
            current_heading = text
        elif btype in ("header", "footer", "image_ref"):
            continue
        elif btype == "equation_uncertain":
            # Mark as uncertain in the text stream so downstream can handle it
            current_lines.append(f"[uncertain equation: {text}]")
        elif btype == "formula":
            current_lines.append(text)
        elif btype == "pseudocode":
            current_lines.append(text)
        else:
            current_lines.append(text)

    # Flush last section
    if current_lines:
        sections[current_heading] = sections.get(current_heading, []) + current_lines

    return list(sections.items())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_heading(text: str) -> str:
    text = text.strip()
    # Remove markdown heading markers if present
    text = re.sub(r'^#+\s+', '', text)
    return text


def _infer_heading_level(block: dict, current_path: list[str]) -> int:
    """
    Estimate heading depth (1=top, 2=sub, 3=sub-sub) from font size info
    when available.  Falls back to depth heuristics based on length.
    """
    font_size = block.get("font_size")
    # We use the block's own font_size relative to typical body text.
    # Without body_font_size in context here we use coarse thresholds.
    if font_size:
        if font_size >= 20:
            return 1
        if font_size >= 15:
            return 2
        return 3

    # Fallback: short uppercase headings are usually top-level
    text = block.get("text", "")
    if text.isupper() or len(text.split()) <= 3:
        return 1
    return 2


def _update_heading_path(path: list[str], level: int, heading: str) -> list[str]:
    """
    Maintain a heading stack.  Level 1 resets the whole path.
    Level 2 replaces everything at depth ≥ 2, etc.
    """
    # Trim path to level-1 slots
    new_path = path[:level - 1]
    new_path.append(heading)
    return new_path
