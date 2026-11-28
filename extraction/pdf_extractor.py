import fitz  # PyMuPDF
from collections import Counter
import os
import logging

logger = logging.getLogger(__name__)

# Maximum PDF file size to process (20 MB)
MAX_PDF_SIZE_BYTES = 20 * 1024 * 1024

def extract_document(pdf_path):
    """
    Layout-aware PDF extraction.

    Extracts:
    - text
    - bounding box
    - page number
    - font information
    - image/drawing metadata

    Keeps the existing page -> blocks structure so the
    downstream classifier and summarizer continue working.

    Raises:
        ValueError  — encrypted, corrupted, or oversized PDF
        RuntimeError — unexpected extraction error
    """

    # Size guard
    file_size = os.path.getsize(pdf_path)
    if file_size > MAX_PDF_SIZE_BYTES:
        raise ValueError(
            f"PDF is too large ({file_size / 1024 / 1024:.1f} MB). "
            f"Maximum supported size is {MAX_PDF_SIZE_BYTES / 1024 / 1024:.0f} MB."
        )

    import fitz

    pages = []

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Could not open PDF — it may be corrupted or in an unsupported format.") from e

    # Encrypted PDF guard
    if doc.is_encrypted:
        doc.close()
        raise ValueError(
            "This PDF is password-protected. Please provide an unlocked version."
        )

    try:
        for page_number, page in enumerate(doc, start=1):

            page_dict = page.get_text("dict")

            blocks = []

            for block in page_dict.get("blocks", []):

                block_type = block.get("type", 0)

                # --------------------------------------------------
                # TEXT BLOCK
                # --------------------------------------------------

                if block_type == 0:

                    lines = []

                    font_sizes = []
                    font_names = []
                    bold_count = 0
                    span_count = 0

                    for line in block.get("lines", []):

                        line_text_parts = []

                        for span in line.get("spans", []):

                            text = span.get("text", "")

                            if not text:
                                continue

                            line_text_parts.append(text)

                            # Font metadata
                            size = span.get("size")

                            if size is not None:
                                font_sizes.append(size)

                            font_name = span.get("font")

                            if font_name:
                                font_names.append(font_name)

                            # PyMuPDF flags contain style information.
                            # Keep the raw flags as well because different
                            # PDFs encode font properties differently.
                            flags = span.get("flags", 0)

                            span_count += 1

                            # Common PyMuPDF bold flag detection
                            if flags & 16:
                                bold_count += 1

                        line_text = "".join(line_text_parts).rstrip()

                        if line_text.strip():
                            lines.append(line_text)

                    text = "\n".join(lines).strip()

                    if not text:
                        continue

                    # Average font size
                    avg_font_size = (
                        sum(font_sizes) / len(font_sizes)
                        if font_sizes
                        else None
                    )

                    # Most common font
                    dominant_font = None

                    if font_names:
                        from collections import Counter
                        dominant_font = Counter(font_names).most_common(1)[0][0]

                    bold_ratio = (
                        bold_count / span_count
                        if span_count > 0
                        else 0.0
                    )

                    blocks.append({
                        "block_id": f"p{page_number:03d}_b{len(blocks):03d}",

                        "type": "text",
                        "text": text,

                        "bbox": block.get("bbox"),
                        "page": page_number,

                        "font_size": avg_font_size,
                        "font": dominant_font,
                        "bold_ratio": bold_ratio,

                        "reading_order": len(blocks),

                        "block_type": None,
                        "type_confidence": 0.0,

                        "section_id": None,
                        "parent_block_id": None,

                        "raw_block": block,
                    })

                # --------------------------------------------------
                # IMAGE BLOCK
                # --------------------------------------------------

                elif block_type == 1:

                    blocks.append({
                        "type": "image",
                        "text": "",
                        "bbox": block.get("bbox"),
                        "page": page_number,

                        "width": block.get("width"),
                        "height": block.get("height"),
                        "image": block.get("image"),
                        "ext": block.get("ext"),

                        "raw_block": block,
                    })

                # --------------------------------------------------
                # OTHER / UNKNOWN BLOCK
                # --------------------------------------------------

                else:

                    blocks.append({
                        "type": "other",
                        "text": "",
                        "bbox": block.get("bbox"),
                        "page": page_number,
                        "raw_block": block,
                    })

            # ------------------------------------------------------
            # DRAWING / VECTOR INFORMATION
            # ------------------------------------------------------

            drawings = page.get_drawings()

            # Store drawing metadata separately.
            # We are NOT attempting OCR/math extraction yet.
            drawing_data = []

            for drawing in drawings:

                drawing_data.append({
                    "bbox": drawing.get("rect"),
                    "items": drawing.get("items"),
                    "type": drawing.get("type"),
                    "fill": drawing.get("fill"),
                    "color": drawing.get("color"),
                    "width": drawing.get("width"),
                })

            # ------------------------------------------------------
            # PAGE STATISTICS
            # ------------------------------------------------------

            text_chars = sum(
                len(block.get("text", ""))
                for block in blocks
                if block.get("type") == "text"
            )

            image_count = sum(
                1
                for block in blocks
                if block.get("type") == "image"
            )

            pages.append({
                "page": page_number,
                "blocks": blocks,

                # New layout information
                "drawings": drawing_data,

                # Useful for Tier-2 quality analysis later
                "text_chars": text_chars,
                "image_count": image_count,
                "drawing_count": len(drawing_data),

                "width": page.rect.width,
                "height": page.rect.height,
            })

    finally:
        doc.close()

    return pages

def extract_text_from_pdf(pdf_path):
    """
    Backward-compatible wrapper for the Streamlit app.
    Returns plain extracted text only.
    """

    pages = extract_document(pdf_path)

    text_parts = []

    for page in pages:
        for block in page.get("blocks", []):
            if block.get("type") != "text":
                continue

            text = block.get("text", "").strip()

            if text:
                text_parts.append(text)

    return "\n".join(text_parts)
# =====================================
# LAYOUT-AWARE BLOCK CLASSIFICATION
# =====================================

from collections import Counter


