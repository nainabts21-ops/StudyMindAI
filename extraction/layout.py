import re
import fitz  # PyMuPDF
from collections import Counter
from detectors.formulas import is_formula
from detectors.pseudocode import _looks_like_pseudocode_line
from detectors.headings import is_heading
from detectors.content_shape import is_list_like, looks_like_problem

def estimate_body_font_size(pages):
    """
    Estimate body font size using text blocks that look like normal
    explanatory content, not headings or titles.

    Hard cap at 18pt: slide decks often have all text at 24-32pt, which
    would make body_font_size = 28 and require 33.6pt for heading detection
    — only the very largest title ever qualifies. Capping at 18pt ensures
    the relative thresholds work for slide decks as well as documents.
    """

    candidates = []

    for page in pages:
        for block in page.get("blocks", []):
            if block.get("type") != "text":
                continue

            text = block.get("text", "").strip()
            size = block.get("font_size")
            bold_ratio = block.get("bold_ratio", 0.0)

            if not text or not size:
                continue

            words = text.split()

            # Body text is usually reasonably long and not strongly bold.
            # The len(words) >= 8 guard prevents short heading-adjacent
            # fragments (single words, labels, stray bullets) from
            # polluting the body-font histogram.
            if bold_ratio < 0.8 and len(words) >= 8:
                weight = min(
                    max(len(words), 1),
                    20
                )

                candidates.extend(
                    [round(size, 1)] * weight
                )

    if not candidates:
        return 11.0

    estimated = Counter(candidates).most_common(1)[0][0]

    # Cap: never treat a font larger than 18pt as "body" — slide decks
    # use large fonts throughout but their body text is still semantically
    # distinct from their headings.
    return min(estimated, 18.0)

def classify_block_with_layout(block, body_font_size):
    """
    Classify a block using both text and layout information.

    Returns:
        (block_type, confidence)
    """

    text = block.get("text", "").strip()

    if not text:
        return "empty", 1.0

    font_size = block.get("font_size") or body_font_size
    bold_ratio = block.get("bold_ratio", 0.0)

    # ---------------------------------
    # Formula
    # ---------------------------------
    if is_formula(text):
        return "formula", 0.90

    # ---------------------------------
    # Pseudocode / code
    # ---------------------------------
    if _looks_like_pseudocode_line(text):
        return "pseudocode", 0.85

    # ---------------------------------
    # Strong heading signal:
    # significantly larger font AND bold
    # ---------------------------------
    if (
        bold_ratio >= 0.80
        and font_size >= body_font_size * 1.20
        and 1 < len(text.split()) <= 12
        and not is_formula(text)
        and not looks_like_problem(text)
        and not _looks_like_pseudocode_line(text)
        and not re.search(r"[=<>≤≥+\-*/]", text)
        and not text.endswith((".", ",", ";", ":", "?", "!"))
    ):
        return "heading", 0.85

    # ---------------------------------
    # Bold heading signal: larger font, moderately bold
    # ---------------------------------
    if (
        font_size >= body_font_size * 1.30
        and bold_ratio >= 0.50
        and 1 < len(text.split()) <= 15
        and not is_formula(text)
        and not looks_like_problem(text)
        and not _looks_like_pseudocode_line(text)
        and not re.search(r"[=<>≤≥+\-*/]", text)
        and not text.endswith((".", ",", ";", ":", "?", "!"))
    ):
        return "heading", 0.85

    # ---------------------------------
    # Text + layout fallback:
    # modest size bump with text-heuristic confirmation
    # ---------------------------------
    if (
        is_heading(text)
        and font_size >= body_font_size * 1.15
        and bold_ratio >= 0.30
        and not is_formula(text)
        and not looks_like_problem(text)
        and not _looks_like_pseudocode_line(text)
    ):
        return "heading", 0.70

    # ---------------------------------
    # Non-bold large font heading:
    # Slide-deck titles and section headers are often NOT bold —
    # the font size alone is the signal.  Require a larger size
    # ratio (1.40×) and stricter text heuristics to compensate for
    # the absent bold signal.
    # ---------------------------------
    if (
        font_size >= body_font_size * 1.40
        and bold_ratio < 0.30          # this branch is specifically for non-bold
        and is_heading(text)
        and not is_formula(text)
        and not looks_like_problem(text)
        and not _looks_like_pseudocode_line(text)
        and len(text.split()) <= 12
    ):
        return "heading", 0.65

    # ---------------------------------
    # List / bullet content
    # ---------------------------------
    if is_list_like(text):
        return "list", 0.75

    # ---------------------------------
    # Problem / question
    # ---------------------------------
    if looks_like_problem(text):
        return "problem", 0.70

    # ---------------------------------
    # Default
    # ---------------------------------
    return "paragraph", 0.60

def classify_document_blocks(pages):
    """
    Classify extracted document blocks using
    text + layout information.
    """

    body_font_size = estimate_body_font_size(pages)

    print(
        f"Detected body font size: {body_font_size}"
    )

    for page in pages:

        for block in page.get("blocks", []):

            if block.get("type") != "text":
                continue

            text = block.get("text", "").strip()

            if not text:
                continue

            block_type, confidence = classify_block_with_layout(
                block,
                body_font_size
            )

            block["block_type"] = block_type
            block["type_confidence"] = confidence

    # Detect repeated headers and footers.
    pages = mark_repeated_page_noise(pages)

    return pages


def assess_page_quality(pdf_path):
    """
    Detect pages where native text extraction may be incomplete.

    This does NOT perform OCR.
    It only identifies suspicious pages for future recovery.
    """
    doc = fitz.open(pdf_path)
    results = []

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        images = page.get_images(full=True)
        drawings = page.get_drawings()

        text_chars = len(text)

        suspicious = (
            text_chars < 50
            and (len(images) > 0 or len(drawings) > 0)
        )

        results.append({
            "page": page_num,
            "text_chars": text_chars,
            "image_count": len(images),
            "drawing_count": len(drawings),
            "needs_visual_recovery": suspicious
        })

    doc.close()
    return results


# =====================================
# FORMULA EXTRACTION (lightweight, no model needed)
# =====================================
# FIX #2 / #7 (review): the old right_digits > 6 threshold let worked
# examples like "Range = 78-55 = 23" through, because that RHS only has
# 6 digits. A *definition* formula ("Range = Maximum - Minimum") always
# has variable names on the right side; a worked *example* substitution
# never does. So instead of counting digits, reject any RHS that has no
# letters at all — that's a strictly more reliable signal.

# Rewrite (review round 2, #1): the old letters-on-both-sides heuristic
# still let three kinds of junk through:
#   - code/constructor calls: "binarizer 1 = Binarizer(35)", "color lb =
#     LabelBinarizer()", "Std dev = sqrt(51.88) = 7.20"
#   - instructional worked-example lines: "Step 1: Calculate i=(k/100)xN"
#   - OCR-mangled fragments: "Mean= M=" (two "=" signs, broken layout)
# A real *definition* formula is a single assignment whose left side
# names one specific, recognizable statistical quantity. Anchoring to a
# whitelist of known quantities is far more reliable than trying to
# regex-detect every flavor of junk.
# Ordered most-specific-first so e.g. "interquartile range" resolves to
# the "iqr" bucket rather than the generic "range" bucket.
#
# FIX (review round 3, item #9): the whitelist was stats-only, so a
# decision-tree deck's actual formulas (Entropy, Information Gain, Gini
# Index, Gain Ratio) never matched and got dropped entirely, while the
# review asked for exactly those to show up in the Formulas section.

def normalize_repeated_text(text):
    """
    Normalize text so repeated headers/footers
    can be detected across pages.
    """

    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)

    # Normalize page numbers.
    text = re.sub(
        r"\bpage\s+\d+(\s+of\s+\d+)?\b",
        "page",
        text
    )

    # Remove standalone numbers.
    text = re.sub(r"\b\d+\b", "", text)

    # Remove punctuation.
    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


def detect_repeated_page_noise(pages):
    """
    Detect text that repeatedly appears near the
    top or bottom of multiple pages.
    """

    occurrences = {}

    total_pages = max(len(pages), 1)

    for page in pages:

        page_number = page.get("page")
        page_height = page.get("height", 0)

        for block in page.get("blocks", []):

            if block.get("type") != "text":
                continue

            text = block.get("text", "").strip()
            bbox = block.get("bbox")  # Fix #2: was `box`, never used as `bbox`

            if not text or not bbox or not page_height:
                continue

            y0 = bbox[1]
            y1 = bbox[3]

            position = None

            # Top 10% = possible header
            if y1 <= page_height * 0.10:
                position = "header"

            # Bottom 10% = possible footer
            elif y0 >= page_height * 0.90:
                position = "footer"

            if position is None:
                continue

            normalized = normalize_repeated_text(text)

            if not normalized:
                continue

            key = (position, normalized)

            occurrences.setdefault(
                key,
                []
            ).append(page_number)

    noise_keys = set()

    for key, page_numbers in occurrences.items():

        unique_pages = len(set(page_numbers))

        # If it appears on at least half the pages,
        # treat it as repeated page noise.
        if unique_pages / total_pages >= 0.50:
            noise_keys.add(key)

    return noise_keys


def mark_repeated_page_noise(pages):
    """
    Mark repeated headers and footers in the block metadata.
    """

    noise_keys = detect_repeated_page_noise(pages)

    for page in pages:

        page_height = page.get("height", 0)

        for block in page.get("blocks", []):

            if block.get("type") != "text":
                continue

            text = block.get("text", "").strip()
            bbox = block.get("bbox")

            if not text or not bbox or not page_height:
                continue

            position = None

            if bbox[3] <= page_height * 0.10:
                position = "header"

            elif bbox[1] >= page_height * 0.90:
                position = "footer"

            if position is None:
                continue

            key = (
                position,
                normalize_repeated_text(text)
            )

            if key in noise_keys:

                if position == "header":
                    block["block_type"] = "running_header"
                else:
                    block["block_type"] = "running_footer"

                block["type_confidence"] = 0.95

    return pages
# =====================================
# HEADING HIERARCHY
# =====================================
# Review item #8: headings like "ID3", "Hunt's Algorithm", "Information
# Gain" were siblings of the broad topic they actually belong under
# ("Tree Induction"), producing a flat list instead of a topic tree.
# Rather than hard-coding a domain-specific taxonomy (which would only
# work for this one deck), a heading is nested under an earlier section
# when that heading's own text shows up inside the earlier section's
# body — i.e. the earlier section already talked about it as a
# sub-topic. This generalizes to any subject matter.

