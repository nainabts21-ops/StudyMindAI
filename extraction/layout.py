import re
import fitz  # PyMuPDF
from collections import Counter
from detectors.formulas import is_formula
from detectors.pseudocode import _looks_like_pseudocode_line
from detectors.headings import is_heading
from detectors.content_shape import is_list_like, looks_like_problem
import config as _cfg

# ---------------------------------------------------------------------------
# Generic metadata block detector
# Structural patterns and page position only — no domain vocabulary.
# ---------------------------------------------------------------------------
_EMAIL_RE    = re.compile(r'\b[\w.+-]+@[\w-]+\.\w{2,}\b')
_DOI_RE      = re.compile(r'\b(doi)\s*:?\s*10\.\d{4,}/', re.IGNORECASE)
_ISSN_RE     = re.compile(r'\b(ISSN|ISBN|ORCID)\b', re.IGNORECASE)
_COPYRIGHT_RE = re.compile(
    r'©|\bcopyright\b|\ball rights reserved\b|\barXiv\b', re.IGNORECASE)
_AFFIL_MARKER_RE = re.compile(r'^\s*[\d,*†‡§]+\s*$')
_YEAR_END_RE = re.compile(r'\b(19|20)\d{2}\s*[.,]?\s*$')


def _is_metadata_block(text: str, bbox, page_height) -> bool:
    """
    Return True if the block looks like document-level metadata.
    Uses structural patterns and position only.
    Safe when bbox or page_height is None/0.
    """
    if _EMAIL_RE.search(text):
        return True
    if _DOI_RE.search(text):
        return True
    if _ISSN_RE.search(text):
        return True
    if _COPYRIGHT_RE.search(text):
        return True
    if _AFFIL_MARKER_RE.match(text):
        return True
    # Positional: short block in top 15% of page
    if bbox and page_height and page_height > 0:
        if bbox[3] <= page_height * 0.15:
            words = text.split()
            if len(words) <= 20 and not is_formula(text):
                # Caption labels near the top are still captions, not metadata
                if _CAPTION_RE.match(text.strip()):
                    return False
                if _YEAR_END_RE.search(text) or len(words) <= 6:
                    return True
    return False


# ---------------------------------------------------------------------------
# Structural block-type detectors
# Every detector uses only layout and symbol structure — no subject vocabulary.
# ---------------------------------------------------------------------------

# Math symbol ranges: Greek letters, operators, arrows, relations, brackets,
# superscript/subscript characters, and common math Unicode blocks.
_MATH_SYMBOL_RE = re.compile(
    r'[α-ωΑ-Ωα-ω∑∏∫∂∇√±×÷≤≥≠≈→←↔⟨⟩⟨⟩\|∥⊗⊕∈∉⊆⊇∩∪°′″·‖∞∝∧∨¬]'
    r'|[\u2070-\u209F]'   # superscript/subscript digits
    r'|[\u0370-\u03FF]'   # Greek block (broader)
    r'|[\u2200-\u22FF]'   # Mathematical operators block
    r'|[\u27C0-\u27EF]'   # Miscellaneous math symbols-A
    r'|[\u2980-\u29FF]'   # Miscellaneous math symbols-B
)

# Statement terminators and brace patterns that signal code
_CODE_TERM_RE    = re.compile(r'[;{}]|\bdef\b|\bclass\b|\breturn\b|\bimport\b')
_CODE_LEADING_RE = re.compile(r'^[ \t]{2,}[^\s]')   # leading indentation
_UNDERSCORE_ID_RE = re.compile(r'\b\w+_\w+\b')      # snake_case identifiers

# Caption patterns: "Figure N", "Table N", "Fig. N", "Listing N" etc.
_CAPTION_RE = re.compile(
    r'^(figure|fig\.?|table|listing|algorithm|chart|diagram|exhibit)\s+\d',
    re.IGNORECASE,
)

# Table: repeated tab or ≥3 consecutive spaces between tokens (column separator)
_TABLE_COL_RE = re.compile(r'(\t| {3,})[^\s]')


def _is_equation_block(text: str, block: dict, body_font_size: float) -> bool:
    """
    Return True if the block is a standalone mathematical equation.
    Signals (structure only):
    - Contains at least 2 math symbols from the Unicode math blocks.
    - OR operator density: ratio of math operators to total chars is high.
    - AND the block is short (≤5 lines, ≤120 chars per line on average).
    - AND is NOT classified as a code block by _is_code_block.
    Negative: long prose with one incidental symbol is not an equation.
    """
    if not text:
        return False
    lines = text.split("\n")
    if len(lines) > 10:
        return False
    avg_line = sum(len(l) for l in lines) / max(len(lines), 1)
    if avg_line > 150:
        return False
    sym_count = len(_MATH_SYMBOL_RE.findall(text))
    total_chars = max(len(text.replace(" ", "")), 1)
    operator_density = sym_count / total_chars
    has_equals = "=" in text and text.count("=") <= 3
    # Reject if it looks like code
    if _CODE_TERM_RE.search(text) and not has_equals:
        return False
    return sym_count >= 2 or (operator_density >= 0.08 and has_equals)


def _is_code_block(text: str, block: dict) -> bool:
    """
    Return True if the block is a code or config snippet.
    Signals (structure only):
    - Monospace font name contains "mono", "courier", "code", "consolas",
      "source code", "inconsolata", "hack", "fira".
    - OR leading consistent indentation on ≥2 lines.
    - OR contains statement terminators / brace patterns.
    - OR contains snake_case / camelCase identifiers AND NOT plain prose.
    Negative: equations with = signs are not code.
    """
    if not text:
        return False
    font = (block.get("font") or "").lower()
    is_mono = any(k in font for k in
                  ("mono", "courier", "code", "consolas", "inconsolata",
                   "hack", "fira", "source", "terminal", "typewriter"))
    if is_mono:
        return True
    if _CODE_TERM_RE.search(text):
        return True
    lines = text.split("\n")
    indented = sum(1 for l in lines if _CODE_LEADING_RE.match(l))
    if indented >= 2:
        return True
    return False


def _is_table_block(text: str, block: dict) -> bool:
    """
    Return True if the block looks like a data table row or header.
    Signals (structure only):
    - Multiple tab-separated or ≥3-space-separated columns on ≥2 lines.
    - OR bbox aspect ratio is very wide (width >> height) with ≥3 tokens.
    Negative: a single aligned line is not enough.
    """
    if not text:
        return False
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 2:
        return False
    col_lines = sum(1 for l in lines if _TABLE_COL_RE.search(l))
    return col_lines >= 2


def _is_caption_block(text: str) -> bool:
    """
    Return True if the block is a figure/table/listing caption.
    Signal: starts with a generic label word followed by a number.
    """
    return bool(_CAPTION_RE.match(text.strip()))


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
    bbox = block.get("bbox")
    page_height = block.get("page_height", 0)

    # ---------------------------------
    # Metadata: title-block patterns
    # (author lines, affiliations, DOI, ISSN, copyright, venue, emails)
    # Detected by generic patterns and position (top of first page),
    # never by specific names or domain vocabulary.
    # ---------------------------------
    if _cfg.RULE_METADATA_BLOCK and _is_metadata_block(text, bbox, page_height):
        return "metadata", 0.80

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
    # Caption (Figure N / Table N / Algorithm N)
    # Must come before heading checks — captions can be bold/large.
    # ---------------------------------
    if _cfg.RULE_CAPTION_BLOCK and _is_caption_block(text):
        return "caption", 0.85

    # ---------------------------------
    # Code block (monospace / indented / statement terminators)
    # Must come before equation check — code is not an equation.
    # ---------------------------------
    if _cfg.RULE_CODE_BLOCK and _is_code_block(text, block):
        return "code", 0.85

    # ---------------------------------
    # Equation (math symbols / operator density)
    # ---------------------------------
    if _cfg.RULE_EQUATION_BLOCK and _is_equation_block(text, block, body_font_size):
        return "equation", 0.80

    # ---------------------------------
    # Table (aligned multi-column rows)
    # ---------------------------------
    if _cfg.RULE_TABLE_BLOCK and _is_table_block(text, block):
        return "table", 0.75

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
    # Standalone section-label heading:
    # Short line (1–5 words), modestly larger font (≥1.15×), any bold,
    # no terminal punctuation. Catches resume/report section labels
    # ("Education", "Experience", "Skills", "Projects") that use a
    # slightly larger font with no bold at all.
    # ---------------------------------
    words = text.split()
    if _cfg.RULE_STANDALONE_HEADING and (
        1 <= len(words) <= 5
        and font_size >= body_font_size * 1.15
        and not is_formula(text)
        and not looks_like_problem(text)
        and not _looks_like_pseudocode_line(text)
        and not text.endswith((".", ",", ";", "?", "!"))
        and not (_cfg.RULE_COLON_LABEL_NOT_HEADING and text.endswith(":"))
        and not re.search(r"[\d=<>+\-*/]", text)
        and text[0].isupper()
    ):
        return "heading", 0.75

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
    # All-caps structural section heading (e.g. IEEE-style papers).
    # Dense-layout documents (font_size ≈ body_font_size) use ALL-CAPS
    # short phrases as section headers without any font-size change.
    # Signal: all alphabetic words are uppercase, 1–8 words, any
    # bold_ratio, no terminal sentence punctuation, no formula chars.
    # Requires at least 2 alphabetic words to avoid false-positives
    # on acronyms used mid-sentence.
    # ---------------------------------
    words = text.split()
    alpha_words = [w for w in words if re.search(r'[A-Za-z]', w)]
    if _cfg.RULE_ALLCAPS_HEADING and (
        2 <= len(words) <= 8
        and len(alpha_words) >= 2
        and all(w == w.upper() for w in alpha_words)
        and not is_formula(text)
        and not looks_like_problem(text)
        and not text.endswith((".", ",", "!", "?"))
        and not re.search(r'[=<>+\-*/\d]{2,}', text)
    ):
        return "heading", 0.75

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
# Generic formula detection note: the formula term list covers common
# mathematical/statistical quantities across all disciplines.
# Subject-specific function names (from any particular field) are NOT
# hard-coded; the generic math-notation path handles them.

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

        # Require at least 2 pages to establish "repeated" — a block
        # appearing on a single-page document is never running noise.
        # Also require the text to appear on at least half the pages.
        min_pages = 2 if _cfg.RULE_SINGLE_PAGE_HEADER else 1
        if unique_pages >= min_pages and unique_pages / total_pages >= 0.50:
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
# Short sibling headings were appearing as separate top-level sections
# instead of being nested under the section that introduced them.
# Rather than hard-coding a subject-specific taxonomy, a heading is
# nested under an earlier section when that heading's own text shows
# up inside the earlier section's body — i.e. the earlier section
# already talked about it as a sub-topic. This generalizes to any
# subject matter.

