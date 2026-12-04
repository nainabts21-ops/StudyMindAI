"""
Structural guards for the topic explainer and renderer.
All rules are based on document structure only - no subject vocabulary.
Every rule is behind a flag in config.py (default ON).

ASCII-only source file; non-ASCII characters in regex strings are written
as \\uXXXX escapes so the file is safe on any locale.
"""
import re
import config as _cfg
from typing import Optional

# ---------------------------------------------------------------------------
# 1. STRUCTURAL label gating
#    Decides whether a sub-label (Definition, Example, Formula, Steps,
#    Explanation, Overview) is structurally warranted for a set of lines.
#    Returns True only when the content matches the label by structure.
# ---------------------------------------------------------------------------

# Definition: "X is/are defined as", "X means", "X refers to",
#             or a bold term "**Term**" followed by its meaning.
_DEFN_RE = re.compile(
    r'\b(is|are)\s+(defined\s+as|called|known\s+as|referred\s+to\s+as)'
    r'|\brefers?\s+to\b'
    r'|\bmeans?\s+that\b'
    r'|\bdenotes?\b',
    re.IGNORECASE,
)
_BOLD_TERM_RE = re.compile(r'^\*\*[^*]{1,40}\*\*\s*[:—-]')

# Example: starts with "Example", "Problem", bare "Q" or "Q." numbering
_EXAMPLE_START_RE = re.compile(
    r'^\s*(example|problem|q\.?\s*\d|\bq\b\s*\d)',
    re.IGNORECASE,
)

# Reference/bibliography line: "[N]", "(Author, Year)", edition/publisher
_REF_LINE_RE = re.compile(
    r'^\s*(\[\d{1,3}\]|\(\w[^)]{0,40}\d{4}\))'
    r'|\b(edition|publisher|press|journal|vol\.|pp\.)\b',
    re.IGNORECASE,
)

# Syllabus-like line: "Unit N", "Module N", "CO\d", "PO\d", credit hours
_SYLLABUS_LINE_RE = re.compile(
    r'^\s*(unit|module|co\s*\d|po\s*\d|credit|lecture\s+hour)',
    re.IGNORECASE,
)

# Ordered/numbered list (genuine steps)
_NUMBERED_LINE_RE = re.compile(r'^\s*(\d+[\).]\s|[a-z]\.\s)', re.IGNORECASE)


def _reference_density(lines):
    """Fraction of lines that look like bibliography / reference entries."""
    if not lines:
        return 0.0
    hits = sum(1 for l in lines if _REF_LINE_RE.search(l))
    return hits / len(lines)


def _syllabus_density(lines):
    """Fraction of lines that look like a syllabus or course-outline list."""
    if not lines:
        return 0.0
    hits = sum(1 for l in lines if _SYLLABUS_LINE_RE.search(l))
    return hits / len(lines)


def label_is_warranted(label: str, lines: list) -> bool:
    """
    Return True only when `label` is structurally justified by `lines`.
    If False, the caller should use the document's own heading instead.
    Gated by STUDYMIND_RULE_LABEL_GATING.
    """
    if not _cfg.RULE_LABEL_GATING:
        return True
    if not lines:
        return False

    # Reference / bibliography blocks must never get these labels
    if _reference_density(lines) >= 0.4:
        return False

    # Syllabus-like lists must never get Definition / Explanation
    if label in ("Definition", "Explanation", "Overview"):
        if _syllabus_density(lines) >= 0.3:
            return False

    if label == "Definition":
        return any(_DEFN_RE.search(l) or _BOLD_TERM_RE.match(l) for l in lines)

    if label in ("Explanation", "Overview"):
        # Suppress sub-labels on short sections (< 4 prose sentences) —
        # slide sections are typically 1-3 bullets; a sub-label would just
        # echo the heading with no added structure.
        prose_sents = [l for l in lines if len(l.split()) >= 5
                       and not l.strip().startswith("-")]
        if len(prose_sents) < 4:
            return False

    if label == "Example":
        return any(_EXAMPLE_START_RE.match(l) for l in lines)

    if label == "Formula":
        from detectors.formulas import is_formula
        return any(is_formula(l) for l in lines)

    if label == "Steps":
        numbered = sum(1 for l in lines if _NUMBERED_LINE_RE.match(l))
        return numbered >= 2

    # Explanation / Overview / Concept: always allowed when not blocked above
    return True


def reference_heading(lines: list) -> Optional[str]:
    """
    If lines look like a reference list, return a suitable structural heading
    ("References") so the caller can avoid putting them under generic labels.
    Returns None if lines are not a reference list.
    """
    if not _cfg.RULE_LABEL_GATING:
        return None
    if _reference_density(lines) >= 0.4:
        return "References"
    return None


# ---------------------------------------------------------------------------
# 2. LEAD-IN bundling
#    A prose sentence that ends with a lead-in phrase should be kept
#    directly together with the following equation/code/table block.
# ---------------------------------------------------------------------------

_LEAD_IN_RE = re.compile(
    # Equation-specific lead-ins only: "is," / "given by" / "as:" / "following:"
    # A bare ":" at end of a line is NOT a lead-in (it usually precedes a list).
    r'(is,|given\s+by|as\s*:|following\s*:|=>)\s*$',
    re.IGNORECASE,
)


def has_lead_in(line: str) -> bool:
    """True when the line ends with a lead-in that expects a block to follow."""
    return bool(_LEAD_IN_RE.search(line.rstrip()))


# ---------------------------------------------------------------------------
# 3. CODE block detection (supplement to block typer)
#    Structural signals only.
# ---------------------------------------------------------------------------

_CODE_LINE_RE = re.compile(
    r'^(#pragma|#include|#define|//)'       # directive / comment
    r'|[;{}\s]\s*$'                          # ends with ; or { or }
    r'|\w+\s*\([^)]*\)\s*[;{]?\s*$'         # call or signature ending ; or {
    r'|=\s*\w+\s*\([^)]*\)',                 # assignment of a call result
    re.IGNORECASE,
)
_CODE_UNDERSCORE_RE = re.compile(r'\b\w+_\w+\b.*\(')  # snake_case + parentheses


def is_code_line(line: str) -> bool:
    """
    True if the line structurally looks like code (not prose).
    Structural signals only: directive prefix, statement terminators,
    assignment with function call, snake_case identifiers with parens.
    Prose sentences (ending with . ? ! with no terminators) stay False.
    """
    s = line.strip()
    if not s:
        return False
    # Directive
    if re.match(r'^(#pragma|#include|#define|//)', s, re.IGNORECASE):
        return True
    # Ends with statement terminator
    if s.endswith((';', '{', '}')):
        return True
    # Assignment of a call: "x = func(...)"
    if re.search(r'=\s*\w+\s*\([^)]*\)', s):
        return True
    # snake_case identifier with parentheses (function call/definition)
    if _CODE_UNDERSCORE_RE.search(s):
        return True
    return False


def strip_stray_trailing_dot(text: str) -> str:
    """
    Remove a trailing dot added after a cut-off code/equation line.
    Only removes the dot when the line otherwise ends with a non-sentence
    terminator (a word character, digit, brace, bracket, or semicolon
    preceding the dot).
    """
    if not _cfg.RULE_STRIP_STRAY_DOT:
        return text
    return re.sub(r'([A-Za-z0-9_\}\]\);])\.\s*$', r'\1', text)


# ---------------------------------------------------------------------------
# 4. SLIDE deck detection
#    Structural signal: many pages with few words each; large font blocks
#    at top of page; short average line count per page.
# ---------------------------------------------------------------------------

def looks_like_slide_deck(pages: list) -> bool:
    """
    Return True when the document looks like a slide deck.
    Signal: average words per page <= 120 AND >= 60% of pages have
    at least one block with font_size >= 1.5x the median block font.
    Pure structural, no subject vocabulary.
    Gated by STUDYMIND_RULE_SLIDE_DETECT.
    """
    if not _cfg.RULE_SLIDE_DETECT or not pages:
        return False
    total_words = 0
    large_font_pages = 0
    for page in pages:
        blocks = page.get("blocks", [])
        page_text = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        total_words += len(page_text.split())
        sizes = [b.get("font_size", 0) for b in blocks if b.get("font_size")]
        if sizes:
            median = sorted(sizes)[len(sizes) // 2]
            if any(s >= median * 1.5 for s in sizes):
                large_font_pages += 1
    avg_words = total_words / max(len(pages), 1)
    large_ratio = large_font_pages / max(len(pages), 1)
    return avg_words <= 120 and large_ratio >= 0.6


def slide_title_line(block_lines: list, page_blocks: list) -> Optional[str]:
    """
    For a slide page, return the topmost short line (the slide title).
    'Topmost' = lowest bbox[1] (y-coordinate) among lines <= 10 words.
    Falls back to first short line if bbox is unavailable.
    Gated by STUDYMIND_RULE_SLIDE_DETECT.
    """
    if not _cfg.RULE_SLIDE_DETECT:
        return None
    candidates = []
    for b in page_blocks:
        if b.get("type") != "text":
            continue
        text = b.get("text", "").strip()
        if not text or len(text.split()) > 10:
            continue
        bbox = b.get("bbox") or (0, 9999, 0, 9999)
        candidates.append((bbox[1], text))
    if candidates:
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]
    return None


# ---------------------------------------------------------------------------
# 5. MATH Unicode normalisation
#    Maps Mathematical Alphanumeric Symbols (U+1D400-U+1D7FF) to plain
#    ASCII or Greek so they survive Markdown rendering.
#    Greek letters (U+0370-U+03FF) are kept as-is (they render correctly).
#    Minus sign U+2212 becomes ASCII hyphen-minus.
#    Only applied inside equation-typed blocks and math-operator lines.
#    Gated by STUDYMIND_RULE_MATH_UNICODE_NORM.
# ---------------------------------------------------------------------------

# Build a normalisation table for the most common math alphanumeric ranges.
# Ranges (each is 26 letters or 10 digits, in order):
#   1D400 math bold capital A-Z   -> A-Z
#   1D41A math bold small a-z     -> a-z
#   1D434 math italic capital A-Z -> A-Z
#   1D44E math italic small a-z   -> a-z  (1D455 is missing; skip)
#   1D468 math bold italic A-Z    -> A-Z
#   1D482 math bold italic a-z    -> a-z
#   1D6A8 math bold capital Greek letters handled via combining
# This covers the common cases; others fall through unchanged.

def _build_math_norm_table():
    table = {}
    ranges = [
        (0x1D400, 'A', 26), (0x1D41A, 'a', 26),   # bold
        (0x1D434, 'A', 26), (0x1D44E, 'a', 26),   # italic (skip hole at 1D455)
        (0x1D468, 'A', 26), (0x1D482, 'a', 26),   # bold italic
        (0x1D49C, 'A', 26), (0x1D4B6, 'a', 26),   # script
        (0x1D504, 'A', 26), (0x1D51E, 'a', 26),   # fraktur
        (0x1D538, 'A', 26), (0x1D552, 'a', 26),   # double-struck
    ]
    for base, plain_base, count in ranges:
        for i in range(count):
            cp = base + i
            # Some code points are not assigned (holes); chr() still works
            try:
                table[chr(cp)] = chr(ord(plain_base) + i)
            except (ValueError, OverflowError):
                pass
    # Digit ranges: bold, double-struck, sans, monospace
    for base in (0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6):
        for i in range(10):
            try:
                table[chr(base + i)] = str(i)
            except (ValueError, OverflowError):
                pass
    # Minus sign -> ASCII hyphen-minus
    table['\u2212'] = '-'
    return table

_MATH_NORM_TABLE = _build_math_norm_table()
_MATH_NORM_TRANS = str.maketrans(_MATH_NORM_TABLE)

_MATH_OP_RE = re.compile(
    r'[\u2200-\u22ff\u2070-\u209f=+\-*/^]'  # ASCII math ops
)


def normalize_math_unicode(text: str) -> str:
    """
    Map Mathematical Alphanumeric Symbols to plain ASCII equivalents.
    Only call on equation-typed blocks or lines confirmed to contain
    math operators (structural signal).
    Gated by STUDYMIND_RULE_MATH_UNICODE_NORM.
    """
    if not _cfg.RULE_MATH_UNICODE_NORM:
        return text
    return text.translate(_MATH_NORM_TRANS)


def should_normalize_line(line: str) -> bool:
    """True when the line contains math operators (structural signal)."""
    return bool(_MATH_OP_RE.search(line))
