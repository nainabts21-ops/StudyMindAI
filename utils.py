import re

import fitz  # PyMuPDF
from transformers import pipeline
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import OrderedDict
import logging 

# =====================================
# SETUP
# =====================================
# Requires: pip install pymupdf transformers torch scikit-learn
# No API key needed. Two lightweight local models, each downloaded once
# and cached by huggingface — not re-downloaded on later runs:
#   - sshleifer/distilbart-cnn-12-6   (~1.2GB, fp32) -> summarization
#   - deepset/roberta-base-squad2     (~500MB) -> question answering

DOCUMENT_DATA = {
    "formulas": [],
    "chunks": [],
    "vectorizer": None,
    "tfidf_matrix": None,
    # Raw section lines preserved for Quick Revision / Key Takeaways
    # so those functions work from source content, not re-parsed markdown.
    "section_lines": [],   # list of (heading, [raw_lines])
}

summarizer = None
qa_pipeline = None


def load_models():
    """
    Load only the QA model eagerly.
    DistilBART (summarizer) is loaded lazily on first fallback use —
    the primary summarization path no longer uses it.
    """
    global qa_pipeline
    device = 0 if torch.cuda.is_available() else -1

    if qa_pipeline is None:
        qa_pipeline = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2",
            device=device,
            model_kwargs={"use_safetensors": True},
        )


def _load_distilbart():
    """
    Lazily load DistilBART — only called when the primary
    generate_topic_explanation path fails for a section.
    """
    global summarizer
    if summarizer is not None:
        return summarizer
    device = 0 if torch.cuda.is_available() else -1
    DISTILBART_LOCAL = "sshleifer/distilbart-cnn-12-6"
    summarizer = pipeline(
        "summarization",
        model=DISTILBART_LOCAL,
        tokenizer=DISTILBART_LOCAL,
        device=device,
    )
    return summarizer


# =====================================
# EXTRACT TEXT FROM PDF
# =====================================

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
    """

    import fitz

    pages = []

    doc = fitz.open(pdf_path)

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

                        line_text = "".join(line_text_parts).strip()

                        if line_text:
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
_FORMULA_TERM_GROUPS = [
    ("information gain", ["information gain", "info gain", "gain ratio"]),
    ("gain ratio", ["gain ratio"]),
    ("split info", ["split info", "splitinfo"]),
    ("gini index", ["gini index", "gini"]),
    ("entropy", ["entropy"]),
    ("iqr", ["iqr", "interquartile range", "inter quartile range"]),
    ("z-score", ["z-score", "z score"]),
    ("standard deviation", ["standard deviation", "std dev", "std"]),
    ("upper quartile", ["upper quartile"]),
    ("lower quartile", ["lower quartile"]),
    ("percentile", ["percentile"]),
    ("quartile", ["quartile"]),
    ("variance", ["variance"]),
    ("range", ["range"]),
    ("mean", ["mean"]),
    ("median", ["median"]),
    ("mode", ["mode"]),
    ("correlation", ["correlation"]),
    ("covariance", ["covariance"]),
    ("gain", ["gain"]),
    ("sd", ["sd"]),
]
_KNOWN_FORMULA_TERMS = [alias for _, aliases in _FORMULA_TERM_GROUPS for alias in aliases]

# Terms short/generic enough ("gain", "sd") that plain substring matching
# would false-positive inside unrelated words ("again", "sdk"). For these,
# require a word boundary; longer, more specific terms keep cheap substring
# matching since collisions are effectively impossible.
_WORD_BOUNDARY_TERMS = {"gain", "sd", "mode"}


def _term_matches(term, text):
    if term in _WORD_BOUNDARY_TERMS:
        return re.search(r'\b' + re.escape(term) + r'\b', text) is not None
    return term in text


_CODE_CALL_RE = re.compile(r'([A-Za-z_]+)\s*\(([^)]*)\)')
_INSTRUCTIONAL_WORDS = {
    "step", "calculate", "find", "let", "suppose", "assume", "consider",
    "solve", "compute",
}

# Function-style formula notation is normal for these terms (e.g.
# "Entropy(D) = ...", "Gain(D, A) = ..."), unlike a stray code/constructor
# call ("Binarizer(35)"). Whitelist the function name so it isn't rejected
# by the code-call check below.
_KNOWN_FORMULA_FUNCTIONS = {"entropy", "gain", "gainratio", "gini", "informationgain", "splitinfo", "info"}


def _is_known_function_call(line):
    m = _CODE_CALL_RE.search(line)
    if not m:
        return False
    fname = re.sub(r'[^a-z]', '', m.group(1).lower())
    return fname in _KNOWN_FORMULA_FUNCTIONS


def _has_letters(s):
    # Unicode-aware: PDF math fonts often encode variable names as
    # Mathematical Alphanumeric Symbols or Greek letters rather than
    # plain A-Z, so a plain [A-Za-z] check silently misses them.
    return re.search(r'[^\W\d_]', s) is not None


def is_formula(line):
    line = line.strip()
    if len(line) < 4:
        return False

    # Continuation lines from a multi-line worked example (each step of a
    # calculation gets printed on its own line, e.g. "= 466.9/9") start
    # with "=" or an operator instead of a variable name.
    if line.startswith(("=", "+", "-", "*", "/")):
        return False

    lowered = line.lower()

    # Code / constructor-call patterns: "Binarizer(35)", "sqrt(51.88)",
    # "LabelBinarizer()" are worked-example code, never a math formula —
    # unless the function name is itself a known formula (Entropy(D)).
    if _CODE_CALL_RE.search(line) and not _is_known_function_call(line):
        return False

    # Instructional worked-example language ("Step 1: Calculate ...").
    words_lower = re.findall(r"[a-z']+", lowered)
    if any(w in _INSTRUCTIONAL_WORDS for w in words_lower):
        return False

    if "=" not in line:
        return False

    # A real definition is a single assignment. Multiple "=" signs mean
    # either a worked-example chain ("Upper Quartile = 87 Lower Quartile
    # = 52") or OCR-mangled layout ("Mean= M="wrongly joined lines).
    if line.count("=") != 1:
        return False

    left, right = line.split("=", 1)
    left = left.strip()
    right = right.strip()

    if not _has_letters(left) or not _has_letters(right):
        return False

    if len(left.split()) > 4 or len(right.split()) > 10:
        return False

    # Anchor to known quantities so OCR junk like "Sum(X) N = X"
    # (mismatched fragments, not a real term) is rejected even though it
    # technically has letters on both sides. Match only against the part
    # of the left side before any "(" — for "Gain(D, A)" the quantity
    # name is "Gain"; blindly stripping punctuation from the whole left
    # side would smash the "(D, A)" argument list into the name itself
    # ("Gain(D, A)" -> "gaind a"), breaking the word-boundary check below.
    left_name = left.split("(", 1)[0]
    left_norm = re.sub(r'[^a-z ]', '', left_name.lower()).strip()

    # Known formula terms are a strong signal,
    # but they are NOT required.
    known_term = any(
        _term_matches(term, left_norm)
        for term in _KNOWN_FORMULA_TERMS
    )

    # Generic mathematical notation.
    generic_math_left = (
        len(left.strip()) <= 12
        and bool(re.search(r'[A-Za-zα-ωΑ-Ω]', left))
    )

    generic_math_right = bool(
        re.search(r'[\dA-Za-zα-ωΑ-Ω]', right)
    )

    math_operator = bool(
        re.search(r'[+\-*/^√∑≤≥≈×÷]', right)
    )

    if not (
        known_term
        or (
            generic_math_left
            and generic_math_right
            and math_operator
        )
    ):
        return False

    return True


def _canonical_formula_term(formula):
    left_name = formula.split("=", 1)[0].split("(", 1)[0]
    left = re.sub(r'[^a-z ]', '', left_name.lower()).strip()
    for canonical, aliases in _FORMULA_TERM_GROUPS:
        if any(_term_matches(alias, left) for alias in aliases):
            return canonical
    return left


def extract_formulas(text):
    """
    Extract formula lines; dedup by normalised key (case-folded,
    whitespace-collapsed) while preserving the original display form.
    """
    formulas = []
    seen_keys = set()

    for line in text.split("\n"):
        line = line.strip()
        if not (4 <= len(line) <= 120 and is_formula(line)):
            continue
        key = re.sub(r'\s+', ' ', line.lower())
        if key not in seen_keys:
            seen_keys.add(key)
            formulas.append(line)

    return formulas[:25]

# =====================================
# CONTENT BLOCK CLASSIFICATION
# =====================================

def looks_like_problem(text):
    text_lower = text.lower()

    problem_words = (
        "calculate",
        "find",
        "determine",
        "compute",
        "consider",
        "given",
        "assume",
        "suppose",
        "derive",
        "solve",
        "what is",
        "what are",
    )

    return (
        len(text.split()) >= 8
        and any(word in text_lower for word in problem_words)
    )


def classify_block(text):
    """
    Assign a semantic type to a block before summarization.

    Types:
        heading
        formula
        pseudocode
        list
        problem
        text
    """
    text = text.strip()

    if not text:
        return "empty"

    if is_heading(text):
        return "heading"

    if is_formula(text):
        return "formula"

    if _looks_like_pseudocode_line(text):
        return "pseudocode"

    if looks_like_problem(text):
        return "problem"

    if is_list_like(text):
        return "list"

    return "text"   

def remove_known_formula_lines(lines, known_formulas):
    kept = []

    for line in lines:
        stripped = line.strip()

        if stripped in known_formulas:
            continue

        kept.append(line)

    return kept


# =====================================
# TABLE / DIAGRAM / EXAMPLE-RUN NOISE COLLAPSING
# =====================================
# Review items #1, #3, #7, #10, #11, #12: leaked dataset table rows
# ("Yes Single 125K No"), decision-tree diagram OCR labels ("Refund",
# "MarSt", "TaxInc", bare "Yes"/"No"/numbers), and runs of bare "Example
# N" markers were surviving into the notes verbatim, row by row / label
# by label. These get collapsed into a single descriptive line *before*
# heading detection and line-merging ever see them, so downstream code
# just treats the placeholder like normal prose.

_TABLE_FRAGMENT_WORDS = {
    "yes",
    "no",
    "single",
    "married",
    "divorced",
    "y",
    "n",
    "true",
    "false",
    "male",
    "female",
}

def _is_table_fragment(line):
    """A single OCR-leaked table cell or diagram-node label: short,
    unpunctuated, and either a bare category word, a bare number/money
    value, or a lone capitalized token."""
    line = line.strip()
    if not line:
        return False
    words = line.split()
    if len(words) > 3 or len(line) > 15:
        return False
    if line.endswith((".", ":", "!")):
        return False
    if line == "?":
        return True
    # Don't classify normal concept names as table fragments
    if (
        re.fullmatch(r'[A-Za-z]{2,14}', line)
        and line[0].isupper()
        and line.lower() in _TABLE_FRAGMENT_WORDS
    ):
        return True
    if line.lower() in _TABLE_FRAGMENT_WORDS:
        return True
    
    return False


def _is_example_marker(line):
    return bool(re.match(r'^Example\s*\d*\s*$', line.strip(), re.IGNORECASE))


def _looks_like_column_header(line):
    """A short, punctuation-free, non-numeric phrase directly above a
    collapsed table run is probably that table's column headers (e.g.
    'Lead Actor Genre Hit(Y/N)') rather than unrelated prose."""
    line = line.strip()
    words = line.split()
    if not (2 <= len(words) <= 6):
        return False
    if any(ch.isdigit() for ch in line):
        return False
    if not line[0].isupper():
        return False
    if line.endswith((".", ":", "?")):
        return False
    return True


def _is_full_data_row(line, ncols):
    """A complete table row on one line ('Amitabh Bacchan Action Yes')
    rather than one OCR fragment per line — same leaked-table problem,
    different PDF extraction layout. Matched by column count agreeing
    with a preceding header and ending in a Yes/No/class-style value."""
    words = line.strip().split()
    if not words or not (ncols - 1 <= len(words) <= ncols + 1):
        return False
    last = words[-1].strip(".,;:()")
    return (
        last.lower() in {"yes", "no", "y", "n"}
        or bool(re.fullmatch(r'\$?\d+(\.\d+)?[a-zA-Z%]*', last))
    )


def _is_table_data_row(line):
    """
    Detect a line that looks like a table/spreadsheet data row rather
    than a natural-language sentence.  Such lines should NOT be merged
    into a running prose paragraph by clean_text().

    Heuristics:
    - Short (≤ 8 words) with no terminal sentence punctuation.
    - Contains at least one bare number OR a known category word
      (Yes/No, column-name style token).
    - Does NOT look like a formula or pseudocode line.
    - Does NOT start with a lowercase word (that would be a sentence
      continuation).
    """
    line = line.strip()
    if not line:
        return False
    words = line.split()
    if len(words) > 10:
        return False
    if line.endswith((".", "?", "!")):
        return False
    if _looks_like_formula_line(line) or _looks_like_pseudocode_line(line):
        return False
    # Must contain at least one number or a known table category word
    has_number = any(re.search(r'\d', w) for w in words)
    has_category = any(w.lower() in _TABLE_FRAGMENT_WORDS for w in words)
    if not (has_number or has_category):
        return False
    # Sentence continuations start with lowercase
    if words[0][0].islower():
        return False
    return True


def collapse_noise_runs(text, min_run=4):
    """
    Preserve table/example content instead of deleting it.

    This function now only collapses repeated 'Example N' markers.
    It does NOT remove table rows, table fragments, numbers, or labels.
    """
    lines = text.split("\n")
    out = []
    i = 0
    n = len(lines)

    while i < n:
        stripped = lines[i].strip()

        # Collapse repeated Example / Example N markers,
        # but do NOT delete the actual example content.
        if _is_example_marker(stripped):
            j = i
            count = 0

            while j < n:
                current = lines[j].strip()

                if _is_example_marker(current):
                    count += 1
                    j += 1
                elif not current:
                    j += 1
                else:
                    break

            if count >= 2:
                out.append("Worked examples:")
                i = j
                continue

        # IMPORTANT:
        # Preserve every other line exactly.
        out.append(lines[i])
        i += 1

    return "\n".join(out)

_EXAMPLE_DATASET_BLOCK_RE = re.compile(
    r'^Example Dataset\b',
    re.IGNORECASE
)

def dedup_example_dataset_blocks(text):
    """
    Kept for backward compatibility.

    Dataset/table content is no longer converted into
    'Example Dataset / Features / Target' placeholders.
    Therefore there is nothing to deduplicate here.
    """
    return text

_ORPHAN_FRAGMENT_PLACEHOLDER = "[Non-narrative OCR content omitted]"

def _is_valid_orphan_run(run_lines):
    lines = [l.strip() for l in run_lines if l.strip()]
    if not lines:
        return False

    for line in lines:
        if not _is_table_fragment(line):
            return False
        if _looks_like_formula_line(line):
            return False
        if _looks_like_pseudocode_line(line):
            return False

    avg_words = sum(len(l.split()) for l in lines) / len(lines)
    if avg_words > 3:
        return False

    return True

def strip_orphan_fragments(text):
    """
    Preserve short fragments.

    A fragment may be:
    - a table cell
    - a diagram label
    - a category
    - a variable
    - a numerical value
    - part of a multi-column PDF extraction

    We must not assume that short means irrelevant.
    """
    return text


# =====================================
# PSEUDOCODE / ALGORITHM PRESERVATION
# =====================================
# Review item #6: pseudocode ("if all samples same class: return leaf
# else: ...") was getting run through sentence-splitting and the
# abstractive summarizer like ordinary prose, destroying its structure.
# Pseudocode-looking lines are now protected from line-wrap merging (like
# headings/formulas already were) and, when a section is mostly
# pseudocode, the whole block is preserved verbatim in a fenced code
# block instead of being summarized.

_PSEUDOCODE_STARTS = (
    "if ", "if(", "else", "elif ", "return", "for each", "for all",
    "while ", "recursively", "choose ", "select ", "split ", "assign ",
    "apply ", "end if", "end for", "end while",
)


def _looks_like_pseudocode_line(line):
    ll = line.strip().lower()
    if not ll:
        return False
    if ll.startswith(_PSEUDOCODE_STARTS):
        return True
    # function-style header like "Hunt(D):"
    if re.match(r'^[A-Za-z_]+\([A-Za-z, ]*\)\s*:?$', line.strip()):
        return True
    return False


def is_pseudocode_block(lines):
    frag_lines = [l for l in lines if l.strip()]
    if len(frag_lines) < 3:
        return False
    hits = sum(1 for l in frag_lines if _looks_like_pseudocode_line(l))
    return (hits / len(frag_lines)) >= 0.4


def format_pseudocode_block(lines):
    body = "\n".join(l.strip() for l in lines if l.strip())
    return f"```\n{body}\n```"


# =====================================
# HEADING DETECTION
# =====================================

def is_heading(line):
    line = line.strip()

    if not line:
        return False
    if len(line) > 80:    # raised from 60 — allows "Definition of Eigenvectors and Eigenvectors"
        return False

    # Allow question-mark endings for titles like "What is Stacking?"
    # but keep all other punctuation exclusions
    if line.endswith((",", ";", "!", "-", "\u2013", "\u2014", "(")):
        return False
    # A colon at the end is only bad for sentence-style text, not
    # for numbered-section headers like "7.1: Eigenvalues..."
    if line.endswith((".", )):
        return False

    words = line.split()
    if len(words) > 10:   # raised from 7 — allows multi-word section titles
        return False

    # Allow section-numbered headings like "7.1: Eigenvalues and Eigenvectors"
    # The old rule `line.count(".") > 0` rejected these entirely.
    # Only reject dots that indicate a sentence ending (i.e. not a section number).
    dot_count = line.count(".")
    if dot_count > 0:
        # Permit if the only dot(s) appear in a leading section number: "7.1 ..." or "3.3.1 ..."
        if not re.match(r'^\d+(\.\d+)+[\s:]', line):
            return False

    if len(words) == 1:
        word = words[0]

        # A single word is only a heading when it is clearly
        # a title/acronym, not an ordinary sentence word.
        if not word.isupper():
            return False

        if len(word) < 2:
            return False

        if word.lower() in _TABLE_FRAGMENT_WORDS:
            return False

    if len(words) == 1:
        if re.fullmatch(r"\$?\d+(\.\d+)?[KkMm%]?", word):
            return False

    if re.match(
        r'^(Step|Example|Slide|Page|Figure|Fig\.?|Table|Chart|Diagram)\s+\d+',
        line,
    ):
        return False
    if re.match(r'^Document\s+\d+$', line):
        return False
    if "=" in line:
        return False

    letters = len(re.findall(r"[A-Za-z]", line))
    digits = len(re.findall(r"\d", line))
    if digits > letters:
        return False
    if not line[0].isupper():
        return False

    # Reject lines that are clearly table data rows:
    # short mixed-token lines containing bare numbers alongside
    # category words (Yes/No, income values like 125K) are not headings.
    if any(w.lower() in _TABLE_FRAGMENT_WORDS for w in words) and any(
        re.search(r'\d', w) for w in words
    ):
        return False

    # Reject lines where more than half the tokens are bare numbers or
    # currency/percentage values — e.g. "125K 100K 70K" — table columns.
    numeric_tokens = sum(
        1 for w in words
        if re.fullmatch(r'\$?\d[\d,]*(\.\d+)?[KkMm%]?', w)
    )
    if len(words) >= 2 and numeric_tokens / len(words) > 0.4:
        return False

    # A colon ending is only acceptable for numbered-section headers
    # like "7.1: Eigenvalues..." — reject colon endings on everything else.
    if line.endswith(":"):
        if not re.match(r'^\d+(\.\d+)+[\s:]', line):
            return False

    # A line with parentheses is likely a sentence aside, not a heading.
    # Exception: section numbers like "7.1(a)" or acronyms like "ID3 (Iterative...)"
    # Keep it if parentheses contain only an acronym expansion (all-caps/short)
    # or appear in a section-number context.
    if "(" in line and ")" in line:
        paren_content = re.findall(r'\(([^)]+)\)', line)
        for pc in paren_content:
            # Reject if parenthetical is a full clause (>3 words)
            if len(pc.split()) > 3:
                return False

    # Reject if the line contains a common sentence connector — real headings
    # are noun phrases, not clauses. This is a generic linguistic signal.
    _SENTENCE_CONNECTORS = re.compile(
        r'\b(is|are|was|were|has|have|had|does|do|did|'
        r'because|therefore|thus|hence|however|although|'
        r'independent|otherwise|otherwise|acceptable)\b',
        re.IGNORECASE,
    )
    # Only apply this to lines of 5+ words to avoid blocking short noun phrases
    if len(words) >= 5 and _SENTENCE_CONNECTORS.search(line):
        return False

    # Reject lines with 5+ words where ALL tokens are Proper-Noun-style
    # (capital first letter, 2+ chars, no lowercase connectives) — these are
    # likely OCR-extracted table rows or name lists, not section titles.
    if len(words) >= 5:
        _connective_words = {
            "of", "in", "for", "and", "or", "the", "a", "an",
            "to", "by", "at", "on", "with", "from", "into",
        }
        proper_noun_tokens = sum(
            1 for w in words
            if w[0].isupper() and len(w) >= 2
            and w.lower() not in _connective_words
        )
        # If >80% of tokens look like proper nouns with no connectives, likely
        # a name list or table header rather than a subject heading.
        if proper_noun_tokens / len(words) > 0.80:
            has_connective = any(w.lower() in _connective_words for w in words)
            if not has_connective:
                return False

    # Reject headings that are just a single generic leftover word/
    # fragment (e.g. "Min –", "Perspective") — real slide titles read
    # as a phrase, not a lone dangling word.
    generic_fragments = {
        "min",
        "max",
        "perspective",
        "contd",
        "example",
        "the",
        "this",
        "that",
        "these",
        "those",
    }
    if len(words) == 1 or (len(words) == 2 and words[1].lower() in ("–", "-")):
        if words[0].lower() in generic_fragments:
            return False

    return True


# FIX #14 (review): headings like "Variance signifies how much" or
# "Measuring the Dispersion of Data" are grammatical fragments, not
# titles — they're the start of a sentence that happened to satisfy the
# heading heuristics. Strip generic lead-in / trigger words so the
# heading collapses down to the actual noun phrase.
_HEADING_PREFIXES = [
    "introduction to", "overview of", "measuring the", "measuring",
    "perspective on", "perspective",
]
_HEADING_TRUNCATE_AT = [
    "signifies", "indicates", "measures how", "shows how", "used for", "can be", "is used", "helps", "allows", "works by"
]


def clean_heading_text(heading):
    cleaned = heading.strip()

    lowered = cleaned.lower()
    for prefix in _HEADING_PREFIXES:
        if lowered.startswith(prefix + " "):
            cleaned = cleaned[len(prefix):].strip()
            lowered = cleaned.lower()

    positions = [
        lowered.find(" " + trigger)
        for trigger in _HEADING_TRUNCATE_AT
    ]

    positions = [p for p in positions if p != -1]

    if positions:
        cleaned = cleaned[:min(positions)].strip()

    return cleaned if cleaned else heading.strip()


def normalize_heading_group(heading):
    """Collapse fragmented sub-headings that share a common topic prefix
    (e.g. 'Measures of dispersion - Percentile', '- Quartiles',
    '- Interquartile') into one parent heading, so the slide deck's
    natural "topic, then sub-points" structure becomes one section
    instead of five near-duplicate ones."""
    heading = clean_heading_text(heading)
    if " - " in heading:
        prefix = heading.split(" - ", 1)[0].strip()
        return prefix
    if ":" in heading:
        prefix = heading.split(":", 1)[0].strip()
        return prefix
    return heading


# FIX #5 (review): merge sections whose headings are near-duplicates
# ("Measures of dispersion" / "Measuring the Dispersion of Data" /
# "Dispersion or Variability of Data") using TF-IDF cosine similarity
# on the heading text, so they collapse into one section instead of
# staying as separate near-identical siblings.

def merge_similar_sections(sections, threshold=0.6):
    if len(sections) <= 1:
        return sections

    headings = [h for h, _ in sections]
    try:
        # Word-level TF-IDF barely works here: headings are only 2-5
        # words, so "Measures of dispersion" and "Dispersion of Data"
        # share just one non-stopword token and score low despite being
        # obvious duplicates. Character n-grams pick up the shared
        # "dispersion" substring regardless of word order/count and
        # separate real duplicate clusters from unrelated headings much
        # more cleanly on short strings like these.
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        matrix = vec.fit_transform(headings)
        sims = cosine_similarity(matrix)
    except ValueError:
        # e.g. all headings are stop words only -> can't vectorize
        return sections

    n = len(sections)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if sims[i][j] > threshold:
                union(i, j)

    groups = OrderedDict()
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    merged = []
    for idxs in groups.values():
        # Keep the shortest heading as the representative title —
        # shorter headings tend to be the cleaner, more generic one.
        rep_idx = min(idxs, key=lambda k: len(headings[k]))
        rep_heading = headings[rep_idx]
        combined_lines = []
        for k in idxs:
            combined_lines.extend(sections[k][1])
        combined_lines = list(dict.fromkeys(combined_lines))
        merged.append((rep_heading, combined_lines))

    return merged


# FIX #3 (review round 2): a wrapped slide title ("Data Types From A
# Machine Learning" / "Perspective" on the next PDF line) currently
# produces a truncated heading plus an orphan continuation word stuck in
# the body. A continuation fragment is short, capitalized, has no
# ending punctuation, and isn't itself heading-worthy — fold it back
# onto the heading it belongs to instead of treating it as content.

def _is_heading_continuation(line):
    line = line.strip()

    words = line.split()

    if not words or len(words) > 3:
        return False

    if line.endswith((".", ",", ";", ":", "?", "!")):
        return False

    if "=" in line:
        return False

    if not line[0].isupper():
        return False

    # Do not treat ordinary sentence starters as
    # heading continuation fragments.
    if line.lower() in {
        "the",
        "this",
        "that",
        "these",
        "those",
        "which",
        "where",
        "when",
        "and",
        "or",
        "but",
    }:
        return False

    return True


def split_into_sections(blocks):
    """
    Split classified PDF blocks into sections.

    The block classifier is the source of truth for headings.
    """

    sections = OrderedDict()

    current_heading = "Overview"
    current_lines = []
    just_started_heading = False

    for block in blocks:

        line = block.get("text", "").strip()
        block_type = block.get("block_type", "paragraph")

        if not line:
            continue

        # -----------------------------------------
        # HEADING
        # -----------------------------------------
        if block_type == "heading":

            # Save previous section
            if current_heading is not None:

                section_content = "\n".join(
                    current_lines
                ).strip()

                if section_content:
                    sections[current_heading] = section_content

            # Start new section
            current_heading = clean_heading_text(line)

            current_lines = []
            just_started_heading = True

            continue

        # -----------------------------------------
        # HEADING CONTINUATION
        # -----------------------------------------
        if (
            just_started_heading
            and not current_lines
            and _is_heading_continuation(line)
        ):
            current_heading = (
                f"{current_heading} {line}"
            )
            continue

        # -----------------------------------------
        # NORMAL CONTENT
        # -----------------------------------------
        current_lines.append(line)

        just_started_heading = False

    # -----------------------------------------
    # SAVE FINAL SECTION
    # -----------------------------------------
    if current_heading is not None:

        section_content = "\n".join(
            current_lines
        ).strip()

        if section_content:
            sections[current_heading] = section_content

    # -----------------------------------------
    # REMOVE DUPLICATE LINES
    # -----------------------------------------
    for heading in sections:

        sections[heading] = list(
            dict.fromkeys(
                sections[heading].split("\n")
            )
        )

    return list(sections.items())
# =====================================
# CLEAN TEXT
# =====================================
# FIX (review #2/#10): formula-like lines ("IQR=Q3-Q1") were getting
# glued onto the next sentence ("Why IQR?") during line-wrap merging,
# because neither line looked like a heading. Formula lines now get the
# same "don't merge across me" treatment as headings. Pseudocode lines
# get the same protection (review item #6) so "if / else / return"
# structure survives instead of being glued into one run-on paragraph.

def _looks_like_formula_line(line):
    return "=" in line and len(line) <= 60 and is_formula(line)

def _looks_like_formula_continuation(line: str, previous_line: str = "") -> bool:
    line = line.strip()
    previous_line = previous_line.strip()

    if not line:
        return False

    # A line beginning with an operator may be a continuation
    # of a mathematical expression extracted from a PDF.
    if re.match(r"^(=|≈|≃|≤|≥|<|>|±|\+|-|\*|/)", line):
        return bool(
            previous_line
            and _looks_like_formula_line(previous_line)
        )

    return False

def formula_is_reliable(formula: str) -> bool:
    """
    Conservative check for obviously corrupted PDF-extracted formulas.
    This does NOT attempt to correct formulas.
    """

    formula = formula.strip()

    if not formula:
        return False

    # Check balanced brackets
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []

    for char in formula:
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack[-1] != pairs[char]:
                return False
            stack.pop()

    if stack:
        return False

    # Too many equality signs usually means multiple
    # extracted equation fragments were glued together.
    equality_count = len(
        re.findall(r"(?<![<>])=(?!=)", formula)
    )

    if equality_count > 2:
        return False

    # Suspicious ending
    if re.search(r"(=|\+|-|\*|/|,)\s*$", formula):
        return False

    return True


# FIX #14 (review round 2): slide boilerplate that carries no study
# content and shouldn't survive into notes.
_BOILERPLATE_LINES = {
    "thank you",
    "questions",
    "queries",
    "queries?",
    "q&a",
    "the end",
    "contents",
    "table of contents",
    "agenda",
    "contd",
    "continued",
    "to be continued",
}

def _strip_boilerplate(text):
    kept = []
    for line in text.split("\n"):
        stripped = line.strip(" ?!.:")
        if stripped.lower() in _BOILERPLATE_LINES:
            continue
        kept.append(line)
    return "\n".join(kept)

def is_standalone_noise(line):
    line = line.strip()

    if re.fullmatch(r'\[\d+(?:-\d+)+\]', line):
        return True

    return False

def clean_text(text: str) -> str:
    text = text.replace("…", "...")
    text = _strip_boilerplate(text)

    # Remove standalone timetable / slide artifacts
    text = "\n".join(
        line for line in text.splitlines()
        if not is_standalone_noise(line)
    )
    text = collapse_noise_runs(text)
    text = dedup_example_dataset_blocks(text)

    # Basic cleanup
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[•■]', '', text)
    text = text.replace("\t", " ")
    text = re.sub(r"_+", " ", text)
    text = re.sub(r"-{2,}", " ", text)
    text = re.sub(r"\.{2,}", ".", text)

    # -------- Merge wrapped PDF lines --------
    lines = text.split("\n")
    merged = []
    current = ""
    prev_was_heading = False

    for line in lines:
        line = line.strip()

        if not line:
            if current:
                merged.append(current)
                current = ""
            continue

        # Remove isolated OCR fragments
        if (
            len(line.split()) == 1
            and len(line) <= 2
            and line.lower() not in {"q1", "q2", "q3"}
        ):
            continue

        if prev_was_heading and _is_heading_continuation(line):
            merged[-1] = f"{merged[-1]} {line}"
            continue

        prev_was_heading = False

        formula_continuation = _looks_like_formula_continuation(
            line,
            current
        )

        is_explicit_heading = line.startswith("\x01HEADING\x01")

        protect_from_merge = (
            is_explicit_heading
            or _looks_like_formula_line(line)
            or formula_continuation
            or _looks_like_pseudocode_line(line)
        )
        if protect_from_merge:
            if current:
                merged.append(current)
                current = ""
            merged.append(line)
            prev_was_heading = (
                is_explicit_heading
                or is_heading(line)
            )
            continue

        if (
            current
            and not current.endswith((".", ":", ";", "?", "!"))
            and not _looks_like_formula_line(current)
            and not _looks_like_pseudocode_line(current)
            and not _is_table_data_row(line)
            and not _is_table_data_row(current)
        ):
            current += " " + line
        else:
            if current:
                merged.append(current)
            current = line

    if current:
        merged.append(current)

    text = "\n".join(merged)
    text = strip_orphan_fragments(text)
    text = dedup_example_dataset_blocks(text)

    # Remove slide numbers standing alone on a line
    text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
    # Remove "Document 3" style labels
    text = re.sub(r'Document\s+\d+', '', text)

    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)

    # Collapse accidental adjacent duplicate words, e.g. "Perspective
    # Perspective Text" — an artifact of merging wrapped PDF lines where
    # a heading/label got duplicated across the line break.
    text = re.sub(r'\b(\w+)( \1\b)+', r'\1', text, flags=re.IGNORECASE)

    return text.strip()


# FIX #10 (review): if a section's body text starts by repeating the
# section's own heading ("Text Data\nText Data Text data is basically
# ...") strip that echoed heading off the front of the body.

def strip_heading_echo(heading, body):
    heading_words = heading.strip().split()
    if not heading_words:
        return body

    body_words = body.split()
    n = len(heading_words)
    if len(body_words) > n and [w.lower() for w in body_words[:n]] == [w.lower() for w in heading_words]:
        return " ".join(body_words[n:]).strip()
    return body


# =====================================
# CHUNKING
# =====================================
# distilbart-cnn-12-6 has a 1024-token input limit (~3500-4000 chars
# of English text is a safe ceiling). Chunk conservatively to that.
# FIX #11 (review): sections are already produced by split_into_sections
# using heading boundaries (semantic, not char-count based). This
# char-count chunker is now only used as a *second pass* inside an
# already-semantically-bounded section, to keep individual model calls
# under the token limit — it no longer decides topic boundaries.

def create_chunks(text, chunk_size=3000):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for para in paragraphs:

        if para.startswith("### "):
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            chunks.append(para)
            continue

        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += "\n\n" + para
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para

    if current_chunk:
        chunks.append(current_chunk.strip())

    deduped = []
    seen = set()

    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk.strip().lower())

        if normalized in seen:
            continue

        seen.add(normalized)
        deduped.append(chunk)

    return deduped


# =====================================
# SENTENCE / BULLET HELPERS
# =====================================
# FIX #8 / #9 (review): long paragraphs and un-bulleted sentences need
# to come out as bullet points, not prose.

_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9])')


def split_sentences(text):
    text = text.strip()
    if not text:
        return []

    sentences = []

    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue

        parts = _SENTENCE_SPLIT_RE.split(line)
        sentences.extend(
            p.strip(" .")
            for p in parts
            if p.strip(" .")
        )

    return sentences


def to_bullets(text):
    """Convert meaningful prose into clean bullets without
    turning OCR fragments into character-by-character bullets."""

    text = text.strip()

    if not text:
        return ""

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    cleaned_lines = []

    for line in lines:

        # Ignore figure placeholders
        if re.match(
            r"^\[Figure\s*[—-]\s*page\s+\d+\]$",
            line,
            re.IGNORECASE
        ):
            continue

        # Ignore tiny OCR fragments
        if len(line) <= 2:
            continue

        # Ignore lines that are mostly single-character fragments
        tokens = line.split()

        if len(tokens) >= 4:
            single_char_ratio = sum(
                1 for token in tokens
                if len(token.strip(".,;:()[]{}")) <= 1
            ) / len(tokens)

            if single_char_ratio >= 0.5:
                continue

        cleaned_lines.append(line)

    if not cleaned_lines:
        return ""

    already_bulleted = all(
        l.startswith(("-", "•", "*"))
        or re.match(r"^\d+[\).]", l)
        for l in cleaned_lines
    )

    if already_bulleted:
        return "\n".join(cleaned_lines)

    bullets = []

    for line in cleaned_lines:
        for sentence in split_sentences(line):
            sentence = sentence.strip(" .")

            if len(sentence) >= 4:
                bullets.append(f"- {sentence}.")

    return "\n".join(bullets)


# FIX #6 (review): examples ("Consider...", "For example...", "An
# example is...") get pulled out of the definition text and shown in
# their own labelled sub-block instead of being blended into one
# undifferentiated paragraph.

_EXAMPLE_LINE_RE = re.compile(
    r'\b(for example|e\.g\.|i\.e\.|example[s]?[:\s]|consider|an example|'
    r'such as|suppose|imagine|assume|illustration|case study)\b',
    re.IGNORECASE,
)
_LIST_INTENT_RE = re.compile(
    r"\b(list|advantages|disadvantages|benefits|drawbacks|types of|examples of|which technologies|which datasets|which algorithms)\b",
    re.IGNORECASE,
)


def split_definition_and_examples(lines):
    definition_lines, example_lines = [], []
    for line in lines:
        if _EXAMPLE_LINE_RE.search(line):
            example_lines.append(line)
        else:
            definition_lines.append(line)
    return definition_lines, example_lines


# =====================================
# LIST-LIKE CONTENT / NUMBERED LISTS
# =====================================

def is_list_like(chunk):
    """Detect slide/bullet-style content (short enumerated fragments)
    that abstractive summarizers like distilbart handle poorly."""
    lines = [l.strip() for l in chunk.split("\n") if l.strip()]
    if len(lines) < 3:
        return False

    numbered = sum(1 for l in lines if re.match(r'^\(?\d+[\).]', l))
    avg_words = sum(len(l.split()) for l in lines) / len(lines)

    return numbered >= 2 or avg_words < 9

# =====================================
# STRUCTURE-PRESERVATION ORCHESTRATION
# =====================================

def should_preserve_structure(text, preserve_lists=True):
    if not text.strip():
        return False

    if preserve_lists and is_list_like(text):
        return True

    lines = [l for l in text.splitlines() if l.strip()]

    if any(_looks_like_formula_line(l) for l in lines):
        return True

    if is_pseudocode_block(lines):
        return True

    return False


def clean_list_notes(chunk):
    """Extractive fallback: dedupe and lightly clean fragments rather
    than forcing them through an abstractive model.
    FIX #12 (review): numbered-list lines keep their original numbering
    instead of being flattened into plain "-" bullets."""
    lines = [l.strip(" ;.") for l in chunk.split("\n") if l.strip()]
    lines = [l for l in lines if len(l) > 2]
    seen = []
    for l in lines:
        if l not in seen:
            seen.append(l)

    out = []
    for l in seen:
        m = re.match(r'^(\d+)[\).]\s*(.+)', l)
        if m:
            out.append(f"{m.group(1)}. {m.group(2)}")
        else:
            out.append(f"- {l}")
    return "\n".join(out)


def has_repetition(text):
    """Safety net: catches degenerate model output where a word repeats
    back-to-back (e.g. 'Data Data Sets')."""
    words = text.lower().split()
    for i in range(len(words) - 1):
        if words[i] == words[i + 1] and len(words[i]) > 2:
            return True
    return False


def summarize_chunk(chunk):
    """
    DistilBART fallback summarizer.
    Only called when generate_topic_explanation fails for a section.
    Relaxed output limits — no artificial 180-word cap.
    """
    word_count = len(chunk.split())
    if word_count < 30:
        return chunk

    ranked_sentences = rank_sentences_tfidf(chunk, keep_ratio=0.85)
    ranked_chunk = (
        ". ".join(ranked_sentences)
        if isinstance(ranked_sentences, list)
        else ranked_sentences
    )
    ranked_word_count = len(ranked_chunk.split())
    if ranked_word_count < 15:
        return ranked_chunk

    max_len = max(80, min(512, int(ranked_word_count * 0.85)))
    min_len = max(30, int(max_len * 0.4))

    try:
        bart = _load_distilbart()
        result = bart(
            ranked_chunk,
            max_length=max_len,
            min_length=min_len,
            truncation=True,
            do_sample=False,
        )
        out = result[0]["summary_text"]
        if has_repetition(out):
            return ranked_chunk
        return out
    except Exception:
        logging.exception("DistilBART summarize_chunk failed")
        return ranked_chunk


def _score_sentences(sentences):
    """
    Weighted multi-signal sentence importance scorer.

    Returns a numpy array of scores (one per sentence), where higher
    means more important.  Scores are normalized to [0, 1] per signal
    before combining.

    Signals and weights:
        0.45  TF-IDF relevance  — domain-specific vocabulary
        0.20  position          — earlier sentences in section carry more
        0.15  definition signal — sentences that define the concept
        0.10  explanation signal — sentences that explain how/why
        0.10  example signal    — sentences containing worked examples
    """
    import numpy as np

    n = len(sentences)
    if n == 0:
        return np.array([])

    # ── TF-IDF ─────────────────────────────────────────────────────────
    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform(sentences)
        tfidf_raw = matrix.sum(axis=1).A1.astype(float)
    except ValueError:
        tfidf_raw = np.ones(n)

    def _norm(arr):
        mn, mx = arr.min(), arr.max()
        return arr if mx == mn else (arr - mn) / (mx - mn)

    tfidf_scores = _norm(tfidf_raw)

    # ── Position (inverse; first sentence = 1.0) ───────────────────────
    pos_scores = np.array([1.0 - (i / n) * 0.5 for i in range(n)])

    # ── Semantic signals ────────────────────────────────────────────────
    def _binary(pattern, sents):
        return np.array([1.0 if pattern.search(s) else 0.0 for s in sents])

    def_scores = _binary(_DEFINITION_SIGNALS, sentences)
    how_scores = _binary(_HOWWORKS_SIGNALS, sentences)
    ex_scores  = _binary(_EXAMPLE_SIGNALS, sentences)

    # ── Combine ─────────────────────────────────────────────────────────
    final = (
        0.45 * tfidf_scores
        + 0.20 * pos_scores
        + 0.15 * def_scores
        + 0.10 * how_scores
        + 0.10 * ex_scores
    )
    return final


def rank_sentences_tfidf(text, keep_ratio=0.70, min_sentences=3):
    """
    Select the most informative sentences using the weighted multi-signal
    scorer.  Pre-filters with _is_study_sentence to remove table blobs,
    OCR noise, and low-value fragments.  Preserves document order.

    keep_ratio=0.70 removes the bottom 30% least-informative sentences.
    """
    all_sentences = split_sentences(text)
    # Filter to genuine study sentences first
    sentences = [s for s in all_sentences if _is_study_sentence(s)]

    if len(sentences) <= min_sentences:
        return sentences

    scores = _score_sentences(sentences)

    keep_n = max(min_sentences, int(len(sentences) * keep_ratio))
    # Argsort descending → keep top-N → re-sort by position
    top_idx = sorted(scores.argsort()[-keep_n:])
    return [sentences[i] for i in top_idx]


# =====================================
# CONTENT TYPE DETECTION
# =====================================

def _detect_content_type(heading, lines):
    """
    Determine what kind of content a section contains so we can
    choose the appropriate explanation structure.

    Returns one of:
        'mathematical'  — dominated by formulas / equations
        'algorithm'     — contains pseudocode / step-by-step procedure
        'comparison'    — explicitly compares two or more things
        'process'       — describes a sequence of steps
        'list'          — primarily enumerated items
        'conceptual'    — definition + explanation prose (default)
    """
    text_block = " ".join(lines).lower()
    heading_lower = heading.lower()

    formula_count = sum(1 for l in lines if is_formula(l))
    pseudocode_count = sum(1 for l in lines if _looks_like_pseudocode_line(l))
    total = max(len(lines), 1)

    if formula_count / total >= 0.25 or formula_count >= 3:
        return "mathematical"

    if pseudocode_count / total >= 0.25 or pseudocode_count >= 3:
        return "algorithm"

    comparison_signals = [
        "vs", "versus", "compared to", "difference between",
        "similarities", "advantages", "disadvantages",
        "pros and cons", "unlike", "whereas", "on the other hand",
    ]
    if any(s in text_block for s in comparison_signals):
        return "comparison"

    process_signals = [
        "step 1", "step 2", "first,", "second,", "third,",
        "finally,", "then,", "next,", "procedure", "algorithm",
        "process", "workflow",
    ]
    if any(s in text_block for s in process_signals):
        return "process"

    numbered_lines = sum(1 for l in lines if re.match(r'^\(?\d+[\).]', l.strip()))
    bullet_lines = sum(1 for l in lines if l.strip().startswith(("-", "•", "*")))
    if (numbered_lines + bullet_lines) / total >= 0.4:
        return "list"

    return "conceptual"


# =====================================
# SENTENCE CLASSIFICATION HELPERS
# =====================================

_DEFINITION_SIGNALS = re.compile(
    r'\b(is defined as|refers to|is called|is known as|means that|'
    r'can be defined|is a type of|is an? |are defined|stands for|'
    r'definition|denotes|represents)\b',
    re.IGNORECASE,
)

_IMPORTANCE_SIGNALS = re.compile(
    r'\b(important|significant|key|critical|essential|fundamental|'
    r'plays a role|used in|useful for|commonly used|widely used|'
    r'main purpose|primary|advantage|benefit|why)\b',
    re.IGNORECASE,
)

_HOWWORKS_SIGNALS = re.compile(
    r'\b(works by|operates by|functions by|achieved by|done by|'
    r'performed|computed|calculated|determined|obtained|based on|'
    r'depends on|relies on|uses|applies|involves|consists of|'
    r'made up of|composed of|contains|includes)\b',
    re.IGNORECASE,
)

_EXAMPLE_SIGNALS = re.compile(
    r'\b(for example|e\.g\.|i\.e\.|example[s]?|consider|'
    r'such as|suppose|imagine|assume|illustration|instance|'
    r'case study|in this case|given that)\b',
    re.IGNORECASE,
)


def _classify_sentence(sentence, position=None, total=None):
    """
    Label a sentence as: definition | importance | how_it_works |
                         example | formula | general

    Uses regex signals as primary indicators, supplemented by structural
    heuristics so sentences without exact keyword matches still get
    sensible labels.

    position / total: optional 0-indexed position in the sentence list
    for position-aware heuristics (e.g. first sentence is often a definition).
    """
    s = sentence.strip()
    if is_formula(s):
        return "formula"

    # ── Keyword-based signals (primary) ─────────────────────────────────
    if _DEFINITION_SIGNALS.search(s):
        return "definition"
    if _EXAMPLE_SIGNALS.search(s):
        return "example"
    if _HOWWORKS_SIGNALS.search(s):
        return "how_it_works"
    if _IMPORTANCE_SIGNALS.search(s):
        return "importance"

    # ── Structural heuristics (supplement keywords) ──────────────────────

    # A sentence in subject-verb-object form that opens a section is
    # usually a definition even without "is defined as".
    # Pattern: "X is/are [a/an] Y" where X is short
    if re.match(r'^[A-Z][A-Za-z\s]{2,30} (is|are) (a |an |the )', s):
        return "definition"

    # Causal/explanatory connectors without explicit "works by"
    if re.search(r'\b(because|therefore|thus|hence|so that|in order to|'
                 r'as a result|this means|this allows|this ensures|'
                 r'enables|allows|provides|gives us)\b', s, re.IGNORECASE):
        return "how_it_works"

    # Numerical/quantitative sentences are often examples or derivations
    if re.search(r'\b\d+\.?\d*\s*(=|is approximately|equals?)\b', s):
        return "example"

    # First sentence in a section is typically the topic definition
    if position == 0 and total and total > 1:
        words = s.split()
        # Short opening statement (≤20 words) that starts with a noun
        if len(words) <= 20 and s[0].isupper():
            return "definition"

    return "general"


def _group_sentences(sentences):
    """
    Group a flat list of sentences into labelled buckets.
    Returns a dict: label -> [sentences]
    Passes position info to _classify_sentence for structural heuristics.
    """
    groups = {
        "definition": [],
        "how_it_works": [],
        "importance": [],
        "example": [],
        "general": [],
    }
    total = len(sentences)
    for i, s in enumerate(sentences):
        label = _classify_sentence(s, position=i, total=total)
        if label == "formula":
            groups["general"].append(s)
        else:
            groups[label].append(s)
    return groups


# =====================================
# STRUCTURED EXPLANATION BUILDER
# =====================================

def _is_study_sentence(s):
    """
    Return True only for sentences that carry genuine educational value.

    Rejects:
    - Very long merged slide/table blobs (> 45 words)
    - Low alpha-density strings (mostly numbers, codes, table cells)
    - Strings with no verb or copula (likely header/label fragments)
    - Strings starting with OCR bullet artifacts (‣, •, ›)
    """
    s = s.strip()
    if not s:
        return False

    words = s.split()
    if len(words) > 45:
        return False
    if len(words) < 3:
        return False

    # Reject if more than 40% of tokens are numeric/code
    numeric_tokens = sum(
        1 for w in words
        if re.fullmatch(r'[\d\W]+', w) or re.fullmatch(r'\$?\d[\d,KkMm%.]*', w)
    )
    if len(words) > 0 and numeric_tokens / len(words) > 0.40:
        return False

    # Reject table-header/column-label strings.
    # Generic check: more than half the words are capitalized single-word
    # tokens with no sentence connectors, typical of column headers or
    # diagram labels. This works for any subject's tables.
    if len(words) <= 6:
        cap_tokens = sum(1 for w in words if w[0].isupper() and len(w) >= 2)
        connector_words = {"is", "are", "was", "were", "has", "have", "the",
                           "a", "an", "and", "or", "but", "of", "in", "to",
                           "that", "which", "this", "not", "with", "by", "for"}
        has_connector = any(w.lower() in connector_words for w in words)
        if cap_tokens / len(words) >= 0.7 and not has_connector:
            return False

    # Reject strings that start with OCR bullet artifacts
    if s[0] in "‣›▸◦":
        return False

    # Must contain at least one alphabetic word of length ≥ 3
    alpha_words = [w for w in words if re.search(r'[A-Za-z]{3,}', w)]
    if len(alpha_words) < 2:
        return False

    return True


def _format_sentences_as_prose(sentences):
    """
    Join sentences into natural readable paragraphs.

    Filters noise via _is_study_sentence, deduplicates, preserves order,
    groups into paragraphs of ~3 sentences. Never produces bullets.
    """
    if not sentences:
        return ""

    cleaned = []
    seen_lower = set()
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if not _is_study_sentence(s):
            continue
        # Deduplicate near-identical sentences (same first 60 chars)
        key = re.sub(r'\s+', ' ', s[:60].lower())
        if key in seen_lower:
            continue
        seen_lower.add(key)
        # Ensure terminal punctuation
        if s[-1] not in ".?!":
            s = s + "."
        # Strip leading bullet/dash artifacts
        s = re.sub(r'^[-•*‣›]\s+', '', s)
        cleaned.append(s)

    if not cleaned:
        return ""

    PARA_SIZE = 3
    paragraphs = []
    for i in range(0, len(cleaned), PARA_SIZE):
        chunk = cleaned[i:i + PARA_SIZE]
        paragraphs.append(" ".join(chunk))

    return "\n\n".join(paragraphs)


def _format_as_numbered_steps(lines):
    """Format step-like lines as a numbered list."""
    out = []
    step_num = 1
    for line in lines:
        line = line.strip().strip("-•*").strip()
        if not line:
            continue
        # If it already starts with a number, keep it
        if re.match(r'^\d+[\).]', line):
            out.append(line)
        else:
            out.append(f"{step_num}. {line}")
            step_num += 1
    return "\n".join(out)


# Pronouns / articles that must never be accepted as variable names
_VAR_STOPWORDS = {
    "it", "its", "in", "is", "an", "as", "at", "be", "by", "do",
    "of", "on", "or", "to", "up", "we", "he", "she", "they",
    "the", "and", "for", "are", "was", "has", "not", "but",
}


def _format_formula_block(formula, surrounding_lines, formula_idx=None):
    """
    Render a formula with variable explanations extracted from
    surrounding text where possible.

    Changes vs previous version:
    - Narrows the search window to +/-5 lines around the formula position
      (formula_idx) rather than searching the entire section.
    - Excludes common pronouns/articles from variable name candidates.
    - Requires that a matched variable name actually appears as a token
      in the formula string itself.

    If formula_idx is None (legacy call), falls back to searching all
    surrounding_lines as before.
    """
    parts = [f"`{formula}`"]

    # Build the search window
    if formula_idx is not None:
        lo = max(0, formula_idx - 5)
        hi = min(len(surrounding_lines), formula_idx + 6)
        window_lines = surrounding_lines[lo:hi]
    else:
        window_lines = surrounding_lines

    surrounding_text = " ".join(
        l for l in window_lines
        if _is_study_sentence(l) or len(l.split()) <= 15
    )

    # Extract symbol tokens from the formula for candidate validation
    formula_tokens = set(re.findall(r'[A-Za-zα-ωΑ-Ω]{1,4}', formula))
    formula_tokens -= _VAR_STOPWORDS

    # Pattern 1: "where X is/means/denotes ..."
    where_match = re.search(
        r'\bwhere\b\s+(.{5,150})',
        surrounding_text,
        re.IGNORECASE,
    )
    if where_match:
        where_text = where_match.group(1).strip().rstrip(".,;")
        if re.search(r'\b(is|are|denotes?|represents?|=)\b', where_text):
            parts.append(f"\n*Where:* {where_text}")
        return "\n".join(parts)

    # Pattern 2: "X is/denotes <definition>"
    strict_var = re.compile(
        r'\b([A-Za-zα-ωΑ-Ω]{1,4})\s+(is|are|denotes?|represents?)\s+([A-Z][^.!?]{5,60})',
        re.IGNORECASE,
    )
    var_defs = []
    seen_vars = set()
    for match in strict_var.finditer(surrounding_text):
        var_name = match.group(1)
        meaning  = match.group(3).strip().rstrip(".,;")
        if (
            var_name.lower() not in _VAR_STOPWORDS
            and var_name not in seen_vars
            and len(meaning) >= 5
            and (not formula_tokens or var_name in formula_tokens)
        ):
            seen_vars.add(var_name)
            var_defs.append(f"- **{var_name}**: {meaning}")
    if var_defs:
        parts.append("\n*Variables:*\n" + "\n".join(var_defs[:5]))

    return "\n".join(parts)

def generate_topic_explanation(heading, lines, content_type=None):
    """
    Produce a structured, readable explanation for one document section.

    Design principles:
    - Preserve original source sentences — do not discard content.
    - Use PROSE PARAGRAPHS for definitions, explanations, and conceptual text.
    - Use BULLETS only for genuine lists, comparisons, key-point summaries,
      or content that was already bulleted/numbered in the source.
    - Formulas rendered verbatim with variable context extracted from source.
    - Pseudocode preserved in fenced code blocks.
    - Sub-headings (injected by build_section_hierarchy) are processed
      recursively and appended after the parent body.
    - No duplicate sentences, no heading echo.
    """
    if not lines:
        return ""

    if content_type is None:
        content_type = _detect_content_type(heading, lines)

    # ------------------------------------------------------------------
    # STEP 1: Partition lines into formulas / pseudocode / sub-sections
    #         / prose — in original document order.
    # ------------------------------------------------------------------
    formula_lines = []          # reliable formula strings
    pseudocode_lines = []       # pseudocode / code lines
    sub_heading_blocks = []     # (sub_heading, [lines]) injected by hierarchy
    prose_lines = []            # everything else

    current_sub = None
    current_sub_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Sub-heading injected by build_section_hierarchy
        if stripped.startswith("### "):
            if current_sub is not None:
                sub_heading_blocks.append((current_sub, current_sub_lines))
            current_sub = stripped[4:].strip()
            current_sub_lines = []
            continue

        if current_sub is not None:
            # Lines after a sub-heading belong to that sub-section
            current_sub_lines.append(stripped)
            continue

        if is_formula(stripped) and formula_is_reliable(stripped):
            formula_lines.append(stripped)
        elif _looks_like_pseudocode_line(stripped):
            pseudocode_lines.append(stripped)
        elif _is_table_data_row(stripped):
            # Table data rows (e.g. "Yes 125K Single") are neither prose
            # nor formulas — drop them so they don't pollute paragraphs.
            pass
        else:
            prose_lines.append(stripped)

    if current_sub is not None:
        sub_heading_blocks.append((current_sub, current_sub_lines))

    # Pseudocode density gate: only treat collected lines as a genuine
    # algorithm block when they form >= 40% of non-empty lines OR
    # there are 3+ pseudocode-style lines.  A lone 'if'-sentence in
    # otherwise ordinary prose stays in prose.
    _total_ne = max(len(prose_lines) + len(pseudocode_lines) + len(formula_lines), 1)
    if len(pseudocode_lines) / _total_ne < 0.40 and len(pseudocode_lines) < 3:
        prose_lines = prose_lines + pseudocode_lines
        pseudocode_lines = []

    # ------------------------------------------------------------------
    # STEP 2: Select important prose sentences.
    #         Use keep_ratio=0.70 — removes the bottom 30% low-value
    #         sentences.  Document order is preserved.
    # ------------------------------------------------------------------
    raw_prose = "\n".join(prose_lines)
    selected_sentences = rank_sentences_tfidf(raw_prose, keep_ratio=0.70,
                                              min_sentences=4)

    # Remove heading echo (sentence that IS the heading)
    heading_prefix = heading.lower().strip()[:25]
    selected_sentences = [
        s for s in selected_sentences
        if not (
            s.strip().lower().startswith(heading_prefix)
            and len(s.split()) <= len(heading.split()) + 2
        )
    ]

    # ------------------------------------------------------------------
    # STEP 3: Label sentences by role (for conditional rendering).
    #         Labels are used to decide WHAT to render, not to reorder.
    #         Source order is always preserved.
    # ------------------------------------------------------------------
    total_sents = len(selected_sentences)
    labeled = [
        (s, _classify_sentence(s, position=i, total=total_sents))
        for i, s in enumerate(selected_sentences)
    ]

    def _sents_by_label(*labels):
        """Return sentences with any of the given labels, in source order."""
        return [s for s, lbl in labeled if lbl in labels]

    def _all_sents_ordered():
        """All selected sentences in source order, deduplicated."""
        seen = set()
        out = []
        for s, _ in labeled:
            key = re.sub(r'\s+', ' ', s[:60].lower())
            if key not in seen:
                seen.add(key)
                out.append(s)
        return out

    # ------------------------------------------------------------------
    # STEP 4: Build the explanation according to content type.
    #
    # KEY PRINCIPLE: source order is ALWAYS preserved within each block.
    # _format_sentences_as_prose() handles dedup, punctuation, paragraphing.
    # Buckets decide WHICH sub-header to show, not the order of sentences.
    # ------------------------------------------------------------------
    parts = []

    # ----------------------------------------------------------------
    # CONCEPTUAL  (definition + explanation + examples)
    # ----------------------------------------------------------------
    if content_type == "conceptual":

        # All prose sentences in source order — no reordering.
        # We add a "Definition" sub-header only if the opening sentence(s)
        # have a clear definition signal; otherwise emit as plain prose.
        all_ordered = _all_sents_ordered()
        def_sents = _sents_by_label("definition")
        how_sents  = _sents_by_label("how_it_works")
        imp_sents  = _sents_by_label("importance")
        ex_sents   = _sents_by_label("example")

        # Show Definition sub-header whenever ANY definition sentence exists
        # — not only when the opening sentence is a definition.
        if def_sents:
            first_def = _format_sentences_as_prose(def_sents[:2])
            if first_def:
                parts.append("**Definition**\n\n" + first_def)
            def_set = set(def_sents[:2])
            remaining = [s for s in all_ordered if s not in def_set]
            if remaining:
                prose = _format_sentences_as_prose(remaining)
                if prose:
                    parts.append("**Explanation**\n\n" + prose)
        else:
            # No definition sentence — emit all in source order
            all_prose = _format_sentences_as_prose(all_ordered)
            if all_prose:
                if len(all_ordered) >= 4:
                    parts.append("**Explanation**\n\n" + all_prose)
                else:
                    parts.append(all_prose)

        # Formulas
        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ----------------------------------------------------------------
    # MATHEMATICAL  (formula-heavy sections)
    # ----------------------------------------------------------------
    elif content_type == "mathematical":

        # Concept paragraph — all prose in source order
        all_ordered = _all_sents_ordered()
        if all_ordered:
            parts.append("**Concept**\n\n" + _format_sentences_as_prose(all_ordered))

        # Each formula on its own with variable context
        if formula_lines:
            for f in formula_lines:
                fb = _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None))
                parts.append("**Formula**\n\n" + fb)

        # Example — only if distinct example sentences exist
        ex_sents = _sents_by_label("example")
        ex_prose = _format_sentences_as_prose(ex_sents) if ex_sents else ""
        if ex_prose:
            parts.append("**Example**\n\n" + ex_prose)

    # ----------------------------------------------------------------
    # ALGORITHM  (pseudocode / step-by-step)
    # ----------------------------------------------------------------
    elif content_type == "algorithm":

        # Purpose — definition + importance sentences, source order
        purpose_sents = _sents_by_label("definition", "importance")
        if purpose_sents:
            parts.append("**Purpose**\n\n" + _format_sentences_as_prose(purpose_sents))

        # Pseudocode block (verbatim, structure preserved)
        if pseudocode_lines:
            parts.append("**Algorithm**\n\n" + format_pseudocode_block(pseudocode_lines))
        else:
            step_sents = _sents_by_label("how_it_works", "general")
            if step_sents:
                source_numbered = any(
                    re.match(r'^\d+[\).]', l.strip()) for l in prose_lines
                )
                if source_numbered:
                    parts.append("**Steps**\n\n" + _format_as_numbered_steps(step_sents))
                else:
                    parts.append("**Working**\n\n" + _format_sentences_as_prose(step_sents))

        ex_sents = _sents_by_label("example")
        if ex_sents:
            parts.append("**Example**\n\n" + _format_sentences_as_prose(ex_sents))

        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ----------------------------------------------------------------
    # COMPARISON  (advantages/disadvantages, vs, differences)
    # ----------------------------------------------------------------
    elif content_type == "comparison":

        # Overview — all definition/general sentences in source order
        overview_sents = _sents_by_label("definition", "general")
        if overview_sents:
            parts.append("**Overview**\n\n" + _format_sentences_as_prose(overview_sents))

        # Comparison points — bullets are appropriate here
        compare_sents = _sents_by_label("how_it_works", "importance", "example")
        if compare_sents:
            bullets = "\n".join(
                f"- {s.strip().rstrip('.')}."
                for s in compare_sents
                if s.strip()
            )
            parts.append("**Key Points**\n\n" + bullets)

        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ----------------------------------------------------------------
    # PROCESS  (sequential steps / workflow)
    # ----------------------------------------------------------------
    elif content_type == "process":

        overview_sents = _sents_by_label("definition", "importance")
        if overview_sents:
            parts.append("**Overview**\n\n" + _format_sentences_as_prose(overview_sents))

        step_sents = _sents_by_label("how_it_works", "general")
        if pseudocode_lines:
            parts.append("**Steps**\n\n" + format_pseudocode_block(pseudocode_lines))
        elif step_sents:
            source_numbered = any(
                re.match(r'^\d+[\).]', l.strip()) for l in prose_lines
            )
            if source_numbered:
                parts.append("**Steps**\n\n" + _format_as_numbered_steps(step_sents))
            else:
                parts.append("**Steps**\n\n" + _format_sentences_as_prose(step_sents))

        ex_sents = _sents_by_label("example")
        if ex_sents:
            parts.append("**Example**\n\n" + _format_sentences_as_prose(ex_sents))

        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ----------------------------------------------------------------
    # LIST  (explicitly enumerated items)
    # ----------------------------------------------------------------
    elif content_type == "list":

        # Intro from definition sentences
        def_sents = _sents_by_label("definition")
        if def_sents:
            parts.append(_format_sentences_as_prose(def_sents))

        # Genuine list items — preserve source formatting if already bulleted
        already_bulleted = [
            l.strip() for l in prose_lines
            if re.match(r'^[-•*\d]', l.strip())
        ]
        if already_bulleted:
            parts.append("\n".join(already_bulleted))
        else:
            list_items = _sents_by_label("general", "how_it_works", "importance")
            if list_items:
                bullets = "\n".join(
                    f"- {s.strip().rstrip('.')}."
                    for s in list_items
                    if s.strip()
                )
                parts.append(bullets)

        ex_sents = _sents_by_label("example")
        if ex_sents:
            parts.append("**Example**\n\n" + _format_sentences_as_prose(ex_sents))

        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ----------------------------------------------------------------
    # FALLBACK — emit all in source order, no sub-headers
    # ----------------------------------------------------------------
    else:
        all_ordered = _all_sents_ordered()
        if all_ordered:
            parts.append(_format_sentences_as_prose(all_ordered))

        if formula_lines:
            formula_blocks = [
                _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None)) for f in formula_lines
            ]
            parts.append("**Formulas**\n\n" + "\n\n".join(formula_blocks))

    # ------------------------------------------------------------------
    # STEP 5: Pseudocode that didn't get handled in a specific branch
    # ------------------------------------------------------------------
    if pseudocode_lines and content_type not in ("algorithm", "process"):
        parts.append("**Algorithm / Pseudocode**\n\n" + format_pseudocode_block(pseudocode_lines))

    # ------------------------------------------------------------------
    # STEP 6: Recursively process sub-sections and append
    # ------------------------------------------------------------------
    for sub_heading, sub_lines in sub_heading_blocks:
        if sub_lines:
            sub_body = generate_topic_explanation(sub_heading, sub_lines)
            if sub_body:
                parts.append(f"#### {sub_heading}\n\n{sub_body}")

    # ------------------------------------------------------------------
    # STEP 7: Key Points for Revision
    #   Only add when section has substantial content.
    #   Use the top-scoring UNIQUE sentences not already shown as definitions.
    #   Format as bullets (this IS a genuine list).
    # ------------------------------------------------------------------
    n_selected = len(selected_sentences)
    def_sents_shown = set()
    if content_type in ("conceptual",) and labeled and labeled[0][1] == "definition":
        # Track what was shown in the definition block to avoid repeating
        def_sents_shown = {
            re.sub(r'\s+', ' ', s[:60].lower())
            for s, lbl in labeled[:2] if lbl == "definition"
        }

    if n_selected >= 6 and content_type in ("conceptual", "mathematical", "algorithm", "process"):
        top_sents = rank_sentences_tfidf(raw_prose, keep_ratio=0.30, min_sentences=2)
        key_points = []
        for s in top_sents:
            s_clean = s.strip().rstrip(".")
            word_count = len(s_clean.split())
            key = re.sub(r'\s+', ' ', s_clean[:60].lower())
            if (
                6 <= word_count <= 50
                and key not in def_sents_shown
                and not is_formula(s_clean)
                and not _is_table_data_row(s_clean)
            ):
                key_points.append(s_clean)
        key_points = key_points[:4]

        if key_points:
            bullets = "\n".join(f"- {p}." for p in key_points)
            parts.append("**Key Points for Revision**\n\n" + bullets)

    return "\n\n".join(p for p in parts if p and p.strip())


# =====================================
# DOCUMENT-LEVEL QUICK REVISION + KEY TAKEAWAYS
# =====================================

def generate_quick_revision(section_notes, all_formulas):
    """
    Build Quick Revision from raw section source lines stored in
    DOCUMENT_DATA["section_lines"] (populated by generate_summary).

    Falls back to stripping rendered markdown when raw lines are absent.

    Priority per section:
        1. definition-labelled sentences
        2. how_it_works-labelled sentences
        3. importance-labelled sentences
        4. general sentences (filtered)
    Formulas listed separately at the end.
    """
    section_lines = DOCUMENT_DATA.get("section_lines", [])
    raw_lookup = {h: ln for h, ln in section_lines} if section_lines else {}

    revision_items = []
    seen_keys = set()

    for heading, body in section_notes:
        raw_lines = raw_lookup.get(heading, [])

        if raw_lines:
            candidate_text = "\n".join(
                l for l in raw_lines
                if l.strip() and not l.strip().startswith("### ")
            )
        else:
            plain = re.sub(r'\*\*[^*]+\*\*\n*', '', body)
            plain = re.sub(r'`[^`]+`', '', plain)
            plain = re.sub(r'^[#]+\s+.+$', '', plain, flags=re.MULTILINE)
            plain = re.sub(r'^[-*]\s+', '', plain, flags=re.MULTILINE)
            candidate_text = plain

        sentences = [s.strip() for s in split_sentences(candidate_text)
                     if _is_study_sentence(s.strip())]
        if not sentences:
            continue

        total = len(sentences)
        scored = []
        for i, s in enumerate(sentences):
            label = _classify_sentence(s, position=i, total=total)
            priority = {"definition": 3, "how_it_works": 2,
                        "importance": 2, "example": 1, "general": 0}.get(label, 0)
            scored.append((priority, s))

        scored.sort(key=lambda x: x[0], reverse=True)

        added = 0
        for priority, s in scored:
            if added >= 2:
                break
            s_clean = s.strip().rstrip(".")
            wc = len(s_clean.split())
            if wc < 6 or wc > 50:
                continue
            key = re.sub(r'\s+', ' ', s_clean[:60].lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            revision_items.append(f"- **{heading}**: {s_clean}.")
            added += 1

    out = ["## Quick Revision\n"]

    if revision_items:
        out.extend(revision_items)
    else:
        out.append("*(See section notes above for key definitions and concepts.)*")

    if all_formulas:
        out.append("\n**Important Formulas**\n")
        for f in all_formulas:
            out.append(f"- `{f}`")

    return "\n".join(out)


def generate_key_takeaways(section_notes):
    """
    Generate document-level key takeaways using structured classification.

    Prefers definition sentences, then how_it_works, then importance.
    Never selects the longest sentence blindly.
    Deduplicates across sections.
    """
    section_lines = DOCUMENT_DATA.get("section_lines", [])
    raw_lookup = {h: ln for h, ln in section_lines} if section_lines else {}

    takeaways = []
    seen_keys = set()

    for heading, body in section_notes:
        raw_lines = raw_lookup.get(heading, [])

        if raw_lines:
            candidate_text = "\n".join(
                l for l in raw_lines
                if l.strip() and not l.strip().startswith("### ")
            )
        else:
            plain = re.sub(r'\*\*[^*]+\*\*\n*', '', body)
            plain = re.sub(r'`[^`]+`', '', plain)
            plain = re.sub(r'^[#]+\s+.+$', '', plain, flags=re.MULTILINE)
            plain = re.sub(r'^[-*]\s+', '', plain, flags=re.MULTILINE)
            candidate_text = plain

        sentences = [s.strip() for s in split_sentences(candidate_text)
                     if _is_study_sentence(s.strip())]
        if not sentences:
            continue

        total = len(sentences)
        best = None
        best_priority = -1
        for i, s in enumerate(sentences):
            label = _classify_sentence(s, position=i, total=total)
            priority = {"definition": 4, "how_it_works": 3,
                        "importance": 2, "example": 1, "general": 0}.get(label, 0)
            wc = len(s.split())
            if 8 <= wc <= 40 and priority > best_priority:
                best = s
                best_priority = priority

        if best is None:
            for s in sentences:
                if 6 <= len(s.split()) <= 40:
                    best = s
                    break

        if best:
            best_clean = best.strip().rstrip(".")
            key = re.sub(r'\s+', ' ', best_clean[:60].lower())
            if key not in seen_keys:
                seen_keys.add(key)
                takeaways.append(f"- {best_clean}.")

    if not takeaways:
        return ""

    out = ["## Key Takeaways\n"]
    out.extend(takeaways)
    return "\n".join(out)


# =====================================
# REPEATED HEADER / FOOTER DETECTION
# =====================================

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

def build_hierarchy(section_notes):
    bodies_lower = {h: b.lower() for h, b in section_notes}
    parent_of = {}
    for i, (h, _) in enumerate(section_notes):
        h_lower = h.lower()
        parent = None
        if len(h_lower) >= 3:
            for j in range(i):
                other_h = section_notes[j][0]
                if h_lower != other_h.lower() and h_lower in bodies_lower[other_h]:
                    parent = other_h
        parent_of[h] = parent
    return parent_of

def _section_word_count(lines):
    return len(" ".join(lines).split())


def build_section_hierarchy(sections, small_threshold=40):
    """
    sections: list of (heading, lines) in document order, as produced by
    split_into_sections() (after the existing tiny-orphan line-count
    merge). Returns a same-shaped list where sections that are
    structurally subtopics of the section immediately preceding them are
    folded into that parent's lines instead of staying as independent
    top-level sections -- e.g. "Numerical Data" merges into "Data Types"
    when it directly follows it, instead of becoming an unrelated sibling
    that gets summarized on its own.

    Two generic, subject-agnostic signals decide a parent/child link, and
    both only ever look at the section *immediately* next to the current
    parent candidate -- so topics can never be merged across unrelated
    sections in between, and document order is never disturbed:

      Cue A (containment): the next heading's own text already appears
      inside the parent candidate's raw content -- i.e. the parent
      section already names/introduces it. This mirrors the same
      substring check build_hierarchy() already uses for heading
      render-level nesting, just applied earlier, to raw section content
      instead of already-summarized bodies.

      Cue B (small contiguous run): a short section (fewer than
      small_threshold words) that directly follows a non-trivial parent
      is treated as one of its subtopics, and the run keeps absorbing
      further small, contiguous sections. A short section is only ever
      absorbed when the thing right before it is a real (non-tiny)
      parent -- two short unrelated asides sitting next to each other do
      NOT get chained together.
    """
    if len(sections) <= 1:
        return sections

    bodies_lower = ["\n".join(lines).lower() for _, lines in sections]
    n = len(sections)
    consumed = [False] * n
    merged = []

    for i in range(n):
        if consumed[i]:
            continue

        heading, lines = sections[i]
        parent_lines = list(lines)
        parent_is_substantial = _section_word_count(lines) >= small_threshold

        j = i + 1
        run_active = True
        while j < n and not consumed[j] and run_active:
            child_heading, child_lines = sections[j]
            child_key = child_heading.strip().lower()

            contained = (
                len(child_key) >= 4
                and re.search(
                    rf"\b{re.escape(child_key)}\b",
                    bodies_lower[i]
                ) is not None
            )
            if contained:
                parent_lines.append("")
                parent_lines.append(f"### {child_heading.strip()}")
                parent_lines.append("")
                parent_lines.extend(child_lines)
                consumed[j] = True
                j += 1
            else:
                run_active = False

        merged.append((heading, parent_lines))
        consumed[i] = True

    return merged
# =====================================
# GENERATE SUMMARY
# =====================================

def generate_summary(text):
    load_models()

    # Reset all document-specific state so no data from a previous PDF leaks.
    DOCUMENT_DATA["formulas"] = []
    DOCUMENT_DATA["chunks"] = []
    DOCUMENT_DATA["vectorizer"] = None
    DOCUMENT_DATA["tfidf_matrix"] = None
    DOCUMENT_DATA["section_lines"] = []

    # Accept either:
    # 1. structured page/block data (list) — normal pipeline path from
    #    extract_document + classify_document_blocks
    # 2. plain text string — fallback / legacy path

    if isinstance(text, list):
        # ---- STRUCTURED PATH ----
        # Collect classified blocks, skipping noise and images.
        # Also build a plain-text string so clean_text() / extract_formulas()
        # continue to work (they both expect a string, not block dicts).
        structured_blocks = []
        text_parts = []

        for page in text:
            for block in page.get("blocks", []):
                block_type = block.get("block_type", block.get("type", "text"))

                if block_type in {"running_header", "running_footer", "image"}:
                    continue

                block_text = block.get("text", "").strip()
                if not block_text:
                    continue

                structured_blocks.append(block)
                text_parts.append(block_text)

        # Flatten to string for clean_text / extract_formulas
        flat_text = "\n".join(text_parts)

    else:
        # ---- STRING PATH ----
        # Wrap the string into minimal block dicts so split_into_sections()
        # (which now expects block dicts) gets the right input type.
        flat_text = text
        structured_blocks = [
            {
                "text": line,
                "block_type": "heading" if is_heading(line) else "paragraph",
            }
            for line in text.splitlines()
            if line.strip()
        ]

    # Clean the document while preserving structural markers
    flat_text = clean_text(flat_text)

    if not flat_text:
        return "No text found in document."

    formulas = extract_formulas(flat_text)
    DOCUMENT_DATA["formulas"] = formulas

    # ------------------------------------------------------------------
    # Rebuild block dicts from the cleaned text.
    #
    # Why not re-use structured_blocks directly?
    # clean_text() merges wrapped PDF lines, strips noise, and collapses
    # multi-line fragments into single strings.  After that transformation
    # a cleaned line rarely matches an original raw block verbatim, so any
    # raw→cleaned lookup by string equality silently falls back to a plain
    # is_heading() guess — wrong for merged paragraphs.
    #
    # Better approach: re-classify every cleaned line from scratch using
    # the same semantic detectors that already exist.  These operate on
    # the text content alone and are independent of PDF layout metadata,
    # which is no longer relevant after line-merging.
    #
    # Classification priority (mirrors classify_block_with_layout order):
    #   1. formula          — is_formula() + formula_is_reliable()
    #   2. pseudocode       — _looks_like_pseudocode_line()
    #   3. heading          — is_heading()
    #   4. list             — is_list_like() on the single line
    #   5. problem          — looks_like_problem()
    #   6. paragraph        — default
    # ------------------------------------------------------------------
    cleaned_blocks = []
    for line in flat_text.splitlines():
        line = line.strip()
        if not line:
            continue

        if is_formula(line) and formula_is_reliable(line):
            bt = "formula"
        elif _looks_like_pseudocode_line(line):
            bt = "pseudocode"
        elif is_heading(line):
            bt = "heading"
        elif looks_like_problem(line):
            bt = "problem"
        elif re.match(r'^[-•*]\s+', line) or re.match(r'^\(?\d+[\).]\s+', line):
            # Explicitly bulleted or numbered line → list item
            bt = "list"
        elif _is_table_data_row(line):
            # Table data row — skip entirely, don't send to sections
            continue
        else:
            bt = "paragraph"

        cleaned_blocks.append({"text": line, "block_type": bt})

    # split_into_sections expects a list of block dicts with "text" and
    # "block_type" keys.  Headings start new sections; everything else
    # becomes content lines.
    sections = split_into_sections(cleaned_blocks)

    # Merge tiny orphan sections into the previous one
    merged = []
    for heading, lines in sections:
        if merged and len(lines) < 3:
            merged[-1][1].extend(lines)
        else:
            merged.append([heading, lines])
    sections = [(h, l) for h, l in merged]
    # Merge genuine subtopics into their parent section
    sections = build_section_hierarchy(sections)

    # Drop sections with too little real content
    cleaned_sections = []

    for heading, lines in sections:

        body = " ".join(lines)

        # Drop genuinely tiny sections only when they contain
        # no academically important structured content.
        if len(body.split()) < 20:
            if not (
                any(is_formula(line) for line in lines)
                or any(_looks_like_pseudocode_line(line) for line in lines)
                or any(re.search(r'\d', line) for line in lines)
            ):
                continue

        if body.count("Definition") > 2:
            continue

        # IMPORTANT: add BOTH short and normal sections.
        cleaned_sections.append((heading, lines))

    sections = cleaned_sections
    # A title-slide heading like "Study Notes" or "Lecture 3" produces a
    # section that's just the document title with no real body — and
    # duplicates the H1 we add below. Drop it.
    _title_like = {"study notes", "lecture notes", "class notes", "notes"}
    sections = [(h, l) for h, l in sections if h.strip().lower() not in _title_like]
    # A slide literally titled "Important Formulas" / "Formulas" is just
    # a formula dump — extract_formulas() already pulls the real
    # formulas out of it. Treating it as a normal prose section produces
    # garbled duplicate content (formula fragments run through sentence
    # splitting/bulleting, which they were never meant for).
    # Formula sections are retained because they may contain
# explanations, derivations, examples, and conditions in addition
# to the formulas themselves.
    # =====================================
    # Build QA chunks from sections
    # =====================================

    qa_chunks = []

    for heading, lines in sections:

        content = "\n".join(lines)

        sub_chunks = create_chunks(content, chunk_size=500)

        for chunk in sub_chunks:
            qa_chunks.append(
                f"{heading}\n\n{chunk}"
            )

    DOCUMENT_DATA["chunks"] = qa_chunks

    if qa_chunks:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        DOCUMENT_DATA["tfidf_matrix"] = vectorizer.fit_transform(qa_chunks)
        DOCUMENT_DATA["vectorizer"] = vectorizer

    else:

        DOCUMENT_DATA["tfidf_matrix"] = None
        DOCUMENT_DATA["vectorizer"] = None

    print(f"Detected Sections: {len(sections)}")

    section_notes = []  # list of (heading, body) — rendered after hierarchy is built
    for i, (heading, lines) in enumerate(sections):

        print(f"Processing section {i + 1}/{len(sections)}: {heading}")

        try:
            # --------------------------------------------------
            # PRIMARY PATH: generate_topic_explanation
            # --------------------------------------------------
            # Pass ALL lines for this section (formulas, pseudocode,
            # and prose) — generate_topic_explanation separates them
            # internally and formats each appropriately.
            body = generate_topic_explanation(heading, lines)

            # Safety check: if the explanation came back empty or
            # suspiciously short, fall through to the DistilBART path.
            if not body or len(body.split()) < 10:
                raise ValueError("Explanation too short — using fallback")

        except Exception as primary_err:
            # --------------------------------------------------
            # FALLBACK PATH: DistilBART + to_bullets
            # --------------------------------------------------
            logging.warning(
                f"generate_topic_explanation failed for '{heading}': "
                f"{primary_err} — using DistilBART fallback"
            )

            formula_lines = []
            non_formula_lines = []

            for line in lines:
                stripped = line.strip()
                if is_formula(stripped) and formula_is_reliable(stripped):
                    formula_lines.append(stripped)
                else:
                    non_formula_lines.append(stripped)

            content = "\n".join(l for l in non_formula_lines if l)

            if not content and not formula_lines:
                continue

            if is_pseudocode_block(non_formula_lines):
                body = format_pseudocode_block(non_formula_lines)
            else:
                # Use DistilBART with relaxed limits
                try:
                    body = to_bullets(summarize_chunk(content))
                except Exception:
                    body = to_bullets(clean_list_notes(content))

                # Content-preservation safety net
                if (
                    len(content.split()) >= 20
                    and len(body.split()) < max(8, int(len(content.split()) * 0.15))
                ):
                    safe_lines = [
                        l.strip() for l in non_formula_lines
                        if l.strip() and len(l.strip()) > 2
                        and not re.match(r"^\[Figure", l.strip(), re.I)
                    ]
                    if safe_lines:
                        body = to_bullets("\n".join(safe_lines))

            # Re-attach formulas in the fallback path
            if formula_lines:
                formula_block = "\n".join(f"- `{f}`" for f in formula_lines)
                body += f"\n\n**Formulas:**\n{formula_block}"

            body = strip_heading_echo(heading, body)

        if body and body.strip():
            section_notes.append((heading, body))

    if not section_notes:
        return "Unable to generate summary."

    # Store raw section lines for Quick Revision / Key Takeaways so those
    # functions work from source content rather than re-parsing rendered markdown.
    DOCUMENT_DATA["section_lines"] = sections  # list of (heading, [raw_lines])

    parent_of = build_hierarchy(section_notes)
    rendered = []
    for heading, body in section_notes:
        level = "###" if parent_of.get(heading) else "##"
        rendered.append(f"{level} {heading}\n\n{body}")

    final_notes = "# Study Notes\n\n" + "\n\n---\n\n".join(rendered)

    # =====================================
    # DOCUMENT-LEVEL QUICK REVISION + TAKEAWAYS
    # =====================================
    quick_revision = generate_quick_revision(section_notes, formulas)
    key_takeaways = generate_key_takeaways(section_notes)

    if quick_revision:
        final_notes += "\n\n---\n\n" + quick_revision
    if key_takeaways:
        final_notes += "\n\n" + key_takeaways

    # =====================================
    # BASIC CONTENT PRESERVATION VALIDATION
    # =====================================

    input_formula_count = len(formulas)

    output_formula_count = sum(
        1
        for line in final_notes.splitlines()
        if "=" in line and len(line.strip()) <= 120
    )

    if input_formula_count > 0:
        if output_formula_count < input_formula_count:
            print(
                f"WARNING: Possible formula loss. "
                f"Input={input_formula_count}, "
                f"Output≈{output_formula_count}"
            )
        else:
            print(
                f"Formula preservation check passed: "
                f"{input_formula_count} detected."
            )

    return final_notes


# FIX #12 / #17 (review round 2), extended in review round 3 (item #9):
# group formulas by category instead of a flat undifferentiated list.
# "Decision Trees / Information Theory" added alongside the original
# statistics categories so entropy/information-gain/gini formulas get a
# home instead of falling into "Other".
_FORMULA_CATEGORIES = [
    ("Decision Trees / Information Theory",
     ["entropy", "information gain", "gain ratio", "split info", "gini", "gain"]),
    ("Central Tendency", ["mean", "median", "mode"]),
    ("Dispersion", ["variance", "std dev", "standard deviation", "range",
                     "iqr", "quartile", "sd"]),
    ("Relationships", ["correlation", "covariance"]),
    ("Scaling & Standardization", ["z-score", "z score"]),
]


def _categorize_formula(formula):
    left = formula.split("=", 1)[0].split("(", 1)[0].lower()
    for category, terms in _FORMULA_CATEGORIES:
        if any(_term_matches(term, left) if term in _WORD_BOUNDARY_TERMS else term in left for term in terms):
            return category
    return "Other"


def format_formulas_section(formulas):
    groups = OrderedDict()
    seen = set()

    for f in formulas:

        if f in seen:
            continue

        seen.add(f)

        term = f.split("=", 1)[0].strip()
        expr = f.split("=", 1)[1].strip() if "=" in f else ""

        category = _categorize_formula(f)

        groups.setdefault(category, []).append((term, expr))

    out = ["## 📌 Important Formulas"]

    for category, items in groups.items():
        out.append(f"\n**{category}**")

        for term, expr in items:
            out.append(f"- {term}\n    Formula: {expr}")

    return "\n".join(out)


# =====================================
# RETRIEVAL FOR Q&A
# =====================================

def retrieve_relevant_chunk(query, chunks, top_k=None):
    """
    TF-IDF retrieval with relative relevance threshold.

    Instead of a fixed 0.15 score cut-off (which behaves differently
    across dense textbooks vs sparse slide decks), we:
      1. Score all chunks against the query.
      2. Keep the top-k candidates.
      3. Discard chunks whose score is < 20% of the best score in the
         candidate set — i.e. clearly irrelevant relative to the best match.
      4. If *all* top-k scores are very low in absolute terms (<0.05), we
         tell the caller there is insufficient source material.

    Also boosts chunks whose heading overlaps with query terms (exact
    multi-word phrase match gets +0.10 additive boost).
    """
    if not chunks:
        return ""

    top_k = top_k or min(4, len(chunks))

    if len(chunks) <= top_k:
        return "\n\n".join(chunks)

    vectorizer = DOCUMENT_DATA.get("vectorizer")
    tfidf_matrix = DOCUMENT_DATA.get("tfidf_matrix")

    if vectorizer is None or tfidf_matrix is None:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
        tfidf_matrix = vectorizer.fit_transform(chunks)
        DOCUMENT_DATA["vectorizer"] = vectorizer
        DOCUMENT_DATA["tfidf_matrix"] = tfidf_matrix

    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, tfidf_matrix)[0]

    # ── Heading-overlap boost ──────────────────────────────────────────
    query_lower = query.lower()
    query_words = set(re.findall(r'[a-z]{3,}', query_lower))
    boosted = similarities.copy()
    for idx, chunk in enumerate(chunks):
        first_line = chunk.split("\n", 1)[0].lower()
        heading_words = set(re.findall(r'[a-z]{3,}', first_line))
        overlap = len(query_words & heading_words)
        if overlap >= 2:
            boosted[idx] += 0.10
        elif overlap == 1 and len(query_words) <= 4:
            boosted[idx] += 0.05

    top_indices = boosted.argsort()[-top_k:][::-1]
    best_score = boosted[top_indices[0]]

    # ── Absolute floor — if best match is near zero, context is absent ─
    ABSOLUTE_FLOOR = 0.05
    if best_score < ABSOLUTE_FLOOR:
        return ""          # caller will detect empty context and say so

    # ── Relative threshold — discard chunks far below the best match ───
    RELATIVE_RATIO = 0.20
    retrieved = []
    for i in top_indices:
        if boosted[i] >= best_score * RELATIVE_RATIO:
            retrieved.append(chunks[i])

    # Always return at least one chunk (the best one)
    if not retrieved:
        retrieved.append(chunks[top_indices[0]])

    return "\n\n".join(retrieved)

def try_list_answer(context):
    lines = []

    for line in context.split("\n"):
        line = line.strip()

        if (
            line.startswith(("-", "•"))
            or re.match(r"^\d+[\).]", line)
        ):
            lines.append(line)

    if len(lines) >= 2:
        return "**Answer (Extracted List):**\n\n" + "\n".join(lines[:15])

    return None


# =====================================
# GENERATE ANSWER
# =====================================

# ── Intent detection patterns (deterministic, no model needed) ───────────────
_INTENT_FACTUAL = re.compile(
    r'\b(what is|what are|define|who is|which is|name the|what does .{1,30} mean)\b',
    re.IGNORECASE,
)
_INTENT_EXPLANATION = re.compile(
    r'\b(explain|describe|elaborate|tell me about|what do you mean by)\b',
    re.IGNORECASE,
)
_INTENT_HOW = re.compile(
    r'\b(how does|how do|how is|how are|how can|how should|how to)\b',
    re.IGNORECASE,
)
_INTENT_WHY = re.compile(
    r'\b(why is|why are|why does|why do|why should|what is the reason|'
    r'what causes|what makes)\b',
    re.IGNORECASE,
)
_INTENT_FORMULA = re.compile(
    r'\b(formula|equation|expression|calculate|formula for|'
    r'variable|what does .{1,20} stand for|what is .{1,20} in the formula)\b',
    re.IGNORECASE,
)
_INTENT_DERIVATION = re.compile(
    r'\b(derive|derivation|derived|proof|prove|where does .{1,30} come from)\b',
    re.IGNORECASE,
)
_INTENT_COMPARISON = re.compile(
    r'\b(difference between|compare|versus|vs\.?|contrast|'
    r'distinguish|similarities|advantages|disadvantages)\b',
    re.IGNORECASE,
)
_INTENT_ALGORITHM = re.compile(
    r'\b(algorithm|steps|procedure|pseudocode|how to perform|'
    r'explain the steps|explain this algorithm|step by step)\b',
    re.IGNORECASE,
)
_INTENT_SUMMARY = re.compile(
    r'\b(summarize|summary|summarise|give me the main points|overview)\b',
    re.IGNORECASE,
)
_INTENT_REVISION = re.compile(
    r'\b(revision|revise|quick revision|key points|what should I remember|'
    r'important points|cheat sheet)\b',
    re.IGNORECASE,
)


def _detect_question_intent(question):
    """
    Return one of: FACTUAL | EXPLANATION | HOW | WHY | FORMULA |
                   DERIVATION | COMPARISON | LIST | ALGORITHM |
                   SUMMARY | REVISION | GENERAL
    Uses deterministic regex — no model needed.
    """
    q = question.strip()
    if _INTENT_REVISION.search(q):    return "REVISION"
    if _INTENT_SUMMARY.search(q):     return "SUMMARY"
    if _INTENT_ALGORITHM.search(q):   return "ALGORITHM"
    if _INTENT_COMPARISON.search(q):  return "COMPARISON"
    if _INTENT_DERIVATION.search(q):  return "DERIVATION"
    if _INTENT_FORMULA.search(q):     return "FORMULA"
    if _INTENT_WHY.search(q):         return "WHY"
    if _INTENT_HOW.search(q):         return "HOW"
    if _INTENT_EXPLANATION.search(q): return "EXPLANATION"
    if _INTENT_FACTUAL.search(q):     return "FACTUAL"
    if _LIST_INTENT_RE.search(q):     return "LIST"
    return "GENERAL"


def _build_explanation_from_context(context, intent):
    """
    Construct a connected explanation from retrieved source sentences.
    Uses structured classification to order:
        definitions → how/why → examples → key points.
    Preserves source order within each group so the flow feels natural.
    Does NOT invent facts; only uses sentences present in context.
    """
    sentences = [s.strip() for s in split_sentences(context)
                 if _is_study_sentence(s.strip())]
    if not sentences:
        return None

    total = len(sentences)
    # Classify each sentence; keep source index for ordering
    buckets = {"definition": [], "how_it_works": [], "importance": [],
               "example": [], "general": []}
    for i, s in enumerate(sentences):
        label = _classify_sentence(s, position=i, total=total)
        if label != "formula":
            buckets.get(label, buckets["general"]).append((i, s))

    def _fmt(bucket_items, limit=4):
        """Format bucket items in source order as prose paragraph."""
        if not bucket_items:
            return ""
        # sort by source position to preserve original order
        items = sorted(bucket_items, key=lambda x: x[0])[:limit]
        sents = []
        seen = set()
        for _, s in items:
            key = re.sub(r'\s+', ' ', s[:60].lower())
            if key not in seen:
                seen.add(key)
                if s[-1] not in ".?!":
                    s = s + "."
                sents.append(s)
        return " ".join(sents) if sents else ""

    parts = []

    # Definition block — always first
    def_text = _fmt(buckets["definition"], 3)
    if def_text:
        parts.append(def_text)

    # How-it-works / mechanism
    how_text = _fmt(buckets["how_it_works"], 3)
    if how_text and intent in ("EXPLANATION", "HOW", "WHY", "GENERAL"):
        parts.append(how_text)

    # Importance / significance — include for WHY and EXPLANATION
    imp_text = _fmt(buckets["importance"], 2)
    if imp_text and intent in ("WHY", "EXPLANATION"):
        parts.append(imp_text)

    # General context — always include when short
    gen_text = _fmt(buckets["general"], 3)
    if gen_text and not parts:
        parts.append(gen_text)
    elif gen_text and intent in ("EXPLANATION", "GENERAL"):
        parts.append(gen_text)

    # Example — last
    ex_text = _fmt(buckets["example"], 2)
    if ex_text:
        parts.append("*Example from the source:* " + ex_text)

    if not parts:
        return None

    return "\n\n".join(parts)


# =====================================
# GENERATE ANSWER
# =====================================

def generate_answer(question, context=None):
    load_models()

    question = question.strip()
    if not question:
        return "Please ask a question."

    question_lower = question.lower()

    # ── Direct formula listing request ───────────────────────────────
    if question_lower.strip() in {
        "formula", "formulas", "important formulas", "important formula",
        "list formulas", "list all formulas", "all formulas",
        "equations", "list equations",
    }:
        formulas = DOCUMENT_DATA.get("formulas", [])
        if not formulas:
            return "No formulas were detected in the provided document."
        formatted = "\n".join(f"- `{f}`" for f in formulas)
        return f"**Formulas found in the document:**\n\n{formatted}"

    # ── Retrieve relevant context ─────────────────────────────────────
    if context is None:
        context = retrieve_relevant_chunk(
            question, DOCUMENT_DATA.get("chunks", [])
        )

    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("RETRIEVED CONTEXT (first 400 chars):", context[:400])
    print("=" * 80 + "\n")

    # ── No context means the document lacks relevant content ──────────
    if not context.strip():
        if not DOCUMENT_DATA.get("chunks"):
            return "The document hasn't been processed yet — please generate study notes first."
        return (
            "**The provided material does not contain enough information "
            "to answer this question.**\n\n"
            "Try rephrasing, or ask about a topic that appears in the document."
        )

    # ── Intent detection ──────────────────────────────────────────────
    intent = _detect_question_intent(question)

    # ── LIST intent — return extracted list items ─────────────────────
    if intent == "LIST" or _LIST_INTENT_RE.search(question):
        list_answer = try_list_answer(context)
        if list_answer:
            return list_answer

    # ── REVISION intent ───────────────────────────────────────────────
    if intent == "REVISION":
        section_notes = [
            (h, "\n".join(ln))
            for h, ln in DOCUMENT_DATA.get("section_lines", [])
        ]
        if section_notes:
            rev = generate_quick_revision(section_notes, DOCUMENT_DATA.get("formulas", []))
            if rev:
                return rev
        # fallback — use context
        explanation = _build_explanation_from_context(context, intent)
        if explanation:
            return f"**Quick Revision Notes:**\n\n{explanation}"

    # ── FORMULA intent ────────────────────────────────────────────────
    if intent == "FORMULA":
        formulas = DOCUMENT_DATA.get("formulas", [])
        # Try to find formulas mentioned in the retrieved context
        context_formulas = [
            l.strip() for l in context.splitlines()
            if is_formula(l.strip()) and formula_is_reliable(l.strip())
        ]
        if context_formulas:
            out = ["**Formula(s) from the source:**\n"]
            for f in context_formulas:
                out.append(f"`{f}`")
                # Look for variable definitions in surrounding context
                fmt = _format_formula_block(f, context.splitlines())
                if "Where:" in fmt or "Variables:" in fmt:
                    out.append(fmt.split("`" + f + "`", 1)[-1].strip())
            return "\n\n".join(out)
        elif formulas:
            # Return all document formulas if question is generic
            formatted = "\n".join(f"- `{f}`" for f in formulas)
            return f"**Formulas found in the document:**\n\n{formatted}"

    # ── EXPLANATION / HOW / WHY — build connected explanation ─────────
    if intent in ("EXPLANATION", "HOW", "WHY"):
        explanation = _build_explanation_from_context(context, intent)
        if explanation:
            header = {
                "EXPLANATION": "**Explanation:**",
                "HOW": "**How it works:**",
                "WHY": "**Why it matters:**",
            }.get(intent, "**Answer:**")
            return f"{header}\n\n{explanation}"

    # ── COMPARISON intent ─────────────────────────────────────────────
    if intent == "COMPARISON":
        # Try extractive bullets first; fall back to prose explanation
        list_answer = try_list_answer(context)
        if list_answer:
            return list_answer
        explanation = _build_explanation_from_context(context, "GENERAL")
        if explanation:
            return f"**Comparison from the source:**\n\n{explanation}"

    # ── FACTUAL / GENERAL — use RoBERTa SQuAD2 ───────────────────────
    try:
        result = qa_pipeline(
            question=question,
            context=context,
            handle_impossible_answer=True,
        )
        answer = result["answer"].strip()
        score  = result["score"]

        print(f"QA Score : {score:.4f}")
        print(f"QA Answer: {answer}")
        print("=" * 80)

        if not answer or score < 0.30:
            # Low-confidence QA — try building an explanation instead
            explanation = _build_explanation_from_context(context, "EXPLANATION")
            if explanation:
                return (
                    f"**I couldn't extract a precise answer, "
                    f"but here is the relevant content:**\n\n{explanation}"
                )
            return (
                "**I couldn't find a confident answer to that in the document.**\n\n"
                "Try rephrasing the question, or asking about a specific "
                "term or section from the text."
            )

        if len(answer.split()) < 3:
            # Very short QA answer — enrich with surrounding context sentence
            start_idx = result.get("start", 0)
            end_idx   = result.get("end", len(context))
            sent_start = max(context.rfind(".", 0, start_idx),
                             context.rfind("\n", 0, start_idx))
            sent_end = context.find(".", end_idx)
            if sent_end == -1:
                sent_end = min(end_idx + 200, len(context))
            snippet = context[sent_start + 1: sent_end + 1].strip()
            return f"**Answer:** {answer}\n\n**Context:**\n{snippet}"

        # Good QA answer — extract supporting sentence
        start_idx = result.get("start", 0)
        end_idx   = result.get("end", len(context))
        sent_start = max(context.rfind(".", 0, start_idx),
                         context.rfind("\n", 0, start_idx))
        sent_end = context.find(".", end_idx)
        if sent_end == -1:
            sent_end = len(context)
        snippet = context[sent_start + 1: sent_end + 1].strip()

        return (
            f"**Answer:** {answer}\n\n"
            f"**Supporting Text:**\n{snippet}"
        )

    except Exception as e:
        logging.exception("QA pipeline failed")
        # Last resort: return the best explanation we can build
        explanation = _build_explanation_from_context(context, "GENERAL")
        if explanation:
            return f"**Relevant content from the document:**\n\n{explanation}"
        return f"Unable to generate an answer: {e}"
