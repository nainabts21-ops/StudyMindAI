import re
from detectors.formulas import is_formula, _looks_like_formula_line, _looks_like_formula_continuation
from detectors.pseudocode import _looks_like_pseudocode_line
from detectors.headings import is_heading, _TABLE_FRAGMENT_WORDS

def looks_like_problem(text):
    """
    Detect worked-problem / question text.
    Word-boundary matching only — "compute" must NOT match inside
    "Computer Science" and "solve" must NOT match inside "solving".
    (Subject-invariance: the trigger is the imperative verb form, not
    any occurrence of the letters.)
    """
    import re as _re

    return (
        len(text.split()) >= 8
        and bool(_re.search(
            r'\b(calculate|find|determine|compute|consider|assume|'
            r'suppose|derive|solve)\b|'
            r'\bwhat\s+(is|are)\b',
            text.lower(),
        ))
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
# (e.g. "Yes Single 125K No"), diagram OCR labels (category words,
# bare "Yes"/"No"/numbers), and runs of bare "Example
# N" markers were surviving into the notes verbatim, row by row / label
# by label. These get collapsed into a single descriptive line *before*
# heading detection and line-merging ever see them, so downstream code
# just treats the placeholder like normal prose.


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
    """A complete table row on one line (e.g. 'Alice Engineer 95000 Yes')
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



def is_standalone_noise(line):
    line = line.strip()

    if re.fullmatch(r'\[\d+(?:-\d+)+\]', line):
        return True

    return False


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


