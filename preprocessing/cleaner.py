import re
from detectors.formulas import is_formula, _looks_like_formula_line, _looks_like_formula_continuation
from detectors.pseudocode import _looks_like_pseudocode_line
from detectors.headings import is_heading, _is_heading_continuation
from detectors.content_shape import _is_table_data_row, _is_example_marker, is_standalone_noise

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
        is_block_boundary  = line == "\x01BLOCK\x01"

        # Block boundary: flush current accumulated line, discard the marker.
        # This prevents lines from different source blocks being joined,
        # regardless of punctuation. The sentinel never appears in output.
        if is_block_boundary:
            if current:
                merged.append(current)
                current = ""
            continue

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

