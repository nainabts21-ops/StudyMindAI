import re
from sklearn.feature_extraction.text import TfidfVectorizer
from detectors.formulas import is_formula
from detectors.pseudocode import _looks_like_pseudocode_line, is_pseudocode_block
from detectors.content_shape import _is_table_data_row
from summarization.sentence_classify import (
    _DEFINITION_SIGNALS, _HOWWORKS_SIGNALS, _EXAMPLE_SIGNALS
)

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
                # Only add period when not ending with comma/dash/terminal punct
                end = sentence[-1] if sentence else ""
                if end not in (".","!","?",":",",","-","\u2013","\u2014"):
                    sentence = sentence + "."
                bullets.append(f"- {sentence}")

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
        # Ensure terminal punctuation — but never after a comma or hyphen
        if s[-1] not in ".?!:" and s[-1] not in (",", "-", "\u2013", "\u2014"):
            s = s + "."
        # Strip leading bullet/dash artifacts
        s = re.sub(r'^[-\u2022*\u2023\u203a]\s+', '', s)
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
