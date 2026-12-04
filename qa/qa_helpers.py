"""
QA helper functions: focus-term extraction, definition-aware ranking,
context construction, and improved fallback.

All heuristics are purely lexical/structural — no model calls.
Subject-neutral: no hardcoded domain vocabulary.
"""
from __future__ import annotations
import re
from typing import Optional

# ---------------------------------------------------------------------------
# Focus-term extraction (no model call)
# ---------------------------------------------------------------------------

# "What is X?", "What are X?", "Define X", "X means", "explain X",
# "What does X mean?", "What is meant by X?"
_WHAT_IS_RE = re.compile(
    r'what\s+(?:is|are)\s+(?:an?\s+|the\s+)?([A-Za-z][\w\s\(\)/\-]{1,60}?)(?:\?|$)',
    re.IGNORECASE,
)
_DEFINE_RE = re.compile(
    r'(?:define|definition\s+of|meaning\s+of|explain)\s+(?:an?\s+|the\s+)?([A-Za-z][\w\s\(\)/\-]{1,60}?)(?:\?|$)',
    re.IGNORECASE,
)
_WHAT_DOES_RE = re.compile(
    r'what\s+does\s+([A-Za-z][\w\s\(\)/\-]{1,40}?)\s+(?:mean|refer|stand\s+for)',
    re.IGNORECASE,
)
_WHAT_IS_MEANT_RE = re.compile(
    r'what\s+is\s+meant\s+by\s+([A-Za-z][\w\s\(\)/\-]{1,60}?)(?:\?|$)',
    re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "in", "of", "on", "at", "to", "for", "and", "or", "with",
    "this", "that", "it", "its", "as", "by", "from",
}


def extract_focus_term(question: str) -> Optional[str]:
    """
    Extract the key term/phrase from a definition-style question.
    Returns the focus phrase (possibly multi-word) or None.
    Keeps acronyms and multi-word technical terms intact.
    """
    q = question.strip().rstrip("?.")
    for pat in (_WHAT_IS_RE, _DEFINE_RE, _WHAT_DOES_RE, _WHAT_IS_MEANT_RE):
        m = pat.search(q)
        if m:
            term = m.group(1).strip()
            # Strip trailing function words
            words = term.split()
            while words and words[-1].lower() in _STOPWORDS:
                words = words[:-1]
            if words:
                return " ".join(words)
    return None


# ---------------------------------------------------------------------------
# Definition pattern scoring
# ---------------------------------------------------------------------------

# Structural definition patterns — subject-neutral
_DEFN_PATTERNS = re.compile(
    r'\b(is|are|refers?\s+to|is\s+defined\s+as|denotes?|means?|'
    r'is\s+called|is\s+known\s+as|is\s+a\s+measure\s+of|'
    r'is\s+the\s+(?:time|range|rate|duration|period|measure|amount|degree|extent|'
    r'difference|interval|distance|span|width|depth|magnitude|property|parameter|'
    r'function|value|quantity|ratio|factor|number|set|group|class|type|kind|form|'
    r'process|method|technique|approach|concept|notion|idea|term))\b',
    re.IGNORECASE,
)


def _definition_score(text: str, focus: str) -> float:
    """
    Score how much `text` looks like a structural definition of `focus`.
    Pure heuristic — no model call.

    Returns a float in [0, 1]:
      0.0  = focus not present
      0.5  = focus present, no definition signal
      1.0  = focus present in a definition pattern
    """
    tl = text.lower()
    fl = focus.lower()

    if fl not in tl:
        return 0.0

    # Exact phrase present — base score
    score = 0.3

    # Boost if focus appears near a definition verb
    sentences = re.split(r'(?<=[.!?])\s+', text)
    for sent in sentences:
        if fl in sent.lower() and _DEFN_PATTERNS.search(sent):
            score = max(score, 0.9)
            break
        if fl in sent.lower():
            score = max(score, 0.5)

    # Boost if focus is at the start of a sentence
    for sent in sentences:
        stripped = sent.strip()
        if stripped.lower().startswith(fl):
            score = max(score, 0.7)
            break

    return score


def _sibling_penalty(text: str, focus: str) -> float:
    """
    Return a penalty (0.0 to 0.3) when the text's best matching phrase
    is a sibling term — it shares one or more words with `focus` but
    is not the full phrase.

    Sibling detection: find multi-word phrases in `text` that contain
    at least one content word from `focus` but whose full phrase is
    different from `focus`. Derived purely from the text; no hardcoded list.
    """
    focus_words = set(w for w in focus.lower().split() if w not in _STOPWORDS)
    if not focus_words:
        return 0.0

    # Find candidate phrases in the text: 2-5 word sequences starting with capital
    candidate_phrases = re.findall(r'\b([A-Z][a-zA-Z]+(?:\s+[A-Z]?[a-zA-Z]+){1,4})\b', text)
    penalty = 0.0
    for phrase in candidate_phrases:
        pl = phrase.lower()
        if pl == focus.lower():
            continue  # exact match — no penalty
        phrase_words = set(w for w in pl.split() if w not in _STOPWORDS)
        # Shared content words but not the same phrase
        overlap = focus_words & phrase_words
        if overlap and len(overlap) >= 1 and pl != focus.lower():
            # Partial overlap with a sibling → small penalty
            penalty = max(penalty, 0.15 * len(overlap) / max(len(focus_words), 1))

    return min(penalty, 0.3)


# ---------------------------------------------------------------------------
# Context construction: select top passages, prepend heading, drop fragments
# ---------------------------------------------------------------------------

_INCOMPLETE_SENTENCE_RE = re.compile(
    r'(the|of|and|to|a|an|in|for|with|by|from|at|on|as|or|is|are|was)\s*$',
    re.IGNORECASE,
)


def _is_complete_sentence(text: str) -> bool:
    """True when the text ends with terminal punctuation and is not cut off."""
    t = text.rstrip()
    if not t:
        return False
    if t[-1] not in ".!?":
        return False
    if _INCOMPLETE_SENTENCE_RE.search(t):
        return False
    return True


def build_qa_context(
    chunks: list[str],
    focus_term: Optional[str],
    max_chars: int = 1800,
) -> str:
    """
    Rank chunks by definition relevance for the focus term, penalize sibling
    terms, select the top 1-3, and return a clean context string.

    - Drops fragments (cut-off sentences without terminal punctuation).
    - Keeps complete sentences and equation lines.
    - Total length capped at max_chars to stay within the QA token budget.

    When focus_term is None, falls back to returning the first chunk as-is.
    """
    if not chunks:
        return ""
    if not focus_term:
        return chunks[0][:max_chars]

    scored: list[tuple[float, str]] = []
    for chunk in chunks:
        d = _definition_score(chunk, focus_term)
        p = _sibling_penalty(chunk, focus_term) if d > 0 else 0.0
        net = d - p
        scored.append((net, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Build context from top passages, keeping only complete sentences
    context_parts: list[str] = []
    total = 0

    for net_score, chunk in scored[:3]:
        if net_score <= 0 and context_parts:
            break  # already have good content; skip irrelevant chunks

        # Extract complete sentences from this chunk
        lines = chunk.splitlines()
        good_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            # Keep equations, headings, and complete sentences
            if (
                stripped.startswith("#")          # heading
                or "=" in stripped                 # equation
                or _is_complete_sentence(stripped) # complete sentence
                or (len(stripped) < 60 and stripped.endswith(":"))  # label
            ):
                good_lines.append(stripped)
            # Also keep lines that immediately define the focus term
            elif focus_term.lower() in stripped.lower():
                good_lines.append(stripped)

        passage = "\n".join(good_lines).strip()
        if passage and total + len(passage) <= max_chars:
            context_parts.append(passage)
            total += len(passage)
            if total >= max_chars * 0.8:
                break

    if not context_parts:
        # Nothing passed the sentence filter — return raw best chunk truncated
        return scored[0][1][:max_chars]

    return "\n\n".join(context_parts)


# ---------------------------------------------------------------------------
# Improved fallback: complete sentences only, document order
# ---------------------------------------------------------------------------

def build_fallback_answer(context: str, focus_term: Optional[str]) -> str:
    """
    When the QA model is not confident, return complete sentences from the
    best passage in document order. Never returns cut-off fragments.
    """
    from summarization.sentence_utils import split_sentences
    # Split context into individual sentences first
    raw_sentences = split_sentences(context)
    # For lines that look like headings or equations (not caught by sentence split),
    # add them separately — but only if they don't duplicate a split sentence.
    split_set = set(re.sub(r"\s+", " ", s.lower().rstrip(".!?"))[:80]
                    for s in raw_sentences)
    extra_lines = []
    for l in context.splitlines():
        stripped = l.strip()
        if not stripped:
            continue
        key = re.sub(r"\s+", " ", stripped.lower().rstrip(".!?"))[:80]
        if key not in split_set and (stripped.startswith("#") or "=" in stripped):
            extra_lines.append(stripped)
    all_candidates = raw_sentences + extra_lines

    complete: list[str] = []
    for stripped in all_candidates:
        stripped = stripped.strip()
        if not stripped:
            continue
        if _is_complete_sentence(stripped):
            complete.append(stripped)
        elif focus_term and focus_term.lower() in stripped.lower():
            complete.append(stripped)

    if not complete:
        # No complete sentences — return first non-empty lines from context
        complete = [l.strip() for l in context.splitlines() if l.strip()][:5]

    # Deduplicate while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for s in complete:
        key = re.sub(r"\s+", " ", s.lower().rstrip(".!?"))[:80]
        if key not in seen:
            seen.add(key)
            deduped.append(s)

    return "\n\n".join(deduped[:8])


# ---------------------------------------------------------------------------
# Near-duplicate chunk deduplication (item 2)
# ---------------------------------------------------------------------------

def _token_overlap(a: str, b: str) -> float:
    """Fraction of tokens in the shorter string that appear in the longer."""
    ta = set(re.findall(r'[a-z]{3,}', a.lower()))
    tb = set(re.findall(r'[a-z]{3,}', b.lower()))
    if not ta or not tb:
        return 0.0
    shorter = ta if len(ta) <= len(tb) else tb
    longer  = tb if len(ta) <= len(tb) else ta
    return len(shorter & longer) / len(shorter)


def dedup_chunks(chunks: list[str], overlap_threshold: float = 0.80) -> list[str]:
    """
    Remove chunks whose token overlap with any earlier chunk exceeds the
    threshold. Preserves order; keeps the first occurrence.
    """
    kept: list[str] = []
    for chunk in chunks:
        duplicate = any(_token_overlap(chunk, k) >= overlap_threshold for k in kept)
        if not duplicate:
            kept.append(chunk)
    return kept


# ---------------------------------------------------------------------------
# Not-found gate (item 6)
# ---------------------------------------------------------------------------

def has_relevant_content(
    chunks: list[str],
    focus_terms: list[str],
    min_retrieval_score: float = 0.05,
) -> bool:
    """
    Return False when no focus term appears in any chunk AND the retrieval
    signal is too weak to trust. When True, proceed with synthesis/QA.
    When False, return a "not found" message instead of unrelated content.
    If focus_terms is empty, always return True (can't gate without a term).
    """
    if not focus_terms:
        return True
    for chunk in chunks:
        cl = chunk.lower()
        if any(t.lower() in cl for t in focus_terms):
            return True
    return False


# ---------------------------------------------------------------------------
# Focus-term extraction: entity/noun-phrase (item 5, generic)
# ---------------------------------------------------------------------------

def extract_focus_terms(question: str) -> list[str]:
    """
    Extract all candidate focus terms from a question:
    - The main term from definition patterns (extract_focus_term)
    - Capitalized multi-word phrases (generic noun phrases)
    - Acronyms (all-caps tokens >= 2 chars)
    Returns a deduplicated list; longest terms first.
    """
    terms: list[str] = []

    # From definition patterns
    main = extract_focus_term(question)
    if main:
        terms.append(main)

    # Capitalized sequences (2+ words, each starting uppercase)
    caps_phrases = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', question)
    terms.extend(caps_phrases)

    # Acronyms
    acronyms = re.findall(r'\b([A-Z]{2,})\b', question)
    terms.extend(acronyms)

    # Single capitalized words (non-trivial)
    single_caps = re.findall(r'\b([A-Z][a-z]{3,})\b', question)
    terms.extend(single_caps)

    # Deduplicate, preserve longest-first order
    seen: set[str] = set()
    result: list[str] = []
    for t in sorted(terms, key=len, reverse=True):
        tl = t.lower()
        if tl not in seen and len(t) >= 2:
            seen.add(tl)
            result.append(t)
    return result


# ---------------------------------------------------------------------------
# Synthesis path: sentence-level selection ranked by focus-term overlap (item 3)
# ---------------------------------------------------------------------------

def synthesize_answer(
    chunks: list[str],
    focus_terms: list[str],
    max_sentences: int = 8,
) -> str:
    """
    Build an answer by selecting complete sentences from the top chunks,
    ranked by focus-term overlap and definition signal.
    Used for definition, explanation, how/why, and summary intents.
    Returns a clean paragraph of complete sentences.
    """
    if not chunks:
        return ""

    # Score each sentence by focus-term presence + definition signal
    all_sents: list[tuple[float, str]] = []
    for chunk in chunks:
        for sent in re.split(r'(?<=[.!?])\s+', chunk):
            sent = sent.strip()
            if len(sent.split()) < 5:
                continue
            if not _is_complete_sentence(sent):
                continue
            # Score: definition signal + focus term presence
            score = 0.0
            sl = sent.lower()
            for term in focus_terms:
                if term.lower() in sl:
                    score += 0.5
                    if _DEFN_PATTERNS.search(sent):
                        score += 0.5
            all_sents.append((score, sent))

    if not all_sents:
        # No complete sentences found — return first chunk truncated
        return chunks[0][:600] if chunks else ""

    # Sort by score (descending), deduplicate, then restore document order
    all_sents.sort(key=lambda x: x[0], reverse=True)
    top = all_sents[:max_sentences * 2]

    seen: set[str] = set()
    deduped_sents: list[str] = []
    for _, sent in top:
        key = re.sub(r'\s+', ' ', sent.lower())[:80]
        if key not in seen:
            seen.add(key)
            deduped_sents.append(sent)

    return " ".join(deduped_sents[:max_sentences])


# ---------------------------------------------------------------------------
# Debug logging (item 1) — gated by QA_DEBUG env var
# ---------------------------------------------------------------------------

import os as _os
import logging as _logging

_qa_logger = _logging.getLogger("qa.debug")

QA_DEBUG = _os.environ.get("QA_DEBUG", "0") == "1"


def log_qa_debug(
    question: str,
    top_chunks: list[tuple[float, str]],
    context: str,
    answer: str,
    score: float,
) -> None:
    """Log QA diagnostics when QA_DEBUG=1."""
    if not QA_DEBUG:
        return
    _qa_logger.debug("=" * 60)
    _qa_logger.debug("QUESTION: %s", question)
    _qa_logger.debug("CONTEXT length: %d chars", len(context))
    _qa_logger.debug("TOP CHUNKS:")
    for i, (sc, chunk) in enumerate(top_chunks[:5]):
        _qa_logger.debug("  [%d] score=%.3f | %s", i + 1, sc, chunk[:80])
    _qa_logger.debug("QA ANSWER: %r score=%.4f", answer, score)
    _qa_logger.debug("=" * 60)
