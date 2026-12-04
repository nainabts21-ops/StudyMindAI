import re
import config as _cfg
from detectors.formulas import is_formula, formula_is_reliable
from detectors.pseudocode import _looks_like_pseudocode_line, format_pseudocode_block
from detectors.content_shape import _is_table_data_row
from summarization.sentence_utils import (
    rank_sentences_tfidf, _is_study_sentence,
    _format_sentences_as_prose, _format_as_numbered_steps
)
from summarization.sentence_classify import _classify_sentence, _detect_content_type
from summarization.content_guards import (
    label_is_warranted, has_lead_in, is_code_line,
    strip_stray_trailing_dot, should_normalize_line, normalize_math_unicode,
    reference_heading,
)

_TERMINAL_PUNCT = (".", "!", "?", ":", ";")


def _end_with_period(s: str) -> str:
    """
    Append a period only when the string does not already end with terminal
    punctuation AND does not end with a comma (which would produce ',.').
    Never adds a period after a hyphen, dash, or comma.
    """
    s = s.rstrip()
    if not s:
        return s
    if s[-1] in _TERMINAL_PUNCT:
        return s
    if s[-1] in (",", "-", "\u2013", "\u2014"):
        return s
    return s + "."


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
    parts = [f"`{normalize_math_unicode(formula)}`"]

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

def generate_topic_explanation(heading, lines, content_type=None, show_per_section_revision=True):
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
        elif _looks_like_pseudocode_line(stripped) or is_code_line(stripped):
            pseudocode_lines.append(stripped)
        elif _is_table_data_row(stripped):
            # Table data rows are neither prose nor formulas — skip
            pass
        else:
            # Apply math Unicode normalisation to operator-containing lines
            if should_normalize_line(stripped):
                stripped = normalize_math_unicode(stripped)
            # Strip stray trailing dot from cut-off code/equation lines
            stripped = strip_stray_trailing_dot(stripped)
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
        if def_sents and label_is_warranted("Definition", prose_lines):
            first_def = _format_sentences_as_prose(def_sents[:2])
            if first_def:
                parts.append("**Definition**\n\n" + first_def)
            def_set = set(def_sents[:2])
            remaining = [s for s in all_ordered if s not in def_set]
            if remaining:
                prose = _format_sentences_as_prose(remaining)
                if prose and label_is_warranted("Explanation", prose_lines):
                    parts.append("**Explanation**\n\n" + prose)
                elif prose:
                    parts.append(prose)
        else:
            # Check if lines are really a reference list
            ref_heading = reference_heading(prose_lines)
            if ref_heading:
                all_prose = "\n".join(prose_lines)
                parts.append(all_prose)
            else:
                all_ordered = _all_sents_ordered()
                all_prose = _format_sentences_as_prose(all_ordered)
                if all_prose:
                    if len(all_ordered) >= 4 and label_is_warranted("Explanation", prose_lines):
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

        # Concept paragraph — all prose in source order (no sub-label)
        all_ordered = _all_sents_ordered()
        if all_ordered:
            parts.append(_format_sentences_as_prose(all_ordered))

        # Each formula on its own with variable context
        if formula_lines:
            for f in formula_lines:
                fb = _format_formula_block(f, prose_lines, formula_idx=(prose_lines.index(f) if f in prose_lines else None))
                parts.append("**Formula**\n\n" + fb)

        # Example — only if distinct example sentences exist and warranted
        ex_sents = _sents_by_label("example")
        ex_prose = _format_sentences_as_prose(ex_sents) if ex_sents else ""
        if ex_prose and label_is_warranted("Example", prose_lines):
            parts.append("**Example**\n\n" + ex_prose)
        elif ex_prose:
            parts.append(ex_prose)

    # ----------------------------------------------------------------
    # ALGORITHM  (pseudocode / step-by-step)
    # ----------------------------------------------------------------
    elif content_type == "algorithm":

        # Purpose — definition + importance sentences, plain prose (no sub-label)
        purpose_sents = _sents_by_label("definition", "importance")
        if purpose_sents:
            parts.append(_format_sentences_as_prose(purpose_sents))

        # Pseudocode block (verbatim, structure preserved)
        if pseudocode_lines:
            parts.append("**Algorithm**\n\n" + format_pseudocode_block(pseudocode_lines))
        else:
            step_sents = _sents_by_label("how_it_works", "general")
            if step_sents:
                source_numbered = any(
                    re.match(r'^\d+[\).]', l.strip()) for l in prose_lines
                )
                if source_numbered and label_is_warranted("Steps", prose_lines):
                    parts.append("**Steps**\n\n" + _format_as_numbered_steps(step_sents))
                else:
                    # No sub-label: emit as plain prose
                    parts.append(_format_sentences_as_prose(step_sents))

        ex_sents = _sents_by_label("example")
        if ex_sents and label_is_warranted("Example", prose_lines):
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
        if overview_sents and label_is_warranted("Overview", prose_lines):
            parts.append("**Overview**\n\n" + _format_sentences_as_prose(overview_sents))
        elif overview_sents:
            parts.append(_format_sentences_as_prose(overview_sents))

        # Comparison points — bullets are appropriate here
        compare_sents = _sents_by_label("how_it_works", "importance", "example")
        if compare_sents and label_is_warranted("Definition", prose_lines):
            bullets = "\n".join(
                "- " + _end_with_period(s.strip())
                for s in compare_sents
                if s.strip()
            )
            parts.append("**Key Points**\n\n" + bullets)
        elif compare_sents:
            bullets = "\n".join(
                "- " + _end_with_period(s.strip())
                for s in compare_sents
                if s.strip()
            )
            parts.append(bullets)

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
        if overview_sents and label_is_warranted("Overview", prose_lines):
            parts.append("**Overview**\n\n" + _format_sentences_as_prose(overview_sents))
        elif overview_sents:
            parts.append(_format_sentences_as_prose(overview_sents))

        step_sents = _sents_by_label("how_it_works", "general")
        if pseudocode_lines:
            parts.append("**Steps**\n\n" + format_pseudocode_block(pseudocode_lines))
        elif step_sents:
            source_numbered = any(
                re.match(r'^\d+[\).]', l.strip()) for l in prose_lines
            )
            if source_numbered and label_is_warranted("Steps", prose_lines):
                parts.append("**Steps**\n\n" + _format_as_numbered_steps(step_sents))
            elif source_numbered:
                parts.append(_format_as_numbered_steps(step_sents))
            else:
                parts.append(_format_sentences_as_prose(step_sents))

        ex_sents = _sents_by_label("example")
        if ex_sents and label_is_warranted("Example", prose_lines):
            parts.append("**Example**\n\n" + _format_sentences_as_prose(ex_sents))
        elif ex_sents:
            parts.append(_format_sentences_as_prose(ex_sents))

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
                    "- " + _end_with_period(s.strip())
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
    # STEP 5b: Lead-in without equation placeholder
    # If a prose line ends with a lead-in phrase and no equation block
    # follows in this section, insert a placeholder.
    # ------------------------------------------------------------------
    # (Lead-in placeholder is handled in renderer.py where page info is available)

    # ------------------------------------------------------------------
    # STEP 5: Pseudocode that didn't get handled in a specific branch
    # Only emit "Algorithm" label when there are real pseudocode blocks.
    if pseudocode_lines and content_type not in ("algorithm", "process"):
        parts.append("**Algorithm**\n\n" + format_pseudocode_block(pseudocode_lines))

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

    if (show_per_section_revision
            and _cfg.RULE_SECTION_REVISION
            and n_selected >= 6
            and content_type in ("conceptual", "mathematical", "algorithm", "process")):
        # Body sentences already shown (normalised) - revision must not repeat them
        body_shown = {
            re.sub(r'\s+', ' ', s[:60].lower())
            for s in selected_sentences
        }
        top_sents = rank_sentences_tfidf(raw_prose, keep_ratio=0.30, min_sentences=2)
        key_points = []
        for s in top_sents:
            s_clean = s.strip().rstrip(".")
            word_count = len(s_clean.split())
            key = re.sub(r'\s+', ' ', s_clean[:60].lower())
            # Complete-sentence check: starts capital/digit, ends with punctuation
            starts_ok = bool(s_clean) and (s_clean[0].isupper() or s_clean[0].isdigit())
            # Fragment check: must not be a "fragment heading: sentence" pair
            is_fragment_pair = bool(re.match(r'^[^:]{1,25}:\s', s_clean))
            if (
                6 <= word_count <= 50
                and starts_ok
                and not is_fragment_pair
                and key not in def_sents_shown
                and key not in body_shown
                and not is_formula(s_clean)
                and not _is_table_data_row(s_clean)
            ):
                key_points.append(s_clean)
        key_points = key_points[:4]

        if key_points:
            bullets = "\n".join("- " + _end_with_period(p) for p in key_points)
            parts.append("**Key Points for Revision**\n\n" + bullets)

    return "\n\n".join(p for p in parts if p and p.strip())


# ---------------------------------------------------------------------------
# URL piece re-join: "domain.tld /path" -> "domain.tld/path"
# Structural signal: whitespace immediately before "/" that follows a token
# with no space (PDF extraction splits URLs across spans/columns).
# ---------------------------------------------------------------------------

_URL_REJOIN_RE = re.compile(
    r'((?:https?://)?[\w.-]+\.[a-z]{2,6}(?:/[\w.-]+)*)\s+(/\S+)',
    re.IGNORECASE,
)


def _rejoin_broken_urls(text: str) -> str:
    """Re-join URL pieces split by PDF extraction (space before '/')."""
    prev = None
    while prev != text:
        prev = text
        text = _URL_REJOIN_RE.sub(r'\1\2', text)
    return text


# ---------------------------------------------------------------------------
# Structure-preserving formatter for document types that must NOT
# have sub-headers (Steps, Explanation, Definition, etc.) injected.
# Used by resume/CV strategy (preserve_structure=True).
# Splits multi-bullet lines on unicode bullet glyphs and dashes,
# deduplicates, and returns clean Markdown bullets.
# ---------------------------------------------------------------------------

_BULLET_SPLIT_RE = re.compile(
    r'(?:^|\n)\s*(?:[•·▪▸‣◦\-–—]|\d+[).]\s)',
)

def format_preserved_section(lines: list[str]) -> str:
    """
    Render section content verbatim, preserving structure.
    - One source line per output line (no flattening).
    - Bullet-glyph lines become separate bullets, one per line.
    - "Label: value" lines stay on their own line.
    - Wrapped lines join only when the next line starts lowercase AND the
      previous line has no terminal punctuation or colon.
    - U+02DC (small tilde) before digits becomes "~".
    - Bare "&" preserved (never swallowed by entity parsing).
    - Deduplicates exact bullet matches.
    - Never adds Steps/Explanation/Definition/Overview headers.
    """
    # Tilde normalisation: \u02dc -> ~ only when adjacent to a digit
    def _norm_tilde(s: str) -> str:
        if not _cfg.RULE_TILDE_NORM:
            return s
        return re.sub(r'\u02dc(?=\s*\d)', '~', s)

    seen: set[str] = set()
    out_lines: list[str] = []

    def _prep(s: str) -> str:
        """Apply all pre-processing to a source line before classifying it."""
        s = _norm_tilde(s)
        s = _rejoin_broken_urls(s)
        return s

    # First pass: expand multi-bullet source lines into individual lines
    # _DASH_ENTRY_SPLIT: split "Role \u2013 Org \u2013 Date" into separate lines.
    # Date ranges (year-year, month-month) are NEVER split.
    _DASH_ENTRY_SPLIT = re.compile(r'\s+[\u2013\u2014]\s+')
    _YEAR_RANGE_RE = re.compile(
        r'\b((?:19|20)\d{2})\s*[\u2013\u2014\u2012-]\s*((?:19|20)\d{2})\b'
    )
    _MONTH_RANGE_RE = re.compile(
        r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*'
        r'\s*[\u2013\u2014\u2012-]\s*'
        r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b',
        re.IGNORECASE,
    )

    expanded: list[str] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        raw = _prep(raw)

        # Split entry titles on en/em dash when both surrounding parts are
        # multi-word AND the line is not a date range (year-year, month-month).
        is_date_range = bool(
            _YEAR_RANGE_RE.search(raw) or _MONTH_RANGE_RE.search(raw)
        )
        dash_parts = _DASH_ENTRY_SPLIT.split(raw)
        if (
            len(dash_parts) >= 2
            and all(len(p.split()) >= 2 for p in dash_parts)
            and not is_date_range
        ):
            expanded.extend(p.strip() for p in dash_parts if p.strip())
            continue

        # Split embedded bullet glyphs (unicode bullets or space-dash-space)
        parts = re.split(r'(?<!\n)(?=[\u2022\u00b7\u25aa\u25b8\u2023\u25e6])'
                        r'|(?<=\s)-\s+(?=[A-Za-z0-9])', raw)
        for part in parts:
            part = part.strip()
            if part:
                expanded.append(part)

    # Second pass: emit one line per item, merging only true continuations
    for i, item in enumerate(expanded):
        is_bullet = bool(re.match(r'^[\u2022\u00b7\u25aa\u25b8\u2023\u25e6\-]', item)
                          or re.match(r'^\d+[).]\s', item))
        label_line = bool(re.match(r'^[A-Z][\w /&-]{0,25}:\s', item))
        # Entry title: "Title \u2013/\u2014/\u2012 component \u2013 component"
        # or "Title (date)" or "Title, Org, Date" — starts a new entry, never joins
        entry_title = bool(re.match(
            r'^[A-Z].{2,}(\s[\u2012\u2013\u2014\u2015\-]\s|\s\(.{1,30}\)|,\s)',
            item
        ))

        if out_lines and not is_bullet and not label_line and not entry_title:
            prev = out_lines[-1]
            prev_stripped = prev.rstrip()
            # De-hyphenate: trailing hyphen signals word-wrap, join and strip it
            if prev_stripped.endswith("-") and item and item[0].islower():
                out_lines[-1] = prev_stripped[:-1] + item
                continue
            prev_no_term = not prev_stripped.endswith((".", ":", ";", "!", "?", "-"))
            cur_starts_lower = bool(item and item[0].islower())
            if prev_no_term and cur_starts_lower:
                out_lines[-1] = prev_stripped + " " + item
                continue

        if is_bullet:
            cleaned = re.sub(r'^[\u2022\u00b7\u25aa\u25b8\u2023\u25e6\-]\s*', '', item)
            cleaned = re.sub(r'^\d+[).]\s*', '', cleaned).strip()
            if not cleaned or len(cleaned) < 3:
                continue
            key = cleaned.lower()[:100]
            if key in seen:
                continue
            seen.add(key)
            # Skip empty bullets and date/footer-only bullets
            # (a bullet whose text is only a date pattern or slide number)
            _DATE_ONLY_RE = re.compile(
                r'^\d{1,2}[/\-\.]\d{1,2}([/\-\.]\d{2,4})?$'
                r'|^\d{4}$'
                r'|^slide\s*\d+$',
                re.IGNORECASE,
            )
            if _DATE_ONLY_RE.match(cleaned):
                continue
            out_lines.append(f"- {cleaned}")
        else:
            out_lines.append(item)

    return "\n".join(out_lines)


# =====================================
# DOCUMENT-LEVEL QUICK REVISION + KEY TAKEAWAYS
# =====================================

