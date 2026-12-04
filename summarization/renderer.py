"""
Structured-content renderer.

Handles blocks that must NOT be summarised: code, pseudocode, equations,
tables, captions, and image references. Called by the pipeline before
generate_topic_explanation so that structured content is preserved verbatim
and prose is passed to the extractive/LLM path.

Rules (.kiro/steering/document-type-not-subject.md):
- Structure only: block type, layout signals, Unicode symbol patterns.
- No subject vocabulary, no domain-specific rules.
- Every rendering rule is behind a flag in config.py (default ON).

Collected uncertain items are appended once at the end of the whole
document as a named list (page, block type, first 60 chars of raw text).
Never say "verify manually" without naming what to verify.
"""

from __future__ import annotations
import re
import config as _cfg
from typing import Optional
from summarization.content_guards import has_lead_in

# ---------------------------------------------------------------------------
# Equation bundle helpers
# ---------------------------------------------------------------------------

_WHERE_RE = re.compile(
    r'^\s*where\b', re.IGNORECASE
)
_LABEL_LINE_RE = re.compile(
    r'^\s*(?:\(\d+\)|\[\d+\]|equation\s+\d+|eq\.?\s*\d+)', re.IGNORECASE
)


def _is_definition_line(line: str) -> bool:
    """True if the line is a 'where X denotes ...' variable definition."""
    return bool(_WHERE_RE.match(line)) or bool(
        re.match(r'^\s*(here|with|and)\s+\w+\s+(is|are|denotes?|=)\b',
                 line, re.IGNORECASE)
    )


def _is_intro_label(line: str) -> bool:
    """True if the line is a short equation number or label like '(1)' or 'Eq. 3'."""
    return bool(_LABEL_LINE_RE.match(line))


# ---------------------------------------------------------------------------
# Code / pseudocode rendering
# ---------------------------------------------------------------------------

def render_code_block(lines: list[str], lang: str = "") -> str:
    """
    Render lines as a fenced code block.
    - Preserves every character: indentation, underscores, asterisks,
      leading #, braces, semicolons.
    - Never summarises, truncates, or reorders.
    - The fence uses a language hint only when it is structurally
      determined (e.g. 'python' when the font was confirmed monospace);
      otherwise no hint.
    """
    if not _cfg.RULE_CODE_RENDER:
        return "\n".join(lines)
    # Join preserving exact whitespace; use rstrip only (never lstrip)
    body = "\n".join(l.rstrip() for l in lines)
    return f"```{lang}\n{body}\n```"


# ---------------------------------------------------------------------------
# Equation bundle rendering
# ---------------------------------------------------------------------------

def render_equation_bundle(
    eq_line: str,
    preceding_label: Optional[str],
    following_defs: list[str],
    page: int,
    uncertain: bool = False,
) -> str:
    """
    Render one equation together with its label and variable definitions
    as a single Markdown block.

    Layout:
        <label line if present>
        ```math
        <equation raw text>
        ```
        <where-clause lines if present>

    If uncertain (extraction was unreliable): wraps in a code block
    labelled "uncertain equation" with the raw text and page reference.
    Never reconstructs or invents missing symbols.
    """
    if not _cfg.RULE_EQUATION_RENDER:
        return eq_line

    if uncertain:
        return (
            f"> \u26a0 **Uncertain equation** (page {page}) -- "
            f"verify against source:\n"
            f"```\n{eq_line}\n```"
        )

    from summarization.content_guards import normalize_math_unicode
    eq_norm = normalize_math_unicode(eq_line)

    parts: list[str] = []
    if preceding_label:
        parts.append(preceding_label.strip())
    parts.append(f"```math\n{eq_norm}\n```")
    for d in following_defs:
        parts.append(d.strip())
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

def render_table(rows: list[list[str]], caption: Optional[str],
                 uncertain: bool = False, page: int = 0,
                 raw_text: str = "") -> str:
    """
    Render a detected table as a Markdown table with header row and caption.
    If uncertain (column count inconsistent), falls back to a code block
    labelled uncertain.
    """
    if not _cfg.RULE_TABLE_RENDER:
        return raw_text

    if uncertain or not rows:
        snippet = raw_text[:60].replace("\n", " ")
        cap = f" — {caption}" if caption else ""
        return (
            f"> ⚠ **Uncertain table** (page {page}{cap}):\n"
            f"```\n{raw_text}\n```"
        )

    header = rows[0]
    body   = rows[1:]
    sep    = "| " + " | ".join("---" for _ in header) + " |"
    md_header = "| " + " | ".join(str(c) for c in header) + " |"
    md_rows = [
        "| " + " | ".join(str(c) for c in row) + " |"
        for row in body
    ]
    table = "\n".join([md_header, sep] + md_rows)
    if caption:
        table = f"*{caption}*\n\n{table}"
    return table


# ---------------------------------------------------------------------------
# Image placeholder
# ---------------------------------------------------------------------------

def render_image_placeholder(page: int, caption: Optional[str]) -> str:
    """
    Insert a visible placeholder at the position of a non-extractable
    image or drawing. Never describes content that cannot be seen.
    """
    if not _cfg.RULE_IMAGE_PLACEHOLDER:
        return ""
    cap = f": {caption}" if caption else ""
    return f"[Figure/diagram on page {page}{cap}]"


# ---------------------------------------------------------------------------
# Uncertain-items collector
# ---------------------------------------------------------------------------

class UncertaintyLog:
    """
    Collects uncertain items throughout a pipeline run and formats them
    as a named list appended once at the end of the document.
    Each entry names: page, block type, first ~60 chars of raw text.
    Never uses a generic "verify manually" message.
    """
    def __init__(self):
        self._items: list[str] = []

    def add(self, page: int, block_type: str, raw_snippet: str) -> None:
        snippet = raw_snippet.replace("\n", " ")[:60]
        self._items.append(
            f"- Page {page}, {block_type}: `{snippet}`"
        )

    def render(self) -> str:
        if not self._items or not _cfg.RULE_UNCERTAINTY_LOG:
            return ""
        lines = ["---", "### Uncertain items — verify against source"]
        lines.extend(self._items)
        return "\n".join(lines)

    def __bool__(self) -> bool:
        return bool(self._items)


# ---------------------------------------------------------------------------
# Section-level renderer: processes a list of IR-style line dicts
# and returns rendered Markdown + collects uncertain items.
# ---------------------------------------------------------------------------

_MATH_SYMBOL_RE = re.compile(
    r'[α-ωΑ-Ω∑∏∫∂∇√±×÷≤≥≠≈→←↔⟨⟩∈∉⊆⊇∩∪∧∨¬∞∝]'
    r'|[\u2070-\u209F\u0370-\u03FF\u2200-\u22FF]'
)


def render_section_blocks(
    lines: list[str],
    block_types: list[str],
    page_nums: list[int],
    uncertainty_log: UncertaintyLog,
) -> tuple[list[str], list[str]]:
    """
    Split a section's lines into:
      rendered_structured : list[str] — code/equation/table/image blocks, rendered
      prose_lines         : list[str] — plain prose to pass to the existing path

    Parameters mirror what the pipeline has: a parallel list of lines,
    their block types, and their page numbers.

    Returns (rendered_structured, prose_lines). The caller inserts
    rendered_structured blocks at the correct position relative to prose.
    """
    rendered_structured: list[str] = []
    prose_lines: list[str] = []

    n = len(lines)
    i = 0
    while i < n:
        line   = lines[i]
        btype  = block_types[i] if i < len(block_types) else "paragraph"
        page   = page_nums[i]   if i < len(page_nums)   else 0

        # ── Code / pseudocode ─────────────────────────────────────
        if btype in ("code", "pseudocode"):
            code_lines = [line]
            while i + 1 < n and block_types[i + 1] in ("code", "pseudocode"):
                i += 1
                code_lines.append(lines[i])
            lang = "python" if btype == "code" else ""
            rendered_structured.append(render_code_block(code_lines, lang))
            i += 1
            continue

        # ── Equation ──────────────────────────────────────────────
        if btype in ("equation", "formula"):
            # Look back one line for a label or lead-in sentence
            label = None
            if rendered_structured and _is_intro_label(rendered_structured[-1]):
                label = rendered_structured.pop()
            elif prose_lines and _is_intro_label(prose_lines[-1]):
                label = prose_lines.pop()
            elif prose_lines and has_lead_in(prose_lines[-1]):
                # Lead-in sentence ("given by", "as:", etc.) stays with equation
                label = prose_lines.pop()

            defs: list[str] = []
            j = i + 1
            while j < n and _is_definition_line(lines[j]):
                defs.append(lines[j])
                j += 1

            from detectors.formulas import formula_is_reliable
            uncertain = not formula_is_reliable(line)
            if uncertain:
                uncertainty_log.add(page, btype, line)

            rendered_structured.append(
                render_equation_bundle(line, label, defs, page, uncertain)
            )
            i = j
            continue

        # ── Image reference ───────────────────────────────────────
        if btype == "image_ref":
            caption = None
            if i + 1 < n and block_types[i + 1] == "caption":
                i += 1
                caption = lines[i]
            rendered_structured.append(render_image_placeholder(page, caption))
            i += 1
            continue

        # ── Caption (without preceding image) ─────────────────────
        if btype == "caption":
            # Keep captions as italic prose lines
            prose_lines.append(f"*{line.strip()}*")
            i += 1
            continue

        # ── Table ─────────────────────────────────────────────────
        if btype == "table":
            raw_rows = [l.rstrip() for l in line.split("\n") if l.strip()]
            # Parse columns by tab or 3+ spaces
            parsed = [re.split(r'\t| {3,}', r) for r in raw_rows]
            col_counts = [len(r) for r in parsed]
            uncertain = len(set(col_counts)) > 1 or len(parsed) < 2
            if uncertain:
                uncertainty_log.add(page, "table", line[:60])
            rendered_structured.append(
                render_table(parsed, None, uncertain, page, line)
            )
            i += 1
            continue

        # ── Plain prose / list / paragraph ────────────────────────
        # Check for unmatched lead-in: if this prose line ends with a lead-in
        # phrase and the NEXT block is also prose (not equation/code/table),
        # insert a placeholder with the page number.
        if has_lead_in(line) and _cfg.RULE_LEAD_IN_PLACEHOLDER:
            next_btype = block_types[i + 1] if i + 1 < n else "end"
            if next_btype not in ("equation", "formula", "code", "pseudocode", "table"):
                prose_lines.append(line)
                placeholder = f"[equation not extracted \u2014 page {page}]"
                prose_lines.append(placeholder)
                uncertainty_log.add(page, "lead-in without equation", line[:60])
                i += 1
                continue
        prose_lines.append(line)
        i += 1

    return rendered_structured, prose_lines


# ---------------------------------------------------------------------------
# Bullet splitter (all document types)
# ---------------------------------------------------------------------------

_BULLET_GLYPH_RE = re.compile(
    r'^[•·▪▸‣◦\-–—]\s*|^\d+[).]\s+'
)
_EMBEDDED_BULLET_RE = re.compile(
    r'(?<=\s)(?=[•·▪▸‣◦])'                       # whitespace then unicode bullet
    r'|(?<=\s)-\s+(?=[A-Za-z0-9])'               # whitespace + dash + space + word-char
)


def split_bullets(lines: list[str]) -> list[str]:
    """
    Ensure each bullet is on its own line.
    - Splits ONLY when the full line starts with a bullet glyph or dash.
    - Splits on embedded unicode bullet glyphs or on ' - ' (space-dash-space)
      only when surrounded by whitespace, so "well-known", "2-3", "A - B"
      in non-bullet lines are never touched.
    - Never truncates; never reorders.
    Returns a flat list of clean lines.
    """
    if not _cfg.RULE_BULLET_SPLIT:
        return lines

    result: list[str] = []
    for raw in lines:
        raw_stripped = raw.strip()
        # Only split lines that themselves start with a bullet marker
        if not _BULLET_GLYPH_RE.match(raw_stripped):
            result.append(raw)
            continue
        parts = _EMBEDDED_BULLET_RE.split(raw_stripped)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            cleaned = _BULLET_GLYPH_RE.sub("", part).strip()
            if cleaned:
                result.append(f"- {cleaned}")
    return result

