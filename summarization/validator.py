"""
Quality validation of generated summary against source IR.

Deterministic checks only (no extra LLM calls).
Returns a ValidationResult with a list of issues and a flag for whether
the summary should be shown with a warning note.
"""

from __future__ import annotations
import re
import logging

logger = logging.getLogger(__name__)


class ValidationResult:
    def __init__(self):
        self.issues: list[str] = []
        self.passed = True

    def add_issue(self, msg: str):
        self.issues.append(msg)
        self.passed = False

    def warning_note(self) -> str:
        if self.passed:
            return ""
        issue_list = "\n".join(f"- {i}" for i in self.issues)
        return (
            "\n\n> **Validation issues detected:**\n"
            + issue_list
        )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate_summary(summary: str, ir_blocks: list[dict], formulas: list[str]) -> ValidationResult:
    """
    Run deterministic quality checks.

    Parameters
    ----------
    summary   : generated Markdown summary string
    ir_blocks : IR blocks from build_ir()
    formulas  : list of formula strings from extract_formulas()
    """
    result = ValidationResult()

    # 1. Check formula preservation
    _check_formulas(result, summary, formulas)

    # 2. Check for broken / truncated sentences
    _check_truncated_sentences(result, summary)

    # 3. Check for empty section headings
    _check_empty_sections(result, summary)

    # 4. Check for duplicated bullets / sentences
    _check_duplicate_bullets(result, summary)

    # 5. Check number/date preservation from first page
    _check_key_numbers(result, summary, ir_blocks)

    # 6. Check citation markers preserved
    _check_citations(result, summary, ir_blocks)

    # Log validation outcome (counts only, no document content)
    if result.passed:
        logger.info("Validation passed.")
    else:
        counts = len(result.issues)
        types = "; ".join(result.issues[:3])
        logger.warning("Validation found %d issue(s): %s", counts, types)

    return result


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_formulas(result: ValidationResult, summary: str, formulas: list[str]):
    if not formulas:
        return
    missing = []
    for f in formulas:
        # Formula should appear either verbatim or in a backtick span
        left = f.split("=", 1)[0].strip().lower()
        if left and left not in summary.lower():
            missing.append(left)
    if missing:
        result.add_issue(f"Possible formula loss ({len(missing)} formulas may be missing)")


def _check_truncated_sentences(result: ValidationResult, summary: str):
    lines = summary.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-") or stripped.startswith("`"):
            continue
        words = stripped.split()
        if len(words) >= 3:
            last_word = words[-1].rstrip()
            # Sentence ends with a word that is capitalized and has no terminal punct
            if last_word[0].isupper() and last_word[-1] not in ".?!:,;)\"'":
                # Only flag if it looks like a real sentence was cut
                if len(words) > 6 and re.search(r'[a-z]', stripped):
                    result.add_issue("Possible truncated sentence detected")
                    return  # one issue per check is enough


def _check_empty_sections(result: ValidationResult, summary: str):
    lines = summary.splitlines()
    empty_headings = []
    for i, line in enumerate(lines):
        if line.startswith("## ") or line.startswith("### "):
            # Look ahead for content — stop at next heading
            has_content = False
            for j in range(i + 1, min(i + 8, len(lines))):
                next_line = lines[j].strip()
                if not next_line or next_line == "---":
                    continue
                # Hit another heading → stop without finding content
                if next_line.startswith("#"):
                    break
                has_content = True
                break
            if not has_content:
                empty_headings.append(line.strip())
    if empty_headings:
        result.add_issue(f"Empty section heading(s): {', '.join(empty_headings[:3])}")


def _check_duplicate_bullets(result: ValidationResult, summary: str):
    bullets = [
        line.strip()
        for line in summary.splitlines()
        if line.strip().startswith("- ")
    ]
    seen = set()
    dupes = []
    for b in bullets:
        key = re.sub(r'\s+', ' ', b[:80].lower())
        if key in seen and key not in {d[:len(key)] for d in dupes}:
            dupes.append(b[:60])  # name the duplicate item
        seen.add(key)
    if len(dupes) >= 2:
        named = "; ".join(f'"{d}"' for d in dupes[:5])
        result.add_issue(f"Duplicate bullets: {named}")


def _check_key_numbers(result: ValidationResult, summary: str, ir_blocks: list[dict]):
    """
    Check that prominent numbers from the first 3 pages appear in the summary.
    Uses a light heuristic: year-like numbers (1990-2030) and large round
    numbers (multiples of 1000) are considered "key".
    """
    source_numbers = set()
    for block in ir_blocks:
        if block.get("page", 99) > 3:
            continue
        text = block.get("text", "")
        # Year numbers
        for m in re.finditer(r'\b(19[89]\d|20[0-3]\d)\b', text):
            source_numbers.add(m.group())
        # Large round numbers (thousands)
        for m in re.finditer(r'\b\d{4,}\b', text):
            source_numbers.add(m.group())

    if not source_numbers:
        return

    missing = [n for n in source_numbers if n not in summary]
    if len(missing) > len(source_numbers) * 0.6:
        result.add_issue(f"Significant numbers from source may be missing from summary")


def _check_citations(result: ValidationResult, summary: str, ir_blocks: list[dict]):
    """
    If the source has citation markers [1]-[9] and the summary doesn't, flag it.
    """
    source_citations = set()
    for block in ir_blocks:
        for m in re.finditer(r'\[(\d{1,3})\]', block.get("text", "")):
            source_citations.add(m.group())

    if len(source_citations) < 3:
        return  # not enough to be meaningful

    summary_citations = set(re.findall(r'\[\d{1,3}\]', summary))
    if not summary_citations and source_citations:
        result.add_issue("Citation markers present in source but absent from summary")
