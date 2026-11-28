"""
GUARDRAIL TEST — Subject-term and sample-PDF-phrase scanner.

Scans all production Python source files (excluding tests/, venv/,
__pycache__, docs/, and scripts/) for terms in
subject_deny_list.SUBJECT_TERMS and subject_deny_list.SAMPLE_PDF_PHRASES.

Fails with file+line detail for every violation found.

Allowed structural terms (see subject_deny_list.ALLOWED_STRUCTURAL_TERMS)
are excluded from the scan to avoid false positives.

No production file is excluded from scanning. The only allowed exclusions
are tests/, venv/, __pycache__, docs/, and scripts/.
"""

import os
import re
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.subject_deny_list import (
    SUBJECT_TERMS,
    SAMPLE_PDF_PHRASES,
    ALLOWED_STRUCTURAL_TERMS,
)

# ---------------------------------------------------------------------------
# Production source roots to scan (relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SCAN_DIRS = [
    "classification",
    "detectors",
    "extraction",
    "preprocessing",
    "qa",
    "revision",
    "state",
    "structure",
    "summarization",
]
SCAN_FILES_ROOT = [
    "pipeline.py",
    "app.py",
    "_test_p0.py",
    "diag_headings.py",
]

EXCLUDE_FILES: set = set()  # no production file is excluded


def _collect_production_files():
    """Return all .py files in production source directories."""
    files = []
    for d in SCAN_DIRS:
        dirpath = os.path.join(PROJECT_ROOT, d)
        if not os.path.isdir(dirpath):
            continue
        for fname in os.listdir(dirpath):
            if fname.endswith(".py") and fname not in EXCLUDE_FILES:
                files.append(os.path.join(dirpath, fname))
    for fname in SCAN_FILES_ROOT:
        fpath = os.path.join(PROJECT_ROOT, fname)
        if os.path.isfile(fpath):
            files.append(fpath)
    return files


def _scan_file(filepath, deny_terms):
    """
    Return list of (line_number, term, line_text) for every denial hit.
    Skips blank lines, pure comments that are only file-path references,
    and terms in ALLOWED_STRUCTURAL_TERMS.
    """
    violations = []
    allowed_lower = {t.lower() for t in ALLOWED_STRUCTURAL_TERMS}

    with open(filepath, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    for lineno, raw_line in enumerate(lines, start=1):
        line_lower = raw_line.lower()
        for term in deny_terms:
            tl = term.lower()
            if tl in allowed_lower:
                continue
            if re.search(r'\b' + re.escape(tl) + r'\b', line_lower):
                violations.append((lineno, term, raw_line.rstrip()))
                break  # one violation per line is enough

    return violations


def _build_deny_list():
    return [t for t in SUBJECT_TERMS + SAMPLE_PDF_PHRASES
            if t.lower() not in {a.lower() for a in ALLOWED_STRUCTURAL_TERMS}]


class TestSubjectTermGuard:
    """Fail if any production file contains a subject-specific term."""

    def test_no_subject_terms_in_production_code(self):
        files = _collect_production_files()
        deny_terms = _build_deny_list()
        all_violations = []

        for fpath in files:
            hits = _scan_file(fpath, deny_terms)
            for lineno, term, line_text in hits:
                rel = os.path.relpath(fpath, PROJECT_ROOT)
                all_violations.append(
                    f"{rel}:{lineno} — forbidden term '{term}'\n    {line_text}"
                )

        assert not all_violations, (
            f"\n{len(all_violations)} subject-specific violation(s) found in production code:\n\n"
            + "\n\n".join(all_violations)
        )

    def test_no_sample_pdf_phrases_in_production_code(self):
        files = _collect_production_files()
        all_violations = []

        for fpath in files:
            hits = _scan_file(fpath, SAMPLE_PDF_PHRASES)
            for lineno, term, line_text in hits:
                rel = os.path.relpath(fpath, PROJECT_ROOT)
                all_violations.append(
                    f"{rel}:{lineno} — sample-PDF phrase '{term}'\n    {line_text}"
                )

        assert not all_violations, (
            f"\n{len(all_violations)} sample-PDF phrase(s) found in production code:\n\n"
            + "\n\n".join(all_violations)
        )
