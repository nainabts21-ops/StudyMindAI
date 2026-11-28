"""
Diagnostic test for the StudyMindAI summarization pipeline.
Tests: heading retention, formula retention, pseudocode retention,
       paragraph prose (no spurious bullets), Q&A chunk isolation.
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from detectors.formulas import is_formula
from detectors.headings import is_heading
from detectors.pseudocode import _looks_like_pseudocode_line
from state.document_state import DOCUMENT_DATA

# ── pick the richest available PDF ──────────────────────────────────────────
import glob
candidates = [
    "pdfs/Decision Tree-Part_1-ID3.pdf",
    "pdfs/Data Preprocessing.pdf",
    "pdfs/Ensemble Learning.pdf",
    "pdfs/Eigenvalues and Eigenvectors of a Matrix (1).pdf",
]
pdf = next((p for p in candidates if os.path.exists(p)), None)
if pdf is None:
    pdf = next(iter(glob.glob("pdfs/*.pdf") + glob.glob("pdf/*.pdf")), None)
if pdf is None:
    print("No PDF found."); sys.exit(1)

print(f"PDF: {pdf}")
print("=" * 70)

# ── run pipeline ─────────────────────────────────────────────────────────────
pages = extract_document(pdf)
print(f"Pages extracted : {len(pages)}")

pages = classify_document_blocks(pages)

# Collect pre-clean block-type distribution
from collections import Counter
pre_types = Counter(
    b.get("block_type", "none")
    for page in pages
    for b in page.get("blocks", [])
    if b.get("type") == "text"
)
print(f"Pre-clean block types : {dict(pre_types)}")

summary = generate_summary(pages)

# ── structural checks on the output ─────────────────────────────────────────
lines = summary.splitlines()

headings   = [l for l in lines if l.startswith("## ") or l.startswith("### ")]
formulas   = [l for l in lines if "`" in l and "=" in l]
pseudocode_blocks = sum(1 for l in lines if l.strip() == "```")
bullet_lines = [l for l in lines if l.strip().startswith("- ")]
prose_lines  = [
    l for l in lines
    if l.strip()
    and not l.startswith("#")
    and not l.startswith("- ")
    and not l.startswith("`")
    and not l.startswith("**")
    and len(l.split()) >= 6
]

print()
print("── OUTPUT STRUCTURAL CHECKS ──────────────────────────────────────────")
print(f"  Headings detected in output : {len(headings)}")
print(f"  Formula lines in output     : {len(formulas)}")
print(f"  Pseudocode fence markers    : {pseudocode_blocks}  (pairs = {pseudocode_blocks//2})")
print(f"  Bullet lines                : {len(bullet_lines)}")
print(f"  Prose paragraph lines       : {len(prose_lines)}")
print(f"  QA chunks (original source) : {len(DOCUMENT_DATA['chunks'])}")

# Check Q&A chunks are from original source, not generated notes
qa_sample = DOCUMENT_DATA["chunks"][0] if DOCUMENT_DATA["chunks"] else ""
notes_in_qa = "**Definition**" in qa_sample or "**Explanation**" in qa_sample
print(f"  QA uses generated notes     : {notes_in_qa}  (should be False)")

print()
print("── HEADING LIST ──────────────────────────────────────────────────────")
for h in headings[:20]:
    print(f"  {h}")

print()
print("── FORMULA LINES IN OUTPUT ───────────────────────────────────────────")
for f in formulas[:8]:
    print(f"  {f}")

print()
print("── SAMPLE PROSE PARAGRAPH ────────────────────────────────────────────")
for l in prose_lines[:6]:
    print(f"  {l}")

print()
print("── FULL OUTPUT (first 5000 chars) ────────────────────────────────────")
print(summary[:5000])
