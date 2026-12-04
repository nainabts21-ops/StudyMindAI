"""
Compare PyMuPDF page.get_text("text") reference lines against
extract_document block lines. Reports which reference lines are missing
from the extractor output, per page and overall.

Usage: python scripts/compare_extractors.py path/to/file.pdf
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

if len(sys.argv) < 2:
    print("Usage: python scripts/compare_extractors.py path/to/file.pdf")
    sys.exit(1)
pdf_path = sys.argv[1]


def norm(s):
    """Normalize for substring presence check."""
    return re.sub(r"\s+", " ", s.strip().lower())


# ---------------------------------------------------------------------------
# Reference: PyMuPDF plain-text lines
# ---------------------------------------------------------------------------
import fitz
doc = fitz.open(pdf_path)
reference_pages = {}   # page_num -> list of stripped non-empty lines
for i, page in enumerate(doc, start=1):
    lines = [l.strip() for l in page.get_text("text").split("\n") if l.strip()]
    reference_pages[i] = lines
doc.close()

# ---------------------------------------------------------------------------
# Extractor: every line of every text block
# ---------------------------------------------------------------------------
from extraction.pdf_extractor import extract_document
pages = extract_document(pdf_path)
extracted_pages = {}   # page_num -> concatenated block text (normalized)
for p in pages:
    pn = p.get("page", 0)
    block_texts = []
    for b in p.get("blocks", []):
        if b.get("type") != "text":
            continue
        block_texts.append(b.get("text", ""))
    extracted_pages[pn] = "\n".join(block_texts)

# ---------------------------------------------------------------------------
# Compare: reference line present if its normalized text is a substring
# of any extracted block text for that page.
# ---------------------------------------------------------------------------
missing_total = 0
first_missing = []    # (page, line) in encounter order

for pn, ref_lines in sorted(reference_pages.items()):
    extracted_norm = norm(extracted_pages.get(pn, ""))
    # Also check each block individually (a line may span blocks)
    block_norms = [norm(b) for b in
                   [blk.get("text", "") for blk in pages[pn-1].get("blocks", [])
                    if blk.get("type") == "text"]]

    missing_on_page = []
    for ref in ref_lines:
        rn = norm(ref)
        if len(rn) < 4:
            continue
        present = (rn in extracted_norm) or any(rn in bn for bn in block_norms if bn)
        if not present:
            missing_on_page.append(ref)

    if missing_on_page:
        print(f"Page {pn}: {len(missing_on_page)} reference lines missing "
              f"out of {len(ref_lines)}")
        for m in missing_on_page[:5]:
            print(f"    MISSING: {repr(m[:70])}")
        missing_total += len(missing_on_page)
        for m in missing_on_page:
            first_missing.append((pn, m))
    else:
        print(f"Page {pn}: all {len(ref_lines)} reference lines present")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
total_ref = sum(len(v) for v in reference_pages.values())
print("\n" + "=" * 60)
print(f"Total reference lines (>=4 chars): {total_ref}")
print(f"Total missing from extract_document: {missing_total}")
print("=" * 60)

if first_missing:
    print("\nFirst 15 missing lines overall:")
    for pn, line in first_missing[:15]:
        print(f"  [p{pn}] {repr(line[:70])}")
