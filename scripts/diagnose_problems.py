"""
Diagnose P1-P11 for the four evaluation PDFs.
Outputs structured evidence for each problem class.
No subject-specific logic — purely structural checks.
"""
import sys, os, re, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from state.document_state import DOCUMENT_DATA
from detectors.formulas import is_formula

PDFS = {
    "resume":    "pdfs/naina_resume.pdf",
    "research":  "pdfs/Hybrid_Quantum_Machine_Learning_for_Intrusion_Detection_A_Comparative_Study_of_QNN_and_QSVM_Models (1).pdf",
    "lecture":   "pdfs/Decision Tree-Part_1-ID3.pdf",
    "internship":"pdfs/INTERNSHIP REPORT.pdf",
}

def verbatim_ratio(summary_lines, source_pages):
    """What fraction of summary lines (>=10 words) appear verbatim in source."""
    source_sents = set()
    for page in source_pages:
        for blk in page.get("blocks", []):
            for sent in re.split(r"(?<=[.!?])\s+", blk.get("text", "")):
                if len(sent.split()) >= 10:
                    source_sents.add(sent.strip().lower()[:120])
    verbatim = sum(
        1 for l in summary_lines
        if len(l.split()) >= 10 and l.strip().lower()[:120] in source_sents
    )
    total = sum(1 for l in summary_lines if len(l.split()) >= 10)
    return verbatim, total

def check_metadata_in_body(summary):
    """P2: metadata patterns appearing in body sections."""
    metadata_patterns = [
        r'\b[\w.+-]+@[\w-]+\.\w+\b',           # email
        r'\bdoi\b',                               # DOI
        r'\b(university|institute|department)\b', # affiliation
        r'\borcid\b',                             # ORCID
        r'\bISBN\b',                              # ISBN
    ]
    hits = []
    for line in summary.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            continue
        for pat in metadata_patterns:
            if re.search(pat, line, re.IGNORECASE):
                hits.append(line.strip()[:80])
                break
    return hits

def check_equation_loss(pages, summary):
    """P3: equations in source not reflected in summary."""
    source_eq = []
    for page in pages:
        for blk in page.get("blocks", []):
            txt = blk.get("text", "").strip()
            if blk.get("block_type") == "formula" or is_formula(txt):
                source_eq.append(txt[:60])
    in_summary = sum(1 for eq in source_eq if eq.lower()[:30] in summary.lower())
    return source_eq, in_summary

def check_cross_section_redundancy(summary):
    """P6: same sentence appearing in multiple sections."""
    sections = {}
    current = None
    for line in summary.splitlines():
        if line.startswith("## ") or line.startswith("# "):
            current = line.strip()
            sections[current] = []
        elif current and line.strip() and not line.startswith("#"):
            sections[current].append(line.strip().lower()[:80])
    # Find sentences appearing in >1 section
    all_sents = {}
    for sec, lines in sections.items():
        for l in lines:
            all_sents.setdefault(l, []).append(sec)
    redundant = {k: v for k, v in all_sents.items() if len(v) > 1 and len(k) > 20}
    return redundant

def block_type_distribution(pages):
    """Distribution of block types in extracted pages."""
    from collections import Counter
    return Counter(
        b.get("block_type", "unknown")
        for p in pages for b in p.get("blocks", [])
        if b.get("type") == "text"
    )

for label, path in PDFS.items():
    if not os.path.exists(path):
        print(f"\n=== {label.upper()} : FILE NOT FOUND ===\n")
        continue

    print(f"\n{'='*70}")
    print(f"=== {label.upper()} ===")
    print(f"{'='*70}")

    pages = extract_document(path)
    pages = classify_document_blocks(pages)
    summary = generate_summary(pages)
    lines = summary.splitlines()

    cls = DOCUMENT_DATA.get("doc_classification", {})
    print(f"Detected type : {cls.get('label','?')} (conf={cls.get('confidence',0):.2f})")
    print(f"Sections      : {sum(1 for l in lines if l.startswith('## '))}")
    print(f"Total chars   : {len(summary)}")

    # P1: verbatim copy
    v_count, v_total = verbatim_ratio(lines, pages)
    v_pct = (v_count / v_total * 100) if v_total else 0
    print(f"\nP1 Verbatim  : {v_count}/{v_total} lines >= 10 words ({v_pct:.0f}%)")
    if v_count:
        # Show first verbatim example
        source_sents = set()
        for page in pages:
            for blk in page.get("blocks", []):
                for sent in re.split(r"(?<=[.!?])\s+", blk.get("text", "")):
                    if len(sent.split()) >= 10:
                        source_sents.add(sent.strip().lower()[:120])
        for l in lines:
            if len(l.split()) >= 10 and l.strip().lower()[:120] in source_sents:
                print(f"  Example: {l.strip()[:100]}")
                break

    # P2: metadata in body
    meta_hits = check_metadata_in_body(summary)
    print(f"\nP2 Metadata in body : {len(meta_hits)} hit(s)")
    for h in meta_hits[:3]:
        print(f"  {h}")

    # P2b: block type distribution
    dist = block_type_distribution(pages)
    print(f"\nP2 Block types in source : {dict(dist)}")

    # P3: equation loss
    src_eq, in_sum = check_equation_loss(pages, summary)
    print(f"\nP3 Equations : {in_sum}/{len(src_eq)} source formulas reflected in summary")
    for eq in src_eq[:4]:
        in_s = eq.lower()[:30] in summary.lower()
        print(f"  {'✓' if in_s else '✗'} {eq}")

    # P5: revision/takeaway section word count vs overview
    rev_lines = [l for l in lines if l.startswith("## Quick Revision") or l.startswith("## Key Takeaways")]
    print(f"\nP5 Revision/takeaway sections: {len(rev_lines)}")
    if cls.get('primary') in ('resume_cv', 'research_paper') and rev_lines:
        print(f"  !! FORBIDDEN on type={cls.get('primary')}: {rev_lines}")

    # P6: cross-section redundancy
    redundant = check_cross_section_redundancy(summary)
    print(f"\nP6 Cross-section redundancy: {len(redundant)} repeated passages")
    for k, v in list(redundant.items())[:2]:
        print(f"  '{k[:60]}' in {v}")

    # P7: tables
    table_rows = sum(1 for p in pages for b in p.get("blocks", [])
                     if b.get("block_type") == "table" or
                     ("|" in b.get("text", "") and len(b.get("text", "").split("|")) >= 3))
    print(f"\nP7 Table-like blocks in source: {table_rows}")
    table_in_summary = summary.count("|")
    print(f"   Pipe chars in summary (table indicator): {table_in_summary}")

    # P8/P9 for research paper: section blur check
    if label == "research":
        wanted = ["abstract", "introduction", "methodology", "result", "conclusion", "related work", "contribution"]
        headings_lower = [l.lower() for l in lines if l.startswith("## ")]
        for w in wanted:
            found = any(w in h for h in headings_lower)
            print(f"P8 Section '{w}': {'found' if found else 'MISSING'}")

    print()
