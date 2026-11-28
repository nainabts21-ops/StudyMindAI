"""Diagnostic: probe all four evaluation PDFs for root causes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from preprocessing.cleaner import clean_text
from structure.sections import split_into_sections

PDFS = {
    "resume":    "pdfs/naina_resume.pdf",
    "research":  "pdfs/Hybrid_Quantum_Machine_Learning_for_Intrusion_Detection_A_Comparative_Study_of_QNN_and_QSVM_Models (1).pdf",
    "lecture":   "pdfs/Decision Tree-Part_1-ID3.pdf",
    "math":      "pdfs/Eigenvalues and Eigenvectors of a Matrix (1).pdf",
}

for label, path in PDFS.items():
    print(f"\n{'='*70}\n=== {label.upper()} : {path}\n{'='*70}")
    pages = extract_document(path)
    pages = classify_document_blocks(pages)

    for i, page in enumerate(pages[:3]):
        blks = page.get("blocks", [])
        tch = page.get("text_chars", 0)
        print(f"  Page {i+1}: {len(blks)} blocks, text_chars={tch}")
        for b in blks[:6]:
            bt = b.get("block_type", "?")
            fs = b.get("font_size", "?")
            br = b.get("bold_ratio", "?")
            tx = repr(b.get("text", "")[:90])
            bbox = b.get("bbox", None)
            print(f"    [{bt}] fs={fs} bold={br} bbox={bbox} text={tx}")

    # Count block types
    from collections import Counter
    all_bt = Counter(b.get("block_type","?") for p in pages for b in p.get("blocks",[]) if b.get("type")=="text")
    print(f"  Block types: {dict(all_bt)}")

    # Check if heading detection is working
    heading_blks = [(p.get("page",0), b.get("text","")[:60]) for p in pages for b in p.get("blocks",[]) if b.get("block_type")=="heading"]
    print(f"  Headings detected ({len(heading_blks)}): {heading_blks[:6]}")

    # Check total text
    total_text = " ".join(b.get("text","") for p in pages for b in p.get("blocks",[]) if b.get("type")=="text")
    print(f"  Total text chars: {len(total_text)}")
    print(f"  First 300 chars: {repr(total_text[:300])}")
