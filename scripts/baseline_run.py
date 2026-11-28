"""
Baseline evaluation run — captures summary output for all four evaluation PDFs.
Run before and after changes to compare.
"""
import sys, warnings, os
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from state.document_state import DOCUMENT_DATA

PDFS = {
    "resume":   "pdfs/naina_resume.pdf",
    "research": "pdfs/Hybrid_Quantum_Machine_Learning_for_Intrusion_Detection_A_Comparative_Study_of_QNN_and_QSVM_Models (1).pdf",
    "lecture":  "pdfs/Decision Tree-Part_1-ID3.pdf",
    "math":     "pdfs/Eigenvalues and Eigenvectors of a Matrix (1).pdf",
}

SAVE_DIR = "docs/baselines"
os.makedirs(SAVE_DIR, exist_ok=True)

for label, path in PDFS.items():
    print(f"\n{'='*60}")
    print(f"=== {label.upper()} === {path}")
    print('='*60)
    try:
        pages = extract_document(path)
        pages = classify_document_blocks(pages)
        out = generate_summary(pages)
        lines = out.splitlines()
        headings = [l for l in lines if l.startswith("## ") or l.startswith("### ") or l.startswith("# ")]
        cls = DOCUMENT_DATA.get("doc_classification", {})

        print(f"Detected type : {cls.get('label','?')} (conf={cls.get('confidence',0):.2f})")
        print(f"Title line    : {lines[0] if lines else 'EMPTY'}")
        print(f"Sections      : {len(headings)}  |  Total chars: {len(out)}")
        print("Headings:")
        for h in headings[:15]:
            print(f"  {h}")

        # Measure duplication
        bullets = [l.strip() for l in lines if l.strip().startswith("- ")]
        seen, dupes = set(), 0
        for b in bullets:
            key = b[:80].lower()
            if key in seen:
                dupes += 1
            seen.add(key)
        print(f"Duplicate bullets: {dupes}/{len(bullets)}")

        # Measure verbatim copy (sentences >12 words appearing in summary from raw text)
        import re
        source_sents = set()
        for page in pages:
            for blk in page.get("blocks", []):
                txt = blk.get("text", "")
                for sent in re.split(r"(?<=[.!?])\s+", txt):
                    if len(sent.split()) >= 12:
                        source_sents.add(sent.strip().lower()[:100])

        verbatim = 0
        for line in lines:
            stripped = line.strip()
            if len(stripped.split()) >= 12:
                if stripped.lower()[:100] in source_sents:
                    verbatim += 1
        print(f"Verbatim lines (>=12 words matching source): {verbatim}")

        # Forbidden sections
        forbidden = {"quick revision", "study notes"} if label in ("resume", "research") else set()
        for f in forbidden:
            if f.lower() in out.lower():
                print(f"  !! FORBIDDEN SECTION: '{f}' found in {label}")

        # Save to file
        with open(os.path.join(SAVE_DIR, f"{label}_baseline.md"), "w", encoding="utf-8") as fh:
            fh.write(out)
        print(f"Saved to {SAVE_DIR}/{label}_baseline.md")

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback; traceback.print_exc()
