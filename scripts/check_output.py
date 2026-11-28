import sys, os, warnings
warnings.filterwarnings("ignore")
os.environ["STUDYMIND_EXTRACTIVE_ONLY"] = "1"
sys.path.insert(0, ".")
from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from state.document_state import DOCUMENT_DATA

pdf = sys.argv[1] if len(sys.argv) > 1 else "pdfs/naina_resume.pdf"
pages = extract_document(pdf)
pages = classify_document_blocks(pages)
out = generate_summary(pages)
lines = out.splitlines()
headings = [l for l in lines if l.startswith('#')]
cls = DOCUMENT_DATA.get('doc_classification', {})
print(f"Type: {cls.get('label','?')} conf={cls.get('confidence',0):.2f}")
print(f"Headings ({len(headings)}): {headings}")
print(f"Total chars: {len(out)}")
print(f"Quick Revision: {'Quick Revision' in out}")
print(f"Key Takeaways: {'Key Takeaways' in out}")
