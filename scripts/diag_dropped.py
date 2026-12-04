"""
Diagnostic: trace which stage first drops a raw text line.
Usage: python scripts/diag_dropped.py path/to/file.pdf
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings; warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.stdout.reconfigure(encoding="utf-8")

if len(sys.argv) < 2:
    print("Usage: python scripts/diag_dropped.py path/to/file.pdf")
    sys.exit(1)
pdf_path = sys.argv[1]


def norm(s):
    """Normalise a text fragment for presence checks."""
    return re.sub(r"\s+", " ", s.strip().lower())


def present(needle, haystack_str):
    """True if the first 40 chars of needle appear in haystack_str."""
    key = norm(needle)[:40]
    return key and key in norm(haystack_str)


# ---------------------------------------------------------------------------
# Stage 1: extraction
# ---------------------------------------------------------------------------
from extraction.pdf_extractor import extract_document
pages_raw = extract_document(pdf_path)

raw_lines = []
for p in pages_raw:
    for b in p.get("blocks", []):
        if b.get("type") != "text":
            continue
        for ln in b.get("text", "").split("\n"):
            ln = ln.strip()
            if ln and len(ln) >= 4:
                raw_lines.append(ln)

print(f"Stage 1 (extraction): {len(raw_lines)} raw lines")

# ---------------------------------------------------------------------------
# Stage 2: classify_document_blocks
# ---------------------------------------------------------------------------
from extraction.layout import classify_document_blocks
pages_cls = classify_document_blocks(pages_raw)

after_cls = set()
for p in pages_cls:
    for b in p.get("blocks", []):
        if b.get("type") != "text":
            continue
        for ln in b.get("text", "").split("\n"):
            after_cls.add(norm(ln.strip())[:40])

# ---------------------------------------------------------------------------
# Stage 3: geometry join
# ---------------------------------------------------------------------------
import config as _cfg
from extraction.block_join import join_continuation_blocks

after_join = set()
pages_joined = []
for p in pages_cls:
    joined_blocks = join_continuation_blocks(p.get("blocks", []))
    pages_joined.append(dict(p, blocks=joined_blocks))
    for b in joined_blocks:
        if b.get("type") != "text":
            continue
        for ln in b.get("text", "").split("\n"):
            after_join.add(norm(ln.strip())[:40])

# ---------------------------------------------------------------------------
# Stage 4: clean_text
# ---------------------------------------------------------------------------
from preprocessing.cleaner import clean_text
import config as _cfg2

SKIP = {"running_header", "running_footer", "image", "metadata", "caption"}
parts = []
for p in pages_joined:
    for b in p.get("blocks", []):
        bt = b.get("block_type", b.get("type", "text"))
        if bt in SKIP:
            continue
        t = b.get("text", "").strip()
        if t:
            if bt == "heading":
                parts.append("\x01HEADING\x01" + t)
            else:
                parts.append(t)
            parts.append("\x01BLOCK\x01")

flat_raw = "\n".join(parts)
flat_clean = clean_text(flat_raw)

after_clean = set()
for ln in flat_clean.splitlines():
    after_clean.add(norm(ln)[:40])

# ---------------------------------------------------------------------------
# Stage 5: section splitting
# ---------------------------------------------------------------------------
from structure.sections import split_into_sections
from extraction.ir_builder import build_ir
import re as _re

# Rebuild cleaned_blocks the same way pipeline.py does
def _norm_key(s):
    return _re.sub(r"\s+", " ", s.strip().lower())

layout_lookup = {}
for p in pages_joined:
    for b in p.get("blocks", []):
        bt = b.get("block_type")
        if bt and bt not in {"running_header", "running_footer", "image", "other"}:
            key = _norm_key(b.get("text", ""))
            if key:
                layout_lookup[key] = bt

cleaned_blocks = []
for ln in flat_clean.splitlines():
    ln = ln.strip()
    if not ln:
        continue
    if ln.startswith("\x01HEADING\x01"):
        ht = ln[len("\x01HEADING\x01"):]
        if ht:
            cleaned_blocks.append({"text": ht, "block_type": "heading"})
        continue
    cleaned_blocks.append({"text": ln, "block_type": layout_lookup.get(_norm_key(ln), "paragraph")})

ir_blocks = build_ir(pages_joined)
if ir_blocks:
    from extraction.ir_builder import ir_to_sections
    sections = ir_to_sections(ir_blocks)
else:
    sections = split_into_sections(cleaned_blocks)

after_sections = set()
for heading, lines in sections:
    after_sections.add(norm(heading)[:40])
    for ln in lines:
        after_sections.add(norm(ln)[:40])

# ---------------------------------------------------------------------------
# Stage 6: final summary
# ---------------------------------------------------------------------------
from pipeline import generate_summary
from state.document_state import DOCUMENT_DATA
summary = generate_summary(pages_cls)
summary_norm = norm(summary)

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
stages = [
    ("1 extraction",        after_cls),
    ("2 classify",          after_cls),
    ("3 geometry_join",     after_join),
    ("4 clean_text",        after_clean),
    ("5 section_split",     after_sections),
    ("6 final_summary",     None),
]

lost_at = {s: [] for s, _ in stages}

for raw in raw_lines:
    key = norm(raw)[:40]
    if not key:
        continue
    for stage_name, stage_set in stages:
        if stage_set is None:
            if not present(raw, summary):
                lost_at[stage_name].append(raw)
            break
        if key not in stage_set:
            lost_at[stage_name].append(raw)
            break

print("\n=== Lines first lost per stage ===")
for stage_name, _ in stages:
    lost = lost_at[stage_name]
    print(f"\nStage {stage_name}: {len(lost)} lines first lost here")
    for ln in lost[:10]:
        print(f"  {repr(ln[:60])}")

print(f"\nTotal raw lines tracked: {len(raw_lines)}")
accounted = sum(len(v) for v in lost_at.values())
print(f"Lines accounted for (lost somewhere): {accounted}")
print(f"Lines present in final summary: {len(raw_lines) - accounted}")
