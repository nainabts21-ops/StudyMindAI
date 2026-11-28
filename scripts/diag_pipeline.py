"""
Diagnostic script: traces a PDF through every pipeline stage and writes
a plain-text report to diag_report.txt.

Usage:
    python scripts/diag_pipeline.py path/to/file.pdf

Writes: diag_report.txt (UTF-8)
Prints: "report written" on success.

No existing files are modified. Each section is wrapped in try/except;
exceptions are recorded in the report rather than crashing the script.
ASCII-safe output: non-printable characters are replaced with backslash
escapes so the report opens cleanly in any editor.
"""
import sys, os, re, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MATH_RE = re.compile(
    r'[=^_]'
    r'|[\\u0370-\\u03ff]'    # Greek (regex literal range)
    r'|[\u0370-\u03ff]'      # Greek (actual range)
    r'|[\u2200-\u22ff]'      # Math operators
    r'|[\u2070-\u209f]'      # Superscript/subscript
    r'|[+\-*/\u00d7\u00f7\u221a\u221e\u2211\u220f\u222b\u2202\u2207]'
)
CODE_RE = re.compile(r'[{};\#]')

SKIP_TYPES = {"running_header", "running_footer", "image", "metadata", "caption"}


def safe(text, limit=100):
    """Return first `limit` chars with non-ASCII replaced by escape sequences."""
    if not isinstance(text, str):
        text = str(text)
    out = []
    for ch in text[:limit]:
        if ord(ch) > 127:
            out.append(repr(ch)[1:-1])  # e.g. \\u03b1
        else:
            out.append(ch)
    return "".join(out).replace("\n", " ").replace("\r", "")


def write_header(fh, title):
    fh.write("\n" + "=" * 70 + "\n")
    fh.write(title + "\n")
    fh.write("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/diag_pipeline.py path/to/file.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    report_path = "diag_report.txt"

    with open(report_path, "w", encoding="utf-8") as fh:

        fh.write("STUDYMINDAI DIAGNOSTIC REPORT\n")
        fh.write("PDF: " + pdf_path + "\n")

        # ==================================================================
        # PART 1: EXTRACTION
        # ==================================================================
        write_header(fh, "PART 1: EXTRACTION")
        pages = None
        try:
            from extraction.pdf_extractor import extract_document
            pages = extract_document(pdf_path)
            fh.write("Pages extracted: %d\n\n" % len(pages))

            for page in pages:
                pn = page.get("page", "?")
                blocks = page.get("blocks", [])
                imgs = page.get("image_count", 0)
                drawings = page.get("drawing_count", 0)
                text_blocks = sum(1 for b in blocks if b.get("type") == "text")
                fh.write("Page %s: text_blocks=%d  images=%d  drawings=%d\n"
                         % (pn, text_blocks, imgs, drawings))

                for block in blocks:
                    if block.get("type") != "text":
                        continue
                    raw_text = block.get("text", "")
                    for line in raw_text.split("\n"):
                        if MATH_RE.search(line) or CODE_RE.search(line):
                            fh.write("  MATH/CODE LINE: %s\n" % safe(line, 120))
                            # Span-level font info lives in raw_block
                            raw = block.get("raw_block") or {}
                            for span_line in raw.get("lines", []):
                                for span in span_line.get("spans", []):
                                    fn = span.get("font", "?")
                                    sz = span.get("size", "?")
                                    st = safe(span.get("text", ""), 40)
                                    fh.write("    span font=%s size=%s text=%s\n"
                                             % (fn, sz, st))
                            break  # one diagnostic line per block is enough

        except Exception:
            fh.write("EXCEPTION in PART 1:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 2: BLOCK TYPES
        # ==================================================================
        write_header(fh, "PART 2: BLOCK TYPES")
        try:
            from extraction.layout import classify_document_blocks
            if pages is None:
                from extraction.pdf_extractor import extract_document
                pages = extract_document(pdf_path)
            pages = classify_document_blocks(pages)

            type_counts = {}
            for page in pages:
                pn = page.get("page", "?")
                for block in page.get("blocks", []):
                    if block.get("type") != "text":
                        continue
                    bt = block.get("block_type", "unknown")
                    text = safe(block.get("text", ""), 80)
                    fh.write("P%s  %-20s  %s\n" % (pn, bt, text))
                    type_counts[bt] = type_counts.get(bt, 0) + 1

            fh.write("\nBlock type counts:\n")
            for bt, cnt in sorted(type_counts.items()):
                fh.write("  %-20s %d\n" % (bt, cnt))

        except Exception:
            fh.write("EXCEPTION in PART 2:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 3: SKIPPED BLOCKS
        # ==================================================================
        write_header(fh, "PART 3: SKIPPED BLOCKS (pipeline skip list)")
        try:
            skipped = {}
            skipped_examples = {}
            if pages:
                for page in pages:
                    for block in page.get("blocks", []):
                        if block.get("type") != "text":
                            continue
                        bt = block.get("block_type", block.get("type", "text"))
                        if bt in SKIP_TYPES:
                            skipped[bt] = skipped.get(bt, 0) + 1
                            exs = skipped_examples.setdefault(bt, [])
                            if len(exs) < 3:
                                exs.append(safe(block.get("text", ""), 60))

            if skipped:
                for bt, cnt in sorted(skipped.items()):
                    fh.write("%-20s skipped=%d\n" % (bt, cnt))
                    for ex in skipped_examples.get(bt, []):
                        fh.write("  example: %s\n" % ex)
            else:
                fh.write("No blocks skipped.\n")

        except Exception:
            fh.write("EXCEPTION in PART 3:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 4: FLATTENING (equations, code, tables surviving to flat_text)
        # ==================================================================
        write_header(fh, "PART 4: FLATTENING")
        try:
            from preprocessing.cleaner import clean_text
            from detectors.formulas import extract_formulas

            structured_types = {"equation", "formula", "code", "pseudocode", "table"}
            structured_blocks = []
            if pages:
                for page in pages:
                    for block in page.get("blocks", []):
                        bt = block.get("block_type", "")
                        if bt in structured_types:
                            structured_blocks.append(block)

            # Build flat_text the same way pipeline.py does
            text_parts = []
            if pages:
                for page in pages:
                    for block in page.get("blocks", []):
                        bt = block.get("block_type", block.get("type", "text"))
                        if bt in SKIP_TYPES:
                            continue
                        t = block.get("text", "").strip()
                        if t:
                            text_parts.append(t)

            flat_text = clean_text("\n".join(text_parts))
            formulas = extract_formulas(flat_text)

            fh.write("Structured blocks (eq/code/table) before flatten: %d\n"
                     % len(structured_blocks))
            fh.write("Formulas extracted from flat_text: %d\n" % len(formulas))

            for block in structured_blocks:
                orig = block.get("text", "")
                bt = block.get("block_type", "?")
                orig60 = safe(orig, 100)
                found = safe(orig[:80], 80) in flat_text or orig[:40] in flat_text
                status = "PRESENT" if found else "MISSING"
                fh.write("  [%s] %s | %s\n" % (bt, status, orig60))

        except Exception:
            fh.write("EXCEPTION in PART 4:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 5: IR
        # ==================================================================
        write_header(fh, "PART 5: IR")
        try:
            from extraction.ir_builder import build_ir
            ir_blocks = build_ir(pages) if pages else []
            fh.write("Total IR blocks: %d\n\n" % len(ir_blocks))

            # Group by heading path
            current_heading = "Overview"
            current_btypes = {}
            current_nonprose = []

            def flush_section(heading, btypes, nonprose, fh):
                fh.write("SECTION: %s\n" % safe(heading, 80))
                for bt, cnt in sorted(btypes.items()):
                    fh.write("  %-20s %d\n" % (bt, cnt))
                for bt, snippet in nonprose[:6]:
                    fh.write("  [%s] %s\n" % (bt, snippet))
                fh.write("\n")

            for blk in ir_blocks:
                bt = blk.get("type", "paragraph")
                text = blk.get("text", "")
                path = blk.get("heading_path", [])
                heading_key = " > ".join(path) if path else current_heading

                if bt == "heading":
                    if current_btypes:
                        flush_section(current_heading, current_btypes,
                                      current_nonprose, fh)
                    current_heading = text
                    current_btypes = {}
                    current_nonprose = []
                else:
                    current_btypes[bt] = current_btypes.get(bt, 0) + 1
                    if bt not in ("paragraph", "list"):
                        current_nonprose.append((bt, safe(text, 60)))

            if current_btypes:
                flush_section(current_heading, current_btypes,
                              current_nonprose, fh)

        except Exception:
            fh.write("EXCEPTION in PART 5:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 6: RENDERER
        # ==================================================================
        write_header(fh, "PART 6: RENDERER")
        try:
            from summarization.renderer import render_section_blocks, UncertaintyLog

            if pages:
                from extraction.ir_builder import build_ir
                ir_blocks = build_ir(pages)
                # Group IR blocks into sections by heading
                sections_ir = {}
                cur_sec = "Overview"
                for blk in ir_blocks:
                    if blk.get("type") == "heading":
                        cur_sec = blk.get("text", cur_sec)
                        sections_ir.setdefault(cur_sec, [])
                    else:
                        sections_ir.setdefault(cur_sec, []).append(blk)

                for sec_name, sec_blocks in list(sections_ir.items())[:8]:
                    lines_in = [b.get("text", "") for b in sec_blocks]
                    btypes_in = [b.get("type", "paragraph") for b in sec_blocks]
                    pages_in  = [b.get("page", 0) for b in sec_blocks]

                    btype_counts = {}
                    for bt in btypes_in:
                        btype_counts[bt] = btype_counts.get(bt, 0) + 1

                    ulog = UncertaintyLog()
                    structured, prose = render_section_blocks(
                        lines_in, btypes_in, pages_in, ulog)

                    fh.write("SECTION: %s\n" % safe(sec_name, 60))
                    fh.write("  Input block counts: %s\n" % str(btype_counts))
                    fh.write("  Structured renders (%d):\n" % len(structured))
                    for s in structured[:3]:
                        fh.write("    %s\n" % safe(s, 100))
                    fh.write("  Prose lines (%d): first=%s\n"
                             % (len(prose),
                                safe(prose[0], 80) if prose else "(none)"))
                    fh.write("\n")
            else:
                fh.write("No pages available.\n")

        except Exception:
            fh.write("EXCEPTION in PART 6:\n" + traceback.format_exc() + "\n")

        # ==================================================================
        # PART 7: FINAL SUMMARY OUTPUT
        # ==================================================================
        write_header(fh, "PART 7: FINAL SUMMARY OUTPUT (first 60 lines)")
        try:
            from pipeline import generate_summary
            from state.document_state import DOCUMENT_DATA

            if pages:
                summary = generate_summary(pages)
                lines = summary.splitlines()
                for line in lines[:60]:
                    fh.write(safe(line, 200) + "\n")
                fh.write("\n[Total lines in summary: %d]\n" % len(lines))
                cls = DOCUMENT_DATA.get("doc_classification", {})
                fh.write("Detected type: %s (conf=%.2f)\n"
                         % (cls.get("label", "?"), cls.get("confidence", 0)))
            else:
                fh.write("No pages available.\n")

        except Exception:
            fh.write("EXCEPTION in PART 7:\n" + traceback.format_exc() + "\n")

    print("report written")


if __name__ == "__main__":
    main()
