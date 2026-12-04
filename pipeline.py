import re
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from state.document_state import DOCUMENT_DATA
from models.model_loader import load_models
from detectors.formulas import is_formula, formula_is_reliable, extract_formulas
from detectors.pseudocode import (
    _looks_like_pseudocode_line, is_pseudocode_block, format_pseudocode_block
)
from detectors.headings import is_heading
from detectors.content_shape import is_list_like, looks_like_problem, _is_table_data_row
from preprocessing.cleaner import clean_text, strip_heading_echo
from structure.sections import (
    split_into_sections, merge_similar_sections,
    build_section_hierarchy, build_hierarchy, create_chunks
)
from summarization.sentence_utils import to_bullets, clean_list_notes
from summarization.topic_explainer import generate_topic_explanation, format_preserved_section
from summarization.renderer import (
    render_section_blocks, split_bullets, render_image_placeholder,
    UncertaintyLog,
)
import config as _cfg
from summarization.fallback_summarizer import summarize_chunk
from revision.revision import generate_quick_revision, generate_key_takeaways
# --- New modules ---
from classification.doc_classifier import classify_document, _TYPE_LABELS, CONFIDENCE_THRESHOLD
from extraction.ir_builder import build_ir
from summarization.chunker import chunk_ir, chunks_to_qa_strings
from summarization.validator import validate_summary
from summarization.strategies import get_strategy
from summarization.security import sanitize_document_text
from summarization.llm_client import summarize_section, summarize_full_document, is_available as llm_available

def generate_summary(text, doc_type_override: str = None):
    load_models()

    # Reset all document-specific state so no data from a previous PDF leaks.
    DOCUMENT_DATA["formulas"] = []
    DOCUMENT_DATA["chunks"] = []
    DOCUMENT_DATA["vectorizer"] = None
    DOCUMENT_DATA["tfidf_matrix"] = None
    DOCUMENT_DATA["section_lines"] = []
    DOCUMENT_DATA["_page1_metadata"] = []

    # Accept either:
    # 1. structured page/block data (list) — normal pipeline path from
    #    extract_document + classify_document_blocks
    # 2. plain text string — fallback / legacy path

    if isinstance(text, list):
        # ---- STRUCTURED PATH ----
        # Collect classified blocks, skipping noise and images.
        # Also build a plain-text string so clean_text() / extract_formulas()
        # continue to work (they both expect a string, not block dicts).
        structured_blocks = []
        text_parts = []
        doc_metadata_lines = []   # page-1 metadata kept for resume Details

        for page in text:
            for block in page.get("blocks", []):
                block_type = block.get("block_type", block.get("type", "text"))

                # Keep page-1 metadata (name/contact/links) for the resume
                # Details section; other pages and other types still skipped.
                if block_type == "metadata" and page.get("page", 1) == 1:
                    meta_text = block.get("text", "").strip()
                    if meta_text:
                        doc_metadata_lines.extend(
                            l.strip() for l in meta_text.split("\n") if l.strip()
                        )
                    continue

                if block_type in {"running_header", "running_footer",
                                  "caption"}:
                    continue

                # Convert image blocks to placeholders at their position
                if block_type == "image":
                    pn = page.get("page", 0)
                    # Look ahead for a caption block
                    cap_text = ""
                    blocks_list = page.get("blocks", [])
                    cur_idx = blocks_list.index(block) if block in blocks_list else -1
                    if cur_idx >= 0 and cur_idx + 1 < len(blocks_list):
                        nxt = blocks_list[cur_idx + 1]
                        if nxt.get("block_type") == "caption":
                            cap_text = nxt.get("text", "").strip()
                    placeholder = f"[Figure/diagram on page {pn}" + (f": {cap_text}" if cap_text else "") + "]"
                    text_parts.append(placeholder)
                    continue

                block_text = block.get("text", "").strip()
                if not block_text:
                    continue

                structured_blocks.append(block)
                # Mark headings with a sentinel so clean_text protects them
                # from line-merging with the following content line.
                if block_type == "heading":
                    text_parts.append("\x01HEADING\x01" + block_text)
                else:
                    text_parts.append(block_text)
                # Block-boundary sentinel: prevents clean_text from joining
                # the last line of this block with the first line of the next.
                # It is stripped by clean_text and never appears in output.
                text_parts.append("\x01BLOCK\x01")

        # Store for later use after classification
        DOCUMENT_DATA["_page1_metadata"] = doc_metadata_lines

        # Flatten to string for clean_text / extract_formulas
        flat_text = "\n".join(text_parts)

    else:
        # ---- STRING PATH ----
        # Wrap the string into minimal block dicts so split_into_sections()
        # (which now expects block dicts) gets the right input type.
        flat_text = text
        structured_blocks = [
            {
                "text": line,
                "block_type": "heading" if is_heading(line) else "paragraph",
            }
            for line in text.splitlines()
            if line.strip()
        ]

    # ------------------------------------------------------------------
    # PHASE 3: Document classification
    # Must run before cleaning so we still have the original page data.
    # ------------------------------------------------------------------
    pages_for_classification = text if isinstance(text, list) else []
    if doc_type_override:
        doc_classification = {
            "primary": doc_type_override,
            "confidence": 1.0,
            "runner_up": "general",
            "runner_up_confidence": 0.0,
            "label": _TYPE_LABELS.get(doc_type_override, doc_type_override),
        }
    else:
        doc_classification = classify_document(pages_for_classification)

    doc_type = doc_classification["primary"]
    strategy = get_strategy(doc_type)

    # Store classification for the UI
    DOCUMENT_DATA["doc_classification"] = doc_classification

    print(f"Document type: {doc_classification['label']} "
          f"(confidence={doc_classification['confidence']:.2f})")

    # ------------------------------------------------------------------
    # PHASE 2: Build structured IR from classified blocks
    # Apply geometry join to each page BEFORE build_ir so the IR and
    # all section-splitting paths receive joined (un-truncated) blocks.
    # Do not join across pages.
    # ------------------------------------------------------------------
    if isinstance(text, list) and _cfg.RULE_GEOMETRY_JOIN:
        from extraction.block_join import join_continuation_blocks
        text = [dict(p, blocks=join_continuation_blocks(p.get("blocks", [])))
                for p in text]

    if isinstance(text, list):
        ir_blocks = build_ir(text)
        DOCUMENT_DATA["ir_blocks"] = ir_blocks
    else:
        ir_blocks = []
        DOCUMENT_DATA["ir_blocks"] = []

    # Clean the document while preserving structural markers
    flat_text = clean_text(flat_text)

    # Security: neutralize any prompt-injection patterns in document text
    flat_text = sanitize_document_text(flat_text)

    if not flat_text:
        return "No text found in document."

    formulas = extract_formulas(flat_text)
    DOCUMENT_DATA["formulas"] = formulas

    # ------------------------------------------------------------------
    # Rebuild block dicts from the cleaned text, preserving layout
    # classification where it exists.
    #
    # The problem with the old approach (reclassify every line from
    # scratch using only text):
    #   - classify_document_blocks() already used font size, bold ratio,
    #     page position, and text heuristics to label each block. That
    #     information is document-adaptive: it learned the body font size
    #     for THIS document and used relative thresholds.
    #   - Discarding that and rerunning text-only heuristics means every
    #     document is treated with the same fixed rules, regardless of its
    #     typography. A research paper and a slide deck get the same
    #     treatment even though their formatting is completely different.
    #
    # New approach:
    #   1. Build a lookup: normalised text → layout-assigned block_type,
    #      from the structured_blocks that already passed through
    #      classify_document_blocks().
    #   2. For each cleaned line, query the lookup first.
    #   3. If found, use the layout-assigned type (high confidence).
    #   4. If not found (line was merged/split/synthesised by clean_text),
    #      fall back to the same text-only heuristics as before.
    #
    # This makes heading detection document-adaptive rather than relying
    # purely on fixed text rules.
    # ------------------------------------------------------------------

    # Build the layout lookup (normalised text → block_type).
    # Normalise by collapsing whitespace and lowercasing so that
    # minor OCR/merge differences don't prevent matching.
    import re as _re
    def _norm(s):
        return _re.sub(r'\s+', ' ', s.strip().lower())

    layout_lookup = {}
    for block in structured_blocks:
        bt = block.get("block_type")
        if bt and bt not in {"running_header", "running_footer", "image", "other"}:
            key = _norm(block.get("text", ""))
            if key:
                layout_lookup[key] = bt

    cleaned_blocks = []
    for line in flat_text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Sentinel injected for heading blocks before clean_text
        if line.startswith("\x01HEADING\x01"):
            heading_text = line[len("\x01HEADING\x01"):]
            if heading_text:
                cleaned_blocks.append({"text": heading_text, "block_type": "heading"})
            continue

        line_key = _norm(line)

        # --- Priority 1: always detect formulas and pseudocode via text,
        #     regardless of layout — they have reliable structural signals.
        if is_formula(line) and formula_is_reliable(line):
            bt = "formula"

        elif _looks_like_pseudocode_line(line):
            bt = "pseudocode"

        # --- Priority 2: use the layout-assigned type when available.
        #     This is the document-adaptive signal: it reflects the actual
        #     typography of THIS document (font size relative to body,
        #     bold ratio, page position) rather than fixed thresholds.
        elif line_key in layout_lookup:
            layout_bt = layout_lookup[line_key]
            # Sanity-check: layout said "heading" but text looks like a
            # formula or pseudocode — the text signal wins for safety.
            if layout_bt == "heading" and (is_formula(line) or _looks_like_pseudocode_line(line)):
                bt = "formula" if is_formula(line) else "pseudocode"
            else:
                bt = layout_bt

        # --- Priority 3: text-only fallback for lines not in the lookup
        #     (merged lines, synthesised lines, string-path documents).
        elif (
            is_heading(line)
            and not is_formula(line)
            and not looks_like_problem(line)
            and not _looks_like_pseudocode_line(line)
        ):
            bt = "heading"

        elif looks_like_problem(line):
            bt = "problem"

        elif re.match(r'^[-•*]\s+', line) or re.match(r'^\(?\d+[\).]\s+', line):
            bt = "list"

        elif _is_table_data_row(line):
            # Table data row — skip
            continue

        else:
            bt = "paragraph"

        cleaned_blocks.append({"text": line, "block_type": bt})

    # Slide deck: build page-based sections BEFORE the IR path so slide
    # decks never go through ir_to_sections (which creates one section per
    # heading block, producing dozens of duplicate-title sections).
    _used_slide_path = False
    _is_slide_deck = False
    if _cfg.RULE_SLIDE_DETECT and pages_for_classification:
        from summarization.content_guards import looks_like_slide_deck, slide_title_line
        if looks_like_slide_deck(pages_for_classification):
            _is_slide_deck = True
            slide_sections = []
            seen_slide_titles: dict[str, list] = {}
            for page in pages_for_classification:
                title = slide_title_line([], page.get("blocks", []))
                page_lines = []
                for block in page.get("blocks", []):
                    bt = block.get("block_type", "")
                    if bt in {"running_header", "running_footer", "metadata", "caption"}:
                        continue
                    if bt == "image":
                        pn = page.get("page", 0)
                        page_lines.append(f"[Figure/diagram on page {pn}]")
                        continue
                    text = block.get("text", "").strip()
                    if not text or (title and text == title):
                        continue
                    for ln in text.split("\n"):
                        ln = ln.strip()
                        if ln:
                            page_lines.append(sanitize_document_text(ln))
                if page_lines:
                    slide_heading = title or f"Slide {page.get('page', '?')}"
                    # Merge consecutive pages with the same slide title
                    if slide_heading in seen_slide_titles:
                        seen_slide_titles[slide_heading].extend(page_lines)
                    else:
                        seen_slide_titles[slide_heading] = page_lines
                        slide_sections.append((slide_heading, seen_slide_titles[slide_heading]))
            if slide_sections:
                sections = slide_sections
                _used_slide_path = True

    if not _used_slide_path:
        # split_into_sections expects a list of block dicts with "text" and
        # "block_type" keys.  Headings start new sections; everything else
        # becomes content lines.
        # When IR is available use ir_to_sections — it respects the full
        # heading hierarchy built by build_ir and treats every heading-typed
        # block as a hard section boundary.
        if ir_blocks:
            from extraction.ir_builder import ir_to_sections as _ir_to_sections
            sections = _ir_to_sections(ir_blocks)
        else:
            sections = split_into_sections(cleaned_blocks)

    # Merge tiny orphan sections and build hierarchy only for non-slide docs.
    # Slide sections are already page-bounded and must not be merged.
    if not _used_slide_path:
        merged = []
        for heading, lines in sections:
            body_words = sum(len(l.split()) for l in lines)
            if merged and body_words < 8 and not strategy.preserve_structure:
                merged[-1][1].extend(lines)
            else:
                merged.append([heading, list(lines)])
        sections = [(h, l) for h, l in merged]
        sections = build_section_hierarchy(sections)

    # Drop sections with too little real content
    # Also merge "Contd." / "Continued" / "(contd)" headings into the previous section.
    _CONTD_HEADINGS = re.compile(
        r'^\s*(contd\.?|cont\.?|continued|\(contd\.?\))\s*$', re.IGNORECASE
    )
    cleaned_sections = []

    for heading, lines in sections:
        # Merge continuation headings into previous section
        if _CONTD_HEADINGS.match(heading) and cleaned_sections:
            cleaned_sections[-1][1].extend(lines)
            continue

        body = " ".join(lines)

        # Drop genuinely tiny sections only when they contain
        # no academically important structured content.
        if len(body.split()) < 20:
            if not (
                any(is_formula(line) for line in lines)
                or any(_looks_like_pseudocode_line(line) for line in lines)
                or any(re.search(r'\d', line) for line in lines)
            ):
                continue

        if body.count("Definition") > 2:
            continue

        # IMPORTANT: add BOTH short and normal sections.
        cleaned_sections.append((heading, lines))

    sections = cleaned_sections
    # A title-slide heading like "Study Notes" or "Lecture 3" produces a
    # section that's just the document title with no real body — and
    # duplicates the H1 we add below. Drop it.
    _title_like = {"study notes", "lecture notes", "class notes", "notes"}
    sections = [(h, l) for h, l in sections if h.strip().lower() not in _title_like]

    # Reference section routing: detect blocks that look like a reference
    # list and give them a "References" heading instead of leaving them
    # under a generic section. Uses content_guards.reference_heading().
    if _cfg.RULE_REFERENCE_ROUTING:
        from summarization.content_guards import reference_heading as _ref_heading
        rerouted = []
        for heading, lines in sections:
            override = _ref_heading(lines)
            if override and heading.lower() not in ("references", "bibliography"):
                rerouted.append((override, lines))
            else:
                rerouted.append((heading, lines))
        sections = rerouted

    # (Slide deck section building moved to before ir_to_sections above)
    # A slide literally titled "Important Formulas" / "Formulas" is just
    # a formula dump — extract_formulas() already pulls the real
    # formulas out of it. Treating it as a normal prose section produces
    # garbled duplicate content (formula fragments run through sentence
    # splitting/bulleting, which they were never meant for).
    # Formula sections are retained because they may contain
# explanations, derivations, examples, and conditions in addition
# to the formulas themselves.
    # =====================================
    # Build QA chunks from sections
    # Use IR-aware chunker when IR is available; fall back to text chunker.
    # =====================================

    if ir_blocks:
        ir_chunks = chunk_ir(ir_blocks, max_chars=2000)
        qa_chunks = chunks_to_qa_strings(ir_chunks)
        DOCUMENT_DATA["ir_chunks"] = ir_chunks
    else:
        DOCUMENT_DATA["ir_chunks"] = []
        qa_chunks = []

    # Also add section-level chunks for heading-overlap boost in QA
    for heading, lines in sections:
        content = "\n".join(lines)
        sub_chunks = create_chunks(content, chunk_size=500)
        for chunk in sub_chunks:
            qa_chunks.append(f"{heading}\n\n{chunk}")

    # Deduplicate QA chunks
    _seen_chunks = set()
    deduped_qa_chunks = []
    for c in qa_chunks:
        key = c[:200].lower()
        if key not in _seen_chunks:
            _seen_chunks.add(key)
            deduped_qa_chunks.append(c)
    qa_chunks = deduped_qa_chunks

    DOCUMENT_DATA["chunks"] = qa_chunks

    if qa_chunks:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        DOCUMENT_DATA["tfidf_matrix"] = vectorizer.fit_transform(qa_chunks)
        DOCUMENT_DATA["vectorizer"] = vectorizer

    else:

        DOCUMENT_DATA["tfidf_matrix"] = None
        DOCUMENT_DATA["vectorizer"] = None

    print(f"Detected Sections: {len(sections)}")

    uncertainty_log = UncertaintyLog()
    section_notes = []  # list of (heading, body) — rendered after hierarchy is built
    for i, (heading, lines) in enumerate(sections):

        print(f"Processing section {i + 1}/{len(sections)}: {heading}")

        try:
            # --------------------------------------------------
            # PRIMARY PATH A: Gemini abstractive summarization
            # (when API is available and section has enough content)
            # --------------------------------------------------
            section_text = "\n".join(lines)
            word_count_section = len(section_text.split())
            llm_body = None

            # ── Renderer pass: extract block types from IR for this section ──
            # Build parallel block_types and page_nums lists for the lines.
            # When IR is available use it; otherwise default to "paragraph".
            _btypes: list[str] = []
            _pages:  list[int] = []
            if ir_blocks:
                # Build a lookup: text → (block_type, page) from IR
                _ir_lookup = {
                    blk.get("text","").strip(): (blk.get("type","paragraph"), blk.get("page",0))
                    for blk in ir_blocks
                }
                for ln in lines:
                    bt, pg = _ir_lookup.get(ln.strip(), ("paragraph", 0))
                    _btypes.append(bt)
                    _pages.append(pg)
            else:
                _btypes = ["paragraph"] * len(lines)
                _pages  = [0] * len(lines)

            structured_parts, prose_lines = render_section_blocks(
                lines, _btypes, _pages, uncertainty_log
            )
            # Apply bullet splitting to prose lines for all doc types
            prose_lines = split_bullets(prose_lines)
            # Sanitize section lines against prompt injection before any path uses them
            prose_lines = [sanitize_document_text(l) for l in prose_lines]
            lines = [sanitize_document_text(l) for l in lines]

            # Structure-preserving / outline-mode path: render bullets verbatim,
            # no sub-headers, no sentence selection, no DistilBART fallback.
            # Gated by STUDYMIND_RULE_PRESERVE_STRUCTURE / STUDYMIND_RULE_OUTLINE_MODE.
            _use_verbatim = (
                (strategy.preserve_structure and _cfg.RULE_PRESERVE_STRUCTURE)
                or (getattr(strategy, "outline_mode", False) and _cfg.RULE_OUTLINE_MODE)
            )
            if _use_verbatim:
                preserved = format_preserved_section(lines)   # original lines
                structured_str = "\n\n".join(structured_parts)
                body = "\n\n".join(p for p in [structured_str, preserved] if p.strip())
                if not body or len(body.split()) < 3:
                    raise ValueError("Empty preserved section")
            else:
                if llm_available() and word_count_section >= 30:
                    h_path: list[str] = []
                    if ir_blocks:
                        for blk in ir_blocks:
                            if blk.get("type") == "heading" and blk.get("text","").strip() == heading:
                                h_path = blk.get("heading_path", [])
                                break
                    llm_body = summarize_section(
                        heading=heading,
                        heading_path=h_path,
                        section_text="\n".join(prose_lines),
                        doc_type=doc_type,
                        strategy_rules=strategy.global_rules,
                        detail_guidance=strategy.detail_guidance,
                    )

                if llm_body and len(llm_body.split()) >= 15:
                    prose_body = llm_body
                else:
                    prose_body = generate_topic_explanation(
                        heading, prose_lines,
                        show_per_section_revision=strategy.show_revision,
                    )
                # Prepend structured renders (code, equations, tables, images)
                structured_str = "\n\n".join(structured_parts)
                body = "\n\n".join(p for p in [structured_str, prose_body] if p.strip())

            # Safety check: if still empty, fall through to DistilBART
            if not body or len(body.split()) < 10:
                raise ValueError("Explanation too short — using fallback")

        except Exception as primary_err:
            # --------------------------------------------------
            # FALLBACK PATH: DistilBART + to_bullets
            # --------------------------------------------------
            logging.warning(
                f"generate_topic_explanation failed for '{heading}': "
                f"{primary_err} — using DistilBART fallback"
            )

            formula_lines = []
            non_formula_lines = []

            for line in lines:
                stripped = line.strip()
                if is_formula(stripped) and formula_is_reliable(stripped):
                    formula_lines.append(stripped)
                else:
                    non_formula_lines.append(stripped)

            content = "\n".join(l for l in non_formula_lines if l)

            if not content and not formula_lines:
                continue

            if is_pseudocode_block(non_formula_lines):
                body = format_pseudocode_block(non_formula_lines)
            else:
                # Use DistilBART with relaxed limits
                try:
                    body = to_bullets(summarize_chunk(content))
                except Exception:
                    body = to_bullets(clean_list_notes(content))

                # Content-preservation safety net
                if (
                    len(content.split()) >= 20
                    and len(body.split()) < max(8, int(len(content.split()) * 0.15))
                ):
                    safe_lines = [
                        l.strip() for l in non_formula_lines
                        if l.strip() and len(l.strip()) > 2
                        and not re.match(r"^\[Figure", l.strip(), re.I)
                    ]
                    if safe_lines:
                        body = to_bullets("\n".join(safe_lines))

            # Re-attach formulas in the fallback path
            if formula_lines:
                formula_block = "\n".join(f"- `{f}`" for f in formula_lines)
                body += f"\n\n**Formulas:**\n{formula_block}"

            body = strip_heading_echo(heading, body)

        if body and body.strip():
            # Apply strategy filter: suppress sections not relevant to doc type
            if strategy.should_emit_section(heading, lines):
                section_notes.append((heading, body))

    if not section_notes:
        return "Unable to generate summary."

    # Prepend resume Details section from page-1 metadata (name, email, links).
    # Also drop the auto-generated "Overview" section for preserve_structure docs
    # since the metadata is now in Details and Overview would just duplicate it.
    if (
        _cfg.RULE_RESUME_DETAILS_SECTION
        and strategy.preserve_structure
        and DOCUMENT_DATA.get("_page1_metadata")
    ):
        details_body = "\n".join(DOCUMENT_DATA["_page1_metadata"])
        # Drop Overview if it only contains metadata-like content
        section_notes = [
            (h, b) for h, b in section_notes
            if h.lower() != "overview"
        ]
        section_notes.insert(0, ("Details", details_body))

    # Store raw section lines for Quick Revision / Key Takeaways so those
    # functions work from source content rather than re-parsing rendered markdown.
    DOCUMENT_DATA["section_lines"] = sections  # list of (heading, [raw_lines])

    # Apply strategy post-processing (dedup, etc.)
    section_notes = strategy.post_process_notes(section_notes)

    parent_of = build_hierarchy(section_notes)
    rendered = []
    for heading, body in section_notes:
        level = "###" if parent_of.get(heading) else "##"
        rendered.append(f"{level} {heading}\n\n{body}")

    # Use strategy heading title instead of hardcoded "# Study Notes"
    doc_title = strategy.heading_title

    final_notes = f"# {doc_title}\n\n" + "\n\n---\n\n".join(rendered)

    # =====================================
    # DOCUMENT-LEVEL QUICK REVISION + TAKEAWAYS
    # (only when the strategy calls for them)
    # =====================================
    # Outline mode suppresses revision/takeaways (bullets are verbatim; no selection)
    _outline_active = getattr(strategy, "outline_mode", False) and _cfg.RULE_OUTLINE_MODE

    if strategy.show_revision and not _outline_active:
        quick_revision = generate_quick_revision(section_notes, formulas)
        if quick_revision:
            final_notes += "\n\n---\n\n" + quick_revision

    if strategy.show_key_takeaways and _cfg.RULE_STRATEGY_TAKEAWAYS and not _outline_active:
        key_takeaways = generate_key_takeaways(section_notes)
        if key_takeaways:
            final_notes += "\n\n" + key_takeaways

    # =====================================
    # PHASE 6: QUALITY VALIDATION
    # =====================================
    validation = validate_summary(final_notes, ir_blocks, formulas)
    DOCUMENT_DATA["validation"] = validation

    if not validation.passed:
        final_notes += validation.warning_note()

    # Append named uncertainty log (page, type, snippet) once at document end
    if uncertainty_log:
        final_notes += "\n\n" + uncertainty_log.render()

    # Basic formula count check (legacy, kept for console logging)
    input_formula_count = len(formulas)
    output_formula_count = sum(
        1
        for line in final_notes.splitlines()
        if "=" in line and len(line.strip()) <= 120
    )

    if input_formula_count > 0:
        if output_formula_count < input_formula_count:
            print(
                f"WARNING: Possible formula loss. "
                f"Input={input_formula_count}, "
                f"Output≈{output_formula_count}"
            )
        else:
            print(
                f"Formula preservation check passed: "
                f"{input_formula_count} detected."
            )

    return final_notes


# Formula display: group formulas by structural category (central tendency,
# dispersion, information measures, etc.) instead of a flat list.
