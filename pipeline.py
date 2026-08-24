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
from summarization.topic_explainer import generate_topic_explanation
from summarization.fallback_summarizer import summarize_chunk
from revision.revision import generate_quick_revision, generate_key_takeaways

def generate_summary(text):
    load_models()

    # Reset all document-specific state so no data from a previous PDF leaks.
    DOCUMENT_DATA["formulas"] = []
    DOCUMENT_DATA["chunks"] = []
    DOCUMENT_DATA["vectorizer"] = None
    DOCUMENT_DATA["tfidf_matrix"] = None
    DOCUMENT_DATA["section_lines"] = []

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

        for page in text:
            for block in page.get("blocks", []):
                block_type = block.get("block_type", block.get("type", "text"))

                if block_type in {"running_header", "running_footer", "image"}:
                    continue

                block_text = block.get("text", "").strip()
                if not block_text:
                    continue

                structured_blocks.append(block)
                text_parts.append(block_text)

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

    # Clean the document while preserving structural markers
    flat_text = clean_text(flat_text)

    if not flat_text:
        return "No text found in document."

    formulas = extract_formulas(flat_text)
    DOCUMENT_DATA["formulas"] = formulas

    # ------------------------------------------------------------------
    # Rebuild block dicts from the cleaned text.
    #
    # Why not re-use structured_blocks directly?
    # clean_text() merges wrapped PDF lines, strips noise, and collapses
    # multi-line fragments into single strings.  After that transformation
    # a cleaned line rarely matches an original raw block verbatim, so any
    # raw→cleaned lookup by string equality silently falls back to a plain
    # is_heading() guess — wrong for merged paragraphs.
    #
    # Better approach: re-classify every cleaned line from scratch using
    # the same semantic detectors that already exist.  These operate on
    # the text content alone and are independent of PDF layout metadata,
    # which is no longer relevant after line-merging.
    #
    # Classification priority (mirrors classify_block_with_layout order):
    #   1. formula          — is_formula() + formula_is_reliable()
    #   2. pseudocode       — _looks_like_pseudocode_line()
    #   3. heading          — is_heading()
    #   4. list             — is_list_like() on the single line
    #   5. problem          — looks_like_problem()
    #   6. paragraph        — default
    # ------------------------------------------------------------------
    cleaned_blocks = []
    for line in flat_text.splitlines():
        line = line.strip()
        if not line:
            continue

        if is_formula(line) and formula_is_reliable(line):
            bt = "formula"
        elif _looks_like_pseudocode_line(line):
            bt = "pseudocode"
        elif is_heading(line):
            bt = "heading"
        elif looks_like_problem(line):
            bt = "problem"
        elif re.match(r'^[-•*]\s+', line) or re.match(r'^\(?\d+[\).]\s+', line):
            # Explicitly bulleted or numbered line → list item
            bt = "list"
        elif _is_table_data_row(line):
            # Table data row — skip entirely, don't send to sections
            continue
        else:
            bt = "paragraph"

        cleaned_blocks.append({"text": line, "block_type": bt})

    # split_into_sections expects a list of block dicts with "text" and
    # "block_type" keys.  Headings start new sections; everything else
    # becomes content lines.
    sections = split_into_sections(cleaned_blocks)

    # Merge tiny orphan sections into the previous one
    merged = []
    for heading, lines in sections:
        if merged and len(lines) < 3:
            merged[-1][1].extend(lines)
        else:
            merged.append([heading, lines])
    sections = [(h, l) for h, l in merged]
    # Merge genuine subtopics into their parent section
    sections = build_section_hierarchy(sections)

    # Drop sections with too little real content
    cleaned_sections = []

    for heading, lines in sections:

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
    # =====================================

    qa_chunks = []

    for heading, lines in sections:

        content = "\n".join(lines)

        sub_chunks = create_chunks(content, chunk_size=500)

        for chunk in sub_chunks:
            qa_chunks.append(
                f"{heading}\n\n{chunk}"
            )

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

    section_notes = []  # list of (heading, body) — rendered after hierarchy is built
    for i, (heading, lines) in enumerate(sections):

        print(f"Processing section {i + 1}/{len(sections)}: {heading}")

        try:
            # --------------------------------------------------
            # PRIMARY PATH: generate_topic_explanation
            # --------------------------------------------------
            # Pass ALL lines for this section (formulas, pseudocode,
            # and prose) — generate_topic_explanation separates them
            # internally and formats each appropriately.
            body = generate_topic_explanation(heading, lines)

            # Safety check: if the explanation came back empty or
            # suspiciously short, fall through to the DistilBART path.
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
            section_notes.append((heading, body))

    if not section_notes:
        return "Unable to generate summary."

    # Store raw section lines for Quick Revision / Key Takeaways so those
    # functions work from source content rather than re-parsing rendered markdown.
    DOCUMENT_DATA["section_lines"] = sections  # list of (heading, [raw_lines])

    parent_of = build_hierarchy(section_notes)
    rendered = []
    for heading, body in section_notes:
        level = "###" if parent_of.get(heading) else "##"
        rendered.append(f"{level} {heading}\n\n{body}")

    final_notes = "# Study Notes\n\n" + "\n\n---\n\n".join(rendered)

    # =====================================
    # DOCUMENT-LEVEL QUICK REVISION + TAKEAWAYS
    # =====================================
    quick_revision = generate_quick_revision(section_notes, formulas)
    key_takeaways = generate_key_takeaways(section_notes)

    if quick_revision:
        final_notes += "\n\n---\n\n" + quick_revision
    if key_takeaways:
        final_notes += "\n\n" + key_takeaways

    # =====================================
    # BASIC CONTENT PRESERVATION VALIDATION
    # =====================================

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


# FIX #12 / #17 (review round 2), extended in review round 3 (item #9):
# group formulas by category instead of a flat undifferentiated list.
# "Decision Trees / Information Theory" added alongside the original
# statistics categories so entropy/information-gain/gini formulas get a
# home instead of falling into "Other".
