# Phase 2 Root-Cause Analysis (Updated)

## Evaluation PDFs

| Label | File | Pages | Classification |
|-------|------|-------|---------------|
| resume | pdfs/naina_resume.pdf | 1 | General/Unknown (0.20) ← WRONG |
| research | pdfs/Hybrid_QML...pdf | 17 | Research Paper (0.40) |
| lecture | pdfs/Decision Tree-Part_1-ID3.pdf | 60 | Presentation (0.40) |
| internship | pdfs/INTERNSHIP REPORT.pdf | 17 | Internship Report (0.45) |

---

## P1 — Content Copying (verbatim paragraphs)

**Stage**: Summarization → `summarization/topic_explainer.py::generate_topic_explanation`

**Evidence**: Research paper 0/188 measured verbatim (TF-IDF keeps 70% of sentences as-is). Internship report 2/69 verbatim. `rank_sentences_tfidf(keep_ratio=0.70)` retains source sentences with no paraphrasing. The Gemini API key exists, `google-generativeai` is installed (0.8.6), but no code calls it — `python-dotenv` was not installed (now fixed) and no `load_dotenv()` call exists anywhere.

**Root cause**: Extractive-only pipeline. `generate_topic_explanation` does sentence selection + template assembly; it never calls an LLM.

**Fix**: Wire Gemini as the primary summarization path with extractive fallback.

---

## P2 — Wrong Section Assignment

**Stage**: Layout classification → `extraction/layout.py::classify_block_with_layout` and block type propagation into section headers.

**Evidence**:
- Resume: 0 headings detected despite having clear structural section markers ("Education", "Experience", "Skills"). All blocks are `running_header`, `list`, or `paragraph`. The first two blocks are misclassified as `running_header` (they appear in top 10% of a 1-page document, but are actual section titles). With no headings, the pipeline creates one "Overview" section for all content.
- Research paper: 0 headings detected despite IEEE-style section headers ("INTRODUCTION", "METHODOLOGY" etc.). These are bold, all-caps, font_size ≈ 9.9 = body_font_size, so the 1.20× threshold is never met.
- Author/affiliation blocks appear in body sections because they aren't distinguished from body text.
- Metadata patterns (DOI, email, affiliations, superscript numbers like "5") leak into section bodies — 6 hits in research paper.

**Root cause A**: `mark_repeated_page_noise` flags top-10% blocks as `running_header` on single-page documents, incorrectly marking real section headings as noise.

**Root cause B**: IEEE two-column papers use uniform small font throughout; the 1.20× font-size threshold never fires for section headings. All-caps multi-word lines with bold_ratio > 0 are not caught by any path.

**Root cause C**: No metadata block type. Author/affiliation/DOI lines go into body content.

**Fix**: (A) Single-page docs: don't apply header/footer noise detection (< 3 pages). (B) Add all-caps multi-word heading detection to `classify_block_with_layout`. (C) Add metadata block detection by generic pattern.

---

## P3 — Equation Loss and Corruption

**Stage**: Formula detection → `detectors/formulas.py::is_formula` and extraction fidelity.

**Evidence**: 
- Research paper: 2 source formulas detected, 0 reflected in summary. The formulas are matrix/quantum-state expressions with Unicode math symbols (│ψ⟩ = α│0⟩ + β│1⟩) — these fail `is_formula` because they contain no `=` sign in standard ASCII, or the `=` has non-alphabetic content that fails the `_has_letters` check.
- Lecture PDF: 1 source formula (`Entropy = 0.971 After split:`) — this is a worked-example substitution, not a definition, correctly not promoted.
- Internship: `PH (h=3.5) + ADWIN` — a parameterized expression, not a simple assignment.

**Root cause**: `is_formula` requires exactly 1 `=` sign with letters on both sides. Unicode math symbols, matrix notation, numbered equations (1), and bracket notation (│ψ⟩) don't match. Also, multi-line equations extracted as single blocks with newlines embedded (`cos(θ/2) −sin(θ/2)\nsin(θ/2) cos(θ/2)`) fail the single-line check.

**Fix**: Add a "broad equation" detector for blocks with math symbols (Greek letters, ⟩⟨, ∑, ∫, superscripts) even without `=`, labeling them `equation` type.

---

## P4 — Code/Pseudocode Merged into Prose

**Stage**: Pseudocode detection → `detectors/pseudocode.py::_looks_like_pseudocode_line`.

**Evidence**: Lecture PDF correctly detects 13 pseudocode blocks. Research paper has algorithm descriptions rendered as prose sections ("Algorithm 1 presents...") — the algorithm block itself is `list` type (long block at font 9.9). The `_looks_like_pseudocode_line` check requires exact keyword starts; algorithm listings in papers don't start with `if/for/while`.

**Fix**: Detect numbered algorithm steps (lines starting with `\d+:` or `Step \d`) as procedural content and preserve their order/indentation.

---

## P5 — Key Takeaways Repeating Overview

**Stage**: Revision generation → `revision/revision.py::generate_key_takeaways`.

**Evidence**: Research paper has `Key Takeaways` (forbidden for research papers, confirmed in diagnosis). Internship shows same bullet appearing in both a section and Key Takeaways. `generate_key_takeaways` selects the highest-scoring sentence per section — for sections that are already summaries (the Overview), that best sentence IS the overview.

**Root cause A**: Strategy `show_key_takeaways=True` for research_paper fires even though the confidence is 0.40 (barely above threshold).

**Root cause B**: `generate_key_takeaways` doesn't deduplicate against the main summary body, only across sections.

**Fix**: (A) Research paper strategy: `show_key_takeaways=False`. (B) Add cross-body deduplication to key-takeaway generation.

---

## P6 — Cross-Section Redundancy

**Stage**: Section assignment + topic explainer template.

**Evidence**: 
- Research paper: "**Key Points for Revision**" header appears in 6 different sections. The `generate_topic_explanation` unconditionally adds `Key Points for Revision` sub-header to multiple section types.
- Lecture: same formula string appears in two adjacent sections (same formula is in two slide pages that both become sections).
- Internship: 5 redundant passages between sections and Key Takeaways.

**Root cause**: `generate_topic_explanation` for each section independently generates sub-headings (Definition, Explanation, Key Points, Steps) without knowing what other sections already contain. The dedup in `strategy.post_process_notes` only deduplicates at whole-section level.

**Fix**: Remove per-section "Key Points for Revision" sub-headers from the topic explainer (that sub-heading is only appropriate in the final revision section, not in every content section). Add cross-section sentence deduplication before final assembly.

---

## P7 — Tables Flattened to Prose

**Stage**: Extraction + block typing.

**Evidence**: Research paper has 7 table-like blocks (detected via pipe count), only 4 pipe chars in summary. These are IEEE-style results tables. `classify_block_with_layout` has no `table` type — tables get classified as `list` or `paragraph`. The IR builder doesn't create table objects.

**Root cause**: No table detection in the extraction/classification pipeline. Tables are flattened to text by PyMuPDF and lose their row/column structure.

**Fix**: Add generic table detection: blocks with consistent column-separator patterns, aligned whitespace, or multiple `\t`-separated tokens across consecutive lines → type `table`.

---

## P8 — Research Paper Section Blur

**Stage**: Section creation → `structure/sections.py::split_into_sections` and heading detection failure.

**Evidence**: ALL 7 expected research-paper sections (abstract, introduction, methodology, results, conclusion, related work, contributions) are MISSING from the output. With 0 headings detected (see P2-B), the whole paper is processed as a flat list of text chunks. The section names that DO appear ("Common single qubit gates...", "U(θ) composed of...") are sentence fragments from the body text that were wrongly classified as headings.

**Root cause**: Same as P2-B. No headings detected → no section structure → section blur is unavoidable.

**Fix**: Same fix as P2-B (all-caps heading detection). Once headings are found, the paper's own structure restores the section plan.

---

## P9 — Background/Literature Reproduced Verbatim in Blocks

**Stage**: Same as P1 — extractive-only. Each cited work becomes its own paragraph/block; without an LLM to group and compare them, they appear as separate items.

**Root cause**: Extractive pipeline + absence of LLM abstraction pass.

**Fix**: Same as P1 — Gemini integration. The research-paper strategy prompt must explicitly instruct grouping of related works by theme, not listing them individually.

---

## P10 — Corrupted Extraction Used Silently

**Stage**: IR builder → `extraction/ir_builder.py`.

**Evidence**: Research paper formulas with Unicode math symbols are marked `formula` even though the extraction is garbled (│ψ⟩ renders as box-drawing characters). The `uncertain=True` flag is set by `formula_is_reliable()` for unreliable formulas, but the validator only checks for formula *presence* in the summary, not for display quality.

**Fix**: The `uncertain=True` path already exists; ensure the renderer shows the raw text with an "uncertain" label for such blocks.

---

## P11 — One-Size-Fits-All Compression

**Stage**: Sentence scoring → `summarization/sentence_utils.py::rank_sentences_tfidf`.

**Evidence**: `keep_ratio=0.70` is applied identically to a 1-page resume, a 17-page research paper, and a 60-page lecture deck. For a resume with 15 total blocks, dropping 30% loses real content. For a 17-page paper, 70% retention means thousands of sentences pass through, causing the verbatim-copy problem.

**Root cause**: Fixed compression ratio independent of document type, length, or section role.

**Fix**: Make `keep_ratio` strategy-aware: resume/syllabus → 0.90 (nearly full extraction since they're already short), research paper → 0.50 (more aggressive compression), lecture/presentation → 0.65. This is a document-type signal, not a subject signal.

---

## Gemini Integration Status

- Key: present in `.env.txt`
- SDK: `google-generativeai==0.8.6` installed in venv
- `python-dotenv`: was not installed → now installed
- No code calls `load_dotenv()` or `genai.configure()` anywhere
- **Conclusion**: LLM is fully absent from the pipeline. P1, P5, P8, P9, P11 all trace back to this.
