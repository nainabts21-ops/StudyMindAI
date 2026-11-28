---
inclusion: always
---

# Document-Type Rule (Non-Negotiable)

The **kind of document** decides the summarization strategy.  
The **subject matter** must never influence code, prompts, classification, heading detection, chunking, ranking, validation, or rendering.

## Test for any change

> "Would this logic behave identically if the document's subject were swapped for a completely different field with the same structure?"

If **No** → redesign it. If **Yes** → it is allowed.

## Allowed (structure and document-type signals)

- Section names common to a document type: Abstract, References, Education, Experience, Methodology, Units/Modules, etc.
- Layout signals: font size/weight, position, columns, numbering patterns, equation density, citation markers like [1]
- Generic content-form signals: presence of equations, dates, tables, code blocks — usable for any subject
- Subject-neutral prompts: "preserve all equations, symbols, units, and numbers exactly"

## Forbidden

- Keywords, regexes, thresholds, templates, or branches tied to a subject or domain (quantum, wireless, decision trees, biology, finance, any field)
- Classifying or choosing a strategy based on what a document is **about**
- Special handling for specific PDFs, filenames, titles, authors, or distinctive phrases
- Domain-specific glossaries, symbol dictionaries, formula repairs, or acronym expansions
- Prompts or examples written around a particular subject
- Fixing one sample PDF by encoding its content

Subjects may appear **only** in `tests/` fixtures and evaluation data, clearly labeled.

## Working rules

- Fix problems at the shared pipeline level (extraction, IR, heading detection, chunking, validation) or at the whole-type strategy level. Never patch for one sample PDF.
- When a sample PDF fails, find the **generic structural cause**. If none can be found, say so explicitly instead of adding a special case.
- Before writing any rule or heuristic, state which **document type** or **structure signal** it relies on.

## Automated enforcement

- `tests/test_subject_guard.py` — scans all production source for forbidden terms
- `tests/test_subject_invariance.py` — asserts identical classification/strategy across subjects
- `tests/subject_deny_list.py` — the maintained deny-list; extend it when needed

See `docs/design-principles.md` for the full rationale and examples.
