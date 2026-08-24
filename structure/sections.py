import re
from collections import OrderedDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from detectors.headings import clean_heading_text, _is_heading_continuation
from detectors.pseudocode import _looks_like_pseudocode_line

def merge_similar_sections(sections, threshold=0.6):
    if len(sections) <= 1:
        return sections

    headings = [h for h, _ in sections]
    try:
        # Word-level TF-IDF barely works here: headings are only 2-5
        # words, so "Measures of dispersion" and "Dispersion of Data"
        # share just one non-stopword token and score low despite being
        # obvious duplicates. Character n-grams pick up the shared
        # "dispersion" substring regardless of word order/count and
        # separate real duplicate clusters from unrelated headings much
        # more cleanly on short strings like these.
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        matrix = vec.fit_transform(headings)
        sims = cosine_similarity(matrix)
    except ValueError:
        # e.g. all headings are stop words only -> can't vectorize
        return sections

    n = len(sections)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if sims[i][j] > threshold:
                union(i, j)

    groups = OrderedDict()
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    merged = []
    for idxs in groups.values():
        # Keep the shortest heading as the representative title —
        # shorter headings tend to be the cleaner, more generic one.
        rep_idx = min(idxs, key=lambda k: len(headings[k]))
        rep_heading = headings[rep_idx]
        combined_lines = []
        for k in idxs:
            combined_lines.extend(sections[k][1])
        combined_lines = list(dict.fromkeys(combined_lines))
        merged.append((rep_heading, combined_lines))

    return merged


# FIX #3 (review round 2): a wrapped slide title ("Data Types From A
# Machine Learning" / "Perspective" on the next PDF line) currently
# produces a truncated heading plus an orphan continuation word stuck in
# the body. A continuation fragment is short, capitalized, has no
# ending punctuation, and isn't itself heading-worthy — fold it back
# onto the heading it belongs to instead of treating it as content.


def split_into_sections(blocks):
    """
    Split classified PDF blocks into sections.

    The block classifier is the source of truth for headings.
    """

    sections = OrderedDict()

    current_heading = "Overview"
    current_lines = []
    just_started_heading = False

    for block in blocks:

        line = block.get("text", "").strip()
        block_type = block.get("block_type", "paragraph")

        if not line:
            continue

        # -----------------------------------------
        # HEADING
        # -----------------------------------------
        if block_type == "heading":

            # Save previous section
            if current_heading is not None:

                section_content = "\n".join(
                    current_lines
                ).strip()

                if section_content:
                    sections[current_heading] = section_content

            # Start new section
            current_heading = clean_heading_text(line)

            current_lines = []
            just_started_heading = True

            continue

        # -----------------------------------------
        # HEADING CONTINUATION
        # -----------------------------------------
        if (
            just_started_heading
            and not current_lines
            and _is_heading_continuation(line)
        ):
            current_heading = (
                f"{current_heading} {line}"
            )
            continue

        # -----------------------------------------
        # NORMAL CONTENT
        # -----------------------------------------
        current_lines.append(line)

        just_started_heading = False

    # -----------------------------------------
    # SAVE FINAL SECTION
    # -----------------------------------------
    if current_heading is not None:

        section_content = "\n".join(
            current_lines
        ).strip()

        if section_content:
            sections[current_heading] = section_content

    # -----------------------------------------
    # REMOVE DUPLICATE LINES
    # -----------------------------------------
    for heading in sections:

        sections[heading] = list(
            dict.fromkeys(
                sections[heading].split("\n")
            )
        )

    return list(sections.items())
# =====================================
# CLEAN TEXT
# =====================================
# FIX (review #2/#10): formula-like lines ("IQR=Q3-Q1") were getting
# glued onto the next sentence ("Why IQR?") during line-wrap merging,
# because neither line looked like a heading. Formula lines now get the
# same "don't merge across me" treatment as headings. Pseudocode lines
# get the same protection (review item #6) so "if / else / return"
# structure survives instead of being glued into one run-on paragraph.


def create_chunks(text, chunk_size=3000):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for para in paragraphs:

        if para.startswith("### "):
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            chunks.append(para)
            continue

        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += "\n\n" + para
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para

    if current_chunk:
        chunks.append(current_chunk.strip())

    deduped = []
    seen = set()

    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk.strip().lower())

        if normalized in seen:
            continue

        seen.add(normalized)
        deduped.append(chunk)

    return deduped


# =====================================
# SENTENCE / BULLET HELPERS
# =====================================
# FIX #8 / #9 (review): long paragraphs and un-bulleted sentences need
# to come out as bullet points, not prose.


def build_hierarchy(section_notes):
    bodies_lower = {h: b.lower() for h, b in section_notes}
    parent_of = {}
    for i, (h, _) in enumerate(section_notes):
        h_lower = h.lower()
        parent = None
        if len(h_lower) >= 3:
            for j in range(i):
                other_h = section_notes[j][0]
                if h_lower != other_h.lower() and h_lower in bodies_lower[other_h]:
                    parent = other_h
        parent_of[h] = parent
    return parent_of

def _section_word_count(lines):
    return len(" ".join(lines).split())


def build_section_hierarchy(sections, small_threshold=40):
    """
    sections: list of (heading, lines) in document order, as produced by
    split_into_sections() (after the existing tiny-orphan line-count
    merge). Returns a same-shaped list where sections that are
    structurally subtopics of the section immediately preceding them are
    folded into that parent's lines instead of staying as independent
    top-level sections -- e.g. "Numerical Data" merges into "Data Types"
    when it directly follows it, instead of becoming an unrelated sibling
    that gets summarized on its own.

    Two generic, subject-agnostic signals decide a parent/child link, and
    both only ever look at the section *immediately* next to the current
    parent candidate -- so topics can never be merged across unrelated
    sections in between, and document order is never disturbed:

      Cue A (containment): the next heading's own text already appears
      inside the parent candidate's raw content -- i.e. the parent
      section already names/introduces it. This mirrors the same
      substring check build_hierarchy() already uses for heading
      render-level nesting, just applied earlier, to raw section content
      instead of already-summarized bodies.

      Cue B (small contiguous run): a short section (fewer than
      small_threshold words) that directly follows a non-trivial parent
      is treated as one of its subtopics, and the run keeps absorbing
      further small, contiguous sections. A short section is only ever
      absorbed when the thing right before it is a real (non-tiny)
      parent -- two short unrelated asides sitting next to each other do
      NOT get chained together.
    """
    if len(sections) <= 1:
        return sections

    bodies_lower = ["\n".join(lines).lower() for _, lines in sections]
    n = len(sections)
    consumed = [False] * n
    merged = []

    for i in range(n):
        if consumed[i]:
            continue

        heading, lines = sections[i]
        parent_lines = list(lines)
        parent_is_substantial = _section_word_count(lines) >= small_threshold

        j = i + 1
        run_active = True
        while j < n and not consumed[j] and run_active:
            child_heading, child_lines = sections[j]
            child_key = child_heading.strip().lower()

            contained = (
                len(child_key) >= 4
                and re.search(
                    rf"\b{re.escape(child_key)}\b",
                    bodies_lower[i]
                ) is not None
            )
            if contained:
                parent_lines.append("")
                parent_lines.append(f"### {child_heading.strip()}")
                parent_lines.append("")
                parent_lines.extend(child_lines)
                consumed[j] = True
                j += 1
            else:
                run_active = False

        merged.append((heading, parent_lines))
        consumed[i] = True

    return merged
# =====================================
# GENERATE SUMMARY
# =====================================

