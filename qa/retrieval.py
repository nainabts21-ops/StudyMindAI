import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from state.document_state import DOCUMENT_DATA

def retrieve_relevant_chunk(query, chunks, top_k=None):
    """
    TF-IDF retrieval with relative relevance threshold.

    Instead of a fixed 0.15 score cut-off (which behaves differently
    across dense textbooks vs sparse slide decks), we:
      1. Score all chunks against the query.
      2. Keep the top-k candidates.
      3. Discard chunks whose score is < 20% of the best score in the
         candidate set — i.e. clearly irrelevant relative to the best match.
      4. If *all* top-k scores are very low in absolute terms (<0.05), we
         tell the caller there is insufficient source material.

    Also boosts chunks whose heading overlaps with query terms (exact
    multi-word phrase match gets +0.10 additive boost).
    """
    if not chunks:
        return ""

    top_k = top_k or min(4, len(chunks))

    if len(chunks) <= top_k:
        return "\n\n".join(chunks)

    vectorizer = DOCUMENT_DATA.get("vectorizer")
    tfidf_matrix = DOCUMENT_DATA.get("tfidf_matrix")

    if vectorizer is None or tfidf_matrix is None:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )
        tfidf_matrix = vectorizer.fit_transform(chunks)
        DOCUMENT_DATA["vectorizer"] = vectorizer
        DOCUMENT_DATA["tfidf_matrix"] = tfidf_matrix

    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, tfidf_matrix)[0]

    # ── Heading-overlap boost ──────────────────────────────────────────
    query_lower = query.lower()
    query_words = set(re.findall(r'[a-z]{3,}', query_lower))
    boosted = similarities.copy()
    for idx, chunk in enumerate(chunks):
        first_line = chunk.split("\n", 1)[0].lower()
        heading_words = set(re.findall(r'[a-z]{3,}', first_line))
        overlap = len(query_words & heading_words)
        if overlap >= 2:
            boosted[idx] += 0.10
        elif overlap == 1 and len(query_words) <= 4:
            boosted[idx] += 0.05

    top_indices = boosted.argsort()[-top_k:][::-1]
    best_score = boosted[top_indices[0]]

    # ── Absolute floor — if best match is near zero, context is absent ─
    ABSOLUTE_FLOOR = 0.05
    if best_score < ABSOLUTE_FLOOR:
        return ""          # caller will detect empty context and say so

    # ── Relative threshold — discard chunks far below the best match ───
    RELATIVE_RATIO = 0.20
    retrieved = []
    for i in top_indices:
        if boosted[i] >= best_score * RELATIVE_RATIO:
            retrieved.append(chunks[i])

    # Always return at least one chunk (the best one)
    if not retrieved:
        retrieved.append(chunks[top_indices[0]])

    return "\n\n".join(retrieved)

def try_list_answer(context):
    lines = []

    for line in context.split("\n"):
        line = line.strip()

        if (
            line.startswith(("-", "•"))
            or re.match(r"^\d+[\).]", line)
        ):
            lines.append(line)

    if len(lines) >= 2:
        return "**Answer (Extracted List):**\n\n" + "\n".join(lines[:15])

    return None


# =====================================
# GENERATE ANSWER
# =====================================

# ── Intent detection patterns (deterministic, no model needed) ───────────────
