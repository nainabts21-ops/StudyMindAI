import re
import logging
import models.model_loader as _ml
from models.model_loader import load_models
from state.document_state import DOCUMENT_DATA
from detectors.formulas import is_formula, formula_is_reliable
from summarization.sentence_utils import split_sentences, _is_study_sentence
from summarization.sentence_classify import _classify_sentence
from summarization.topic_explainer import _format_formula_block
from revision.revision import generate_quick_revision
from qa.intent import _detect_question_intent, _LIST_INTENT_RE
from qa.retrieval import retrieve_relevant_chunk, try_list_answer
from qa.qa_helpers import (
    extract_focus_term, build_qa_context, build_fallback_answer,
    extract_focus_terms, dedup_chunks, has_relevant_content,
    synthesize_answer, log_qa_debug, QA_DEBUG,
)

def _build_explanation_from_context(context, intent):
    """
    Construct a connected explanation from retrieved source sentences.
    Uses structured classification to order:
        definitions → how/why → examples → key points.
    Preserves source order within each group so the flow feels natural.
    Does NOT invent facts; only uses sentences present in context.
    """
    sentences = [s.strip() for s in split_sentences(context)
                 if _is_study_sentence(s.strip())]
    if not sentences:
        return None

    total = len(sentences)
    # Classify each sentence; keep source index for ordering
    buckets = {"definition": [], "how_it_works": [], "importance": [],
               "example": [], "general": []}
    for i, s in enumerate(sentences):
        label = _classify_sentence(s, position=i, total=total)
        if label != "formula":
            buckets.get(label, buckets["general"]).append((i, s))

    def _fmt(bucket_items, limit=4):
        """Format bucket items in source order as prose paragraph."""
        if not bucket_items:
            return ""
        # sort by source position to preserve original order
        items = sorted(bucket_items, key=lambda x: x[0])[:limit]
        sents = []
        seen = set()
        for _, s in items:
            key = re.sub(r'\s+', ' ', s[:60].lower())
            if key not in seen:
                seen.add(key)
                if s[-1] not in ".?!":
                    s = s + "."
                sents.append(s)
        return " ".join(sents) if sents else ""

    parts = []

    # Definition block — always first
    def_text = _fmt(buckets["definition"], 3)
    if def_text:
        parts.append(def_text)

    # How-it-works / mechanism
    how_text = _fmt(buckets["how_it_works"], 3)
    if how_text and intent in ("EXPLANATION", "HOW", "WHY", "GENERAL"):
        parts.append(how_text)

    # Importance / significance — include for WHY and EXPLANATION
    imp_text = _fmt(buckets["importance"], 2)
    if imp_text and intent in ("WHY", "EXPLANATION"):
        parts.append(imp_text)

    # General context — always include when short
    gen_text = _fmt(buckets["general"], 3)
    if gen_text and not parts:
        parts.append(gen_text)
    elif gen_text and intent in ("EXPLANATION", "GENERAL"):
        parts.append(gen_text)

    # Example — last
    ex_text = _fmt(buckets["example"], 2)
    if ex_text:
        parts.append("*Example from the source:* " + ex_text)

    if not parts:
        return None

    return "\n\n".join(parts)


# =====================================
# GENERATE ANSWER
# =====================================

def generate_answer(question, context=None):
    load_models()

    question = question.strip()
    if not question:
        return "Please ask a question."

    question_lower = question.lower()

    # ── Direct formula listing request ───────────────────────────────
    if question_lower.strip() in {
        "formula", "formulas", "important formulas", "important formula",
        "list formulas", "list all formulas", "all formulas",
        "equations", "list equations",
    }:
        formulas = DOCUMENT_DATA.get("formulas", [])
        if not formulas:
            return "No formulas were detected in the provided document."
        formatted = "\n".join(f"- `{f}`" for f in formulas)
        return f"**Formulas found in the document:**\n\n{formatted}"

    # ── Focus terms + retrieval ───────────────────────────────────────
    focus_terms = extract_focus_terms(question)
    focus_term  = focus_terms[0] if focus_terms else None

    if context is None:
        raw_chunks = DOCUMENT_DATA.get("chunks", [])

        # Near-duplicate dedup before ranking
        raw_chunks_deduped = dedup_chunks(raw_chunks, overlap_threshold=0.80)

        # Not-found gate: if no focus term appears in any chunk, say so
        if not has_relevant_content(raw_chunks_deduped, focus_terms):
            return (
                "**I couldn't find this topic in the document.**\n\n"
                "Try asking about a term or concept that appears in the text."
            )

        # Build top-k candidate chunks via TF-IDF
        top_k = min(6, len(raw_chunks_deduped))
        vectorizer  = DOCUMENT_DATA.get("vectorizer")
        tfidf_matrix = DOCUMENT_DATA.get("tfidf_matrix")
        if vectorizer is not None and tfidf_matrix is not None and len(raw_chunks_deduped) > top_k:
            from sklearn.metrics.pairwise import cosine_similarity as _cos
            qv = vectorizer.transform([question])
            sims = _cos(qv, tfidf_matrix)[0]
            # Remap to deduped indices (approximate: use head of sorted list)
            top_idx = sims.argsort()[-top_k:][::-1]
            candidate_chunks = [
                raw_chunks[i] for i in top_idx if i < len(raw_chunks)
            ]
            top_scores = [float(sims[i]) for i in top_idx if i < len(raw_chunks)]
        else:
            candidate_chunks = raw_chunks_deduped[:top_k]
            top_scores = [1.0] * len(candidate_chunks)

        # Dedup the candidates too
        candidate_chunks = dedup_chunks(candidate_chunks)

        context = build_qa_context(candidate_chunks, focus_term)
        log_qa_debug(question,
                     list(zip(top_scores, candidate_chunks)),
                     context, "", 0.0)

    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("RETRIEVED CONTEXT (first 400 chars):", context[:400])
    print("=" * 80 + "\n")

    # ── No context means the document lacks relevant content ──────────
    if not context.strip():
        if not DOCUMENT_DATA.get("chunks"):
            return "The document hasn't been processed yet — please generate study notes first."
        return (
            "**The provided material does not contain enough information "
            "to answer this question.**\n\n"
            "Try rephrasing, or ask about a topic that appears in the document."
        )

    # ── Intent detection ──────────────────────────────────────────────
    intent = _detect_question_intent(question)

    # ── LIST intent — return extracted list items ─────────────────────
    if intent == "LIST" or _LIST_INTENT_RE.search(question):
        list_answer = try_list_answer(context)
        if list_answer:
            return list_answer

    # ── REVISION intent ───────────────────────────────────────────────
    if intent == "REVISION":
        section_notes = [
            (h, "\n".join(ln))
            for h, ln in DOCUMENT_DATA.get("section_lines", [])
        ]
        if section_notes:
            rev = generate_quick_revision(section_notes, DOCUMENT_DATA.get("formulas", []))
            if rev:
                return rev
        # fallback — use context
        explanation = _build_explanation_from_context(context, intent)
        if explanation:
            return f"**Quick Revision Notes:**\n\n{explanation}"

    # ── FORMULA intent ────────────────────────────────────────────────
    if intent == "FORMULA":
        formulas = DOCUMENT_DATA.get("formulas", [])
        # Try to find formulas mentioned in the retrieved context
        context_formulas = [
            l.strip() for l in context.splitlines()
            if is_formula(l.strip()) and formula_is_reliable(l.strip())
        ]
        if context_formulas:
            out = ["**Formula(s) from the source:**\n"]
            for f in context_formulas:
                out.append(f"`{f}`")
                # Look for variable definitions in surrounding context
                fmt = _format_formula_block(f, context.splitlines())
                if "Where:" in fmt or "Variables:" in fmt:
                    out.append(fmt.split("`" + f + "`", 1)[-1].strip())
            return "\n\n".join(out)
        elif formulas:
            # Return all document formulas if question is generic
            formatted = "\n".join(f"- `{f}`" for f in formulas)
            return f"**Formulas found in the document:**\n\n{formatted}"

    # ── EXPLANATION / HOW / WHY / FACTUAL-definition — synthesis path ─
    # For intents where a span answer is unlikely, use synthesis directly.
    _SYNTHESIS_INTENTS = {"EXPLANATION", "HOW", "WHY", "SUMMARY", "ALGORITHM",
                          "DERIVATION"}
    if intent in _SYNTHESIS_INTENTS:
        synth = synthesize_answer(
            [context], focus_terms, max_sentences=6
        )
        if synth:
            header = {
                "EXPLANATION": "**Explanation:**",
                "HOW": "**How it works:**",
                "WHY": "**Why it matters:**",
                "SUMMARY": "**Summary:**",
                "ALGORITHM": "**Steps / Algorithm:**",
                "DERIVATION": "**Derivation:**",
            }.get(intent, "**Answer:**")
            return f"{header}\n\n{synth}"

    # ── COMPARISON intent ─────────────────────────────────────────────
    if intent == "COMPARISON":
        # Try extractive bullets first; fall back to prose explanation
        list_answer = try_list_answer(context)
        if list_answer:
            return list_answer
        explanation = _build_explanation_from_context(context, "GENERAL")
        if explanation:
            return f"**Comparison from the source:**\n\n{explanation}"

    # ── FACTUAL / GENERAL — use RoBERTa SQuAD2 ───────────────────────
    try:
        result = _ml.qa_pipeline(
            question=question,
            context=context,
            handle_impossible_answer=True,
        )
        answer = result["answer"].strip()
        score  = result["score"]

        log_qa_debug(question, [], context, answer, score)

        # Empty answer = abstention (item 4): route to synthesis regardless of score
        if not answer:
            synth = synthesize_answer([context], focus_terms, max_sentences=6)
            if synth:
                return f"**Here is the relevant content:**\n\n{synth}"
            return (
                "**I couldn't find a confident answer to that in the document.**\n\n"
                "Try rephrasing the question."
            )

        if score < 0.30:
            # Low-confidence QA — build a clean fallback from complete sentences
            fallback_text = build_fallback_answer(context, focus_term)
            if fallback_text:
                return (
                    f"**I couldn't extract a precise answer, "
                    f"but here is the relevant content:**\n\n{fallback_text}"
                )
            return (
                "**I couldn't find a confident answer to that in the document.**\n\n"
                "Try rephrasing the question, or asking about a specific "
                "term or section from the text."
            )

        if len(answer.split()) < 3:
            # Very short QA answer — enrich with surrounding context sentence
            start_idx = result.get("start", 0)
            end_idx   = result.get("end", len(context))
            sent_start = max(context.rfind(".", 0, start_idx),
                             context.rfind("\n", 0, start_idx))
            sent_end = context.find(".", end_idx)
            if sent_end == -1:
                sent_end = min(end_idx + 200, len(context))
            snippet = context[sent_start + 1: sent_end + 1].strip()
            return f"**Answer:** {answer}\n\n**Context:**\n{snippet}"

        # Good QA answer — extract supporting sentence
        start_idx = result.get("start", 0)
        end_idx   = result.get("end", len(context))
        sent_start = max(context.rfind(".", 0, start_idx),
                         context.rfind("\n", 0, start_idx))
        sent_end = context.find(".", end_idx)
        if sent_end == -1:
            sent_end = len(context)
        snippet = context[sent_start + 1: sent_end + 1].strip()

        return (
            f"**Answer:** {answer}\n\n"
            f"**Supporting Text:**\n{snippet}"
        )

    except Exception as e:
        logging.exception("QA pipeline failed")
        # Last resort: return the best explanation we can build
        explanation = _build_explanation_from_context(context, "GENERAL")
        if explanation:
            return f"**Relevant content from the document:**\n\n{explanation}"
        return f"Unable to generate an answer: {e}"
