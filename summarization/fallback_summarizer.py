import logging
from models.model_loader import _load_distilbart
from summarization.sentence_utils import rank_sentences_tfidf, has_repetition

def summarize_chunk(chunk):
    """
    DistilBART fallback summarizer.
    Only called when generate_topic_explanation fails for a section.
    Relaxed output limits — no artificial 180-word cap.
    """
    word_count = len(chunk.split())
    if word_count < 30:
        return chunk

    ranked_sentences = rank_sentences_tfidf(chunk, keep_ratio=0.85)
    ranked_chunk = (
        ". ".join(ranked_sentences)
        if isinstance(ranked_sentences, list)
        else ranked_sentences
    )
    ranked_word_count = len(ranked_chunk.split())
    if ranked_word_count < 15:
        return ranked_chunk

    max_len = max(80, min(512, int(ranked_word_count * 0.85)))
    min_len = max(30, int(max_len * 0.4))

    try:
        bart = _load_distilbart()
        result = bart(
            ranked_chunk,
            max_length=max_len,
            min_length=min_len,
            truncation=True,
            do_sample=False,
        )
        out = result[0]["summary_text"]
        if has_repetition(out):
            return ranked_chunk
        return out
    except Exception:
        logging.exception("DistilBART summarize_chunk failed")
        return ranked_chunk


