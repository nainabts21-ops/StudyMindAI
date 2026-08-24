from transformers import pipeline
import torch
import logging

summarizer = None
qa_pipeline = None

def load_models():
    """
    Load only the QA model eagerly.
    DistilBART (summarizer) is loaded lazily on first fallback use —
    the primary summarization path no longer uses it.
    """
    global qa_pipeline
    device = 0 if torch.cuda.is_available() else -1

    if qa_pipeline is None:
        qa_pipeline = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2",
            device=device,
            model_kwargs={"use_safetensors": True},
        )


def _load_distilbart():
    """
    Lazily load DistilBART — only called when the primary
    generate_topic_explanation path fails for a section.
    """
    global summarizer
    if summarizer is not None:
        return summarizer
    device = 0 if torch.cuda.is_available() else -1
    DISTILBART_LOCAL = "sshleifer/distilbart-cnn-12-6"
    summarizer = pipeline(
        "summarization",
        model=DISTILBART_LOCAL,
        tokenizer=DISTILBART_LOCAL,
        device=device,
    )
    return summarizer


# =====================================
# EXTRACT TEXT FROM PDF
# =====================================

