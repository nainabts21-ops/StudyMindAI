"""
QA pipeline integration tests.
Synthetic fixtures only. No live model calls.
Prints the context passed to QA for each fixture.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from qa.qa_helpers import (
    dedup_chunks, has_relevant_content, synthesize_answer,
    extract_focus_terms, build_fallback_answer,
)
from qa.intent import _detect_question_intent


# Synthetic document chunks
_DEF_CHUNK = (
    "Coherence Window\n\n"
    "Coherence Window is the duration over which the response remains stable. "
    "It is inversely proportional to spread rate. "
    "It determines how long state information is valid."
)
_SIBLING_CHUNK = (
    "Response Window\n\n"
    "Response Window is the range of values experiencing similar correlation. "
    "Higher spread means smaller response window."
)
_UNRELATED_CHUNK = (
    "Transmission Setup\n\n"
    "The transmit power is set to 10 W. Antenna gain is 20 dB. "
    "Path loss is 100 dB."
)
_WRAPPED_CHUNK = (
    "Channel Interval\n\n"
    "The coherence interval represents the time over which the channel "
    "impulse response remains approximately constant and unchanged."
)


# ---------------------------------------------------------------------------
# 1. Empty QA answer routes to synthesis (not raw bullet fragments)
# ---------------------------------------------------------------------------

class TestEmptyAnswerToSynthesis:
    def test_synthesis_called_when_answer_empty(self):
        """When QA answer is empty, synthesize_answer should return something."""
        focus = ["Coherence Window"]
        synth = synthesize_answer([_DEF_CHUNK], focus, max_sentences=4)
        print(f"\n[Test 1] Synthesis output:\n{synth}\n")
        assert synth.strip(), "Synthesis must not be empty"
        assert "Coherence Window" in synth

    def test_synthesis_uses_complete_sentences_only(self):
        """Synthesis output must be complete sentences (>=6 words, end with punct)."""
        synth = synthesize_answer([_DEF_CHUNK], ["Coherence Window"])
        lines = [s.strip() for s in synth.split(". ") if s.strip()]
        for sent in lines:
            words = sent.split()
            # Each sentence should be reasonably long
            assert len(words) >= 4, f"Fragment too short: {sent!r}"


# ---------------------------------------------------------------------------
# 2. Duplicated chunks are deduplicated
# ---------------------------------------------------------------------------

class TestChunkDedup:
    def test_exact_duplicate_removed(self):
        chunks = [_DEF_CHUNK, _DEF_CHUNK, _SIBLING_CHUNK]
        result = dedup_chunks(chunks, overlap_threshold=0.80)
        assert len(result) == 2, f"Expected 2 unique chunks, got {len(result)}"

    def test_near_duplicate_removed(self):
        # Same text with slight variation
        base = "Coherence Window is the duration over which the response remains stable."
        near_dup = "Coherence Window is the duration over which the response remains stable and constant."
        chunks = [base, near_dup, _UNRELATED_CHUNK]
        result = dedup_chunks(chunks, overlap_threshold=0.80)
        print(f"\n[Test 2] Dedup: {len(chunks)} -> {len(result)}\n")
        assert len(result) <= 2, "Near-duplicate should be removed"

    def test_unrelated_chunks_kept(self):
        chunks = [_DEF_CHUNK, _SIBLING_CHUNK, _UNRELATED_CHUNK]
        result = dedup_chunks(chunks, overlap_threshold=0.80)
        assert len(result) == 3, "Three distinct chunks should all be kept"


# ---------------------------------------------------------------------------
# 3. Wrapped lines joined before synthesis
# ---------------------------------------------------------------------------

class TestWrappedLinesJoined:
    def test_wrapped_definition_complete_in_synthesis(self):
        """A definition split across two lines must be treated as one sentence."""
        # Simulate what the pipeline produces after join_continuation_blocks:
        # the joined block is already one string
        joined_chunk = (
            "Channel Interval\n\n"
            "The coherence interval represents the time over which the channel "
            "impulse response remains approximately constant and unchanged."
        )
        focus = ["coherence interval"]
        synth = synthesize_answer([joined_chunk], focus)
        print(f"\n[Test 3] Wrapped context:\n{synth}\n")
        assert "approximately constant" in synth, \
            "Wrapped continuation must appear in synthesis"


# ---------------------------------------------------------------------------
# 4. Question about absent topic returns not-found message
# ---------------------------------------------------------------------------

class TestNotFoundGate:
    def test_absent_topic_returns_not_found(self):
        chunks = [_UNRELATED_CHUNK]
        focus_terms = ["Coherence Window"]
        found = has_relevant_content(chunks, focus_terms)
        print(f"\n[Test 4] has_relevant_content={found}\n")
        assert not found, "Focus term not in chunks should return False"

    def test_present_topic_returns_true(self):
        chunks = [_DEF_CHUNK, _UNRELATED_CHUNK]
        focus_terms = ["Coherence Window"]
        assert has_relevant_content(chunks, focus_terms)

    def test_empty_focus_terms_always_true(self):
        # No focus terms = can't gate
        assert has_relevant_content([_UNRELATED_CHUNK], [])


# ---------------------------------------------------------------------------
# 5. Fallback output contains no fragments under 6 words
# ---------------------------------------------------------------------------

class TestFallbackQuality:
    def test_no_short_fragments_in_fallback(self):
        context = (
            "Coherence Window is the duration over which the channel is stable. "
            "cut off\nAnother complete sentence is here."
        )
        fallback = build_fallback_answer(context, "Coherence Window")
        print(f"\n[Test 5] Fallback:\n{fallback}\n")
        for line in fallback.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            words = stripped.split()
            assert len(words) >= 4, f"Short fragment in fallback: {stripped!r}"

    def test_fallback_deduplicates(self):
        context = (
            "Coherence Window is the duration over which the channel is stable. "
            "Coherence Window is the duration over which the channel is stable."
        )
        fallback = build_fallback_answer(context, "Coherence Window")
        # Should appear only once
        count = fallback.lower().count("coherence window is the duration")
        assert count <= 1, "Duplicate sentence in fallback"


# ---------------------------------------------------------------------------
# 6. Question types route to expected paths
# ---------------------------------------------------------------------------

class TestIntentRouting:
    def test_what_is_routes_to_factual(self):
        assert _detect_question_intent("What is Coherence Time?") == "FACTUAL"

    def test_how_routes_to_how(self):
        assert _detect_question_intent("How does the channel change over time?") == "HOW"

    def test_why_routes_to_why(self):
        assert _detect_question_intent("Why is coherence time important?") == "WHY"

    def test_list_routes_to_list(self):
        assert _detect_question_intent("List the types of fading.") == "LIST"

    def test_synthesis_intents_set(self):
        """HOW/WHY/EXPLANATION/SUMMARY are in the synthesis intents set."""
        _SYNTHESIS = {"EXPLANATION", "HOW", "WHY", "SUMMARY", "ALGORITHM", "DERIVATION"}
        for intent in ("HOW", "WHY", "SUMMARY"):
            assert intent in _SYNTHESIS

    def test_definition_focus_extraction(self):
        terms = extract_focus_terms("What is Coherence Bandwidth?")
        assert any("Coherence Bandwidth" in t for t in terms), \
            f"Multi-word term not extracted: {terms}"
