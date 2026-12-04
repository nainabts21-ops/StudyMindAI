"""
QA helper tests.
Synthetic fixtures only. Subject-neutral, structure-based.
No live model calls. Prints context passed to QA model for inspection.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from qa.qa_helpers import (
    extract_focus_term, build_qa_context,
    build_fallback_answer, _definition_score, _sibling_penalty,
)


# ---------------------------------------------------------------------------
# Fixture texts - synthetic, no domain-specific vocabulary
# ---------------------------------------------------------------------------

DOC_WITH_DEFINITION = """
## Coherence Window

Coherence Window is the duration over which the channel's response remains stable.
It is inversely proportional to spread rate.
Significance: determines how long state information is valid.

## Response Window

Response Window is a different parameter.
It describes the range of values that experience similar correlation.
Higher spread means smaller response window.

## Overlap Parameter

Overlap Parameter measures the degree of overlap between adjacent intervals.
"""

DOC_WRAPPED = """
The coherence interval represents the time over which the channel
impulse response remains approximately constant and unchanged.
"""

DOC_UNRELATED = """
## Transmission Power

The transmit power is set to 10 W.
Antenna gain is 20 dB.
Path loss is 100 dB.
"""


# ---------------------------------------------------------------------------
# 1. Explicit definition + sibling terms: correct passage ranked first
# ---------------------------------------------------------------------------

class TestDefinitionRanking:
    def test_definition_passage_ranked_first(self):
        chunks = [
            "Response Window is a different parameter. It describes the range of values.",
            "Coherence Window is the duration over which the channel's response remains stable. It is inversely proportional to spread rate.",
            "Overlap Parameter measures the degree of overlap between adjacent intervals.",
        ]
        focus = "Coherence Window"
        context = build_qa_context(chunks, focus)
        print(f"\n[Test 1] Context:\n{context}\n")
        # The definition of Coherence Window must appear in context
        assert "Coherence Window is the duration" in context

    def test_sibling_passage_excluded_or_ranked_lower(self):
        chunks = [
            "Response Window is a different parameter. It describes the range of values.",
            "Coherence Window is the duration over which the channel's response remains stable.",
        ]
        focus = "Coherence Window"
        context = build_qa_context(chunks, focus)
        # The definition chunk must score higher than the sibling
        defn_score = _definition_score(chunks[1], focus)
        sibling_score = _definition_score(chunks[0], focus)
        assert defn_score > sibling_score, (
            f"Definition score {defn_score} should exceed sibling {sibling_score}"
        )

    def test_sibling_penalty_applied(self):
        # Text about Response Window (sibling of Coherence Window)
        text = "Response Window determines how long the channel Window remains valid."
        penalty = _sibling_penalty(text, "Coherence Window")
        # Shares "Window" with the focus — should get a non-zero penalty
        assert penalty > 0.0, "Sibling sharing one word should get a penalty"


# ---------------------------------------------------------------------------
# 2. Definition split across two wrapped blocks → one complete sentence
# ---------------------------------------------------------------------------

class TestWrappedDefinition:
    def test_wrapped_definition_joined_in_context(self):
        # Simulate two wrapped lines that form one sentence
        chunks = [
            "The coherence interval represents the time over which the channel\nimpulse response remains approximately constant and unchanged.",
        ]
        focus = "coherence interval"
        context = build_qa_context(chunks, focus)
        print(f"\n[Test 2] Context:\n{context}\n")
        # Both parts of the wrapped sentence should be in the context
        assert "coherence interval" in context.lower()
        assert "approximately constant" in context


# ---------------------------------------------------------------------------
# 3. No relevant content → fallback with no unrelated fragments
# ---------------------------------------------------------------------------

class TestFallbackNoContent:
    def test_no_relevant_content_returns_fallback(self):
        chunks = [
            "The transmit power is set to 10 W. Antenna gain is 20 dB.",
            "Path loss is 100 dB. Link budget calculation is straightforward.",
        ]
        focus = "coherence interval"
        context = build_qa_context(chunks, focus)
        print(f"\n[Test 3] Context:\n{context}\n")
        # Focus term not in either chunk → context should be minimal/raw best
        # The fallback should not include "10 W" and "coherence" in the same answer
        fallback = build_fallback_answer(context, focus)
        # Fallback must only use complete sentences
        for line in fallback.splitlines():
            line = line.strip()
            if not line:
                continue
            # Every non-empty line must end with terminal punctuation
            # OR contain the focus term (possibly incomplete definition fragment)
            ends_with_punct = line[-1] in ".!?:"
            has_focus = focus.lower() in line.lower()
            assert ends_with_punct or has_focus, (
                f"Fallback contains incomplete fragment: {line!r}"
            )

    def test_fallback_no_unrelated_fragments(self):
        chunks = ["The transmit power is set to 10 W. Antenna gain is 20 dB."]
        fallback = build_fallback_answer(chunks[0], "coherence interval")
        print(f"\n[Test 3b] Fallback:\n{fallback}\n")
        # Fallback may return the best available complete sentences,
        # but must not mix in cut-off text
        lines = [l for l in fallback.splitlines() if l.strip()]
        for line in lines:
            stripped = line.strip()
            assert len(stripped) >= 5, f"Too-short fragment: {stripped!r}"


# ---------------------------------------------------------------------------
# 4. Non-definition question: no regression
# ---------------------------------------------------------------------------

class TestNonDefinitionNoRegression:
    def test_how_question_not_distorted(self):
        focus = extract_focus_term("How does path loss affect signal strength?")
        # "How" questions may or may not extract a focus term — that's fine
        # The key is that definition boosting doesn't corrupt a "how" answer
        chunks = [
            "Path loss reduces signal strength with distance. It follows a log formula.",
            "The signal strength decreases as distance squared in free space.",
        ]
        context = build_qa_context(chunks, focus)
        print(f"\n[Test 4] How-question context:\n{context}\n")
        # Context must contain relevant content and not be empty
        assert "path loss" in context.lower() or "signal" in context.lower()

    def test_why_question_no_definition_injection(self):
        focus = extract_focus_term("Why is coherence time important?")
        # "Why" questions should still get relevant context
        chunks = [
            "Coherence time is important because it limits the validity of channel estimates.",
            "Delay spread causes inter-symbol interference in wideband systems.",
        ]
        context = build_qa_context(chunks, focus)
        print(f"\n[Test 4b] Why-question context:\n{context}\n")
        assert context  # must not be empty


# ---------------------------------------------------------------------------
# 5. Multi-word term and acronym match as whole phrases
# ---------------------------------------------------------------------------

class TestMultiWordAndAcronym:
    def test_multiword_term_matched_whole(self):
        focus = extract_focus_term("What is Coherence Bandwidth?")
        assert focus is not None
        assert focus.lower() == "coherence bandwidth", f"Got: {focus!r}"

    def test_acronym_term_matched(self):
        focus = extract_focus_term("What is SNR?")
        assert focus is not None
        assert "snr" in focus.lower(), f"Got: {focus!r}"

    def test_multiword_definition_scores_higher_than_partial(self):
        full_def = "Coherence Bandwidth is the range of frequencies over which the channel is flat."
        partial_match = "Bandwidth requirements vary by application."
        focus = "Coherence Bandwidth"
        score_full = _definition_score(full_def, focus)
        score_partial = _definition_score(partial_match, focus)
        print(f"\n[Test 5] full={score_full:.2f} partial={score_partial:.2f}\n")
        assert score_full > score_partial
