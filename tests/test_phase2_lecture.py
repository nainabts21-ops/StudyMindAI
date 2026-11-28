"""
Phase 2 tests - lecture/notes output fixes.
Subject-neutral, structure-based only.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest


# ---------------------------------------------------------------------------
# 1. Revision section: no fragment pairs, no body duplicates
# ---------------------------------------------------------------------------

class TestRevisionSection:
    def test_no_fragment_pairs(self):
        """A 'fragment: sentence' pair must not appear in key points."""
        from summarization.topic_explainer import generate_topic_explanation
        lines = [
            "A system is defined as a set of interacting components.",
            "These components exchange information through defined interfaces.",
            "The boundary separates the system from its environment.",
            "Internal state: the current configuration of all components.",
            "Output: the response produced by the system given an input.",
            "Transfer function: maps inputs to outputs via internal state.",
        ]
        result = generate_topic_explanation(
            "System Definition", lines, show_per_section_revision=True
        )
        # Fragment pattern: short text then colon then sentence
        fragment_pairs = re.findall(r'- [^:]{1,20}:[^.]{10,}\.', result)
        assert not fragment_pairs, f"Fragment pairs found: {fragment_pairs}"

    def test_no_body_duplicate_in_revision(self):
        """A sentence already in the body must not reappear in Key Points."""
        from summarization.topic_explainer import generate_topic_explanation
        sentinel = "A system is defined as a set of interacting components"
        lines = [sentinel + "."] + [
            "These components exchange information through defined interfaces.",
            "The boundary separates the system from its environment.",
            "Internal state determines the behaviour of the system at any time.",
            "Transfer functions map inputs to outputs via internal state changes.",
            "Stability is a key property of well-designed systems.",
        ]
        result = generate_topic_explanation(
            "System Definition", lines, show_per_section_revision=True
        )
        # Count occurrences of the sentinel
        count = result.lower().count(sentinel.lower()[:40])
        assert count <= 1, f"Sentinel sentence appears {count} times"


# ---------------------------------------------------------------------------
# 2. Syllabus-like lines get no Definition/Explanation label
# ---------------------------------------------------------------------------

class TestSyllabusLabels:
    def test_syllabus_no_definition_label(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = [
            "Unit 1: Introduction to the subject",
            "CO1: Students will understand the foundations",
            "Unit 2: Core concepts and methods",
            "CO2: Students will apply the methods",
            "Module 3: Advanced applications",
        ]
        result = generate_topic_explanation("Course Outline", lines)
        assert "**Definition**" not in result, "Syllabus should not get Definition label"
        assert "**Explanation**" not in result, "Syllabus should not get Explanation label"


# ---------------------------------------------------------------------------
# 3. Image block becomes a placeholder with page number
# ---------------------------------------------------------------------------

class TestImagePlaceholder:
    def test_image_produces_placeholder(self):
        from summarization.renderer import render_image_placeholder, UncertaintyLog
        result = render_image_placeholder(page=5, caption="Block diagram")
        assert "page 5" in result.lower() or "5" in result
        assert "Figure" in result or "diagram" in result or "5" in result

    def test_image_no_caption_still_has_page(self):
        from summarization.renderer import render_image_placeholder, UncertaintyLog
        result = render_image_placeholder(page=3, caption=None)
        assert "3" in result


# ---------------------------------------------------------------------------
# 4. Math-italic letters normalise inside equation bundle
# ---------------------------------------------------------------------------

class TestMathNormInEquation:
    def test_math_italic_in_formula_block(self):
        from summarization.topic_explainer import _format_formula_block
        # U+1D44E = math italic small a (requires \U 8-digit escape)
        formula = "\U0001D44E = \U0001D465 + \U0001D466"  # a = x + y in math italic
        result = _format_formula_block(formula, [])
        # Should contain plain ASCII letters, not the math-italic codepoints
        assert "\U0001D44E" not in result, "Math italic 'a' should be normalised"


# ---------------------------------------------------------------------------
# 5. Lead-in stays attached to its equation
# ---------------------------------------------------------------------------

class TestLeadInAttachment:
    def test_lead_in_prose_stays_with_equation(self):
        from summarization.renderer import render_section_blocks, UncertaintyLog
        lines = [
            "The relationship is given by",
            "F = m * a",
        ]
        btypes = ["paragraph", "formula"]
        pages = [1, 1]
        ulog = UncertaintyLog()
        structured, prose = render_section_blocks(lines, btypes, pages, ulog)
        # The lead-in sentence must end up bundled with the formula render,
        # not left as a separate prose line.
        combined = " ".join(structured)
        assert "given by" in combined, (
            f"Lead-in should be in structured bundle. structured={structured}, prose={prose}"
        )


# ---------------------------------------------------------------------------
# 6. No generic note when uncertainty log is empty
# ---------------------------------------------------------------------------

class TestNoGenericNote:
    def test_empty_log_produces_no_note(self):
        from summarization.renderer import UncertaintyLog
        ulog = UncertaintyLog()
        assert ulog.render() == "", "Empty log should produce no output"

    def test_named_list_when_log_has_items(self):
        from summarization.renderer import UncertaintyLog
        ulog = UncertaintyLog()
        ulog.add(page=2, block_type="equation", raw_snippet="x = y + z")
        result = ulog.render()
        assert "page 2" in result.lower() or "2" in result
        assert "equation" in result.lower()
        assert "x = y + z" in result
