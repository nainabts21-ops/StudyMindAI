"""
Phase 2 additional tests - lecture/notes output fixes.
Subject-neutral, structure-based only.
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


# ---------------------------------------------------------------------------
# 1. No sub-label over a list of numbers
# ---------------------------------------------------------------------------

class TestNoSubLabelOverNumbers:
    def test_list_of_numbers_no_algorithm_label(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = ["125", "250", "375", "500", "625", "750"]
        result = generate_topic_explanation("Sample Values", lines)
        assert "**Algorithm**" not in result
        assert "**Algorithm / Pseudocode**" not in result
        assert "**Steps**" not in result

    def test_numbered_list_needs_real_steps(self):
        from summarization.content_guards import label_is_warranted
        # Only 1 numbered line — not enough for Steps
        assert not label_is_warranted("Steps", ["125", "250", "375"])


# ---------------------------------------------------------------------------
# 2. Fragment line is not a heading
# ---------------------------------------------------------------------------

class TestFragmentHeading:
    def test_line_ending_function_word_not_heading(self):
        from detectors.headings import is_heading
        # Ends with function word "the" — a fragment, not a heading
        assert not is_heading("Properties of the")

    def test_line_ending_of_not_heading(self):
        from detectors.headings import is_heading
        assert not is_heading("Analysis of")

    def test_lowercase_start_not_heading(self):
        from detectors.headings import is_heading
        assert not is_heading("continued from previous section")

    def test_normal_heading_still_works(self):
        from detectors.headings import is_heading
        assert is_heading("INTRODUCTION") or is_heading("1. Introduction")


# ---------------------------------------------------------------------------
# 3. Takeaways: no fragments, no overlap with body or revision
# ---------------------------------------------------------------------------

class TestTakeawaysQuality:
    def _make_notes(self, body_text):
        return [(f"Section {i}", body_text) for i in range(5)]

    def test_takeaways_no_fragment_pairs(self):
        from revision.revision import generate_key_takeaways
        # Bodies contain fragment-pair style text
        notes = [
            ("Section A", "Parameter: controls the rate. Time: measured in seconds. Value: set empirically."),
            ("Section B", "The method achieves high accuracy on standard benchmarks."),
            ("Section C", "Results show consistent improvement across all conditions tested."),
            ("Section D", "The approach generalises well to unseen data distributions."),
            ("Section E", "Efficiency is maintained even with large input sizes."),
        ]
        result = generate_key_takeaways(notes)
        if result:
            # Fragment pairs match "short label: sentence" at bullet start
            fragment_pairs = re.findall(r'- [^:]{1,20}:[^.]{10,}\.', result)
            assert not fragment_pairs, f"Fragment pairs in takeaways: {fragment_pairs}"

    def test_takeaways_cap_at_8(self):
        from revision.revision import generate_key_takeaways
        # Provide many sections each with a good sentence
        notes = [
            (f"Topic {i}",
             f"This concept{i} is fundamental to understanding the broader framework of the subject.")
            for i in range(12)
        ]
        result = generate_key_takeaways(notes)
        if result:
            bullets = [l for l in result.splitlines() if l.strip().startswith("- ")]
            assert len(bullets) <= 8, f"Too many takeaways: {len(bullets)}"

    def test_takeaways_skip_if_fewer_than_3(self):
        from revision.revision import generate_key_takeaways
        # Only 2 sections with valid sentences — should return empty
        notes = [
            ("A", "Fragment: not a sentence."),
            ("B", "Another: fragment here."),
        ]
        result = generate_key_takeaways(notes)
        assert result == "", f"Expected empty takeaways, got: {result!r}"


# ---------------------------------------------------------------------------
# 4. Lead-in without equation gets placeholder
# ---------------------------------------------------------------------------

class TestLeadInPlaceholder:
    def test_lead_in_no_equation_produces_placeholder(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = [
            "The relationship is given by",
            "Some prose that is not an equation.",
            "Further prose to give the section enough content.",
            "Additional content to reach the minimum sentence count.",
        ]
        result = generate_topic_explanation("Relationship", lines)
        # Should contain a placeholder since lead-in has no equation following
        assert "not extracted" in result or "source document" in result or "equation" in result.lower()


# ---------------------------------------------------------------------------
# 5. Empty heading gets placeholder (image/diagram notice)
# ---------------------------------------------------------------------------

class TestEmptyHeadingPlaceholder:
    def test_image_block_produces_placeholder(self):
        from summarization.renderer import render_image_placeholder
        result = render_image_placeholder(page=7, caption=None)
        assert "7" in result
        assert result.strip() != ""


# ---------------------------------------------------------------------------
# 6. Validator lists named items, not generic message
# ---------------------------------------------------------------------------

class TestValidatorNamedItems:
    def test_warning_note_names_issues(self):
        from summarization.validator import ValidationResult
        r = ValidationResult()
        r.add_issue("Truncated sentence at page 4: 'The system processes each'")
        r.add_issue("Missing number: 0.92 (page 6)")
        note = r.warning_note()
        assert "0.92" in note
        assert "page 4" in note
        assert "Review sections" not in note

    def test_empty_validation_no_note(self):
        from summarization.validator import ValidationResult
        r = ValidationResult()
        # No issues added — warning_note must be empty
        assert r.warning_note() == ""
