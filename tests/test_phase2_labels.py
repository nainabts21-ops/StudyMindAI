"""
Phase 2: label, fragment, duplicate, lead-in, and slide-number tests.
Synthetic blocks only. Subject-neutral, structure-based.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest


# ---------------------------------------------------------------------------
# 1. No sub-label over a list of numbers (Algorithm/Pseudocode only over code)
# ---------------------------------------------------------------------------

class TestNoSubLabelNumbers:
    def test_list_of_numbers_no_algorithm_label(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = ["10", "20", "30", "40", "50", "60", "70", "80"]
        result = generate_topic_explanation("Values", lines)
        assert "**Algorithm**" not in result
        assert "**Key Points**" not in result

    def test_pseudocode_gets_algorithm_label(self):
        from summarization.topic_explainer import generate_topic_explanation
        lines = [
            "if condition holds:",
            "    execute step A",
            "else:",
            "    execute step B",
            "return result",
        ]
        result = generate_topic_explanation("Procedure", lines)
        assert "```" in result  # fenced block = algorithm rendered


# ---------------------------------------------------------------------------
# 2. Fragment heading detection: function-word endings, lowercase start
# ---------------------------------------------------------------------------

class TestFragmentHeadings:
    def test_line_ending_function_word_not_heading(self):
        from detectors.headings import is_heading
        assert not is_heading("Properties of the")
        assert not is_heading("Analysis of")

    def test_lowercase_start_not_heading(self):
        from detectors.headings import is_heading
        assert not is_heading("continued from above")

    def test_valid_heading_accepted(self):
        from detectors.headings import is_heading
        assert is_heading("RESULTS") or is_heading("1. Results")


# ---------------------------------------------------------------------------
# 3. Key Takeaways quality: no fragments, no overlap with body
# ---------------------------------------------------------------------------

class TestTakeawaysQuality:
    def test_no_fragment_pairs(self):
        from revision.revision import generate_key_takeaways
        notes = [
            (f"Topic {i}", f"The method{i} achieves accurate results on standard benchmarks.")
            for i in range(8)
        ]
        result = generate_key_takeaways(notes)
        if result:
            import re
            assert not re.search(r'- [^:]{1,20}:[^.]{10,}\.', result), \
                "Fragment pair found in takeaways"

    def test_cap_at_8(self):
        from revision.revision import generate_key_takeaways
        notes = [
            (f"T{i}", f"This principle{i} is fundamental to the broader framework of the subject.")
            for i in range(12)
        ]
        result = generate_key_takeaways(notes)
        if result:
            bullets = [l for l in result.splitlines() if l.strip().startswith("- ")]
            assert len(bullets) <= 8


# ---------------------------------------------------------------------------
# 4. Duplicate bullet check names items
# ---------------------------------------------------------------------------

class TestNamedDuplicates:
    def test_duplicate_names_item(self):
        from summarization.validator import validate_summary
        dup = "- The method processes each input element in sequence."
        summary = f"## A\n\n{dup}\n{dup}\n{dup}\n"
        ir = [{"type": "paragraph", "text": "Content.", "heading_path": [],
               "page": 1, "uncertain": False}]
        result = validate_summary(summary, ir, [])
        issue_text = " ".join(result.issues)
        assert "method processes" in issue_text.lower() or "The method" in issue_text


# ---------------------------------------------------------------------------
# 5. Lead-in: bare colon before a list is NOT a lead-in
# ---------------------------------------------------------------------------

class TestLeadInColon:
    def test_bare_colon_not_lead_in(self):
        from summarization.content_guards import has_lead_in
        assert not has_lead_in("The following items:")
        assert not has_lead_in("Requirements:")

    def test_equation_lead_in_detected(self):
        from summarization.content_guards import has_lead_in
        assert has_lead_in("The result is given by")
        assert has_lead_in("The formula is as:")


# ---------------------------------------------------------------------------
# 6. Slide number removal: bare numbers on a line are dropped
# ---------------------------------------------------------------------------

class TestSlideNumberRemoval:
    def test_bare_number_removed(self):
        from preprocessing.cleaner import clean_text
        text = "Introduction\n42\nThis is the content."
        result = clean_text(text)
        lines = [l for l in result.splitlines() if l.strip()]
        for l in lines:
            assert l.strip() != "42", f"Bare slide number survived: {l!r}"

    def test_content_preserved_after_number(self):
        from preprocessing.cleaner import clean_text
        text = "Section One\n7\nBody content here."
        result = clean_text(text)
        assert "Body content" in result
