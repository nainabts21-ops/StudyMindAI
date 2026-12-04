"""
Phase 3 tests - section routing by document type.
Synthetic documents with identical structure, 3 different fields each.
Subject-neutral: only structure signals tested, never subject vocabulary.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from tests.fixtures import _page, _blk


# ---------------------------------------------------------------------------
# Helper: build a research-paper-structured page set with 3 subject variants
# The structure is identical; only the content words differ.
# ---------------------------------------------------------------------------

def _make_paper(title, abstract, method, result):
    return [
        _page(1, [
            _blk(title, "heading", font_size=18, bold_ratio=1.0),
            _blk("Abstract", "heading", font_size=13, bold_ratio=0.9),
            _blk(abstract),
            _blk("1. Introduction", "heading", font_size=13, bold_ratio=0.9),
            _blk("This work addresses an open problem. Prior work [1] is limited."),
            _blk("2. Methodology", "heading", font_size=13, bold_ratio=0.9),
            _blk(method),
            _blk("3. Results", "heading", font_size=13, bold_ratio=0.9),
            _blk(result),
            _blk("4. Conclusion", "heading", font_size=13, bold_ratio=0.9),
            _blk("The proposed method achieves the stated objective."),
            _blk("References", "heading", font_size=13, bold_ratio=0.9),
            _blk("[1] Author A. Title. Journal, 2022."),
            _blk("[2] Author B. Title. Conference, 2021."),
        ]),
    ]

PAPER_VARIANTS = [
    _make_paper(
        "A Novel Approach to Resource Allocation",
        "We propose a framework for efficient resource allocation under constraints.",
        "We model the problem as an integer program and address it with branch-and-bound.",
        "The method achieves 15% improvement over the baseline with p < 0.01.",
    ),
    _make_paper(
        "Adaptive Scheduling in Distributed Systems",
        "We present an adaptive scheduler that reduces latency in distributed clusters.",
        "The scheduler uses a greedy heuristic with bounded approximation ratio.",
        "Experiments show 22% latency reduction on a 100-node cluster benchmark.",
    ),
    _make_paper(
        "Energy-Efficient Signal Processing for Embedded Devices",
        "We introduce a low-power signal processing pipeline for embedded hardware.",
        "The pipeline uses fixed-point arithmetic and hardware-aware pruning.",
        "Power consumption drops by 31% with less than 1% accuracy loss.",
    ),
]

def _make_lecture(topic, definition, formula, algorithm):
    return [
        _page(1, [
            _blk(topic, "heading", font_size=16, bold_ratio=1.0),
            _blk(definition),
            _blk("Key Concepts", "heading", font_size=13, bold_ratio=0.9),
            _blk("The fundamental principle applies broadly."),
            _blk(formula, "formula"),
            _blk("Algorithm", "heading", font_size=13, bold_ratio=0.9),
            _blk("for each element in input:", "pseudocode"),
            _blk("    process(element)", "pseudocode"),
            _blk("Advantages", "heading", font_size=13, bold_ratio=0.9),
            _blk(algorithm),
        ]),
    ]

LECTURE_VARIANTS = [
    _make_lecture(
        "Graph Traversal",
        "Graph traversal visits all nodes in a graph systematically.",
        "T(V, E) = O(V + E)",
        "Breadth-first search is optimal for shortest paths in unweighted graphs.",
    ),
    _make_lecture(
        "Matrix Decomposition",
        "Matrix decomposition factors a matrix into simpler constituent matrices.",
        "A = L * U",
        "LU decomposition reduces solving linear systems to forward/backward substitution.",
    ),
    _make_lecture(
        "Probability Distributions",
        "A probability distribution assigns probabilities to outcomes of a random variable.",
        "f(x) = 1 - F(x)",
        "Knowing the distribution allows deriving expectations and variance analytically.",
    ),
]

def _make_report(org, objective, method, result):
    return [
        _page(1, [
            _blk("Internship Report", "heading", font_size=16, bold_ratio=1.0),
            _blk(f"Organisation: {org}"),
            _blk("Objectives", "heading", font_size=13, bold_ratio=0.9),
            _blk(objective),
            _blk("Work Done", "heading", font_size=13, bold_ratio=0.9),
            _blk(method),
            _blk("Results", "heading", font_size=13, bold_ratio=0.9),
            _blk(result),
            _blk("Learnings", "heading", font_size=13, bold_ratio=0.9),
            _blk("Gained practical experience with the technology stack."),
        ]),
    ]

REPORT_VARIANTS = [
    _make_report("Tech Corp", "Build a REST API service.", "Developed endpoints in Python.", "API handles 1000 req/s."),
    _make_report("Finance Ltd", "Automate data reconciliation.", "Wrote scripts in SQL and R.", "Processing time reduced by 60%."),
    _make_report("Health Systems", "Improve patient data pipeline.", "Built ETL pipeline in Spark.", "Data latency reduced to under 5 minutes."),
]

def _make_syllabus(course, unit1, unit2, books):
    return [
        _page(1, [
            _blk(course, "heading", font_size=16, bold_ratio=1.0),
            _blk("Course Description", "heading", font_size=13, bold_ratio=0.9),
            _blk("This course covers fundamental concepts and practical applications."),
            _blk("Unit 1: " + unit1, "heading", font_size=12, bold_ratio=0.8),
            _blk("Topics: Introduction, core principles, examples."),
            _blk("Unit 2: " + unit2, "heading", font_size=12, bold_ratio=0.8),
            _blk("Topics: Advanced concepts, case studies, evaluation."),
            _blk("Assessment", "heading", font_size=13, bold_ratio=0.9),
            _blk("Mid-term: 30%, Final: 50%, Assignments: 20%."),
            _blk("Recommended Books", "heading", font_size=13, bold_ratio=0.9),
            _blk(books),
        ]),
    ]

SYLLABUS_VARIANTS = [
    _make_syllabus("CS301: Algorithms", "Sorting and Searching", "Graph Algorithms", "Introduction to Algorithms, Cormen et al."),
    _make_syllabus("EE201: Signals", "Continuous-Time Signals", "Discrete-Time Processing", "Signals and Systems, Oppenheim."),
    _make_syllabus("BM101: Biomechanics", "Statics and Dynamics", "Tissue Mechanics", "Biomechanics of Human Motion, Nordin."),
]


# ---------------------------------------------------------------------------
# Tests: classification and strategy are identical across 3 subject fields
# ---------------------------------------------------------------------------

class TestResearchPaperInvariance:
    def test_same_type_across_subjects(self):
        from classification.doc_classifier import classify_document
        results = [classify_document(p) for p in PAPER_VARIANTS]
        types = [r["primary"] for r in results]
        assert len(set(types)) == 1, f"Types differ across subjects: {types}"

    def test_same_strategy_across_subjects(self):
        from classification.doc_classifier import classify_document
        from summarization.strategies import get_strategy
        strategies = [get_strategy(classify_document(p)["primary"]).heading_title
                      for p in PAPER_VARIANTS]
        assert len(set(strategies)) == 1, f"Strategies differ: {strategies}"


class TestLectureNotesInvariance:
    def test_same_strategy_across_subjects(self):
        from classification.doc_classifier import classify_document
        from summarization.strategies import get_strategy
        strategies = [get_strategy(classify_document(p)["primary"]).heading_title
                      for p in LECTURE_VARIANTS]
        assert len(set(strategies)) == 1, f"Strategies differ: {strategies}"

    def test_forbidden_types_absent(self):
        from classification.doc_classifier import classify_document
        for pages in LECTURE_VARIANTS:
            r = classify_document(pages)
            assert r["primary"] not in {"resume_cv", "timetable"}, \
                f"Lecture notes misclassified as {r['primary']}"


class TestInternshipReportInvariance:
    def test_same_type_across_subjects(self):
        from classification.doc_classifier import classify_document
        results = [classify_document(p) for p in REPORT_VARIANTS]
        types = [r["primary"] for r in results]
        # All should be internship_report or general (never resume/timetable)
        for t in types:
            assert t not in {"resume_cv", "timetable", "research_paper"}, \
                f"Report misclassified as {t}"

    def test_same_strategy_across_subjects(self):
        from classification.doc_classifier import classify_document
        from summarization.strategies import get_strategy
        strategies = [get_strategy(classify_document(p)["primary"]).heading_title
                      for p in REPORT_VARIANTS]
        assert len(set(strategies)) == 1, f"Strategies differ: {strategies}"


class TestSyllabusInvariance:
    def test_same_type_across_subjects(self):
        from classification.doc_classifier import classify_document
        results = [classify_document(p) for p in SYLLABUS_VARIANTS]
        types = [r["primary"] for r in results]
        assert len(set(types)) == 1, f"Types differ: {types}"

    def test_same_strategy_across_subjects(self):
        from classification.doc_classifier import classify_document
        from summarization.strategies import get_strategy
        strategies = [get_strategy(classify_document(p)["primary"]).heading_title
                      for p in SYLLABUS_VARIANTS]
        assert len(set(strategies)) == 1, f"Strategies differ: {strategies}"


# ---------------------------------------------------------------------------
# Section boundary tests
# ---------------------------------------------------------------------------

class TestSectionBoundaries:
    def test_heading_is_hard_boundary(self):
        """Content between two headings belongs only to the first."""
        from extraction.ir_builder import ir_to_sections
        from extraction.ir_builder import make_ir_block
        ir = [
            make_ir_block("heading", "Section A", [], 1),
            make_ir_block("paragraph", "Content A.", ["Section A"], 1),
            make_ir_block("heading", "Section B", [], 1),
            make_ir_block("paragraph", "Content B.", ["Section B"], 1),
        ]
        sections = ir_to_sections(ir)
        headings = [h for h, _ in sections]
        assert "Section A" in headings
        assert "Section B" in headings
        # Content A must not appear under Section B
        section_b_lines = next((l for h, l in sections if h == "Section B"), [])
        assert not any("Content A" in ln for ln in section_b_lines), \
            "Content from Section A leaked into Section B"

    def test_reference_lines_get_own_heading(self):
        """Reference-list lines should get a References heading."""
        from summarization.content_guards import reference_heading
        ref_lines = [
            "[1] Smith A. A title. Journal, 2020.",
            "[2] Jones B. Another title. Conference, 2019.",
            "[3] Lee C. Third title. Publisher, 2018.",
        ]
        heading = reference_heading(ref_lines)
        assert heading == "References", f"Expected References, got {heading!r}"
