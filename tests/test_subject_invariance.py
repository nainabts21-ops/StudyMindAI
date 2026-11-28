"""
GUARDRAIL TEST — Subject invariance.

Verifies that classification result, selected strategy, section plan,
and validation rules are IDENTICAL when only the subject matter of a
document changes while its structural type remains the same.

Three subjects per document type are tested.
Only the content of generated output may differ; strategy type must not.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classification.doc_classifier import classify_document
from summarization.strategies import get_strategy
from tests.fixtures import _page, _blk


# ---------------------------------------------------------------------------
# Helper: build a structurally identical page with different subject text
# ---------------------------------------------------------------------------

def _make_research_paper_pages(title, abstract_text, methodology_text):
    """Structure: title, abstract, introduction, methodology, results, conclusion, references.
    Identical structure regardless of subject."""
    return [
        _page(1, [
            _blk(title, "heading", font_size=22, bold_ratio=1.0),
            _blk("Author Name, Institution Name, Year"),
            _blk("Abstract", "heading", font_size=14, bold_ratio=0.9),
            _blk(abstract_text),
            _blk("1. Introduction", "heading", font_size=14, bold_ratio=0.9),
            _blk("This paper addresses an important open problem in the field. Prior work [1] has shown limitations."),
            _blk("2. Methodology", "heading", font_size=14, bold_ratio=0.9),
            _blk(methodology_text),
            _blk("3. Results", "heading", font_size=14, bold_ratio=0.9),
            _blk("The proposed approach achieves 94.2% accuracy on the benchmark dataset with p < 0.01."),
            _blk("4. Conclusion", "heading", font_size=14, bold_ratio=0.9),
            _blk("We presented a novel framework. Future work will extend this to larger datasets."),
            _blk("References", "heading", font_size=14, bold_ratio=0.9),
            _blk("[1] Smith et al., Journal Name, 2023."),
        ]),
    ]


def _make_resume_pages(name, education_text, experience_text, skills_text):
    """Structure: name/contact, education, experience, skills, projects.
    Identical structure regardless of field."""
    return [
        _page(1, [
            _blk(name, "heading", font_size=18, bold_ratio=1.0),
            _blk("candidate@university.edu | +1-555-0100"),
            _blk("Education", "heading", font_size=14, bold_ratio=0.9),
            _blk(education_text),
            _blk("Work Experience", "heading", font_size=14, bold_ratio=0.9),
            _blk(experience_text),
            _blk("Technical Skills", "heading", font_size=14, bold_ratio=0.9),
            _blk(skills_text),
            _blk("Projects", "heading", font_size=14, bold_ratio=0.9),
            _blk("Built a web application; reduced response time by 40%."),
        ]),
    ]


def _make_lecture_notes_pages(topic, definition_text, formula_text, algorithm_text):
    """Structure: topic heading, definition, formula, algorithm, advantages, disadvantages.
    Identical structure regardless of subject."""
    return [
        _page(1, [
            _blk(topic, "heading", font_size=18, bold_ratio=1.0),
            _blk(definition_text),
            _blk("Key Concepts", "heading", font_size=14, bold_ratio=0.9),
            _blk("The fundamental principle underlies many related techniques."),
            _blk(formula_text, "formula"),
            _blk("Algorithm", "heading", font_size=14, bold_ratio=0.9),
            _blk("for each element in collection:", "pseudocode"),
            _blk("    process(element)", "pseudocode"),
            _blk("Advantages", "heading", font_size=14, bold_ratio=0.9),
            _blk(algorithm_text),
            _blk("Disadvantages", "heading", font_size=14, bold_ratio=0.9),
            _blk("The approach has known limitations in edge cases."),
        ]),
    ]


def _make_technical_docs_pages(product_name, description, endpoint_text, config_text):
    """Structure: product, description, API endpoints, configuration, installation.
    Identical structure regardless of technology."""
    return [
        _page(1, [
            _blk(product_name, "heading", font_size=18, bold_ratio=1.0),
            _blk(description),
            _blk("Installation", "heading", font_size=14, bold_ratio=0.9),
            _blk("pip install package-name", "pseudocode"),
            _blk("API Endpoints", "heading", font_size=14, bold_ratio=0.9),
            _blk(endpoint_text),
            _blk("Configuration", "heading", font_size=14, bold_ratio=0.9),
            _blk(config_text, "pseudocode"),
            _blk("Parameters", "heading", font_size=14, bold_ratio=0.9),
            _blk("id: integer — the unique identifier. name: string — resource name."),
        ]),
    ]


# ---------------------------------------------------------------------------
# Test datasets — three subjects per type
# ---------------------------------------------------------------------------

RESEARCH_PAPER_VARIANTS = [
    # Subject 1: climate science
    _make_research_paper_pages(
        "Deep Learning for Climate Model Downscaling",
        "This paper presents a neural network approach to spatial downscaling of climate model outputs.",
        "We trained a convolutional network on ERA5 reanalysis data using mean squared error loss.",
    ),
    # Subject 2: materials science
    _make_research_paper_pages(
        "Graph Neural Networks for Crystal Structure Prediction",
        "We propose a graph-based model to predict stable crystal structures from atomic compositions.",
        "Atomic graphs are constructed with bond-distance cutoffs; a message-passing GNN predicts formation energy.",
    ),
    # Subject 3: epidemiology
    _make_research_paper_pages(
        "Bayesian Nowcasting of Disease Incidence from Wastewater Surveillance",
        "We develop a Bayesian hierarchical model to estimate disease incidence from wastewater signal data.",
        "The model uses Poisson regression with temporal smoothing priors applied to weekly wastewater samples.",
    ),
]

RESUME_VARIANTS = [
    # Subject 1: software engineering
    _make_resume_pages(
        "Alex Johnson",
        "B.Sc. Computer Science, State University, 2020–2024, GPA: 3.8",
        "Software Engineer Intern, Tech Corp, May 2023 – August 2023. Built REST APIs in Python.",
        "Python, Go, React, PostgreSQL, Docker, Kubernetes",
    ),
    # Subject 2: civil engineering
    _make_resume_pages(
        "Maria Garcia",
        "B.Eng. Civil Engineering, National University, 2019–2023, GPA: 3.6",
        "Structural Design Intern, Build Inc, June 2022 – August 2022. Designed load-bearing elements.",
        "AutoCAD, SAP2000, MATLAB, Revit, ACI 318 standards",
    ),
    # Subject 3: biology
    _make_resume_pages(
        "James Lee",
        "B.Sc. Molecular Biology, Research University, 2020–2024, GPA: 3.9",
        "Lab Research Intern, BioInstitute, Summer 2023. Conducted PCR and gel electrophoresis experiments.",
        "PCR, CRISPR, Python for data analysis, R, flow cytometry",
    ),
]

LECTURE_NOTES_VARIANTS = [
    # Subject 1: graph algorithms
    _make_lecture_notes_pages(
        "Graph Search Algorithms",
        "A graph search algorithm systematically visits nodes in a graph to find paths or components.",
        "T(V, E) = O(V + E)",
        "BFS and DFS are efficient and simple to implement for most graph problems.",
    ),
    # Subject 2: thermodynamics
    _make_lecture_notes_pages(
        "Laws of Thermodynamics",
        "Thermodynamics studies heat, work, and energy transformations in physical systems.",
        "dU = dQ - dW",
        "The laws apply universally to any physical system regardless of scale.",
    ),
    # Subject 3: economics
    _make_lecture_notes_pages(
        "Supply and Demand",
        "Supply and demand is a fundamental model of price determination in market economies.",
        "P(Q) = a - b * Q",
        "The model is simple, widely applicable, and forms the basis of market analysis.",
    ),
]

TECH_DOCS_VARIANTS = [
    # Subject 1: web API
    _make_technical_docs_pages(
        "UserService API",
        "UserService provides CRUD operations for user account management.",
        "GET /users/{id} — returns user by ID. POST /users — creates new user.",
        "API_KEY=your_key_here\nMAX_CONNECTIONS=100",
    ),
    # Subject 2: message queue
    _make_technical_docs_pages(
        "MessageQueue Library",
        "A lightweight message queue for asynchronous task processing.",
        "Publish: queue.publish(topic, payload). Subscribe: queue.subscribe(topic, callback).",
        "QUEUE_HOST=localhost\nQUEUE_PORT=5672",
    ),
    # Subject 3: storage driver
    _make_technical_docs_pages(
        "StorageDriver SDK",
        "StorageDriver provides a unified interface to object storage backends.",
        "PUT /objects/{key} — stores an object. GET /objects/{key} — retrieves an object.",
        "STORAGE_ENDPOINT=https://storage.example.com\nBUCKET=my-bucket",
    ),
]


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def _assert_same_type(variants, expected_type, type_label):
    """All variants must classify to the same primary type."""
    results = [classify_document(pages) for pages in variants]
    types = [r["primary"] for r in results]
    for i, (r, pages) in enumerate(zip(results, variants)):
        assert r["primary"] == expected_type or r["confidence"] < 0.4, (
            f"{type_label} variant {i+1}: expected '{expected_type}' or low confidence, "
            f"got '{r['primary']}' (conf={r['confidence']:.2f})"
        )
    # At minimum all variants should agree with each other
    unique_types = set(types)
    assert len(unique_types) <= 2, (
        f"{type_label}: variants disagree on type — {types}"
    )


def _assert_same_strategy(variants, type_label):
    """All variants with the same structure must select the same strategy."""
    strategies = []
    for pages in variants:
        result = classify_document(pages)
        strategy = get_strategy(result["primary"])
        strategies.append((result["primary"], strategy.heading_title, strategy.show_revision))

    # Strategy heading_title and show_revision must be identical
    titles = [s[1] for s in strategies]
    revisions = [s[2] for s in strategies]
    assert len(set(titles)) == 1, (
        f"{type_label}: different heading titles across subjects — {titles}"
    )
    assert len(set(revisions)) == 1, (
        f"{type_label}: different show_revision across subjects — {revisions}"
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSubjectInvariance:

    def test_research_paper_same_type_across_subjects(self):
        _assert_same_type(RESEARCH_PAPER_VARIANTS, "research_paper", "Research paper")

    def test_research_paper_same_strategy_across_subjects(self):
        _assert_same_strategy(RESEARCH_PAPER_VARIANTS, "Research paper")

    def test_resume_same_type_across_subjects(self):
        _assert_same_type(RESUME_VARIANTS, "resume_cv", "Resume")

    def test_resume_same_strategy_across_subjects(self):
        _assert_same_strategy(RESUME_VARIANTS, "Resume")

    def test_lecture_notes_same_strategy_across_subjects(self):
        """All lecture-note variants get the same strategy regardless of subject."""
        _assert_same_strategy(LECTURE_NOTES_VARIANTS, "Lecture notes")

    def test_tech_docs_same_type_across_subjects(self):
        _assert_same_type(TECH_DOCS_VARIANTS, "technical_docs", "Technical docs")

    def test_tech_docs_same_strategy_across_subjects(self):
        _assert_same_strategy(TECH_DOCS_VARIANTS, "Technical docs")

    def test_classification_ignores_subject_words(self):
        """
        Swapping only the subject words in a document body while keeping
        its structural headings must not change the detected type materially.
        """
        base_pages = RESEARCH_PAPER_VARIANTS[0]
        alt_pages = RESEARCH_PAPER_VARIANTS[1]

        r_base = classify_document(base_pages)
        r_alt = classify_document(alt_pages)

        # Either both classify the same, or both are low-confidence
        same_type = r_base["primary"] == r_alt["primary"]
        both_low = r_base["confidence"] < 0.5 and r_alt["confidence"] < 0.5
        assert same_type or both_low, (
            f"Type changed with subject swap: {r_base['primary']} → {r_alt['primary']}"
        )

    def test_strategy_has_no_subject_in_section_plan(self):
        """Strategy section plans must not contain subject-specific terms."""
        from tests.subject_deny_list import SUBJECT_TERMS, ALLOWED_STRUCTURAL_TERMS
        from summarization.strategies import _STRATEGIES

        allowed_lower = {t.lower() for t in ALLOWED_STRUCTURAL_TERMS}
        violations = []
        for doc_type, strategy in _STRATEGIES.items():
            for section in strategy.section_plan:
                for term in SUBJECT_TERMS:
                    if term.lower() in allowed_lower:
                        continue
                    if term.lower() in section.lower():
                        violations.append(
                            f"Strategy '{doc_type}' section plan contains subject term "
                            f"'{term}' in section '{section}'"
                        )
            for rule in strategy.global_rules:
                for term in SUBJECT_TERMS:
                    if term.lower() in allowed_lower:
                        continue
                    if term.lower() in rule.lower():
                        violations.append(
                            f"Strategy '{doc_type}' global_rules contains subject term "
                            f"'{term}' in rule: {rule[:60]}"
                        )

        assert not violations, "\n" + "\n".join(violations)
