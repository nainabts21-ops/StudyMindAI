"""
SUBJECT-TERM DENY LIST for the guardrail tests.

This file defines:
  SUBJECT_TERMS  — domain/subject-specific terms that must NOT appear in
                   production source, strategy definitions, or prompt
                   templates. These are words tied to a subject matter
                   rather than a document structure.

  SAMPLE_PDF_PHRASES — verbatim strings from the four evaluation PDFs that
                       must NOT appear in production logic.

DESIGN RULE (from docs/design-principles.md):
  Classification and strategy selection must be DOCUMENT-TYPE-AWARE,
  never SUBJECT-AWARE. Add a term here whenever a new subject-specific
  string is introduced. Keep this list in a separate file so it can be
  extended without touching test logic.

HOW TO EXTEND:
  - Add new subject terms to SUBJECT_TERMS.
  - Add new sample-PDF phrases to SAMPLE_PDF_PHRASES.
  - Both lists are automatically picked up by test_subject_guard.py.
"""

# ---------------------------------------------------------------------------
# Domain / subject terms — things tied to what a document is ABOUT,
# not what KIND of document it is.
# ---------------------------------------------------------------------------
SUBJECT_TERMS = [
    # Decision-tree / ML subject terms that were previously hard-coded
    "decision tree",
    "decision trees",
    "information gain",
    "gain ratio",
    "split info",
    "splitinfo",
    "informationgain",
    "gainratio",
    "gini index",
    # Sample-PDF-specific algorithm names
    "id3",
    "hunt's algorithm",
    # Quantum computing / QML
    "quantum",
    "qubit",
    "qnn",
    "qsvm",
    "qml",
    "nisq",
    "hilbert space",
    # Network security / intrusion detection
    "intrusion detection",
    "nsl-kdd",
    "nsl kdd",
    "cybersecurity",
    # Linear algebra subject terms (not generic math structures)
    "eigenvalue",
    "eigenvector",
    # Wireless / communications
    "wireless",
    "mimo",
    "simo",
    "diversity combining",
    "maximal ratio combining",
    "mrc",
    "selection combining",
    # Biology / chemistry (future-proofing)
    "dna sequence",
    "protein folding",
    # Banking / finance domain (from a report-type test document)
    "concept drift",
    "credit risk",
    "retraining window",
    # Underwater sensor networks (from a paper-type test document)
    "underwater sensor",
    "auv-aided",
    "cross-layer mobile data gathering",
    # Generic ML subject vocabulary (must not trigger rules)
    "supervised learning",
    "ensemble learning",
    "random forest",
    "neural network",
    "deep learning",
    "training set",
    "test set",
    "overfitting",
]

# ---------------------------------------------------------------------------
# Sample-PDF-specific verbatim phrases — these must never appear in
# production logic (they are specific to the evaluation documents).
# ---------------------------------------------------------------------------
SAMPLE_PDF_PHRASES = [
    # Resume
    "naina kumari",
    "iiit kottayam",
    "iiitkottayam",
    # Research paper authors
    "kerkatou",
    "belhadef",
    "stefanova",
    # Lecture PDF table data
    "amitabh bacchan",
    "abhishek bacchan",
    "marst",
    "taxinc",
    # Math PDF specific
    # (none — "eigenvalues" already in SUBJECT_TERMS above)
]

# ---------------------------------------------------------------------------
# Legitimate structure words that happen to appear in subject contexts
# but are ALLOWED because they describe document structure, not subject.
# These are excluded from the deny-list scan.
# ---------------------------------------------------------------------------
ALLOWED_STRUCTURAL_TERMS = {
    # These appear in strategy/classifier as document-structure signals,
    # not subject triggers.
    "abstract",
    "methodology",
    "references",
    "introduction",
    "conclusion",
    "results",
    "discussion",
    "education",
    "experience",
    "skills",
    "projects",
    "entropy",        # generic info-theory term used cross-domain; kept in
                      # formula detection as a measurement concept
    "algorithm",      # document-structure term (Algorithm section)
    "mean",
    "variance",
    "correlation",
    "probability",
    "accuracy",
    "precision",
    "recall",
}
