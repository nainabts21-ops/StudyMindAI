import re
from detectors.formulas import is_formula
from detectors.pseudocode import _looks_like_pseudocode_line

def _detect_content_type(heading, lines):
    """
    Determine what kind of content a section contains so we can
    choose the appropriate explanation structure.

    Returns one of:
        'mathematical'  — dominated by formulas / equations
        'algorithm'     — contains pseudocode / step-by-step procedure
        'comparison'    — explicitly compares two or more things
        'process'       — describes a sequence of steps
        'list'          — primarily enumerated items
        'conceptual'    — definition + explanation prose (default)
    """
    text_block = " ".join(lines).lower()
    heading_lower = heading.lower()

    formula_count = sum(1 for l in lines if is_formula(l))
    pseudocode_count = sum(1 for l in lines if _looks_like_pseudocode_line(l))
    total = max(len(lines), 1)

    if formula_count / total >= 0.25 or formula_count >= 3:
        return "mathematical"

    if pseudocode_count / total >= 0.25 or pseudocode_count >= 3:
        return "algorithm"

    comparison_signals = [
        "vs", "versus", "compared to", "difference between",
        "similarities", "advantages", "disadvantages",
        "pros and cons", "unlike", "whereas", "on the other hand",
    ]
    if any(s in text_block for s in comparison_signals):
        return "comparison"

    process_signals = [
        "step 1", "step 2", "first,", "second,", "third,",
        "finally,", "then,", "next,", "procedure", "algorithm",
        "process", "workflow",
    ]
    if any(s in text_block for s in process_signals):
        return "process"

    numbered_lines = sum(1 for l in lines if re.match(r'^\(?\d+[\).]', l.strip()))
    bullet_lines = sum(1 for l in lines if l.strip().startswith(("-", "•", "*")))
    if (numbered_lines + bullet_lines) / total >= 0.4:
        return "list"

    return "conceptual"


# =====================================
# SENTENCE CLASSIFICATION HELPERS
# =====================================


_DEFINITION_SIGNALS = re.compile(
    r'\b(is defined as|refers to|is called|is known as|means that|'
    r'can be defined|is a type of|is an? |are defined|stands for|'
    r'definition|denotes|represents)\b',
    re.IGNORECASE,
)

_IMPORTANCE_SIGNALS = re.compile(
    r'\b(important|significant|key|critical|essential|fundamental|'
    r'plays a role|used in|useful for|commonly used|widely used|'
    r'main purpose|primary|advantage|benefit|why)\b',
    re.IGNORECASE,
)

_HOWWORKS_SIGNALS = re.compile(
    r'\b(works by|operates by|functions by|achieved by|done by|'
    r'performed|computed|calculated|determined|obtained|based on|'
    r'depends on|relies on|uses|applies|involves|consists of|'
    r'made up of|composed of|contains|includes)\b',
    re.IGNORECASE,
)

_EXAMPLE_SIGNALS = re.compile(
    r'\b(for example|e\.g\.|i\.e\.|example[s]?|consider|'
    r'such as|suppose|imagine|assume|illustration|instance|'
    r'case study|in this case|given that)\b',
    re.IGNORECASE,
)


def _classify_sentence(sentence, position=None, total=None):
    """
    Label a sentence as: definition | importance | how_it_works |
                         example | formula | general

    Uses regex signals as primary indicators, supplemented by structural
    heuristics so sentences without exact keyword matches still get
    sensible labels.

    position / total: optional 0-indexed position in the sentence list
    for position-aware heuristics (e.g. first sentence is often a definition).
    """
    s = sentence.strip()
    if is_formula(s):
        return "formula"

    # ── Keyword-based signals (primary) ─────────────────────────────────
    if _DEFINITION_SIGNALS.search(s):
        return "definition"
    if _EXAMPLE_SIGNALS.search(s):
        return "example"
    if _HOWWORKS_SIGNALS.search(s):
        return "how_it_works"
    if _IMPORTANCE_SIGNALS.search(s):
        return "importance"

    # ── Structural heuristics (supplement keywords) ──────────────────────

    # A sentence in subject-verb-object form that opens a section is
    # usually a definition even without "is defined as".
    # Pattern: "X is/are [a/an] Y" where X is short
    if re.match(r'^[A-Z][A-Za-z\s]{2,30} (is|are) (a |an |the )', s):
        return "definition"

    # Causal/explanatory connectors without explicit "works by"
    if re.search(r'\b(because|therefore|thus|hence|so that|in order to|'
                 r'as a result|this means|this allows|this ensures|'
                 r'enables|allows|provides|gives us)\b', s, re.IGNORECASE):
        return "how_it_works"

    # Numerical/quantitative sentences are often examples or derivations
    if re.search(r'\b\d+\.?\d*\s*(=|is approximately|equals?)\b', s):
        return "example"

    # First sentence in a section is typically the topic definition
    if position == 0 and total and total > 1:
        words = s.split()
        # Short opening statement (≤20 words) that starts with a noun
        if len(words) <= 20 and s[0].isupper():
            return "definition"

    return "general"


def _group_sentences(sentences):
    """
    Group a flat list of sentences into labelled buckets.
    Returns a dict: label -> [sentences]
    Passes position info to _classify_sentence for structural heuristics.
    """
    groups = {
        "definition": [],
        "how_it_works": [],
        "importance": [],
        "example": [],
        "general": [],
    }
    total = len(sentences)
    for i, s in enumerate(sentences):
        label = _classify_sentence(s, position=i, total=total)
        if label == "formula":
            groups["general"].append(s)
        else:
            groups[label].append(s)
    return groups


# =====================================
# STRUCTURED EXPLANATION BUILDER
# =====================================

