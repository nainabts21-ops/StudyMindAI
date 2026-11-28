import re
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Formula term groups — SUBJECT-NEUTRAL, STRUCTURE-BASED.
#
# The purpose of this list is to prevent OCR junk from being classified as
# formulas by anchoring detection to plausible mathematical quantity names.
# Every entry here represents a generic mathematical/statistical concept
# that could appear in ANY quantitative discipline, not a subject-specific
# one. Terms are matched against the left-hand side of an assignment.
#
# DESIGN RULE: add a term only if it is a generic mathematical or
# statistical construct that could appear in documents from any field
# (physics, biology, economics, computer science, engineering…).
# Never add terms from a specific subject domain.
# ---------------------------------------------------------------------------

_FORMULA_TERM_GROUPS = [
    # Generic statistical measures (appear in every quantitative field)
    ("mean",               ["mean", "average"]),
    ("median",             ["median"]),
    ("mode",               ["mode"]),
    ("variance",           ["variance"]),
    ("standard deviation", ["standard deviation", "std dev", "std"]),
    ("range",              ["range"]),
    ("iqr",                ["iqr", "interquartile range", "inter quartile range"]),
    ("percentile",         ["percentile"]),
    ("quartile",           ["quartile", "upper quartile", "lower quartile"]),
    ("z-score",            ["z-score", "z score"]),
    ("correlation",        ["correlation"]),
    ("covariance",         ["covariance"]),
    ("sd",                 ["sd"]),
    # Generic information-theoretic measures (cross-domain: physics,
    # communications, ML, biology, finance — all use these concepts)
    ("entropy",            ["entropy"]),
    ("gain",               ["gain"]),
    # Generic mathematical / algorithmic measures
    ("error",              ["error", "loss"]),
    ("probability",        ["probability", "prob"]),
    ("accuracy",           ["accuracy"]),
    ("precision",          ["precision"]),
    ("recall",             ["recall"]),
    ("f1",                 ["f1", "f-measure"]),
    ("cost",               ["cost"]),
    ("score",              ["score"]),
]

_KNOWN_FORMULA_TERMS = [alias for _, aliases in _FORMULA_TERM_GROUPS for alias in aliases]

# Terms short/generic enough ("gain", "sd", "mode") that plain substring
# matching would false-positive inside unrelated words ("again", "sdk",
# "model"). Require a word boundary for these.
_WORD_BOUNDARY_TERMS = {"gain", "sd", "mode", "cost", "score", "loss", "range", "prob"}


def _term_matches(term, text):
    if term in _WORD_BOUNDARY_TERMS:
        return re.search(r'\b' + re.escape(term) + r'\b', text) is not None
    return term in text


_CODE_CALL_RE = re.compile(r'([A-Za-z_]+)\s*\(([^)]*)\)')
_INSTRUCTIONAL_WORDS = {
    "step", "calculate", "find", "let", "suppose", "assume", "consider",
    "solve", "compute",
}

# Generic function-style formula notation: any identifier followed by
# parenthesized arguments that contains an "=" assignment.
# Examples from any field: Entropy(S) = ..., Loss(y, ŷ) = ...,
# Prob(X) = ..., F(x, y) = ...
# The rule: if the function name is short (≤ 15 chars, all letters) AND
# the whole line passes is_formula(), allow it.
# No subject-specific whitelist of function names.
def _is_known_function_call(line):
    """
    Return True if the line looks like a legitimate formula expressed in
    function-call notation (e.g. F(x) = expression).

    Subject-neutral: accepts any short alphabetic function name, not a
    domain-specific whitelist.
    """
    m = _CODE_CALL_RE.search(line)
    if not m:
        return False
    fname = m.group(1)
    # Accept if function name is short, alphabetic (possibly with
    # underscores), and the args are variable-like (letters/commas/spaces).
    if not re.fullmatch(r'[A-Za-z_]{1,20}', fname):
        return False
    args = m.group(2)
    # Reject if args look like numeric literals (constructor call, not formula)
    if re.fullmatch(r'[\d\s,.]+', args):
        return False
    return True


def _has_letters(s):
    # Unicode-aware: PDF math fonts often encode variable names as
    # Mathematical Alphanumeric Symbols or Greek letters rather than
    # plain A-Z, so a plain [A-Za-z] check silently misses them.
    return re.search(r'[^\W\d_]', s) is not None


def is_formula(line):
    line = line.strip()
    if len(line) < 4:
        return False

    # Continuation lines from a multi-line worked example (each step of a
    # calculation gets printed on its own line, e.g. "= 466.9/9") start
    # with "=" or an operator instead of a variable name.
    if line.startswith(("=", "+", "-", "*", "/")):
        return False

    lowered = line.lower()

    # Code / constructor-call patterns: "Binarizer(35)", "sqrt(51.88)",
    # "LabelBinarizer()" are worked-example code, never a math formula —
    # unless the function name passes the generic formula-notation check.
    if _CODE_CALL_RE.search(line) and not _is_known_function_call(line):
        return False

    # Instructional worked-example language ("Step 1: Calculate ...").
    words_lower = re.findall(r"[a-z']+", lowered)
    if any(w in _INSTRUCTIONAL_WORDS for w in words_lower):
        return False

    if "=" not in line:
        return False

    # A real definition is a single assignment. Multiple "=" signs mean
    # either a worked-example chain ("Upper Quartile = 87 Lower Quartile
    # = 52") or OCR-mangled layout ("Mean= M="wrongly joined lines).
    if line.count("=") != 1:
        return False

    left, right = line.split("=", 1)
    left = left.strip()
    right = right.strip()

    if not _has_letters(left) or not _has_letters(right):
        return False

    if len(left.split()) > 4 or len(right.split()) > 10:
        return False

    # Anchor to known quantities so OCR junk like "Sum(X) N = X"
    # (mismatched fragments, not a real term) is rejected even though it
    # technically has letters on both sides. Match only against the part
    # of the left side before any "(" — for "Gain(D, A)" the quantity
    # name is "Gain"; blindly stripping punctuation from the whole left
    # side would smash the "(D, A)" argument list into the name itself
    # ("Gain(D, A)" -> "gaind a"), breaking the word-boundary check below.
    left_name = left.split("(", 1)[0]
    left_norm = re.sub(r'[^a-z ]', '', left_name.lower()).strip()

    # Known formula terms are a strong signal,
    # but they are NOT required.
    known_term = any(
        _term_matches(term, left_norm)
        for term in _KNOWN_FORMULA_TERMS
    )

    # Generic mathematical notation.
    generic_math_left = (
        len(left.strip()) <= 12
        and bool(re.search(r'[A-Za-zα-ωΑ-Ω]', left))
    )

    generic_math_right = bool(
        re.search(r'[\dA-Za-zα-ωΑ-Ω]', right)
    )

    math_operator = bool(
        re.search(r'[+\-*/^√∑≤≥≈×÷]', right)
    )

    if not (
        known_term
        or (
            generic_math_left
            and generic_math_right
            and math_operator
        )
    ):
        return False

    return True


def _canonical_formula_term(formula):
    left_name = formula.split("=", 1)[0].split("(", 1)[0]
    left = re.sub(r'[^a-z ]', '', left_name.lower()).strip()
    for canonical, aliases in _FORMULA_TERM_GROUPS:
        if any(_term_matches(alias, left) for alias in aliases):
            return canonical
    return left


def extract_formulas(text):
    """
    Extract formula lines; dedup by normalised key (case-folded,
    whitespace-collapsed) while preserving the original display form.
    """
    formulas = []
    seen_keys = set()

    for line in text.split("\n"):
        line = line.strip()
        if not (4 <= len(line) <= 120 and is_formula(line)):
            continue
        key = re.sub(r'\s+', ' ', line.lower())
        if key not in seen_keys:
            seen_keys.add(key)
            formulas.append(line)

    return formulas[:25]

# =====================================
# CONTENT BLOCK CLASSIFICATION
# =====================================


def _looks_like_formula_line(line):
    return "=" in line and len(line) <= 60 and is_formula(line)

def _looks_like_formula_continuation(line: str, previous_line: str = "") -> bool:
    line = line.strip()
    previous_line = previous_line.strip()

    if not line:
        return False

    # A line beginning with an operator may be a continuation
    # of a mathematical expression extracted from a PDF.
    if re.match(r"^(=|≈|≃|≤|≥|<|>|±|\+|-|\*|/)", line):
        return bool(
            previous_line
            and _looks_like_formula_line(previous_line)
        )

    return False

def formula_is_reliable(formula: str) -> bool:
    """
    Conservative check for obviously corrupted PDF-extracted formulas.
    This does NOT attempt to correct formulas.
    """

    formula = formula.strip()

    if not formula:
        return False

    # Check balanced brackets
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []

    for char in formula:
        if char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack[-1] != pairs[char]:
                return False
            stack.pop()

    if stack:
        return False

    # Too many equality signs usually means multiple
    # extracted equation fragments were glued together.
    equality_count = len(
        re.findall(r"(?<![<>])=(?!=)", formula)
    )

    if equality_count > 2:
        return False

    # Suspicious ending
    if re.search(r"(=|\+|-|\*|/|,)\s*$", formula):
        return False

    return True


# ---------------------------------------------------------------------------
# Formula categories — SUBJECT-NEUTRAL, STRUCTURE-BASED.
#
# Categories are based on the mathematical role of the quantity, not the
# subject domain. A formula from any field will fall into one of these
# structural categories.
#
# DESIGN RULE: category names describe mathematical structure, never a
# subject domain. "Central Tendency" describes a mathematical property;
# a subject name describes what a document is about.
# ---------------------------------------------------------------------------

_FORMULA_CATEGORIES = [
    # Generic information / entropy measures (appear in physics,
    # communications, ML, biology, finance, and many other fields)
    ("Information & Uncertainty Measures",
     ["entropy", "information", "gain", "uncertainty", "surprise"]),
    # Measures of central tendency — any quantitative field
    ("Central Tendency",
     ["mean", "median", "mode", "average"]),
    # Measures of spread / dispersion — any quantitative field
    ("Dispersion & Spread",
     ["variance", "std dev", "standard deviation", "range",
      "iqr", "quartile", "sd", "spread", "deviation"]),
    # Association / relationship measures
    ("Relationships & Association",
     ["correlation", "covariance"]),
    # Normalisation / standardisation
    ("Normalisation & Scaling",
     ["z-score", "z score", "normaliz", "standardiz", "scaling"]),
    # Error / loss / performance metrics
    ("Performance Metrics",
     ["error", "loss", "accuracy", "precision", "recall", "f1", "score",
      "cost", "objective", "metric"]),
]


def _categorize_formula(formula):
    left = formula.split("=", 1)[0].split("(", 1)[0].lower()
    for category, terms in _FORMULA_CATEGORIES:
        if any(_term_matches(term, left) if term in _WORD_BOUNDARY_TERMS else term in left for term in terms):
            return category
    return "Other"


def format_formulas_section(formulas):
    groups = OrderedDict()
    seen = set()

    for f in formulas:

        if f in seen:
            continue

        seen.add(f)

        term = f.split("=", 1)[0].strip()
        expr = f.split("=", 1)[1].strip() if "=" in f else ""

        category = _categorize_formula(f)

        groups.setdefault(category, []).append((term, expr))

    out = ["## 📌 Important Formulas"]

    for category, items in groups.items():
        out.append(f"\n**{category}**")

        for term, expr in items:
            out.append(f"- {term}\n    Formula: {expr}")

    return "\n".join(out)


# =====================================
# RETRIEVAL FOR Q&A
# =====================================

