import re
from collections import OrderedDict

_FORMULA_TERM_GROUPS = [
    ("information gain", ["information gain", "info gain", "gain ratio"]),
    ("gain ratio", ["gain ratio"]),
    ("split info", ["split info", "splitinfo"]),
    ("gini index", ["gini index", "gini"]),
    ("entropy", ["entropy"]),
    ("iqr", ["iqr", "interquartile range", "inter quartile range"]),
    ("z-score", ["z-score", "z score"]),
    ("standard deviation", ["standard deviation", "std dev", "std"]),
    ("upper quartile", ["upper quartile"]),
    ("lower quartile", ["lower quartile"]),
    ("percentile", ["percentile"]),
    ("quartile", ["quartile"]),
    ("variance", ["variance"]),
    ("range", ["range"]),
    ("mean", ["mean"]),
    ("median", ["median"]),
    ("mode", ["mode"]),
    ("correlation", ["correlation"]),
    ("covariance", ["covariance"]),
    ("gain", ["gain"]),
    ("sd", ["sd"]),
]
_KNOWN_FORMULA_TERMS = [alias for _, aliases in _FORMULA_TERM_GROUPS for alias in aliases]

# Terms short/generic enough ("gain", "sd") that plain substring matching
# would false-positive inside unrelated words ("again", "sdk"). For these,
# require a word boundary; longer, more specific terms keep cheap substring
# matching since collisions are effectively impossible.
_WORD_BOUNDARY_TERMS = {"gain", "sd", "mode"}


def _term_matches(term, text):
    if term in _WORD_BOUNDARY_TERMS:
        return re.search(r'\b' + re.escape(term) + r'\b', text) is not None
    return term in text


_CODE_CALL_RE = re.compile(r'([A-Za-z_]+)\s*\(([^)]*)\)')
_INSTRUCTIONAL_WORDS = {
    "step", "calculate", "find", "let", "suppose", "assume", "consider",
    "solve", "compute",
}

# Function-style formula notation is normal for these terms (e.g.
# "Entropy(D) = ...", "Gain(D, A) = ..."), unlike a stray code/constructor
# call ("Binarizer(35)"). Whitelist the function name so it isn't rejected
# by the code-call check below.
_KNOWN_FORMULA_FUNCTIONS = {"entropy", "gain", "gainratio", "gini", "informationgain", "splitinfo", "info"}


def _is_known_function_call(line):
    m = _CODE_CALL_RE.search(line)
    if not m:
        return False
    fname = re.sub(r'[^a-z]', '', m.group(1).lower())
    return fname in _KNOWN_FORMULA_FUNCTIONS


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
    # unless the function name is itself a known formula (Entropy(D)).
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


# FIX #14 (review round 2): slide boilerplate that carries no study
# content and shouldn't survive into notes.

_FORMULA_CATEGORIES = [
    ("Decision Trees / Information Theory",
     ["entropy", "information gain", "gain ratio", "split info", "gini", "gain"]),
    ("Central Tendency", ["mean", "median", "mode"]),
    ("Dispersion", ["variance", "std dev", "standard deviation", "range",
                     "iqr", "quartile", "sd"]),
    ("Relationships", ["correlation", "covariance"]),
    ("Scaling & Standardization", ["z-score", "z score"]),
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

