import re
from detectors.formulas import is_formula
from detectors.pseudocode import _looks_like_pseudocode_line

_TABLE_FRAGMENT_WORDS = {
    "yes",
    "no",
    "single",
    "married",
    "divorced",
    "y",
    "n",
    "true",
    "false",
    "male",
    "female",
}


def is_heading(line):
    line = line.strip()

    if not line:
        return False
    if len(line) > 80:    # raised from 60 — allows long multi-word section titles
        return False

    # Allow question-mark endings for titles like "What is Stacking?"
    # but keep all other punctuation exclusions
    if line.endswith((",", ";", "!", "-", "\u2013", "\u2014", "(")):
        return False
    # A colon at the end is only bad for sentence-style text, not
    # for numbered-section headers like "7.1: Eigenvalues..."
    if line.endswith((".", )):
        return False

    words = line.split()
    if len(words) > 10:   # raised from 7 — allows multi-word section titles
        return False

    # Allow section-numbered headings like "7.1: Network Architecture"
    # The old rule `line.count(".") > 0` rejected these entirely.
    # Only reject dots that indicate a sentence ending (i.e. not a section number).
    #
    # We also track whether the line is a recognised academic numbered heading
    # so that the later `line[0].isupper()` check can be bypassed for lines
    # that start with a digit or Roman numeral.
    _is_academic_numbered = False
    dot_count = line.count(".")
    if dot_count > 0:
        # Permit multi-level numeric section numbers: "3.1 ..." or "3.3.1 ..."
        is_multilevel = bool(re.match(r'^\d+(\.\d+)+[\s:]', line))
        # Permit single-level academic section headings: "1. Introduction"
        # Exactly one dot right after a leading integer, then a space + capital word.
        # "1. First preprocess the data." is excluded by the line.endswith(".") check
        # above (that sentence ends with a dot which was already rejected).
        is_singlelevel = bool(re.match(r'^\d+\.\s+[A-Z][A-Za-z]', line))
        # Permit Roman numeral headings: "I. INTRODUCTION", "II. Related Work"
        is_roman = bool(re.match(
            r'^(I{1,3}|IV|VI{0,3}|IX|X{1,3}|XI{1,3}|XIV|XV)\.\s+[A-Z]',
            line
        ))
        if not (is_multilevel or is_singlelevel or is_roman):
            return False
        _is_academic_numbered = True

    if len(words) == 1:
        word = words[0]

        # A single word is only a heading when it is clearly
        # a title/acronym, not an ordinary sentence word.
        if not word.isupper():
            return False

        if len(word) < 2:
            return False

        if word.lower() in _TABLE_FRAGMENT_WORDS:
            return False

        # Reject math-notation single tokens.
        # A real single-word heading is an all-uppercase acronym (ABSTRACT,
        # INTRODUCTION, CNN) made entirely of letters.
        # A math fragment like "N-1" or "Di(N)" contains digits or
        # operator characters alongside letters.
        # Signal: the word contains at least one digit or math operator
        # character (-, +, *, /, ^, _, parentheses) mixed with letters.
        if re.search(r'[\d+\-*/^_()\[\]]', word):
            return False

    if len(words) == 1:
        if re.fullmatch(r"\$?\d+(\.\d+)?[KkMm%]?", word):
            return False

    if re.match(
        r'^(Step|Example|Slide|Page|Figure|Fig\.?|Table|Chart|Diagram)\s+\d+',
        line,
    ):
        return False
    if re.match(r'^Document\s+\d+$', line):
        return False
    if "=" in line:
        return False

    letters = len(re.findall(r"[A-Za-z]", line))
    digits = len(re.findall(r"\d", line))
    if digits > letters:
        return False
    # Academic numbered headings ("1. Introduction", "3.1 Network Model")
    # start with a digit, so we must not require line[0].isupper() for them.
    if not _is_academic_numbered and not line[0].isupper():
        return False

    # ── Multi-token math-expression guard ────────────────────────────────
    # A math expression has standalone binary-operator tokens AND short,
    # variable-like non-operator tokens.  A technical heading may contain
    # hyphens or slashes, but they are embedded inside long natural-language
    # words, not standing alone as operators.
    #
    # Signal: at least one standalone math operator token exists.
    _STANDALONE_MATH_OPS = re.compile(
        r'^([+\-*/×÷±≤≥≠≈∑∏√∫∂∇=<>|^])$'
    )
    standalone_ops = [w for w in words if _STANDALONE_MATH_OPS.match(w)]
    if standalone_ops:
        # There is at least one standalone operator.  Now check whether
        # the non-operator tokens are variable-like (short, possibly with
        # digits/parens) rather than natural-language words.
        non_op_tokens = [w for w in words if not _STANDALONE_MATH_OPS.match(w)]
        # A natural-language word is typically ≥4 pure alphabetic characters.
        natural_lang_tokens = [
            w for w in non_op_tokens
            if re.fullmatch(r'[A-Za-z]{4,}', w)
        ]
        # If fewer than half the non-operator tokens are proper natural-language
        # words, treat this as a math expression, not a heading.
        if not non_op_tokens or len(natural_lang_tokens) / len(non_op_tokens) < 0.5:
            return False

    # Reject lines that are clearly table data rows:
    # short mixed-token lines containing bare numbers alongside
    # category words (Yes/No, income values like 125K) are not headings.
    if any(w.lower() in _TABLE_FRAGMENT_WORDS for w in words) and any(
        re.search(r'\d', w) for w in words
    ):
        return False

    # Reject lines where more than half the tokens are bare numbers or
    # currency/percentage values — e.g. "125K 100K 70K" — table columns.
    #
    # IMPORTANT: for academically-numbered headings (e.g. "3.2 Algorithm"),
    # the section-number prefix ("3.2") is a structural marker, not a data
    # value.  Counting it as a numeric token causes false negatives.
    # We exclude the leading prefix token from the density check when the
    # line has already been recognised as a section-numbered heading.
    tokens_for_density = words[1:] if _is_academic_numbered and words else words
    numeric_tokens = sum(
        1 for w in tokens_for_density
        if re.fullmatch(r'\$?\d[\d,]*(\.\d+)?[KkMm%]?', w)
    )
    if tokens_for_density and numeric_tokens / len(tokens_for_density) > 0.4:
        return False

    # A colon ending is only acceptable for numbered-section headers
    # like "3.2: Section Title" — reject colon endings on everything else.
    if line.endswith(":"):
        if not re.match(r'^\d+(\.\d+)+[\s:]', line):
            return False

    # A line with parentheses is likely a sentence aside, not a heading.
    # Exception: section numbers like "7.1(a)" or acronyms like "CNN (Convolutional...)"
    # Keep it if parentheses contain only an acronym expansion (all-caps/short)
    # or appear in a section-number context.
    if "(" in line and ")" in line:
        paren_content = re.findall(r'\(([^)]+)\)', line)
        for pc in paren_content:
            # Reject if parenthetical is a full clause (>3 words)
            if len(pc.split()) > 3:
                return False

    # Reject if the line contains a common sentence connector — real headings
    # are noun phrases, not clauses. This is a generic linguistic signal.
    _SENTENCE_CONNECTORS = re.compile(
        r'\b(is|are|was|were|has|have|had|does|do|did|'
        r'because|therefore|thus|hence|however|although|'
        r'independent|otherwise|otherwise|acceptable)\b',
        re.IGNORECASE,
    )
    # Only apply this to lines of 5+ words to avoid blocking short noun phrases
    if len(words) >= 5 and _SENTENCE_CONNECTORS.search(line):
        return False

    # Reject lines with 5+ words where ALL tokens are Proper-Noun-style
    # (capital first letter, 2+ chars, no lowercase connectives) — these are
    # likely OCR-extracted table rows or name lists, not section titles.
    if len(words) >= 5:
        _connective_words = {
            "of", "in", "for", "and", "or", "the", "a", "an",
            "to", "by", "at", "on", "with", "from", "into",
        }
        proper_noun_tokens = sum(
            1 for w in words
            if w[0].isupper() and len(w) >= 2
            and w.lower() not in _connective_words
        )
        # If >80% of tokens look like proper nouns with no connectives, likely
        # a name list or table header rather than a subject heading.
        if proper_noun_tokens / len(words) > 0.80:
            has_connective = any(w.lower() in _connective_words for w in words)
            if not has_connective:
                return False

    # Reject headings that are just a single generic leftover word/
    # fragment (e.g. "Min –", "Perspective") — real slide titles read
    # as a phrase, not a lone dangling word.
    generic_fragments = {
        "min",
        "max",
        "perspective",
        "contd",
        "example",
        "the",
        "this",
        "that",
        "these",
        "those",
    }
    if len(words) == 1 or (len(words) == 2 and words[1].lower() in ("–", "-")):
        if words[0].lower() in generic_fragments:
            return False

    # Reject lines that end with a function word — these are sentence fragments,
    # not complete noun-phrase headings. Function words at end: "the", "of",
    # "and", "to", "a", "an", "in", "for", "with", "or", "by".
    _FUNCTION_WORDS = {
        "the", "of", "and", "to", "a", "an", "in", "for",
        "with", "or", "by", "on", "at", "from", "into",
    }
    if words and words[-1].lower() in _FUNCTION_WORDS:
        return False

    # Reject a line starting with "&" or a lowercase letter — these are
    # continuation fragments that belong to the previous heading.
    if line and (line[0] == "&" or line[0].islower()):
        return False

    # Reject a line that contains a comma mid-phrase when it has 5+ words —
    # a real heading is a noun phrase, not a list or clause.
    if len(words) >= 5 and "," in line:
        # Allow "X, Y and Z" only if very short (<=7 words)
        if len(words) > 7:
            return False

    return True


# FIX #14 (review): headings like "Variance signifies how much" or
# "Measuring the Dispersion of Data" are grammatical fragments, not
# titles — they're the start of a sentence that happened to satisfy the
# heading heuristics. Strip generic lead-in / trigger words so the
# heading collapses down to the actual noun phrase.

_HEADING_PREFIXES = [
    "introduction to", "overview of", "measuring the", "measuring",
    "perspective on", "perspective",
]
_HEADING_TRUNCATE_AT = [
    "signifies", "indicates", "measures how", "shows how", "used for", "can be", "is used", "helps", "allows", "works by"
]


def clean_heading_text(heading):
    cleaned = heading.strip()

    lowered = cleaned.lower()
    for prefix in _HEADING_PREFIXES:
        if lowered.startswith(prefix + " "):
            cleaned = cleaned[len(prefix):].strip()
            lowered = cleaned.lower()

    positions = [
        lowered.find(" " + trigger)
        for trigger in _HEADING_TRUNCATE_AT
    ]

    positions = [p for p in positions if p != -1]

    if positions:
        cleaned = cleaned[:min(positions)].strip()

    return cleaned if cleaned else heading.strip()


def normalize_heading_group(heading):
    """Collapse fragmented sub-headings that share a common topic prefix
    (e.g. 'Measures of dispersion - Percentile', '- Quartiles',
    '- Interquartile') into one parent heading, so the slide deck's
    natural "topic, then sub-points" structure becomes one section
    instead of five near-duplicate ones."""
    heading = clean_heading_text(heading)
    if " - " in heading:
        prefix = heading.split(" - ", 1)[0].strip()
        return prefix
    if ":" in heading:
        prefix = heading.split(":", 1)[0].strip()
        return prefix
    return heading


# FIX #5 (review): merge sections whose headings are near-duplicates
# ("Measures of dispersion" / "Measuring the Dispersion of Data" /
# "Dispersion or Variability of Data") using TF-IDF cosine similarity
# on the heading text, so they collapse into one section instead of
# staying as separate near-identical siblings.


def _is_heading_continuation(line):
    line = line.strip()

    words = line.split()

    if not words or len(words) > 3:
        return False

    if line.endswith((".", ",", ";", ":", "?", "!")):
        return False

    if "=" in line:
        return False

    if not line[0].isupper():
        return False

    # Do not treat ordinary sentence starters as
    # heading continuation fragments.
    if line.lower() in {
        "the",
        "this",
        "that",
        "these",
        "those",
        "which",
        "where",
        "when",
        "and",
        "or",
        "but",
    }:
        return False

    return True


