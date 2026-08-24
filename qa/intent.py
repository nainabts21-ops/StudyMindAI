import re

_LIST_INTENT_RE = re.compile(
    r"\b(list|advantages|disadvantages|benefits|drawbacks|types of|examples of|which technologies|which datasets|which algorithms)\b",
    re.IGNORECASE,
)



_INTENT_FACTUAL = re.compile(
    r'\b(what is|what are|define|who is|which is|name the|what does .{1,30} mean)\b',
    re.IGNORECASE,
)
_INTENT_EXPLANATION = re.compile(
    r'\b(explain|describe|elaborate|tell me about|what do you mean by)\b',
    re.IGNORECASE,
)
_INTENT_HOW = re.compile(
    r'\b(how does|how do|how is|how are|how can|how should|how to)\b',
    re.IGNORECASE,
)
_INTENT_WHY = re.compile(
    r'\b(why is|why are|why does|why do|why should|what is the reason|'
    r'what causes|what makes)\b',
    re.IGNORECASE,
)
_INTENT_FORMULA = re.compile(
    r'\b(formula|equation|expression|calculate|formula for|'
    r'variable|what does .{1,20} stand for|what is .{1,20} in the formula)\b',
    re.IGNORECASE,
)
_INTENT_DERIVATION = re.compile(
    r'\b(derive|derivation|derived|proof|prove|where does .{1,30} come from)\b',
    re.IGNORECASE,
)
_INTENT_COMPARISON = re.compile(
    r'\b(difference between|compare|versus|vs\.?|contrast|'
    r'distinguish|similarities|advantages|disadvantages)\b',
    re.IGNORECASE,
)
_INTENT_ALGORITHM = re.compile(
    r'\b(algorithm|steps|procedure|pseudocode|how to perform|'
    r'explain the steps|explain this algorithm|step by step)\b',
    re.IGNORECASE,
)
_INTENT_SUMMARY = re.compile(
    r'\b(summarize|summary|summarise|give me the main points|overview)\b',
    re.IGNORECASE,
)
_INTENT_REVISION = re.compile(
    r'\b(revision|revise|quick revision|key points|what should I remember|'
    r'important points|cheat sheet)\b',
    re.IGNORECASE,
)


def _detect_question_intent(question):
    """
    Return one of: FACTUAL | EXPLANATION | HOW | WHY | FORMULA |
                   DERIVATION | COMPARISON | LIST | ALGORITHM |
                   SUMMARY | REVISION | GENERAL
    Uses deterministic regex — no model needed.
    """
    q = question.strip()
    if _INTENT_REVISION.search(q):    return "REVISION"
    if _INTENT_SUMMARY.search(q):     return "SUMMARY"
    if _INTENT_ALGORITHM.search(q):   return "ALGORITHM"
    if _INTENT_COMPARISON.search(q):  return "COMPARISON"
    if _INTENT_DERIVATION.search(q):  return "DERIVATION"
    if _INTENT_FORMULA.search(q):     return "FORMULA"
    if _INTENT_WHY.search(q):         return "WHY"
    if _INTENT_HOW.search(q):         return "HOW"
    if _INTENT_EXPLANATION.search(q): return "EXPLANATION"
    if _INTENT_FACTUAL.search(q):     return "FACTUAL"
    if _LIST_INTENT_RE.search(q):     return "LIST"
    return "GENERAL"


