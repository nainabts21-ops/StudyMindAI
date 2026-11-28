"""
Document type classifier.

Runs after structure extraction. Uses multiple heuristic signals combined
into a confidence score, with an optional LLM-assisted tiebreaker via
Gemini if available. Falls back gracefully if no LLM is configured.

Output:
    {
        "primary": str,       # one of DOCUMENT_TYPES
        "confidence": float,  # 0.0 – 1.0
        "runner_up": str,
        "runner_up_confidence": float,
    }
"""

import re
import os
import logging
from collections import Counter

# ---------------------------------------------------------------------------
# Supported types
# ---------------------------------------------------------------------------
DOCUMENT_TYPES = [
    "resume_cv",
    "research_paper",
    "internship_report",
    "lecture_notes",
    "syllabus",
    "timetable",
    "technical_docs",
    "business_report",
    "book_chapter",
    "presentation",
    "general",
]

_TYPE_LABELS = {
    "resume_cv": "Resume / CV",
    "research_paper": "Research Paper",
    "internship_report": "Internship / Project Report",
    "lecture_notes": "Lecture Notes / Study Material",
    "syllabus": "Syllabus / Course Outline",
    "timetable": "Timetable / Schedule",
    "technical_docs": "Technical Documentation",
    "business_report": "Business / Financial Report",
    "book_chapter": "Book / Chapter",
    "presentation": "Presentation / Slides",
    "general": "General / Unknown",
}

CONFIDENCE_THRESHOLD = 0.40  # below this → use general strategy


# ---------------------------------------------------------------------------
# Signal extractors
# ---------------------------------------------------------------------------

def _extract_signals(pages):
    """
    Return a flat dict of signals derived from the structured page list.
    Every signal is normalised to [0, 1] or a boolean.
    """
    all_headings = []
    all_text_tokens = []
    total_text_chars = 0
    formula_count = 0
    code_block_count = 0
    table_row_count = 0
    image_count = 0
    list_block_count = 0
    slide_like_pages = 0
    total_pages = len(pages)
    page_texts = []

    for page in pages:
        page_text_parts = []
        for block in page.get("blocks", []):
            bt = block.get("block_type", block.get("type", ""))
            text = block.get("text", "").strip()
            if not text:
                continue
            page_text_parts.append(text)
            total_text_chars += len(text)
            tokens = re.findall(r'[a-z]{3,}', text.lower())
            all_text_tokens.extend(tokens)
            if bt == "heading":
                all_headings.append(text.lower())
            elif bt == "formula":
                formula_count += 1
            elif bt == "pseudocode":
                code_block_count += 1
            elif bt in ("list",):
                list_block_count += 1
        if page.get("image_count", 0) > 0:
            image_count += page["image_count"]
        page_text = " ".join(page_text_parts)
        page_texts.append(page_text)
        # Slide-like: few text chars but has blocks
        if 0 < total_text_chars < 500 and len(page.get("blocks", [])) >= 3:
            slide_like_pages += 1

    full_text = " ".join(page_texts).lower()
    heading_text = " ".join(all_headings)
    token_counter = Counter(all_text_tokens)

    # Average words per page (slide decks have few)
    avg_words_per_page = (
        len(all_text_tokens) / total_pages if total_pages else 0
    )

    return {
        "headings": all_headings,
        "heading_text": heading_text,
        "full_text": full_text,
        "tokens": token_counter,
        "avg_words_per_page": avg_words_per_page,
        "formula_density": formula_count / max(total_pages, 1),
        "code_density": code_block_count / max(total_pages, 1),
        "image_density": image_count / max(total_pages, 1),
        "list_density": list_block_count / max(total_pages, 1),
        "slide_ratio": slide_like_pages / max(total_pages, 1),
        "total_pages": total_pages,
        "total_text_chars": total_text_chars,
    }


# ---------------------------------------------------------------------------
# Per-type scoring functions
# ---------------------------------------------------------------------------

def _has(text, *patterns):
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)

def _count(text, *patterns):
    return sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))


def _score_resume(sig):
    s = 0.0
    t = sig["full_text"]
    h = sig["heading_text"]
    # Strong positive signals
    if _has(h, r'\bexperience\b', r'\bwork experience\b'):
        s += 0.30
    if _has(h, r'\beducation\b', r'\bacademic\b', r'\bqualification'):
        s += 0.25
    if _has(h, r'\bskills\b', r'\btechnical skills\b'):
        s += 0.20
    if _has(h, r'\bprojects?\b', r'\binternship\b'):
        s += 0.15
    if _has(h, r'\bachievement|certification|award|position'):
        s += 0.10
    if _has(t, r'\bcurriculum vitae\b', r'\bresume\b', r'\bcv\b'):
        s += 0.15
    # Contact info pattern
    if _has(t, r'\b[\w.+-]+@[\w-]+\.\w+\b'):
        s += 0.10
    if _has(t, r'\bgpa\b|\bcgpa\b|\bpercentage\b'):
        s += 0.10
    # Negative — research paper headings shouldn't be in a resume
    if _has(h, r'\babstract\b', r'\bmethodology\b', r'\bconclusion\b'):
        s -= 0.20
    return min(s, 1.0)


def _score_research_paper(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    strong = _count(h,
        r'\babstract\b', r'\bintroduction\b', r'\brelated work\b',
        r'\bmethodology\b', r'\bexperiments?\b', r'\bresults?\b',
        r'\bconclusion\b', r'\breferences?\b', r'\bliterature review\b',
    )
    s += min(strong * 0.12, 0.60)
    if _has(t, r'\bwe propose\b|\bour approach\b|\bour method\b|\bthis paper\b|\bthis work\b'):
        s += 0.15
    if _has(t, r'\[1\]|\[2\]|\[3\]|\bet al\.'):
        s += 0.10
    if sig["formula_density"] > 0.5:
        s += 0.10
    if _has(h, r'\bdataset\b|\bbaseline\b|\bbenchmark\b|\bablation\b'):
        s += 0.10
    if sig["total_pages"] >= 4:
        s += 0.05
    # Venue / DOI signals
    if _has(t, r'\bieee\b|\barxiv\b|\bacm\b|\bdoi\b|\bproceedings\b'):
        s += 0.10
    return min(s, 1.0)


def _score_internship_report(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if _has(h, r'\binternship\b|\btrainee\b|\bproject report\b'):
        s += 0.35
    strong = _count(h,
        r'\backnowledgement\b', r'\bobjective\b', r'\bscope\b',
        r'\bimplementation\b', r'\bconclusion\b', r'\btools\b',
    )
    s += min(strong * 0.08, 0.30)
    if _has(t, r'\bmentor\b|\bsupervisor\b|\bcompany\b|\borganization\b'):
        s += 0.10
    if _has(t, r'\bduration\b|\bweek\b|\bmonth\b') and _has(t, r'\binternship\b'):
        s += 0.10
    return min(s, 1.0)


def _score_lecture_notes(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if _has(h, r'\bdefinition\b|\bexample\b|\bproperties\b|\btheorem\b|\blemma\b|\bproof\b'):
        s += 0.20
    if _has(t, r'\blearning objectives?\b|\bby the end\b|\bafter this\b|\bstudents? will\b'):
        s += 0.15
    if _has(t, r'\blecture\b|\bslide\b|\bmodule\b|\btopic\b'):
        s += 0.10
    if sig["formula_density"] > 1.0:
        s += 0.15
    if _has(h, r'\badvantages?\b|\bdisadvantages?\b|\bcomparison\b|\bvs\b'):
        s += 0.10
    if sig["avg_words_per_page"] > 150:
        s += 0.10
    if _has(h, r'\bsummary\b|\bquiz\b|\breview\b|\bhomework\b|\bassignment\b'):
        s += 0.10
    return min(s, 1.0)


def _score_syllabus(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if _has(h, r'\bcourse outline\b|\bsyllabus\b|\bcurriculum\b'):
        s += 0.40
    if _has(t, r'\bcredit hours?\b|\bcredit units?\b|\blecture hours?\b'):
        s += 0.20
    if _has(h, r'\bunit\s+\d|\bmodule\s+\d|\bchapter\s+\d'):
        s += 0.15
    if _has(t, r'\bprerequisites?\b|\bcourse code\b|\bcourse title\b'):
        s += 0.15
    if _has(t, r'\btextbook\b|\breference books?\b|\brecommended books?\b'):
        s += 0.15
    strong = _count(h,
        r'\bunit\b', r'\bmodule\b', r'\btopics?\b', r'\bco\b', r'\bpo\b',
    )
    s += min(strong * 0.05, 0.15)
    return min(s, 1.0)


def _score_timetable(sig):
    s = 0.0
    t = sig["full_text"]
    h = sig["heading_text"]
    # Time pattern signals
    if len(re.findall(r'\d{1,2}:\d{2}\s*(am|pm)?', t, re.IGNORECASE)) >= 4:
        s += 0.35
    if len(re.findall(r'\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b', t, re.IGNORECASE)) >= 3:
        s += 0.30
    if _has(t, r'\broom\b|\bhall\b|\blaboratory\b|\blab\b|\bvenue\b') and _has(t, r'\d{1,2}:\d{2}'):
        s += 0.15
    if _has(h, r'\btimetable\b|\bschedule\b|\btime table\b'):
        s += 0.20
    return min(s, 1.0)


def _score_technical_docs(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if sig["code_density"] > 0.5:
        s += 0.25
    if _has(h, r'\bapi\b|\bendpoint\b|\bconfiguration\b|\binstallation\b|\bsetup\b'):
        s += 0.20
    if _has(t, r'\bhttp[s]?://\b|\bget\b.*\bpost\b|\bput\b.*\bdelete\b', r'\b(GET|POST|PUT|DELETE)\b'):
        s += 0.15
    if _has(h, r'\bdependencies\b|\brequirements?\b|\bparameters?\b|\breturns?\b'):
        s += 0.15
    if _has(t, r'\bversion\b.*\b\d+\.\d+', r'\bdeprecated\b|\bchangelog\b|\brelease\b'):
        s += 0.10
    if _has(t, r'\$\s+\w+|\b(npm|pip|yarn|docker|kubectl)\b|\bcommand\b.*\bterminal\b'):
        s += 0.10
    return min(s, 1.0)


def _score_business_report(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if _has(h, r'\bexecutive summary\b|\bkey findings\b|\bfinancial\b|\bmarket\b'):
        s += 0.25
    if _has(t, r'\brevenue\b|\bprofit\b|\bloss\b|\bquarter\b|\bfiscal\b|\bannual\b'):
        s += 0.20
    if _has(t, r'\$\s*\d|\brs\.?\s*\d|\b€\s*\d|\b£\s*\d'):
        s += 0.15
    if _has(h, r'\brecommendation\b|\brisk\b|\bforecast\b|\btrend\b|\bkpi\b'):
        s += 0.15
    if _has(t, r'\bstakeholder\b|\bboard\b|\bmanagement\b|\bceo\b|\bcfo\b'):
        s += 0.10
    return min(s, 1.0)


def _score_book_chapter(sig):
    s = 0.0
    h = sig["heading_text"]
    t = sig["full_text"]
    if _has(h, r'\bchapter\s+\d|\bpart\s+[IVX\d]|\bsection\s+\d'):
        s += 0.25
    if sig["total_pages"] >= 15:
        s += 0.15
    if _has(t, r'\bfigure\s+\d+\.\d+|\btable\s+\d+\.\d+'):
        s += 0.10
    if _has(h, r'\bexercises?\b|\bproblems?\b|\bsummary\b|\breview questions?\b'):
        s += 0.15
    if sig["avg_words_per_page"] > 300:
        s += 0.10
    return min(s, 1.0)


def _score_presentation(sig):
    s = 0.0
    t = sig["full_text"]
    h = sig["heading_text"]
    if sig["avg_words_per_page"] < 80:
        s += 0.20
    if sig["slide_ratio"] > 0.3:
        s += 0.20
    if sig["image_density"] > 0.5:
        s += 0.10
    if _has(h, r'\boutline\b|\bagenda\b|\bcontents?\b|\boverview\b|\bsummary\b'):
        s += 0.10
    if _has(t, r'\bthank you\b|\bquestions?\b|\bq&a\b'):
        s += 0.10
    return min(s, 1.0)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

_SCORERS = {
    "resume_cv":         _score_resume,
    "research_paper":    _score_research_paper,
    "internship_report": _score_internship_report,
    "lecture_notes":     _score_lecture_notes,
    "syllabus":          _score_syllabus,
    "timetable":         _score_timetable,
    "technical_docs":    _score_technical_docs,
    "business_report":   _score_business_report,
    "book_chapter":      _score_book_chapter,
    "presentation":      _score_presentation,
}


def classify_document(pages):
    """
    Classify the document type from structured page/block data.

    Returns:
        {
            "primary": str,
            "confidence": float,
            "runner_up": str,
            "runner_up_confidence": float,
            "label": str,          # human-readable primary label
        }
    """
    if not pages:
        return _make_result("general", 0.0, "general", 0.0)

    sig = _extract_signals(pages)
    scores = {dtype: scorer(sig) for dtype, scorer in _SCORERS.items()}

    # Sort descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    primary_type, primary_score = ranked[0]
    runner_up_type, runner_up_score = ranked[1] if len(ranked) > 1 else ("general", 0.0)

    # Resolve confusable pairs with explicit tiebreakers
    primary_type, primary_score = _resolve_confusables(
        primary_type, primary_score,
        runner_up_type, runner_up_score,
        sig,
    )

    # Below threshold → fall back to general
    if primary_score < CONFIDENCE_THRESHOLD:
        primary_type = "general"
        primary_score = max(primary_score, 0.0)

    return _make_result(primary_type, primary_score, runner_up_type, runner_up_score)


def _make_result(primary, conf, runner_up, runner_up_conf):
    return {
        "primary": primary,
        "confidence": round(conf, 3),
        "runner_up": runner_up,
        "runner_up_confidence": round(runner_up_conf, 3),
        "label": _TYPE_LABELS.get(primary, "General / Unknown"),
    }


def _resolve_confusables(primary, primary_score, runner_up, runner_up_score, sig):
    """
    Handle pairs that often confuse heuristics.
    Returns potentially updated (primary, score).
    """
    pair = frozenset([primary, runner_up])

    # Resume vs internship report
    if pair == frozenset(["resume_cv", "internship_report"]):
        h = sig["heading_text"]
        t = sig["full_text"]
        if _has(h, r'\binternship\b') and _has(t, r'\bcompany\b|\borganization\b|\bmentor\b'):
            # Has internship content in body — lean toward internship report
            if primary == "resume_cv" and runner_up_score > primary_score * 0.7:
                return "internship_report", runner_up_score
        # Resume typically has an email and multiple short bullet sections
        if _has(t, r'\b[\w.+-]+@[\w-]+\.\w+\b') and not _has(sig["heading_text"], r'\binternship\b'):
            return "resume_cv", primary_score

    # Research paper vs lecture notes
    if pair == frozenset(["research_paper", "lecture_notes"]):
        h = sig["heading_text"]
        t = sig["full_text"]
        if _has(h, r'\babstract\b') and _has(t, r'\bthis paper\b|\bwe propose\b|\bwe present\b'):
            return "research_paper", max(primary_score, 0.55)
        if _has(h, r'\bdefinition\b') and not _has(t, r'\bthis paper\b'):
            return "lecture_notes", max(primary_score, 0.50)

    # Syllabus vs timetable
    if pair == frozenset(["syllabus", "timetable"]):
        t = sig["full_text"]
        if len(re.findall(r'\d{1,2}:\d{2}', t)) >= 6:
            return "timetable", max(primary_score, 0.55)
        return "syllabus", max(primary_score, 0.50)

    # Technical docs vs business report
    if pair == frozenset(["technical_docs", "business_report"]):
        if sig["code_density"] > 0.3:
            return "technical_docs", max(primary_score, 0.50)

    return primary, primary_score
