"""
Adaptive summarization strategy registry.

Each strategy defines:
  - section_plan: ordered list of preferred section names (emitted only
    when source content supports them)
  - prompt_rules: list of plain-text rules injected into the section
    prompt (used when an LLM is available, ignored otherwise)
  - section_filters: callable(heading, lines) → bool — whether to emit
    this section given the actual content found
  - post_process: callable(doc_type, section_notes) → section_notes —
    final assembly pass
  - show_revision: bool — whether to append Quick Revision / Key Takeaways
  - heading_title: str — the H1 to use for the output
"""

from __future__ import annotations
from typing import Callable, List, Optional, Tuple

SectionNote = Tuple[str, str]       # (heading, body markdown)
SectionFilter = Callable[[str, list], bool]


class Strategy:
    def __init__(
        self,
        doc_type: str,
        heading_title: str,
        section_plan: List[str],
        show_revision: bool = False,
        show_key_takeaways: bool = False,
        min_section_words: int = 20,
        preserve_structure: bool = False,  # True = keep bullets/fields verbatim, no sub-headers
        outline_mode: bool = False,        # True = verbatim bullets, no ranking/selection/BART
        detail_guidance: str = "",
        global_rules: Optional[List[str]] = None,
    ):
        self.doc_type = doc_type
        self.heading_title = heading_title
        self.section_plan = section_plan
        self.show_revision = show_revision
        self.show_key_takeaways = show_key_takeaways
        self.min_section_words = min_section_words
        self.preserve_structure = preserve_structure
        self.outline_mode = outline_mode
        self.detail_guidance = detail_guidance
        self.global_rules = global_rules or []

    def should_emit_section(self, heading: str, lines: list) -> bool:
        """Return False to suppress an empty or irrelevant section."""
        body = " ".join(lines)
        return len(body.split()) >= self.min_section_words

    def post_process_notes(self, section_notes: List[SectionNote]) -> List[SectionNote]:
        """Remove empty / duplicate notes after generation."""
        seen_bodies = set()
        out = []
        for heading, body in section_notes:
            if not body.strip():
                continue
            # Drop sections whose body is essentially the same as a previous one
            key = body.strip()[:120].lower()
            if key in seen_bodies:
                continue
            seen_bodies.add(key)
            out.append((heading, body))
        return out


# ---------------------------------------------------------------------------
# Strategy definitions per document type
# ---------------------------------------------------------------------------

_STRATEGIES: dict[str, Strategy] = {}


def register(strategy: Strategy):
    _STRATEGIES[strategy.doc_type] = strategy
    return strategy


# --- Resume / CV ---
register(Strategy(
    doc_type="resume_cv",
    heading_title="Resume Summary",
    section_plan=[
        "Candidate Information",
        "Education",
        "Work Experience",
        "Internships",
        "Projects",
        "Technical Skills",
        "Achievements & Certifications",
        "Positions of Responsibility",
    ],
    show_revision=False,
    show_key_takeaways=False,
    min_section_words=5,
    preserve_structure=True,
    detail_guidance="Preserve every bullet, name, date, metric, and technology exactly. Resumes are already concise — retain all details without truncation.",
    global_rules=[
        "Preserve exact names, dates, institutions, GPA values, and technologies.",
        "Keep each bullet under its own section. Do not reorder or merge bullet points.",
        "Do not add lecture-note sub-headers like Definition or Explanation.",
        "Do not exaggerate or invent achievements.",
        "Do not add revision notes or key takeaways.",
    ],
))

# --- Research Paper ---
register(Strategy(
    doc_type="research_paper",
    heading_title="Research Paper Summary",
    section_plan=[
        "Title / Authors / Venue",
        "Abstract",
        "Problem & Motivation",
        "Objectives",
        "Background / Related Work",
        "Research Gap",
        "Contributions / Novelty",
        "Methodology",
        "Dataset & Preprocessing",
        "Experimental Setup",
        "Evaluation Metrics",
        "Results",
        "Discussion",
        "Limitations",
        "Conclusion",
        "References",
    ],
    show_revision=False,
    show_key_takeaways=False,
    min_section_words=15,
    detail_guidance="Definitions, equations, results, and algorithms deserve full detail. Background and related-work surveys should be grouped and compressed more than primary contributions. Exact numeric results must be preserved verbatim.",
    global_rules=[
        "Attribute all claims to the authors (use 'the authors report/propose').",
        "Preserve exact numeric results with their experimental conditions.",
        "Preserve equation labels, algorithm names, and citation markers [1], [2].",
        "Never claim superiority or novelty unless the paper explicitly states it.",
        "Do not mix literature review, methodology, results, and conclusion.",
    ],
))

# --- Internship / Project Report ---
register(Strategy(
    doc_type="internship_report",
    heading_title="Internship / Project Report Summary",
    section_plan=[
        "Title & Internship Details",
        "Abstract / Executive Summary",
        "Introduction / Problem Statement",
        "Objectives & Scope",
        "Background / Literature Review",
        "Proposed Approach",
        "Methodology",
        "Tools & Technologies",
        "Architecture & Implementation",
        "Experiments & Evaluation",
        "Results & Analysis",
        "Challenges & Limitations",
        "Conclusion & Future Work",
    ],
    show_revision=False,
    show_key_takeaways=True,
    min_section_words=15,
    detail_guidance="Technical implementation details, tools, metrics, and results deserve full detail. Introductory and background sections can be more concise.",
    global_rules=[
        "Follow the report's actual section hierarchy.",
        "Preserve technical details, figures, tables, metrics, and dates.",
        "Do not invent activities or achievements.",
    ],
))

# --- Lecture Notes ---
register(Strategy(
    doc_type="lecture_notes",
    heading_title="Study Notes",
    section_plan=[],           # Follow the document's own headings
    show_revision=True,        # suppressed at runtime when outline_mode=True
    show_key_takeaways=True,
    min_section_words=20,
    outline_mode=True,
    global_rules=[
        "Keep unrelated topics in separate sections.",
        "Preserve derivations, definitions, matrices, and notation.",
        "Only add revision points for this document type.",
    ],
))

# --- Syllabus ---
register(Strategy(
    doc_type="syllabus",
    heading_title="Course Outline Summary",
    section_plan=[
        "Course Title & Code",
        "Course Description",
        "Learning Objectives",
        "Learning Outcomes",
        "Units / Modules",
        "Assessment",
        "Recommended Books & References",
    ],
    show_revision=False,
    show_key_takeaways=False,
    min_section_words=5,
    outline_mode=True,
    global_rules=[
        "Keep references separate from topic content.",
        "Do not add lecture content or explanations.",
    ],
))

# --- Timetable ---
register(Strategy(
    doc_type="timetable",
    heading_title="Schedule Summary",
    section_plan=[
        "Schedule",
    ],
    show_revision=False,
    show_key_takeaways=False,
    min_section_words=2,
    global_rules=[
        "Never infer missing time slots.",
        "Render as a table: Day/Date | Time | Subject | Room | Instructor.",
    ],
))

# --- Technical Docs ---
register(Strategy(
    doc_type="technical_docs",
    heading_title="Technical Documentation Summary",
    section_plan=[
        "Overview & Architecture",
        "Components",
        "APIs & Endpoints",
        "Parameters & Return Values",
        "Commands & Configuration",
        "Dependencies & Versions",
        "Workflows",
        "Setup & Installation",
        "Troubleshooting",
    ],
    show_revision=False,
    show_key_takeaways=False,
    min_section_words=10,
    global_rules=[
        "Keep code, commands, and identifiers byte-exact inside code blocks.",
    ],
))

# --- Business / Financial Report ---
register(Strategy(
    doc_type="business_report",
    heading_title="Business Report Summary",
    section_plan=[
        "Executive Summary",
        "Objectives",
        "Key Findings",
        "Financial Figures",
        "Trends & Comparisons",
        "Assumptions",
        "Risks",
        "Recommendations",
        "Limitations",
    ],
    show_revision=False,
    show_key_takeaways=True,
    min_section_words=10,
    global_rules=[
        "Keep all numbers with their units and context.",
        "Do not round or paraphrase financial figures.",
    ],
))

# --- Book / Chapter ---
register(Strategy(
    doc_type="book_chapter",
    heading_title="Chapter Summary",
    section_plan=[],           # Follow the chapter's own hierarchy
    show_revision=False,
    show_key_takeaways=True,
    min_section_words=20,
    global_rules=[
        "Never mix content from different chapters.",
        "Preserve definitions, theorems, and examples separately.",
    ],
))

# --- Presentation ---
register(Strategy(
    doc_type="presentation",
    heading_title="Presentation Summary",
    section_plan=[],           # Follow slide titles as sections
    show_revision=False,
    show_key_takeaways=False,  # outline mode: no takeaways
    min_section_words=5,
    outline_mode=True,
    global_rules=[
        "Each slide or section is its own block.",
        "Keep speaker notes if present.",
    ],
))

# --- General / Unknown ---
register(Strategy(
    doc_type="general",
    heading_title="Document Summary",
    section_plan=[],           # Follow the document's own headings
    show_revision=False,
    show_key_takeaways=True,
    min_section_words=20,
    global_rules=[
        "Use the document's own heading structure.",
        "Do not force a template.",
    ],
))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_strategy(doc_type: str) -> Strategy:
    """Return the strategy for the given type, falling back to general."""
    return _STRATEGIES.get(doc_type, _STRATEGIES["general"])


def list_strategies() -> list[str]:
    return list(_STRATEGIES.keys())
