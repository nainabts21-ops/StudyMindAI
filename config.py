"""
StudyMindAI runtime configuration flags.
Every layout, heading, metadata, strategy, takeaway, and rendering rule is
behind a flag here. Set the env var to "0" to disable any rule.

Layout / block-typing flags (env var → default ON):
  STUDYMIND_RULE_STANDALONE_HEADING      short line ≥1.15× font → heading
  STUDYMIND_RULE_ALLCAPS_HEADING         all-caps multi-word → heading
  STUDYMIND_RULE_METADATA_BLOCK          email/DOI/copyright → metadata type
  STUDYMIND_RULE_SINGLE_PAGE_HEADER      skip running-header on 1-page docs
  STUDYMIND_RULE_EQUATION_BLOCK          math-symbol / operator-density → equation type
  STUDYMIND_RULE_CODE_BLOCK              monospace / brace / terminator → code type
  STUDYMIND_RULE_TABLE_BLOCK             aligned columns / ruling lines → table type
  STUDYMIND_RULE_CAPTION_BLOCK           "Figure N" / "Table N" prefix → caption type
  STUDYMIND_RULE_COLON_LABEL_NOT_HEADING short colon-ending line rejected as heading

Rendering flags (env var → default ON):
  STUDYMIND_RULE_CODE_RENDER             code/pseudocode in fenced blocks
  STUDYMIND_RULE_EQUATION_RENDER         equations as math bundles with label+defs
  STUDYMIND_RULE_TABLE_RENDER            tables as Markdown tables (fallback code block)
  STUDYMIND_RULE_IMAGE_PLACEHOLDER       image block → visible placeholder
  STUDYMIND_RULE_UNCERTAINTY_LOG         named uncertain-items list at document end
  STUDYMIND_RULE_BULLET_SPLIT            split multi-bullet lines into one-per-line

Summarisation flags (env var → default ON):
  STUDYMIND_RULE_PRESERVE_STRUCTURE      resume/CV: bullets verbatim, no sub-headers
  STUDYMIND_RULE_SECTION_REVISION        per-section revision bullets
  STUDYMIND_RULE_STRATEGY_TAKEAWAYS      Key Takeaways section per strategy setting
"""
import os

def _flag(name: str, default: bool = True) -> bool:
    return os.environ.get(name, "1" if default else "0").strip() != "0"

# Layout / block-typing
RULE_STANDALONE_HEADING = _flag("STUDYMIND_RULE_STANDALONE_HEADING")
RULE_ALLCAPS_HEADING    = _flag("STUDYMIND_RULE_ALLCAPS_HEADING")
RULE_METADATA_BLOCK     = _flag("STUDYMIND_RULE_METADATA_BLOCK")
RULE_SINGLE_PAGE_HEADER = _flag("STUDYMIND_RULE_SINGLE_PAGE_HEADER")
RULE_EQUATION_BLOCK     = _flag("STUDYMIND_RULE_EQUATION_BLOCK")
RULE_CODE_BLOCK         = _flag("STUDYMIND_RULE_CODE_BLOCK")
RULE_TABLE_BLOCK        = _flag("STUDYMIND_RULE_TABLE_BLOCK")
RULE_CAPTION_BLOCK      = _flag("STUDYMIND_RULE_CAPTION_BLOCK")

# Content-guard / lecture-template rules
RULE_LABEL_GATING       = _flag("STUDYMIND_RULE_LABEL_GATING")       # structural label check
RULE_STRIP_STRAY_DOT    = _flag("STUDYMIND_RULE_STRIP_STRAY_DOT")    # remove stray trailing dot
RULE_SLIDE_DETECT       = _flag("STUDYMIND_RULE_SLIDE_DETECT")       # slide deck layout detection
RULE_MATH_UNICODE_NORM  = _flag("STUDYMIND_RULE_MATH_UNICODE_NORM")  # math alphanumeric -> ASCII
RULE_LEAD_IN_PLACEHOLDER = _flag("STUDYMIND_RULE_LEAD_IN_PLACEHOLDER")  # placeholder when lead-in has no equation
RULE_REFERENCE_ROUTING  = _flag("STUDYMIND_RULE_REFERENCE_ROUTING")    # reference blocks get own References heading

# Resume-specific rendering rules
RULE_RESUME_DETAILS_SECTION = _flag("STUDYMIND_RULE_RESUME_DETAILS_SECTION")  # keep metadata as Details
RULE_RESUME_HEADING_LINES   = _flag("STUDYMIND_RULE_RESUME_HEADING_LINES")    # heading on own line
RULE_TILDE_NORM             = _flag("STUDYMIND_RULE_TILDE_NORM")              # U+02DC->~ near digits

# Summarisation
RULE_PRESERVE_STRUCTURE = _flag("STUDYMIND_RULE_PRESERVE_STRUCTURE")
RULE_SECTION_REVISION   = _flag("STUDYMIND_RULE_SECTION_REVISION")
RULE_STRATEGY_TAKEAWAYS = _flag("STUDYMIND_RULE_STRATEGY_TAKEAWAYS")
RULE_COLON_LABEL_NOT_HEADING = _flag("STUDYMIND_RULE_COLON_LABEL_NOT_HEADING")
# When ON: a short line ending with ":" is rejected as a heading by the
# standalone-label and fallback heading rules (inline labels like "Note:"
# are not section headings). The strong/bold heading rules already exclude
# colon endings unconditionally.

# Rendering rules
RULE_CODE_RENDER         = _flag("STUDYMIND_RULE_CODE_RENDER")        # code/pseudocode in fenced blocks
RULE_EQUATION_RENDER     = _flag("STUDYMIND_RULE_EQUATION_RENDER")    # equations as math bundles
RULE_TABLE_RENDER        = _flag("STUDYMIND_RULE_TABLE_RENDER")       # tables as Markdown tables
RULE_IMAGE_PLACEHOLDER   = _flag("STUDYMIND_RULE_IMAGE_PLACEHOLDER")  # image → visible placeholder
RULE_UNCERTAINTY_LOG     = _flag("STUDYMIND_RULE_UNCERTAINTY_LOG")    # named uncertain-items list
RULE_BULLET_SPLIT        = _flag("STUDYMIND_RULE_BULLET_SPLIT")       # split multi-bullet lines

# Local summarization (DistilBART) rules — only active when LLM_PROVIDER=local
RULE_LOCAL_NUMBER_CHECK  = _flag("STUDYMIND_RULE_LOCAL_NUMBER_CHECK")  # reject summary that alters/adds numbers
RULE_LOCAL_VERBATIM_CHECK = _flag("STUDYMIND_RULE_LOCAL_VERBATIM_CHECK") # reject verbatim-copy summaries
RULE_LOCAL_REPETITION    = _flag("STUDYMIND_RULE_LOCAL_REPETITION")    # no_repeat_ngram_size=3 in DistilBART
RULE_GEOMETRY_JOIN       = _flag("STUDYMIND_RULE_GEOMETRY_JOIN")        # join wrapped continuation blocks by geometry
RULE_OUTLINE_MODE        = _flag("STUDYMIND_RULE_OUTLINE_MODE")         # slide/lecture: verbatim bullets, no selection
