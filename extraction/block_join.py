"""
Geometry-based block continuation join.
Joins block B to the previous block A (same page) when structural
signals indicate B is a wrapped continuation of A.
Subject-neutral: uses only layout geometry and punctuation structure.
Gated by STUDYMIND_RULE_GEOMETRY_JOIN (default ON).
"""
import re
import config as _cfg

# Block types that must never be joined across a boundary
_NO_JOIN_TYPES = {"heading", "code", "pseudocode", "equation", "formula",
                  "table", "caption", "metadata", "image", "image_ref",
                  "running_header", "running_footer"}

# Function words whose presence at the end of A signals continuation
_FUNCTION_WORDS = {
    "the", "of", "and", "to", "a", "an", "in", "for",
    "with", "by", "from", "at", "on", "as", "or",
}

# Terminal punctuation that signals A is complete (no continuation)
_TERMINAL = set(".?!:")

# Bullet/list start patterns — blocks starting with these are NOT joined
_BULLET_RE = re.compile(r'^\s*[\u2022\u00b7\u25aa\u25b8\u2023\u25e6\-]|\s*\d+[).]\s')


def _last_word(text: str) -> str:
    """Return the last whitespace-separated token of text."""
    tokens = text.rstrip().split()
    return tokens[-1].lower() if tokens else ""


def _first_char(text: str) -> str:
    s = text.lstrip()
    return s[0] if s else ""


def _is_continuation(a_text: str, b_text: str,
                     a_bbox, b_bbox,
                     a_fs: float, b_fs: float,
                     gap: float, line_height: float) -> bool:
    """
    Return True when block B looks like a wrapped continuation of block A.

    All of the following must hold:
      - Vertical gap < 0.6 * line_height
      - Font sizes match within 0.5pt
      - Neither block starts with a bullet glyph or numbering
      - At least ONE continuation signal:
          (a) B starts with a lowercase letter
          (b) A ends with a comma, hyphen or open bracket
          (c) A ends with a function word (and both have no terminal punct)
          (d) A has no terminal punctuation AND B.x0 is within tolerance of A.x0
    A heading followed by a capitalized body block does NOT join.
    """
    if gap > 0.6 * line_height:
        return False
    if abs(a_fs - b_fs) > 0.5:
        return False
    # Neither block may start with a bullet
    if _BULLET_RE.match(a_text) or _BULLET_RE.match(b_text):
        return False

    a_last = a_text.rstrip()[-1] if a_text.rstrip() else ""
    b_first = _first_char(b_text)
    last_word = _last_word(a_text)

    # Continuation signal (a): B starts lowercase
    if b_first.islower():
        return True

    # Continuation signal (a2): B starts with an arrow symbol — a parameter
    # definition line ("→ name") is structurally a continuation of the
    # preceding definition or list item.  Applies to any subject.
    if b_text.lstrip().startswith(("\u2192", "\u2190", "\u2194", "->", "=>", "\u21d2")):
        return True

    # Continuation signal (b): A ends with comma, hyphen or open bracket
    if a_last in (",", "-", "\u2013", "\u2014", "(", "["):
        return True

    # Continuation signal (c): A ends with a function word and no terminal punct
    if a_last not in _TERMINAL and last_word in _FUNCTION_WORDS:
        return True

    # Continuation signal (d): A has no terminal punct, B.x0 close to A.x0
    if a_last not in _TERMINAL and a_bbox and b_bbox:
        x_tol = max(5.0, 0.03 * (a_bbox[2] - a_bbox[0]))
        if abs(b_bbox[0] - a_bbox[0]) <= x_tol:
            # Only join if B starts with a capital only when A is not a heading
            # (a heading followed by a capital body block must NOT join)
            return True

    return False


def join_continuation_blocks(blocks: list[dict]) -> list[dict]:
    """
    Scan a list of text blocks (single page) and merge wrapped continuation
    blocks into their predecessor. Returns a new list; original dicts unchanged.
    Only call when RULE_GEOMETRY_JOIN is ON.
    """
    if not _cfg.RULE_GEOMETRY_JOIN or not blocks:
        return blocks

    result: list[dict] = []
    for block in blocks:
        if block.get("type") != "text":
            result.append(block)
            continue

        bt = block.get("block_type", "paragraph")
        if bt in _NO_JOIN_TYPES:
            result.append(block)
            continue

        if not result:
            result.append(block)
            continue

        # Find the last text block in result that is not a no-join type
        prev = None
        prev_idx = -1
        for i in range(len(result) - 1, -1, -1):
            if result[i].get("type") == "text" and \
               result[i].get("block_type", "paragraph") not in _NO_JOIN_TYPES:
                prev = result[i]
                prev_idx = i
                break

        if prev is None:
            result.append(block)
            continue

        a_bbox = prev.get("bbox") or [0, 0, 0, 0]
        b_bbox = block.get("bbox") or [0, 0, 0, 0]
        a_fs   = prev.get("font_size") or 11.0
        b_fs   = block.get("font_size") or 11.0
        a_text = prev.get("text", "")
        b_text = block.get("text", "")

        # Line height from A's bbox height; fall back to font size
        a_height = a_bbox[3] - a_bbox[1]
        line_height = a_height if a_height > 1 else a_fs
        gap = b_bbox[1] - a_bbox[3]

        if gap < 0 or gap > line_height * 2:
            # Negative gap (overlap) or very large gap — no join
            result.append(block)
            continue

        if _is_continuation(a_text, b_text, a_bbox, b_bbox, a_fs, b_fs,
                             gap, line_height):
            # Join: append B's text to A's text, expand A's bbox
            joined_text = a_text.rstrip() + " " + b_text.lstrip()
            new_bbox = (
                min(a_bbox[0], b_bbox[0]),
                a_bbox[1],
                max(a_bbox[2], b_bbox[2]),
                b_bbox[3],
            )
            # Create a merged block dict (copy of prev with updated fields)
            merged = dict(prev)
            merged["text"] = joined_text
            merged["bbox"] = new_bbox
            result[prev_idx] = merged
        else:
            result.append(block)

    return result
