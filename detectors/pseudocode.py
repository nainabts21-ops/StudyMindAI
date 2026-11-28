import re

_PSEUDOCODE_STARTS = (
    "if ", "if(", "else", "elif ", "return", "for each", "for all",
    "while ", "recursively", "choose ", "select ", "split ", "assign ",
    "apply ", "end if", "end for", "end while",
)


def _looks_like_pseudocode_line(line):
    ll = line.strip().lower()
    if not ll:
        return False
    if ll.startswith(_PSEUDOCODE_STARTS):
        return True
    # function-style algorithm header: e.g. "Build(D):", "Train(X, y):", "Sort(arr):"
    if re.match(r'^[A-Za-z_]+\([A-Za-z, ]*\)\s*:?$', line.strip()):
        return True
    return False


def is_pseudocode_block(lines):
    frag_lines = [l for l in lines if l.strip()]
    if len(frag_lines) < 3:
        return False
    hits = sum(1 for l in frag_lines if _looks_like_pseudocode_line(l))
    return (hits / len(frag_lines)) >= 0.4


def format_pseudocode_block(lines):
    body = "\n".join(l.strip() for l in lines if l.strip())
    return f"```\n{body}\n```"


# =====================================
# HEADING DETECTION
# =====================================

