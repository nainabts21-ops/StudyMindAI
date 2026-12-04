import re
from sklearn.feature_extraction.text import TfidfVectorizer
from state.document_state import DOCUMENT_DATA
from summarization.sentence_utils import split_sentences, _is_study_sentence
from summarization.sentence_classify import _classify_sentence

def generate_quick_revision(section_notes, all_formulas):
    """
    Build Quick Revision from raw section source lines stored in
    DOCUMENT_DATA["section_lines"] (populated by generate_summary).

    Falls back to stripping rendered markdown when raw lines are absent.

    Priority per section:
        1. definition-labelled sentences
        2. how_it_works-labelled sentences
        3. importance-labelled sentences
        4. general sentences (filtered)
    Formulas listed separately at the end.
    """
    section_lines = DOCUMENT_DATA.get("section_lines", [])
    raw_lookup = {h: ln for h, ln in section_lines} if section_lines else {}

    revision_items = []
    seen_keys = set()

    for heading, body in section_notes:
        raw_lines = raw_lookup.get(heading, [])

        if raw_lines:
            candidate_text = "\n".join(
                l for l in raw_lines
                if l.strip() and not l.strip().startswith("### ")
            )
        else:
            plain = re.sub(r'\*\*[^*]+\*\*\n*', '', body)
            plain = re.sub(r'`[^`]+`', '', plain)
            plain = re.sub(r'^[#]+\s+.+$', '', plain, flags=re.MULTILINE)
            plain = re.sub(r'^[-*]\s+', '', plain, flags=re.MULTILINE)
            candidate_text = plain

        sentences = [s.strip() for s in split_sentences(candidate_text)
                     if _is_study_sentence(s.strip())]
        if not sentences:
            continue

        total = len(sentences)
        scored = []
        for i, s in enumerate(sentences):
            label = _classify_sentence(s, position=i, total=total)
            priority = {"definition": 3, "how_it_works": 2,
                        "importance": 2, "example": 1, "general": 0}.get(label, 0)
            scored.append((priority, s))

        scored.sort(key=lambda x: x[0], reverse=True)

        added = 0
        for priority, s in scored:
            if added >= 2:
                break
            s_clean = s.strip().rstrip(".")
            wc = len(s_clean.split())
            if wc < 6 or wc > 50:
                continue
            # Complete-sentence check: starts capital/digit
            if not s_clean or not (s_clean[0].isupper() or s_clean[0].isdigit()):
                continue
            # Fragment-pair guard: "short label: sentence" is not a takeaway
            if re.match(r'^[^:]{1,25}:\s', s_clean):
                continue
            key = re.sub(r'\s+', ' ', s_clean[:60].lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            revision_items.append(f"- **{heading}**: {s_clean}" + ("." if s_clean and s_clean[-1] not in ".!?:," else ""))
            added += 1

    out = ["## Quick Revision\n"]

    # Cap at 8 items; skip the whole section if fewer than 3 remain
    revision_items = revision_items[:8]
    if len(revision_items) >= 3:
        out.extend(revision_items)
    elif revision_items:
        # Too few items — still show them but no Revision header
        out = []  # discard header
        return ""  # skip the section entirely
    else:
        return ""  # nothing to show

    if all_formulas:
        out.append("\n**Important Formulas**\n")
        for f in all_formulas:
            out.append(f"- `{f}`")

    return "\n".join(out)


def generate_key_takeaways(section_notes):
    """
    Generate document-level key takeaways using structured classification.

    Prefers definition sentences, then how_it_works, then importance.
    Never selects the longest sentence blindly.
    Deduplicates across sections.
    """
    section_lines = DOCUMENT_DATA.get("section_lines", [])
    raw_lookup = {h: ln for h, ln in section_lines} if section_lines else {}

    takeaways = []
    seen_keys = set()

    for heading, body in section_notes:
        raw_lines = raw_lookup.get(heading, [])

        if raw_lines:
            candidate_text = "\n".join(
                l for l in raw_lines
                if l.strip() and not l.strip().startswith("### ")
            )
        else:
            plain = re.sub(r'\*\*[^*]+\*\*\n*', '', body)
            plain = re.sub(r'`[^`]+`', '', plain)
            plain = re.sub(r'^[#]+\s+.+$', '', plain, flags=re.MULTILINE)
            plain = re.sub(r'^[-*]\s+', '', plain, flags=re.MULTILINE)
            candidate_text = plain

        sentences = [s.strip() for s in split_sentences(candidate_text)
                     if _is_study_sentence(s.strip())]
        if not sentences:
            continue

        total = len(sentences)
        best = None
        best_priority = -1
        for i, s in enumerate(sentences):
            label = _classify_sentence(s, position=i, total=total)
            priority = {"definition": 4, "how_it_works": 3,
                        "importance": 2, "example": 1, "general": 0}.get(label, 0)
            wc = len(s.split())
            if 8 <= wc <= 40 and priority > best_priority:
                best = s
                best_priority = priority

        if best is None:
            for s in sentences:
                if 6 <= len(s.split()) <= 40:
                    best = s
                    break

        if best:
            best_clean = best.strip().rstrip(".")
            wc = len(best_clean.split())
            # Complete-sentence check: starts capital/digit, ends with punctuation
            starts_ok = bool(best_clean) and (best_clean[0].isupper() or best_clean[0].isdigit())
            ends_ok = best_clean.rstrip()[-1:] in (".", "!", "?") if best_clean else False
            # Fragment-pair guard: "short label: sentence" is not a takeaway
            is_fragment_pair = bool(re.match(r'^[^:]{1,25}:\s', best_clean))
            if not (6 <= wc <= 60 and starts_ok and not is_fragment_pair):
                best = None

        if best is None:
            for s in sentences:
                if 6 <= len(s.split()) <= 60:
                    s_clean = s.strip()
                    if s_clean and (s_clean[0].isupper() or s_clean[0].isdigit()) \
                       and not re.match(r'^[^:]{1,25}:\s', s_clean):
                        best = s
                        break

        if best:
            best_clean = best.strip().rstrip(".")
            key = re.sub(r'\s+', ' ', best_clean[:60].lower())
            if key not in seen_keys:
                seen_keys.add(key)
                takeaways.append("- " + best_clean + ("." if best_clean and best_clean[-1] not in ".!?:," else ""))

    # Cap at 8 items; skip the whole section if fewer than 3 remain
    takeaways = takeaways[:8]
    if len(takeaways) < 3:
        return ""

    out = ["## Key Takeaways\n"]
    out.extend(takeaways)
    return "\n".join(out)


# =====================================
# REPEATED HEADER / FOOTER DETECTION
# =====================================

