import os
import hashlib
import streamlit as st

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from qa.answer_generator import generate_answer
from state.document_state import DOCUMENT_DATA
from classification.doc_classifier import DOCUMENT_TYPES, _TYPE_LABELS
from summarization.llm_client import is_available as _llm_available


# ==================================================
# APP CONFIGURATION
# ==================================================

os.makedirs("pdfs", exist_ok=True)

st.set_page_config(
    page_title="StudyMindAI",
    page_icon="📘",
    layout="centered",
)

# ------------------------------------------------------------------
# TYPOGRAPHY — inject a compact CSS block to improve readability
# without redesigning the app.
# ------------------------------------------------------------------
st.markdown("""
<style>
/* Main heading */
h1 { font-size: 26px !important; font-weight: 700 !important; margin-bottom: 0.4em !important; }
/* Section headings */
h2 { font-size: 22px !important; font-weight: 700 !important; margin-top: 1.2em !important; }
/* Subsection headings */
h3 { font-size: 18px !important; font-weight: 600 !important; margin-top: 0.9em !important; }
/* Body text */
p, li { font-size: 15px !important; line-height: 1.65 !important; }
/* Code / formula blocks */
code { font-size: 13px !important; }
pre  { font-size: 13px !important; overflow-x: auto; }
/* Tables — scrollable on mobile */
table { width: 100% !important; border-collapse: collapse !important; font-size: 14px !important; }
th, td { border: 1px solid #ddd !important; padding: 6px 10px !important; text-align: left !important; }
th { background: #f4f4f4 !important; font-weight: 600 !important; }
.table-wrapper { overflow-x: auto; }
/* Caption / supporting text */
figcaption, .caption { font-size: 13px !important; color: #666 !important; }
/* Validation note */
blockquote { border-left: 4px solid #f0ad4e !important; padding: 6px 12px !important; color: #856404 !important; }
</style>
""", unsafe_allow_html=True)

st.title("📘 StudyMindAI")
st.write("Upload a PDF and get AI-powered study notes and answers.")

# Privacy notice — shown only when cloud LLM is active
if _llm_available():
    st.info(
        "☁️ **Cloud summarization active:** document text is sent to the Gemini API "
        "to generate abstractive summaries. Set `STUDYMIND_EXTRACTIVE_ONLY=1` in your "
        "environment to use local-only processing.",
        icon="ℹ️",
    )


# ==================================================
# SESSION STATE
# ==================================================

if "processed_file_id" not in st.session_state:
    st.session_state.processed_file_id = None

if "summary" not in st.session_state:
    st.session_state.summary = None

if "document_data" not in st.session_state:
    st.session_state.document_data = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "doc_type_override" not in st.session_state:
    st.session_state.doc_type_override = None


# ==================================================
# PDF UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"],
    help="Upload lecture notes, slides, textbooks, research papers, resumes, or any study material.",
)


if uploaded_file is not None:

    # ------------------------------------------------
    # CREATE UNIQUE FILE ID
    # ------------------------------------------------

    file_bytes = uploaded_file.getvalue()
    file_id = hashlib.md5(file_bytes).hexdigest()

    # ------------------------------------------------
    # PROCESS ONLY WHEN A NEW PDF IS UPLOADED
    # (or when the user changes the type override)
    # ------------------------------------------------

    override_changed = (
        st.session_state.get("_last_override") != st.session_state.doc_type_override
    )

    if st.session_state.processed_file_id != file_id or override_changed:

        st.session_state._last_override = st.session_state.doc_type_override

        pdf_path = os.path.join("pdfs", uploaded_file.name)

        # Save uploaded PDF
        with open(pdf_path, "wb") as f:
            f.write(file_bytes)

        try:

            # ==================================================
            # STAGE 1 — STRUCTURED PDF EXTRACTION
            # ==================================================

            with st.spinner("📄 Reading PDF..."):
                pages = extract_document(pdf_path)

            # Warn about likely scanned / empty PDF
            total_chars = sum(p.get("text_chars", 0) for p in pages)
            if total_chars < 100 and len(pages) > 0:
                st.warning(
                    "⚠️ This PDF appears to contain very little selectable text. "
                    "It may be scanned or image-only. OCR is not currently supported — "
                    "results may be incomplete."
                )

            # ==================================================
            # SMALL DEBUG PANEL
            # ==================================================

            with st.expander("🔧 Debug Information"):
                st.write(f"Pages extracted: {len(pages)}")
                for i, page in enumerate(pages[:3]):
                    if isinstance(page, dict):
                        blocks = page.get("blocks", [])
                        st.write(f"Page {i + 1}: {len(blocks)} blocks")
                    else:
                        st.write(f"Page {i + 1}: {type(page).__name__}")

            # ==================================================
            # STAGE 2 — CONTENT CLASSIFICATION
            # ==================================================

            with st.spinner("🔍 Detecting headings, formulas, and structure..."):
                pages = classify_document_blocks(pages)

            # ==================================================
            # STAGE 3 — GENERATE STUDY NOTES
            # ==================================================

            with st.spinner("🧠 Generating study notes..."):
                summary = generate_summary(
                    pages,
                    doc_type_override=st.session_state.doc_type_override or None,
                )

            # ==================================================
            # SAVE PROCESSED DATA
            # ==================================================

            st.session_state.processed_file_id = file_id
            st.session_state.summary = summary
            st.session_state.document_data = pages
            st.session_state.pdf_name = uploaded_file.name

        except Exception as e:
            st.error("❌ Something went wrong while processing the PDF.")
            with st.expander("Show technical error"):
                st.exception(e)
            st.stop()

    else:
        st.success("PDF already processed ✅")


# ==================================================
# DISPLAY STUDY NOTES
# ==================================================

if st.session_state.summary:

    st.success("PDF processed successfully ✅")

    # --------------------------------------------------
    # DETECTED DOCUMENT TYPE BADGE + MANUAL OVERRIDE
    # --------------------------------------------------
    classification = DOCUMENT_DATA.get("doc_classification")
    if classification:
        detected_label = classification.get("label", "Unknown")
        confidence = classification.get("confidence", 0.0)
        runner_up = _TYPE_LABELS.get(classification.get("runner_up", ""), "")

        col1, col2 = st.columns([3, 1])
        with col1:
            if confidence >= 0.4:
                st.info(
                    f"🏷 **Detected type:** {detected_label} "
                    f"(confidence: {confidence:.0%})"
                    + (f" · Runner-up: {runner_up}" if runner_up else "")
                )
            else:
                st.info(
                    f"🏷 **Detected type:** General / Unknown "
                    f"(low confidence — using structure-following strategy)"
                )
        with col2:
            type_options = ["(auto-detect)"] + [
                _TYPE_LABELS[t] for t in DOCUMENT_TYPES
            ]
            current_label = _TYPE_LABELS.get(
                st.session_state.doc_type_override, "(auto-detect)"
            )
            selected = st.selectbox(
                "Change type",
                options=type_options,
                index=type_options.index(current_label) if current_label in type_options else 0,
                key="type_selector",
                label_visibility="collapsed",
            )
            # Reverse-lookup type key from label
            label_to_key = {v: k for k, v in _TYPE_LABELS.items()}
            new_override = label_to_key.get(selected) if selected != "(auto-detect)" else None
            if new_override != st.session_state.doc_type_override:
                st.session_state.doc_type_override = new_override
                st.rerun()

    st.divider()

    st.subheader("📘 Study Notes")

    # Render with unsafe_allow_html to pass through any HTML we inject
    st.markdown(st.session_state.summary, unsafe_allow_html=True)

    # --------------------------------------------------
    # DOWNLOAD / EXPORT
    # --------------------------------------------------
    st.divider()
    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            label="⬇️ Download as Markdown",
            data=st.session_state.summary.encode("utf-8"),
            file_name=f"{st.session_state.pdf_name or 'summary'}.md",
            mime="text/markdown",
        )
    with col_dl2:
        # Plain-text export (strip markdown markers)
        import re as _re
        plain = _re.sub(r'[#*`_>]', '', st.session_state.summary)
        plain = _re.sub(r'\n{3,}', '\n\n', plain)
        st.download_button(
            label="⬇️ Download as Plain Text",
            data=plain.encode("utf-8"),
            file_name=f"{st.session_state.pdf_name or 'summary'}.txt",
            mime="text/plain",
        )


# ==================================================
# ASK QUESTIONS
# ==================================================

if st.session_state.summary:

    st.divider()

    st.subheader("❓ Ask Questions")

    query = st.text_input(
        "Enter your question",
        placeholder="Example: What is delay spread?"
    )

    if query:

        with st.spinner("🔎 Finding the answer..."):

            try:
                answer = generate_answer(query)
                st.subheader("📖 Answer")
                st.markdown(answer)

            except Exception as e:
                st.error("❌ Unable to generate answer.")
                with st.expander("Show technical error"):
                    st.exception(e)