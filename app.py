import os
import hashlib
import streamlit as st

from extraction.pdf_extractor import extract_document
from extraction.layout import classify_document_blocks
from pipeline import generate_summary
from qa.answer_generator import generate_answer


# ==================================================
# APP CONFIGURATION
# ==================================================

os.makedirs("pdfs", exist_ok=True)

st.set_page_config(
    page_title="StudyMindAI",
    page_icon="📘",
    layout="centered",
)

st.title("📘 StudyMindAI")
st.write("Upload a PDF and get AI-powered study notes and answers.")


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


# ==================================================
# PDF UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"],
    help="Upload lecture notes, slides, textbooks, or study material.",
)


if uploaded_file is not None:

    # ------------------------------------------------
    # CREATE UNIQUE FILE ID
    # ------------------------------------------------

    file_bytes = uploaded_file.getvalue()
    file_id = hashlib.md5(file_bytes).hexdigest()

    # ------------------------------------------------
    # PROCESS ONLY WHEN A NEW PDF IS UPLOADED
    # ------------------------------------------------

    if st.session_state.processed_file_id != file_id:

        pdf_path = os.path.join(
            "pdfs",
            uploaded_file.name
        )

        # Save uploaded PDF
        with open(pdf_path, "wb") as f:
            f.write(file_bytes)

        try:

            # ==================================================
            # STAGE 1 — STRUCTURED PDF EXTRACTION
            # ==================================================

            with st.spinner("📄 Reading PDF..."):

                pages = extract_document(pdf_path)


            # ==================================================
            # SMALL DEBUG PANEL
            # ==================================================

            with st.expander("🔧 Debug Information"):

                st.write(
                    f"Pages extracted: {len(pages)}"
                )

                # Show only a small amount of information.
                # DO NOT dump the complete pages object here.
                for i, page in enumerate(pages[:3]):

                    if isinstance(page, dict):

                        blocks = page.get("blocks", [])

                        st.write(
                            f"Page {i + 1}: "
                            f"{len(blocks)} blocks"
                        )

                    else:

                        st.write(
                            f"Page {i + 1}: "
                            f"{type(page).__name__}"
                        )


            # ==================================================
            # STAGE 2 — CONTENT CLASSIFICATION
            # ==================================================

            with st.spinner(
                "🔍 Detecting headings, formulas, problems and lists..."
            ):

                pages = classify_document_blocks(pages)


            # ==================================================
            # STAGE 3 — GENERATE STUDY NOTES
            # ==================================================

            with st.spinner(
                "🧠 Generating study notes..."
            ):

                summary = generate_summary(pages)


            # ==================================================
            # SAVE PROCESSED DATA
            # ==================================================

            st.session_state.processed_file_id = file_id
            st.session_state.summary = summary
            st.session_state.document_data = pages
            st.session_state.pdf_name = uploaded_file.name


        except Exception as e:

            st.error(
                "❌ Something went wrong while processing the PDF."
            )

            with st.expander("Show technical error"):

                st.exception(e)

            st.stop()

    else:

        st.success(
            "PDF already processed ✅"
        )


# ==================================================
# DISPLAY STUDY NOTES
# ==================================================

if st.session_state.summary:

    st.success(
        "PDF processed successfully ✅"
    )

    st.divider()

    st.subheader(
        "📘 Study Notes"
    )

    st.markdown(
        st.session_state.summary
    )


# ==================================================
# ASK QUESTIONS
# ==================================================

if st.session_state.summary:

    st.divider()

    st.subheader(
        "❓ Ask Questions"
    )

    query = st.text_input(
        "Enter your question",
        placeholder="Example: What is delay spread?"
    )

    if query:

        with st.spinner(
            "🔎 Finding the answer..."
        ):

            try:

                # generate_answer() retrieves
                # relevant information from the
                # processed document.

                answer = generate_answer(query)

                st.subheader(
                    "📖 Answer"
                )

                st.markdown(
                    answer
                )

            except Exception as e:

                st.error(
                    "❌ Unable to generate answer."
                )

                with st.expander(
                    "Show technical error"
                ):

                    st.exception(e)