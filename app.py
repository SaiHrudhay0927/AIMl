"""
app.py — Streamlit Web Interface
==================================
This is the frontend of your RAG app. It provides:
  - A file uploader for PDFs
  - A text input for questions
  - A display area for AI-generated answers
  - Source references showing which parts of your notes were used

Run with: streamlit run app.py
"""

import os
import tempfile
import streamlit as st
from rag_pipeline import process_pdfs, ask_question

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="📚 Study Notes AI",
    page_icon="📚",
    layout="centered"
)

# =============================================================================
# CUSTOM STYLING
# =============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        border-left: 3px solid #4a6cf7;
        padding: 10px 15px;
        margin: 8px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
    }
    .answer-box {
        background-color: #f8f9ff;
        border: 1px solid #e0e4f2;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        line-height: 1.6;
    }
    .status-success {
        color: #0d904f;
        font-weight: 600;
    }
    .status-info {
        color: #4a6cf7;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# APP HEADER
# =============================================================================
st.markdown('<div class="main-header">📚 Study Notes AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Upload your lecture PDFs → Ask questions → Get answers from YOUR notes</div>',
    unsafe_allow_html=True
)


# =============================================================================
# SESSION STATE
# =============================================================================
# Streamlit reruns the script on every interaction, so we use
# session_state to persist data between reruns (like the vector store).

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# =============================================================================
# STEP 1: FILE UPLOAD
# =============================================================================
st.markdown("### 📄 Step 1: Upload Your Notes")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload your lecture notes, textbook chapters, or any study material in PDF format."
)

if uploaded_files:
    # Check if new files have been uploaded
    current_file_names = sorted([f.name for f in uploaded_files])
    already_processed = current_file_names == st.session_state.processed_files

    if not already_processed:
        with st.spinner("🔄 Processing your PDFs... (loading → chunking → embedding)"):
            # Save uploaded files to temp directory
            temp_dir = tempfile.mkdtemp()
            file_paths = []

            for uploaded_file in uploaded_files:
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                file_paths.append(temp_path)

            # Run the full RAG pipeline
            try:
                vector_store, rag_chain = process_pdfs(file_paths)
                st.session_state.vector_store = vector_store
                st.session_state.rag_chain = rag_chain
                st.session_state.processed_files = current_file_names
                st.session_state.chat_history = []  # Reset chat for new docs

                st.success(f"✅ Processed {len(uploaded_files)} file(s) successfully!")
                st.caption(f"Files: {', '.join(current_file_names)}")

            except Exception as e:
                st.error(f"❌ Error processing files: {str(e)}")
                st.info("Make sure your .env file has a valid ANTHROPIC_API_KEY")
    else:
        st.markdown(
            f'<span class="status-success">✅ {len(uploaded_files)} file(s) ready</span>',
            unsafe_allow_html=True
        )


# =============================================================================
# STEP 2: ASK QUESTIONS
# =============================================================================
st.markdown("---")
st.markdown("### 💬 Step 2: Ask Questions About Your Notes")

if st.session_state.rag_chain is None:
    st.info("👆 Upload your PDFs first to start asking questions.")
else:
    # Question input
    question = st.text_input(
        "Type your question:",
        placeholder="e.g., What is ecofeminism? / Explain the key concepts in chapter 3...",
        key="question_input"
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("🔍 Ask", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear History", use_container_width=False)

    if clear_button:
        st.session_state.chat_history = []
        st.rerun()

    # Process question
    if ask_button and question.strip():
        with st.spinner("🧠 Searching your notes and generating answer..."):
            try:
                result = ask_question(st.session_state.rag_chain, question)

                # Add to chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": result["answer"],
                    "sources": result["sources"]
                })

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    # Display chat history (most recent first)
    if st.session_state.chat_history:
        for i, entry in enumerate(reversed(st.session_state.chat_history)):
            st.markdown(f"**🙋 You:** {entry['question']}")
            st.markdown(
                f'<div class="answer-box">🤖 <strong>AI:</strong> {entry["answer"]}</div>',
                unsafe_allow_html=True
            )

            # Show source references (expandable)
            if entry["sources"]:
                with st.expander(f"📖 View source chunks ({len(entry['sources'])} references)"):
                    for j, source in enumerate(entry["sources"]):
                        page_info = f"Page {source['page']}" if source['page'] != "N/A" else "Page unknown"
                        st.markdown(
                            f'<div class="source-box">'
                            f'<strong>Source {j+1}</strong> ({page_info}):<br>'
                            f'{source["content"]}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
            st.markdown("---")


# =============================================================================
# SIDEBAR — HOW IT WORKS
# =============================================================================
with st.sidebar:
    st.markdown("## 🧠 How It Works")
    st.markdown("""
    **This app uses RAG (Retrieval-Augmented Generation):**

    1. **Upload** — Your PDFs are loaded and text is extracted

    2. **Chunk** — Text is split into small, overlapping pieces (~500 chars)

    3. **Embed** — Each chunk is converted to a numerical vector using AI

    4. **Store** — Vectors are indexed in FAISS for fast similarity search

    5. **Query** — Your question is also embedded, and the most similar chunks are retrieved

    6. **Generate** — Claude reads the retrieved chunks and writes an answer grounded in your notes
    """)

    st.markdown("---")
    st.markdown("## ⚙️ Configuration")
    st.markdown(f"""
    - **Embedding Model:** all-MiniLM-L6-v2
    - **Vector Store:** FAISS (local)
    - **LLM:** Claude Sonnet
    - **Chunk Size:** 500 chars
    - **Top-K Retrieval:** 4 chunks
    """)

    st.markdown("---")
    st.markdown(
        "Built by Sai Hrudhay | "
        "[GitHub](https://github.com) | "
        "GITAM School of Technology"
    )
