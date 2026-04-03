"""
rag_pipeline.py — The Core RAG Engine
======================================
This file handles all the AI/ML logic:
  1. Loading PDFs
  2. Splitting text into chunks
  3. Creating embeddings (converting text → numbers)
  4. Storing embeddings in a vector database (FAISS)
  5. Retrieving relevant chunks for a question
  6. Generating an answer using an LLM

Each section has detailed comments so you understand every concept.
"""

import os
from typing import List, Dict, Any
from dotenv import load_dotenv

# --- LangChain imports ---
# LangChain is a framework that connects all RAG components together.
# Think of it as the "glue" between PDFs, embeddings, vector stores, and LLMs.

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Load environment variables (API keys) from .env file
load_dotenv()


# =============================================================================
# CONCEPT 1: DOCUMENT LOADING
# =============================================================================
# We need to extract text from PDFs. PyPDF reads each page and returns
# a list of "Document" objects, each containing the text of one page
# plus metadata (like page number).

def load_pdf(file_path: str) -> List:
    """
    Load a PDF file and extract text from each page.

    Args:
        file_path: Path to the PDF file

    Returns:
        List of Document objects (one per page)

    CONCEPT: Document Loading
    -------------------------
    Before we can search through your notes, we need to extract the text.
    PyPDFLoader reads the PDF page by page and gives us structured text
    that we can then split into smaller chunks.
    """
    loader = PyPDFLoader(file_path)
    pages = loader.load()  # Each page becomes a Document object
    return pages


# =============================================================================
# CONCEPT 2: TEXT CHUNKING
# =============================================================================
# Why chunk? Two reasons:
#   1. Embeddings work better on smaller, focused pieces of text
#   2. LLMs have limited context windows — we want to send only
#      the most relevant pieces, not entire documents
#
# "RecursiveCharacterTextSplitter" tries to split at natural boundaries:
#   - First tries to split at paragraphs (\n\n)
#   - Then at sentences (\n)
#   - Then at words (spaces)
#   - Only as a last resort, splits mid-word
#
# "chunk_overlap" means chunks share some text at boundaries.
# This prevents losing context when a concept spans two chunks.
#
# Example: If chunk 1 ends with "...Ecofeminism connects" and chunk 2
# starts with "women's oppression to environmental...", the overlap
# ensures we don't lose the full sentence.

def chunk_documents(
    documents: List,
    chunk_size: int = 500,
    chunk_overlap: int = 50
) -> List:
    """
    Split documents into smaller, overlapping chunks.

    Args:
        documents:     List of Document objects from load_pdf()
        chunk_size:    Max characters per chunk (500 ≈ ~100-125 words)
        chunk_overlap: Characters shared between consecutive chunks

    Returns:
        List of smaller Document chunks

    CONCEPT: Text Chunking / Splitting
    -----------------------------------
    Imagine your 50-page PDF as a book. Instead of searching the whole
    book for an answer, we tear it into index cards. Each card has a
    focused piece of information that's easy to match against questions.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Split priority order
    )
    chunks = splitter.split_documents(documents)
    return chunks


# =============================================================================
# CONCEPT 3: EMBEDDINGS
# =============================================================================
# An "embedding" converts text into a list of numbers (a vector).
# Similar meanings → similar vectors.
#
# Example:
#   "dog"    → [0.2, 0.8, 0.1, ...]
#   "puppy"  → [0.21, 0.79, 0.12, ...]  ← very similar numbers!
#   "car"    → [0.9, 0.1, 0.7, ...]     ← very different numbers
#
# We use HuggingFace's "all-MiniLM-L6-v2" model:
#   - Free and runs locally (no API needed)
#   - Fast and lightweight (~80MB)
#   - Produces 384-dimensional vectors
#   - Good balance of speed and quality
#
# Each chunk of your notes gets an embedding. When you ask a question,
# your question ALSO gets an embedding. Then we find which chunk
# embeddings are closest to your question embedding.

def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialize the embedding model.

    Returns:
        HuggingFaceEmbeddings model ready to convert text → vectors

    CONCEPT: Embeddings / Semantic Representation
    -----------------------------------------------
    Think of embeddings as giving every sentence a "coordinate" in
    meaning-space. Sentences about similar topics end up near each
    other, letting us find relevant content by proximity.
    """
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",  # Free, local model
        model_kwargs={"device": "cpu"},   # Use CPU (works everywhere)
        encode_kwargs={"normalize_embeddings": True}  # Helps with similarity
    )


# =============================================================================
# CONCEPT 4: VECTOR STORE (FAISS)
# =============================================================================
# FAISS = Facebook AI Similarity Search
# It's a library that stores embeddings and lets you quickly find
# the most similar ones. Think of it as a "smart index" for meanings.
#
# Normal search: "Find documents containing the word 'photosynthesis'"
# Vector search: "Find documents with similar MEANING to 'how do plants make food'"
#
# This is why RAG is powerful — it understands meaning, not just keywords.

def create_vector_store(chunks: List, embeddings) -> FAISS:
    """
    Create a FAISS vector store from document chunks.

    Args:
        chunks:     List of Document chunks from chunk_documents()
        embeddings: Embedding model from get_embedding_model()

    Returns:
        FAISS vector store ready for similarity search

    CONCEPT: Vector Store / Vector Database
    -----------------------------------------
    Imagine a library where books aren't sorted alphabetically, but
    by topic similarity. If you ask about "plant energy", it instantly
    pulls books about photosynthesis, chlorophyll, and solar biology —
    even if none of them contain the exact words "plant energy".
    """
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    return vector_store


# =============================================================================
# CONCEPT 5: THE RAG CHAIN (Putting It All Together)
# =============================================================================
# The "chain" connects retrieval and generation:
#   1. Your question comes in
#   2. The retriever finds top-k similar chunks from FAISS
#   3. Those chunks become "context" in a prompt template
#   4. The LLM reads the context + question and generates an answer
#
# The prompt template is crucial — it tells the LLM:
#   "Here's some context from the student's notes. Answer their
#    question using ONLY this context. If the answer isn't there,
#    say so honestly."

# Custom prompt template
RAG_PROMPT_TEMPLATE = """You are a helpful study assistant. Use the following
context from the student's uploaded notes to answer their question.

RULES:
- Answer ONLY based on the provided context
- If the context doesn't contain the answer, say "I couldn't find this in your notes"
- Keep answers clear and concise
- Use simple language suitable for a student

Context from notes:
{context}

Student's Question: {question}

Answer:"""


def create_rag_chain(vector_store: FAISS) -> RetrievalQA:
    """
    Create the complete RAG chain: Retriever + LLM + Prompt.

    Args:
        vector_store: FAISS store with your embedded document chunks

    Returns:
        RetrievalQA chain ready to answer questions

    CONCEPT: RAG Chain / Pipeline
    -------------------------------
    This is the "brain" that connects everything:
      Question → Retrieve relevant chunks → Feed to LLM → Answer

    The retriever pulls top 4 most relevant chunks (k=4).
    The LLM (Claude) then reads those chunks and writes an answer.
    """

    # Initialize Claude as our LLM
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.3,  # Low = more focused/factual answers
        max_tokens=1024
    )

    # Create the prompt template
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    # Build the retriever (searches FAISS for top 4 similar chunks)
    retriever = vector_store.as_retriever(
        search_type="similarity",  # Find most similar chunks
        search_kwargs={"k": 4}     # Return top 4 matches
    )

    # Assemble the full RAG chain
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" = put all chunks into one prompt
        retriever=retriever,
        return_source_documents=True,  # Also return which chunks were used
        chain_type_kwargs={"prompt": prompt}
    )

    return rag_chain


# =============================================================================
# CONCEPT 6: QUERY FUNCTION
# =============================================================================
# This ties the whole pipeline into one simple function call.

def ask_question(rag_chain: RetrievalQA, question: str) -> Dict[str, Any]:
    """
    Ask a question and get an answer from your notes.

    Args:
        rag_chain: The assembled RAG chain
        question:  Your question in natural language

    Returns:
        Dict with 'answer' and 'sources' (the chunks used)

    CONCEPT: The Query Flow
    ------------------------
    When you ask "What is ecofeminism?":
      1. Your question → embedded to a vector [0.3, 0.7, ...]
      2. FAISS finds the 4 chunks closest to that vector
      3. Those chunks + your question → sent to Claude
      4. Claude reads the chunks and writes a focused answer
      5. You get the answer + references to which parts were used
    """
    response = rag_chain.invoke({"query": question})

    # Extract source chunks for transparency
    sources = []
    if "source_documents" in response:
        for doc in response["source_documents"]:
            sources.append({
                "content": doc.page_content[:200] + "...",  # Preview
                "page": doc.metadata.get("page", "N/A")
            })

    return {
        "answer": response["result"],
        "sources": sources
    }


# =============================================================================
# FULL PIPELINE HELPER
# =============================================================================
# Convenience function that runs the entire ingestion pipeline at once.

def process_pdfs(file_paths: List[str]) -> tuple:
    """
    Run the full ingestion pipeline: Load → Chunk → Embed → Store.

    Args:
        file_paths: List of PDF file paths to process

    Returns:
        (vector_store, rag_chain) tuple ready for querying
    """
    # Step 1: Load all PDFs
    all_documents = []
    for path in file_paths:
        docs = load_pdf(path)
        all_documents.extend(docs)

    # Step 2: Chunk the documents
    chunks = chunk_documents(all_documents)

    # Step 3: Create embedding model
    embeddings = get_embedding_model()

    # Step 4: Build vector store
    vector_store = create_vector_store(chunks, embeddings)

    # Step 5: Create RAG chain
    rag_chain = create_rag_chain(vector_store)

    return vector_store, rag_chain
