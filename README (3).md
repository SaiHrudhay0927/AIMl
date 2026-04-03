# 📚 AI-Powered Study Notes Generator — RAG

> Upload your lecture PDFs and ask questions in plain English. The app retrieves the most relevant sections from **your own notes** and generates accurate, grounded answers — like having a personal AI tutor that has actually read your material.

---

## 📌 What is this project?

Most AI chatbots answer from their general training data — which means they can hallucinate, go off-topic, or simply not know your specific syllabus.

**This project solves that** using **RAG (Retrieval-Augmented Generation)** — a technique where the AI first *retrieves* relevant chunks from your uploaded documents, then *generates* an answer grounded strictly in what your notes say. If the answer isn't in your notes, it tells you that too.

**Real use case:** You upload 5 lecture PDFs before an exam. You ask *"What is the difference between symmetric and asymmetric encryption?"* — the app finds the exact section in your notes that covers this and generates a clear, accurate answer from it. No hallucination. No generic internet answer.

---

## 🧠 How RAG works — step by step

```
Your PDF Notes
      │
      ▼
 1. LOAD         Extract text from each page (PyPDF)
      │
      ▼
 2. CHUNK        Split into small overlapping pieces (~500 chars)
      │           (overlaps preserve context at boundaries)
      ▼
 3. EMBED        Convert each chunk → numerical vector
      │           (all-MiniLM-L6-v2, runs locally, free)
      ▼
 4. STORE        Index all vectors in FAISS
      │           (Facebook's fast similarity search library)
      ▼
      │
You type a question
      │
      ▼
 5. RETRIEVE     Embed your question → find top-4 most similar chunks in FAISS
      │
      ▼
 6. GENERATE     Send chunks + question to Claude API → grounded answer
      │
      ▼
   Your Answer (with source references)
```

### Why not just send the whole PDF to the AI?

- PDFs can be 100+ pages — way over the context window limit
- Sending everything is slow and expensive
- Retrieval finds the *specific* 4 chunks that matter, making answers faster and more focused

### Why Bidirectional similarity search?

When you ask *"how do plants make food"*, FAISS finds chunks about *photosynthesis* even though the word "food" never appears. That's because embeddings capture **meaning**, not just keywords — similar concepts end up near each other in vector space.

---

## 🗂️ Project Structure

```
rag-study-notes/
├── app.py              ← Streamlit web UI (upload, chat, source viewer)
├── rag_pipeline.py     ← Core RAG logic (load, chunk, embed, retrieve, generate)
├── requirements.txt    ← Python dependencies
├── .env.example        ← Template for your API key
└── README.md
```

---

## ⚙️ Setup & Run

**Requirements:** Python 3.9+, Anthropic API key (free at [console.anthropic.com](https://console.anthropic.com))

```bash
# 1. Clone the repository
git clone https://github.com/saihrudhay/rag-study-notes.git
cd rag-study-notes

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# Open .env and paste your Anthropic API key

# 5. Run the app
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

---

## 🚀 How to use it

1. **Upload** one or more PDF files (lecture notes, textbook chapters, lab manuals)
2. **Wait** a few seconds for processing (chunking + embedding)
3. **Ask** any question about the content in plain English
4. **Get** an AI-generated answer with expandable source references showing exactly which part of your notes was used

---

## 📈 Features

| Feature | Description |
|---------|-------------|
| 📄 Multi-file upload | Upload multiple PDFs at once |
| 🔍 Semantic search | Finds relevant content by meaning, not just keywords |
| 🤖 Grounded answers | Claude only answers from your notes — no hallucination |
| 📖 Source references | See exactly which chunks were used to generate the answer |
| 💬 Chat history | All Q&A stored in session for easy review |
| 🔄 Auto re-processing | Detects new uploads and re-builds the index automatically |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.9+ | Core language |
| Streamlit | Web UI — file upload, chat interface |
| LangChain | RAG orchestration — connects all pipeline components |
| FAISS | Vector store — fast similarity search over embeddings |
| HuggingFace `all-MiniLM-L6-v2` | Local embedding model (free, no API needed) |
| Anthropic Claude API | LLM for generating grounded answers |
| PyPDF | PDF text extraction |

---

## 🔑 Key Design Decisions

**Local embeddings (HuggingFace)** — The `all-MiniLM-L6-v2` model runs entirely on your CPU with no API calls. This keeps embedding fast, free, and private — your notes never leave your machine during indexing.

**Chunk overlap** — Each chunk shares 50 characters with its neighbours. This prevents losing context when a concept spans two chunks (e.g. a definition that starts at the end of one chunk and continues into the next).

**`k=4` retrieval** — The top 4 most semantically similar chunks are retrieved per question. Too few and you miss context; too many and you dilute the prompt with irrelevant material.

**Strict prompt template** — Claude is explicitly instructed to answer *only* from the provided context and to say *"I couldn't find this in your notes"* if the answer isn't there. This eliminates hallucination entirely.

**Session state** — Streamlit reruns the script on every interaction. Session state persists the vector store and chat history across reruns without reprocessing PDFs on every click.

---

## 💡 Ideas to extend this project

- Add `.docx` and `.txt` file support
- Deploy on [Streamlit Cloud](https://streamlit.io/cloud) for free hosting
- Swap Claude for Ollama + Llama 3 for a fully offline, free version
- Add multi-turn conversation memory
- Export Q&A session as a PDF revision sheet

---

## 👤 Author

**Sai Hrudhay**
B.Tech Computer Science (Cybersecurity) — GITAM University, Hyderabad
[linkedin.com/in/saihrudhay](https://linkedin.com/in/saihrudhay) · [github.com/saihrudhay](https://github.com/saihrudhay)
