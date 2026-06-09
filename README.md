# 🧠 RAG Knowledge Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.70-blueviolet?logo=langchain&logoColor=white)](https://github.com/langchain-ai/langgraph)
[![Gemini](https://img.shields.io/badge/Google%20Gemini-1.5%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45.1-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6.3-orange)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you chat with your own documents. Upload PDFs or text files, and the assistant will answer questions grounded in your knowledge base — complete with cited sources, relevance grading, and multi-turn conversation memory.

---

## ✨ Features

- **Multi-format ingestion** — Upload PDFs (with per-page metadata) and plain-text files.
- **Agentic RAG workflow** — A four-node LangGraph graph handles retrieval, relevance grading, generation, and the no-documents fallback.
- **Relevance grading** — Gemini 1.5 Flash acts as a relevance judge before generation, filtering out noisy chunks.
- **Cited answers** — Every response surfaces the source file name and page number of the chunks used.
- **Multi-turn memory** — The last 4 conversation turns are passed as context so follow-up questions work naturally.
- **In-memory vector store** — ChromaDB runs in-memory; no database server required.
- **Clean Streamlit UI** — Sidebar file management, chat bubble interface, collapsible source viewer, and real-time spinners.
- **Production patterns** — `.env`-based secrets, proper error handling, no hardcoded API keys.

---

## 🏗️ Architecture

### LangGraph Workflow

```
                        ┌─────────────────────────────────────────────┐
                        │            RAG StateGraph                   │
                        │                                             │
              has_docs  │  ┌───────────────┐    ┌───────────────┐    │
    START ──────YES────►│  │ retrieve_node │───►│  grade_node   │    │
      │                 │  └───────────────┘    └───────┬───────┘    │
      │                 │                               │            │
      │                 │                       ┌───────▼───────┐    │
      │                 │                       │ generate_node │───►│──► END
      │                 │                       └───────────────┘    │
      │                 └─────────────────────────────────────────────┘
      │
      │  no docs
      └────NO────► ┌──────────────────┐
                   │  no_docs_node    │──────────────────────────────► END
                   └──────────────────┘
```

### Node Descriptions

| Node | Role |
|---|---|
| `retrieve_node` | Embeds the query with `models/embedding-001` and performs similarity search in ChromaDB, returning top-5 chunks. |
| `grade_node` | Sends each retrieved chunk to Gemini with a yes/no relevance prompt; filters out irrelevant chunks. Falls back to unfiltered results if all are rejected. |
| `generate_node` | Assembles a prompt with context chunks + last-4-turn chat history, then streams a grounded answer from Gemini 1.5 Flash. |
| `no_docs_node` | Short-circuits the graph when the vector store is empty, returning a friendly onboarding message. |

---

## 🗂️ Project Structure

```
rag-knowledge-assistant/
├── app.py                  # Streamlit UI entrypoint
├── rag/
│   ├── __init__.py         # Public API re-exports
│   ├── embeddings.py       # GoogleGenerativeAIEmbeddings setup
│   ├── retriever.py        # ChromaDB vector store helpers
│   └── workflow.py         # LangGraph StateGraph definition
├── .env.example            # Environment variable template
├── requirements.txt        # Pinned dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Library / Service | Version |
|---|---|---|
| UI | Streamlit | 1.45.1 |
| Workflow orchestration | LangGraph | 0.2.70 |
| LLM (generation + grading) | Google Gemini 1.5 Flash | via `langchain-google-genai` 2.1.4 |
| Embeddings | Google `embedding-001` | via `langchain-google-genai` 2.1.4 |
| Vector store | ChromaDB (in-memory) | 0.6.3 |
| PDF parsing | PyPDF2 | 3.0.1 |
| LangChain core | langchain + langchain-community | 0.3.25 / 0.3.24 |
| Env management | python-dotenv | 1.0.1 |

---

## 🚀 Setup

### Prerequisites

- Python 3.10 or higher
- A [Google AI Studio](https://aistudio.google.com/) API key (free tier available)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-knowledge-assistant.git
cd rag-knowledge-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder:

```env
GOOGLE_API_KEY=AIza...your_real_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 📖 Usage

1. **Upload documents** — Use the sidebar to select one or more PDF or TXT files, then click **Upload**.
   The files are chunked, embedded, and stored in the in-memory ChromaDB collection.

2. **Ask questions** — Type a question in the chat input at the bottom of the page and press Enter.
   The assistant retrieves relevant chunks, grades their relevance, and generates a grounded answer.

3. **View sources** — Expand the **📎 Sources used** section beneath any answer to see which file and page each chunk came from.

4. **Clear the knowledge base** — Click **Clear All** in the sidebar to wipe all documents and start fresh.

> **Tip:** You can upload multiple files in one session — they all contribute to the same knowledge base.

---

## ⚙️ How It Works

### Ingestion pipeline

```
User uploads file
      │
      ▼
  PyPDF2 / UTF-8 decode
      │
      ▼
  RecursiveCharacterTextSplitter
  (chunk_size=1000, overlap=200)
      │
      ▼
  GoogleGenerativeAIEmbeddings
  (models/embedding-001)
      │
      ▼
  ChromaDB in-memory collection
```

### Query pipeline (LangGraph)

1. **`retrieve_node`** — The user query is embedded and a cosine similarity search returns the top-5 document chunks from ChromaDB.

2. **`grade_node`** — Each chunk is individually sent to Gemini with a strict yes/no prompt: *"Is this chunk relevant to the question?"* Irrelevant chunks are dropped.

3. **`generate_node`** — The surviving chunks are concatenated into a context block. The last 4 conversation turns are prepended as history. Gemini is instructed to answer strictly from the provided context and to acknowledge gaps rather than hallucinate.

4. **`no_docs_node`** — If `has_docs` is `False` at graph entry, this node fires instead of the retrieval path and returns a helpful onboarding message.

---

## 🔮 Future Improvements

| Area | Idea |
|---|---|
| **Evaluation** | Integrate [RAGAS](https://docs.ragas.io/) for automated faithfulness, answer relevancy, and context precision scoring. |
| **Multi-user support** | Replace the single in-memory ChromaDB client with a per-session collection keyed by a UUID, enabling concurrent users. |
| **Cloud deployment** | Containerise with Docker and deploy to Cloud Run or Hugging Face Spaces; persist the vector store with ChromaDB's persistent client or a managed service like Pinecone. |
| **Advanced chunking** | Experiment with semantic chunking or LangChain's `SemanticChunker` for better context boundaries. |
| **Hybrid search** | Add BM25 keyword search alongside dense retrieval and use a cross-encoder reranker (e.g., Cohere Rerank) for higher recall. |
| **Streaming responses** | Use Streamlit's `st.write_stream` with LangChain's streaming callbacks to display token-by-token output. |
| **Document management** | Allow selective removal of individual files from the knowledge base without a full reset. |
| **Auth & multi-tenancy** | Add Streamlit Authenticator with per-user knowledge bases stored in a cloud vector DB. |

---

## 📄 License

MIT © 2024
