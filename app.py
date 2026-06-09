from dotenv import load_dotenv
import os
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env file")

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

import io
from typing import List

import streamlit as st
import PyPDF2
from langchain.schema import Document

from rag.embeddings import get_embeddings
from rag.retriever import create_vectorstore, add_documents
from rag.workflow import build_workflow

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []   # track names already processed

if "workflow" not in st.session_state:
    st.session_state.workflow = build_workflow()

# ---------------------------------------------------------------------------
# Document parsing helpers
# ---------------------------------------------------------------------------

def _parse_pdf(file_bytes: bytes, filename: str) -> List[Document]:
    """Extract text from a PDF file, one Document per page."""
    docs = []
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"source": filename, "page": page_num},
            ))
    return docs


def _parse_txt(file_bytes: bytes, filename: str) -> List[Document]:
    """Parse a plain-text file as a single Document."""
    text = file_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    return [Document(
        page_content=text,
        metadata={"source": filename, "page": None},
    )]


def process_uploaded_file(uploaded_file) -> List[Document]:
    """Dispatch to the correct parser based on file extension."""
    file_bytes = uploaded_file.read()
    name = uploaded_file.name
    ext = name.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        return _parse_pdf(file_bytes, name)
    elif ext == "txt":
        return _parse_txt(file_bytes, name)
    else:
        st.warning(f"Unsupported file type: {ext}")
        return []

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📂 Knowledge Base")
    st.caption("Upload PDFs or text files to build your knowledge base.")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col1, col2 = st.columns(2)

    with col1:
        upload_btn = st.button("Upload", use_container_width=True, type="primary")

    with col2:
        clear_btn = st.button("Clear All", use_container_width=True, type="secondary")

    if upload_btn and uploaded_files:
        new_files = [
            f for f in uploaded_files
            if f.name not in st.session_state.uploaded_files
        ]
        if not new_files:
            st.info("All selected files are already in the knowledge base.")
        else:
            with st.spinner(f"Processing {len(new_files)} file(s)..."):
                all_docs: List[Document] = []
                for f in new_files:
                    docs = process_uploaded_file(f)
                    all_docs.extend(docs)

                if all_docs:
                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = create_vectorstore(all_docs, get_embeddings())
                    else:
                        st.session_state.vectorstore = add_documents(
                            st.session_state.vectorstore, all_docs, get_embeddings()
                        )
                    for f in new_files:
                        st.session_state.uploaded_files.append(f.name)
                    st.success(
                        f"Added {len(all_docs)} chunk(s) from "
                        f"{len(new_files)} file(s)."
                    )
                else:
                    st.error("No extractable text found in the uploaded files.")

    if clear_btn:
        st.session_state.vectorstore = None
        st.session_state.uploaded_files = []
        st.session_state.chat_history = []
        st.success("Knowledge base cleared.")
        st.rerun()

    if st.session_state.uploaded_files:
        st.markdown("---")
        st.markdown("**Indexed files:**")
        for fname in st.session_state.uploaded_files:
            st.markdown(f"- `{fname}`")

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("🧠 RAG Knowledge Assistant")
st.caption(
    "Ask questions about your uploaded documents. "
    "Powered by Google Gemini + LangGraph + FAISS."
)

st.divider()

# Render chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 Sources used", expanded=False):
                for i, src in enumerate(msg["sources"], start=1):
                    page_str = f" · Page {src['page']}" if src.get("page") else ""
                    st.markdown(f"**{i}. {src['source']}{page_str}**")
                    st.caption(src["content"] + ("…" if len(src["content"]) >= 300 else ""))

# Chat input
query = st.chat_input("Ask a question about your documents…")

if query:
    # Show user message immediately
    with st.chat_message("user"):
        st.markdown(query)

    st.session_state.chat_history.append({"role": "user", "content": query})

    # Run the LangGraph workflow
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            initial_state = {
                "query": query,
                "documents": [],
                "generation": "",
                "chat_history": st.session_state.chat_history[:-1],  # exclude current user msg
                "has_docs": st.session_state.vectorstore is not None,
                "sources": [],
                "vectorstore": st.session_state.vectorstore,
            }
            try:
                result = st.session_state.workflow.invoke(initial_state)
                answer = result.get("generation", "Sorry, I could not generate a response.")
                sources = result.get("sources", [])
            except Exception as e:
                answer = f"An error occurred while processing your query: {str(e)}"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander("📎 Sources used", expanded=False):
                for i, src in enumerate(sources, start=1):
                    page_str = f" · Page {src['page']}" if src.get("page") else ""
                    st.markdown(f"**{i}. {src['source']}{page_str}**")
                    st.caption(src["content"] + ("…" if len(src["content"]) >= 300 else ""))

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
