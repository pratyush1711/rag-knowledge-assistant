from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def _split_documents(documents: List[Document]) -> List[Document]:
    return _splitter.split_documents(documents)


def create_vectorstore(chunks: List[Document], embeddings) -> FAISS:
    """Create a new FAISS vector store from the provided document chunks."""
    split_chunks = _split_documents(chunks)
    return FAISS.from_documents(split_chunks, embeddings)


def add_documents(vectorstore: FAISS, chunks: List[Document], embeddings) -> FAISS:
    """Merge new chunks into an existing FAISS vector store."""
    split_chunks = _split_documents(chunks)
    new_store = FAISS.from_documents(split_chunks, embeddings)
    vectorstore.merge_from(new_store)
    return vectorstore


def retrieve(vectorstore: FAISS, query: str, k: int = 5) -> List[Document]:
    """Return the top-k most relevant chunks for a query."""
    try:
        return vectorstore.similarity_search(query, k=k)
    except Exception:
        return []
