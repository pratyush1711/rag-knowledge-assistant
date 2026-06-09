import os
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from langchain.schema import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from rag.retriever import retrieve

load_dotenv()


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    query: str
    documents: List[Document]
    generation: str
    chat_history: List[dict]   # [{"role": "user"|"assistant", "content": "..."}]
    has_docs: bool
    sources: List[dict]        # [{"source": str, "page": int|None, "content": str}]
    vectorstore: Optional[object]


# ---------------------------------------------------------------------------
# LLM helper
# ---------------------------------------------------------------------------

def _get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GOOGLE_API_KEY is not set.")
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        google_api_key=api_key,
        temperature=0.3,
        convert_system_message_to_human=True,
    )


# ---------------------------------------------------------------------------
# Node: no_docs_node — user hasn't uploaded anything yet
# ---------------------------------------------------------------------------

def no_docs_node(state: RAGState) -> RAGState:
    return {
        **state,
        "generation": (
            "I don't have any documents in my knowledge base yet. "
            "Please upload a PDF or TXT file using the sidebar to get started."
        ),
        "documents": [],
        "sources": [],
    }


# ---------------------------------------------------------------------------
# Node: retrieve_node — similarity search against vector store
# ---------------------------------------------------------------------------

def retrieve_node(state: RAGState) -> RAGState:
    try:
        docs = retrieve(state["vectorstore"], state["query"], k=5)
    except Exception as e:
        docs = []

    sources = []
    for doc in docs:
        meta = doc.metadata or {}
        sources.append({
            "source": meta.get("source", "Unknown"),
            "page": meta.get("page", None),
            "content": doc.page_content[:300],
        })

    return {**state, "documents": docs, "sources": sources}


# ---------------------------------------------------------------------------
# Node: grade_node — filter irrelevant chunks with Gemini
# ---------------------------------------------------------------------------

def grade_node(state: RAGState) -> RAGState:
    if not state["documents"]:
        return state

    llm = _get_llm()
    query = state["query"]
    graded_docs = []
    graded_sources = []

    for doc, src in zip(state["documents"], state["sources"]):
        prompt = (
            f"You are a relevance grader. Given the following question and document chunk, "
            f"respond with only 'yes' if the chunk is relevant to the question, or 'no' if it is not.\n\n"
            f"Question: {query}\n\n"
            f"Document chunk:\n{doc.page_content}\n\n"
            f"Is this chunk relevant? Answer yes or no:"
        )
        try:
            response = llm.invoke(prompt)
            verdict = response.content.strip().lower()
            if verdict.startswith("yes"):
                graded_docs.append(doc)
                graded_sources.append(src)
        except Exception:
            # Keep the doc on grading error to avoid silent data loss
            graded_docs.append(doc)
            graded_sources.append(src)

    # If grading filtered everything out, fall back to original set
    if not graded_docs:
        graded_docs = state["documents"]
        graded_sources = state["sources"]

    return {**state, "documents": graded_docs, "sources": graded_sources}


# ---------------------------------------------------------------------------
# Node: generate_node — answer the query using context + chat history
# ---------------------------------------------------------------------------

def generate_node(state: RAGState) -> RAGState:
    llm = _get_llm()
    query = state["query"]
    docs = state["documents"]
    history = state.get("chat_history", [])

    context = "\n\n---\n\n".join(doc.page_content for doc in docs) if docs else ""

    # Build conversation history string (last 4 messages)
    history_str = ""
    for msg in history[-4:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    if context:
        system_prompt = (
            "You are a knowledgeable assistant that answers questions based strictly on "
            "the provided context. If the context does not contain enough information to "
            "answer the question fully, say so explicitly rather than guessing. "
            "Be concise, accurate, and cite relevant details from the context.\n\n"
            f"Context:\n{context}\n\n"
            f"Conversation history:\n{history_str}"
            f"User: {query}\nAssistant:"
        )
    else:
        system_prompt = (
            "You are a helpful assistant. The user's knowledge base is empty or no relevant "
            "documents were found for this query. Let the user know and suggest uploading "
            "relevant documents.\n\n"
            f"Conversation history:\n{history_str}"
            f"User: {query}\nAssistant:"
        )

    try:
        response = llm.invoke(system_prompt)
        generation = response.content.strip()
    except Exception as e:
        generation = f"I encountered an error while generating a response: {str(e)}"

    return {**state, "generation": generation}


# ---------------------------------------------------------------------------
# Conditional router: decides entry path based on has_docs
# ---------------------------------------------------------------------------

def route_entry(state: RAGState) -> str:
    return "retrieve_node" if state.get("has_docs") else "no_docs_node"


# ---------------------------------------------------------------------------
# Build and compile the LangGraph workflow
# ---------------------------------------------------------------------------

def build_workflow():
    """Compile and return the RAG StateGraph."""
    graph = StateGraph(RAGState)

    graph.add_node("retrieve_node", retrieve_node)
    graph.add_node("grade_node", grade_node)
    graph.add_node("generate_node", generate_node)
    graph.add_node("no_docs_node", no_docs_node)

    graph.add_conditional_edges(START, route_entry, {
        "retrieve_node": "retrieve_node",
        "no_docs_node": "no_docs_node",
    })

    graph.add_edge("retrieve_node", "grade_node")
    graph.add_edge("grade_node", "generate_node")
    graph.add_edge("generate_node", END)
    graph.add_edge("no_docs_node", END)

    return graph.compile()
