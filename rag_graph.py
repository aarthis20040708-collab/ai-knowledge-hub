"""LangGraph StateGraph orchestrating RAG retrieval, web search grounding, and Groq synthesis."""

import re
from typing import Annotated, Any, Callable, Iterator, Literal, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from ai_engine import (
    build_system_prompt,
    convert_history_to_langchain_messages,
    get_chat_llm,
    stream_chat_with_fallback,
)
from search_service import format_search_context, search_live_web
from vector_store import get_workspace_summary_chunks, retrieve_relevant_chunks

_FRESHNESS_PATTERN = re.compile(
    r"(?i)\b(latest|current|today|recent|news|now|2025|2026|2027|2030|forecast|trend|update|live)\b"
)
_GREETING_PATTERN = re.compile(r"(?i)^\s*(hi|hello|hey|thanks|thank you|good morning|good evening)[!.\s]*$")


class AgentState(TypedDict):
    """Shared state passed through LangGraph nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    raw_messages: list[dict]
    user_id: int
    workspace_id: int
    model: str
    system_prompt: str
    enable_web_search: bool
    has_indexed_docs: bool
    force_doc_summary: bool
    retrieved_docs: list[Document]
    web_results: list[dict]
    sources: list[dict]
    route_decision: Literal["retrieve", "web_only", "direct"]
    prepared_messages: list[BaseMessage]
    answer: str


def _latest_user_query(state: AgentState) -> str:
    """Extract the most recent user prompt from state."""
    raw = state.get("raw_messages") or []
    for msg in reversed(raw):
        if msg.get("role") == "user":
            return str(msg.get("content", "")).strip()
    for msg in reversed(state.get("messages") or []):
        if getattr(msg, "type", "") == "human":
            return str(msg.content).strip()
    return ""


def format_retrieved_chunks(docs: list[Document]) -> str:
    """Format retrieved LangChain Document chunks with filename and page citations."""
    if not docs:
        return ""
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        filename = meta.get("filename", "Unknown Document")
        page = meta.get("page")
        location = f", Page {page}" if page else ""
        blocks.append(f"[Doc {idx}: {filename}{location}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def _extract_doc_sources(docs: list[Document]) -> list[dict]:
    """Build deduplicated document citation objects from retrieved chunks."""
    seen: set[tuple] = set()
    sources: list[dict] = []
    for doc in docs:
        meta = doc.metadata or {}
        filename = meta.get("filename", "Document")
        page = meta.get("page")
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "type": "document",
                "filename": filename,
                "page": page,
                "snippet": doc.page_content[:200].replace("\n", " ").strip(),
            }
        )
    return sources


def _extract_web_sources(web_results: list[dict]) -> list[dict]:
    """Build web citation objects from DuckDuckGo results."""
    return [
        {
            "type": "web",
            "title": item.get("title", "Web Result"),
            "link": item.get("link", ""),
            "snippet": item.get("snippet", "")[:200],
        }
        for item in web_results
    ]


def _build_context_subgraph(
    retriever_fn: Callable[..., list[Document]] = retrieve_relevant_chunks,
    summary_retriever_fn: Callable[..., list[Document]] = get_workspace_summary_chunks,
    web_search_fn: Callable[..., list[dict]] = search_live_web,
    include_generate: bool = False,
    llm_fn: Optional[Callable[[list[BaseMessage], str], str]] = None,
) -> StateGraph:
    """Build the LangGraph nodes responsible for routing, pgvector retrieval, grading, and search."""

    def route_query(state: AgentState) -> dict:
        query = _latest_user_query(state)
        if state.get("force_doc_summary") and state.get("has_indexed_docs"):
            return {"route_decision": "retrieve"}
        if _GREETING_PATTERN.match(query) and not state.get("has_indexed_docs"):
            return {"route_decision": "direct"}
        if state.get("has_indexed_docs"):
            return {"route_decision": "retrieve"}
        if state.get("enable_web_search") and query:
            return {"route_decision": "web_only"}
        return {"route_decision": "direct"}

    def retrieve_docs(state: AgentState) -> dict:
        user_id = state["user_id"]
        workspace_id = state["workspace_id"]
        if state.get("force_doc_summary"):
            docs = summary_retriever_fn(user_id=user_id, workspace_id=workspace_id)
        else:
            query = _latest_user_query(state)
            docs = retriever_fn(user_id=user_id, workspace_id=workspace_id, query=query)
        return {
            "retrieved_docs": docs,
            "sources": _extract_doc_sources(docs),
        }

    def assess_context(state: AgentState) -> Literal["web_search", "prepare_prompt"]:
        if not state.get("enable_web_search"):
            return "prepare_prompt"
        if state.get("force_doc_summary") and state.get("retrieved_docs"):
            return "prepare_prompt"
        query = _latest_user_query(state)
        docs = state.get("retrieved_docs") or []
        if not docs or _FRESHNESS_PATTERN.search(query):
            return "web_search"
        return "prepare_prompt"

    def run_web_search(state: AgentState) -> dict:
        query = _latest_user_query(state)
        results = web_search_fn(query, max_results=3)
        existing_sources = list(state.get("sources") or [])
        existing_sources.extend(_extract_web_sources(results))
        return {
            "web_results": results,
            "sources": existing_sources,
        }

    def prepare_prompt(state: AgentState) -> dict:
        doc_context = format_retrieved_chunks(state.get("retrieved_docs") or [])
        search_context = format_search_context(state.get("web_results") or [])
        full_system = build_system_prompt(
            system_prompt=state.get("system_prompt", ""),
            search_context=search_context,
            document_context=doc_context,
        )
        raw_msgs = state.get("raw_messages") or []
        prepared = convert_history_to_langchain_messages(raw_msgs, full_system)
        return {"prepared_messages": prepared}

    graph = StateGraph(AgentState)
    graph.add_node("route_query", route_query)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("web_search", run_web_search)
    graph.add_node("prepare_prompt", prepare_prompt)

    graph.add_edge(START, "route_query")
    graph.add_conditional_edges(
        "route_query",
        lambda state: state["route_decision"],
        {
            "retrieve": "retrieve_docs",
            "web_only": "web_search",
            "direct": "prepare_prompt",
        },
    )
    graph.add_conditional_edges(
        "retrieve_docs",
        assess_context,
        {
            "web_search": "web_search",
            "prepare_prompt": "prepare_prompt",
        },
    )
    graph.add_edge("web_search", "prepare_prompt")
    if include_generate:
        def generate_answer(state: AgentState) -> dict:
            prepared = state["prepared_messages"]
            model = state.get("model", "openai/gpt-oss-20b")
            if llm_fn is not None:
                text = llm_fn(prepared, model)
            else:
                llm = get_chat_llm(model=model, streaming=False)
                text = str(llm.invoke(prepared).content)
            return {"answer": text, "messages": [AIMessage(content=text)]}

        graph.add_node("generate", generate_answer)
        graph.add_edge("prepare_prompt", "generate")
        graph.add_edge("generate", END)
    else:
        graph.add_edge("prepare_prompt", END)
    return graph


def build_context_graph(**kwargs: Any):
    """Compile the context-gathering LangGraph workflow."""
    return _build_context_subgraph(include_generate=False, **kwargs).compile()


def build_rag_graph(
    retriever_fn: Callable[..., list[Document]] = retrieve_relevant_chunks,
    summary_retriever_fn: Callable[..., list[Document]] = get_workspace_summary_chunks,
    web_search_fn: Callable[..., list[dict]] = search_live_web,
    llm_fn: Optional[Callable[[list[BaseMessage], str], str]] = None,
):
    """Compile the complete end-to-end LangGraph workflow including answer generation."""
    return _build_context_subgraph(
        retriever_fn=retriever_fn,
        summary_retriever_fn=summary_retriever_fn,
        web_search_fn=web_search_fn,
        include_generate=True,
        llm_fn=llm_fn,
    ).compile()


def stream_rag_response(
    messages: list[dict],
    user_id: int,
    workspace_id: int,
    model: str = "openai/gpt-oss-20b",
    system_prompt: str = "",
    enable_web_search: bool = True,
    has_indexed_docs: bool = False,
    force_doc_summary: bool = False,
    context_graph: Optional[Any] = None,
) -> tuple[Iterator[str], list[dict]]:
    """Run LangGraph routing/retrieval/search and return (token_stream, sources)."""
    compiled = context_graph or build_context_graph()
    initial_state: AgentState = {
        "messages": [],
        "raw_messages": messages,
        "user_id": int(user_id),
        "workspace_id": int(workspace_id),
        "model": model,
        "system_prompt": system_prompt,
        "enable_web_search": enable_web_search,
        "has_indexed_docs": has_indexed_docs,
        "force_doc_summary": force_doc_summary,
        "retrieved_docs": [],
        "web_results": [],
        "sources": [],
        "route_decision": "direct",
        "prepared_messages": [],
        "answer": "",
    }
    final_state = compiled.invoke(initial_state)
    sources = final_state.get("sources") or []
    prepared_messages = final_state["prepared_messages"]
    token_stream = stream_chat_with_fallback(prepared_messages, model=model)
    return token_stream, sources
