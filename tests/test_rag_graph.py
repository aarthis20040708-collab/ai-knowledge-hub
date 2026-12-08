"""Unit tests for LangGraph RAG routing, retrieval, web fallback, and generation."""

from langchain_core.documents import Document

from rag_graph import build_rag_graph


def _base_state(**overrides):
    state = {
        "messages": [],
        "raw_messages": [{"role": "user", "content": "What does the report say about revenue?"}],
        "user_id": 1,
        "workspace_id": 10,
        "model": "openai/gpt-oss-20b",
        "system_prompt": "Be concise.",
        "enable_web_search": True,
        "has_indexed_docs": True,
        "force_doc_summary": False,
        "retrieved_docs": [],
        "web_results": [],
        "sources": [],
        "route_decision": "direct",
        "prepared_messages": [],
        "answer": "",
    }
    state.update(overrides)
    return state


def test_rag_graph_retrieves_docs_without_web_when_chunks_sufficient():
    called = {"web": False}

    def fake_retriever(**kwargs):
        return [
            Document(
                page_content="Q4 revenue grew 28% year over year.",
                metadata={"filename": "annual_report.pdf", "page": 4},
            )
        ]

    def fake_web(query, max_results=3):
        called["web"] = True
        return []

    def fake_llm(messages, model):
        return "Revenue grew 28% YoY according to annual_report.pdf (Page 4)."

    graph = build_rag_graph(retriever_fn=fake_retriever, web_search_fn=fake_web, llm_fn=fake_llm)
    result = graph.invoke(_base_state())

    assert result["route_decision"] == "retrieve"
    assert called["web"] is False
    assert result["sources"] == [
        {
            "type": "document",
            "filename": "annual_report.pdf",
            "page": 4,
            "snippet": "Q4 revenue grew 28% year over year.",
        }
    ]
    assert "28% YoY" in result["answer"]


def test_rag_graph_falls_back_to_web_when_retrieval_empty():
    def fake_retriever(**kwargs):
        return []

    def fake_web(query, max_results=3):
        return [{"title": "Live News", "snippet": "Current update", "link": "https://example.com"}]

    def fake_llm(messages, model):
        return "Synthesized from live web search."

    graph = build_rag_graph(retriever_fn=fake_retriever, web_search_fn=fake_web, llm_fn=fake_llm)
    result = graph.invoke(_base_state())

    assert len(result["web_results"]) == 1
    assert result["sources"][0]["type"] == "web"
    assert result["sources"][0]["link"] == "https://example.com"


def test_rag_graph_routes_directly_for_greeting_without_docs():
    called = {"retrieve": False, "web": False}

    def fake_retriever(**kwargs):
        called["retrieve"] = True
        return []

    def fake_web(query, max_results=3):
        called["web"] = True
        return []

    graph = build_rag_graph(
        retriever_fn=fake_retriever,
        web_search_fn=fake_web,
        llm_fn=lambda msgs, m: "Hello!",
    )
    result = graph.invoke(
        _base_state(
            raw_messages=[{"role": "user", "content": "Hello!"}],
            has_indexed_docs=False,
        )
    )

    assert result["route_decision"] == "direct"
    assert called["retrieve"] is False
    assert called["web"] is False
    assert result["answer"] == "Hello!"
