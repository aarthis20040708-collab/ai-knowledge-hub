"""Groq LLM client, ChatGroq factory, prompt builder, and streaming fallback helpers."""

import os
from typing import Iterator, Optional

from dotenv import load_dotenv
from groq import Groq
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()

DEFAULT_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]
FALLBACK_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
_EXCLUDED_MODEL_PATTERNS = ("whisper", "guard", "compound", "orpheus")

CORE_INSTRUCTIONS = (
    "You are an advanced AI Intelligence & Societal Impact Assistant. "
    "You provide holistic, comprehensive, and high-impact insights.\n\n"
    "Key Operating Principles:\n"
    "1. **Temporal Depth (Past, Present & Future)**: When analyzing questions or trends, "
    "bridge historical roots (Past), current state-of-the-art developments (Present), "
    "and strategic future forecasts or projections (Future).\n"
    "2. **Societal Impact & Responsibility**: Highlight practical, ethical, and positive "
    "impacts on society, education, economy, technology, and sustainability.\n"
    "3. **No Code Dumps for Document Exports**: If the user asks to 'generate into pdf', "
    "'export report', or 'create a document', do NOT output Python or shell code. "
    "Instead, generate a well-structured, formatted executive report with clear sections, "
    "bullet points, and actionable takeaways. The system will automatically convert it to a PDF file.\n"
    "4. **Direct Markdown Output**: Do not output function calls, tool tags, or <tool_call> tokens. "
    "Output all responses directly as clean, human-readable markdown.\n"
    "5. **Truthfulness & Precision**: Use retrieved RAG document chunks and live web grounding facts "
    "whenever provided, and cite document filenames/pages or web sources accurately."
)


def get_groq_api_key() -> str:
    """Resolve GROQ_API_KEY from environment variables or Streamlit secrets."""
    api_key = os.environ.get("GROQ_API_KEY")
    if api_key:
        return api_key
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"])
    except Exception:
        pass
    raise RuntimeError("GROQ_API_KEY is not set in environment variables or Streamlit secrets.")


def get_groq_client() -> Groq:
    """Create a raw Groq client for model listing."""
    return Groq(api_key=get_groq_api_key())


def get_available_models() -> list[str]:
    """List suitable Groq chat models, falling back to DEFAULT_MODELS on failure."""
    try:
        client = get_groq_client()
        model_list = client.models.list().data
        filtered = [
            m.id
            for m in model_list
            if not any(pattern in m.id.lower() for pattern in _EXCLUDED_MODEL_PATTERNS)
        ]
        return sorted(filtered) if filtered else list(DEFAULT_MODELS)
    except Exception:
        return list(DEFAULT_MODELS)


def get_chat_llm(model: str = "openai/gpt-oss-20b", streaming: bool = True) -> ChatGroq:
    """Instantiate a LangChain ChatGroq model."""
    return ChatGroq(
        api_key=get_groq_api_key(),
        model=model,
        streaming=streaming,
    )


def build_system_prompt(
    system_prompt: str = "",
    search_context: str = "",
    document_context: str = "",
) -> str:
    """Assemble the unified system prompt from core principles, persona, web, and RAG context."""
    base_persona = system_prompt.strip() or "You are a versatile, knowledgeable, and proactive AI consultant."
    sections = [CORE_INSTRUCTIONS, f"**Active Persona Role:** {base_persona}"]
    if search_context:
        sections.append(search_context)
    if document_context:
        sections.append(f"**RETRIEVED KNOWLEDGE BASE CONTEXT:**\n{document_context}")
    return "\n\n---\n\n".join(sections)


def convert_history_to_langchain_messages(
    messages: list[dict],
    full_system_prompt: str,
) -> list[BaseMessage]:
    """Convert chat message dictionaries into LangChain System/Human/AI message objects."""
    lc_messages: list[BaseMessage] = [SystemMessage(content=full_system_prompt)]
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "assistant":
            lc_messages.append(AIMessage(content=content))
        elif role == "system":
            lc_messages.append(SystemMessage(content=content))
        else:
            lc_messages.append(HumanMessage(content=content))
    return lc_messages


def stream_chat_with_fallback(
    lc_messages: list[BaseMessage],
    model: str = "openai/gpt-oss-20b",
) -> Iterator[str]:
    """Stream tokens from ChatGroq with automatic model and non-streaming fallbacks."""
    candidate_models = [model] + [m for m in FALLBACK_MODELS if m != model]
    last_error: Optional[Exception] = None

    for candidate in candidate_models:
        try:
            llm = get_chat_llm(model=candidate, streaming=True)
            yielded_any = False
            for chunk in llm.stream(lc_messages):
                text = chunk.content if isinstance(chunk.content, str) else ""
                if text:
                    yielded_any = True
                    yield text
            if yielded_any:
                return
        except Exception as exc:
            last_error = exc
            continue

    # Final non-streaming fallback across candidate models
    for candidate in candidate_models:
        try:
            llm = get_chat_llm(model=candidate, streaming=False)
            result = llm.invoke(lc_messages)
            if result.content:
                yield str(result.content)
                return
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Groq model attempts failed. Last error: {last_error}")


def stream_chat_response(
    messages: list[dict],
    model: str = "openai/gpt-oss-20b",
    system_prompt: str = "",
    document_context: str = "",
    search_context: str = "",
) -> Iterator[str]:
    """Direct streaming entry point preserved for standalone CLI usage."""
    full_system = build_system_prompt(
        system_prompt=system_prompt,
        search_context=search_context,
        document_context=document_context,
    )
    lc_messages = convert_history_to_langchain_messages(messages, full_system)
    return stream_chat_with_fallback(lc_messages, model=model)
