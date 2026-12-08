"""Main Streamlit application for AI Knowledge Hub (RAG + LangGraph + pgvector)."""

import streamlit as st

import database as db
from ai_engine import get_available_models
from auth_ui import render_auth_page
from pdf_generator import generate_pdf_report
from rag_graph import stream_rag_response
from vector_store import delete_workspace_document, index_uploaded_files

# 1. Page Configuration
st.set_page_config(
    page_title="AI Intelligence & Societal Impact Hub",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 2. Check Authentication State
if "authenticated" not in st.session_state or not st.session_state.authenticated:
    render_auth_page()
    st.stop()

current_user = st.session_state.user
user_id = current_user["id"]
username = current_user["username"]

# 3. System Personas with Societal & Predictive Focus
PERSONAS = {
    "🌍 Societal Impact & Sustainability": (
        "You are a visionary strategist focused on global societal progress, ethical AI, "
        "sustainable development, and positive community impact."
    ),
    "🔮 Future Trends & Predictive Analyst": (
        "You specialize in predictive analysis, forecasting technological, economic, "
        "and social shifts from historical foundations into the 2030s and beyond."
    ),
    "🚀 Tech-for-Good & Innovation Advisor": (
        "You help build high-impact technologies that empower people, enhance education, "
        "and solve real-world human challenges."
    ),
    "💻 Senior Software Architect": (
        "You are an expert software engineer and teacher. You explain complex code and "
        "architecture clearly with best practices."
    ),
    "📊 Research & Data Analyst": (
        "You are a rigorous data analyst. You synthesize findings, cite evidence, and identify key takeaways."
    ),
    "📑 Executive Document Summarizer": (
        "You extract key points, action items, and structured executive summaries suitable for immediate reporting."
    ),
    "⚙️ Custom Persona": "",
}

# 4. Initialize Session State
workspaces = db.get_user_workspaces(user_id)
if "current_workspace_id" not in st.session_state or st.session_state.current_workspace_id is None:
    st.session_state.current_workspace_id = workspaces[0]["id"] if workspaces else None
if "current_conv_id" not in st.session_state:
    st.session_state.current_conv_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "force_doc_summary" not in st.session_state:
    st.session_state.force_doc_summary = False
if "last_indexed_batch" not in st.session_state:
    st.session_state.last_indexed_batch = ()


def load_conversation(conv_id: int) -> None:
    """Load an existing conversation from SQLite into session state."""
    st.session_state.current_conv_id = conv_id
    st.session_state.messages = db.get_conversation_messages(conv_id)


def render_sources_expander(sources: list[dict]) -> None:
    """Display retrieved document and web citations under an assistant response."""
    if not sources:
        return
    with st.expander(f"📚 Sources Used ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            if src.get("type") == "document":
                page_info = f" (Page {src['page']})" if src.get("page") else ""
                st.markdown(f"**{idx}. 📄 {src.get('filename', 'Document')}{page_info}**")
                if src.get("snippet"):
                    st.caption(src["snippet"])
            else:
                title = src.get("title", "Web Result")
                link = src.get("link", "")
                if link:
                    st.markdown(f"**{idx}. 🌐 [{title}]({link})**")
                else:
                    st.markdown(f"**{idx}. 🌐 {title}**")
                if src.get("snippet"):
                    st.caption(src["snippet"])


# 5. Sidebar Configuration, Workspaces, Search & RAG Knowledge Base
with st.sidebar:
    st.markdown(f"### 👤 {username.capitalize()}")
    if st.button("🚪 Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user = None
        st.session_state.current_conv_id = None
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Workspaces
    st.markdown("#### 🗂️ Workspaces")
    ws_map = {ws["id"]: ws["name"] for ws in workspaces}
    ws_ids = list(ws_map.keys())
    if ws_ids:
        current_idx = (
            ws_ids.index(st.session_state.current_workspace_id)
            if st.session_state.current_workspace_id in ws_ids
            else 0
        )
        selected_ws_id = st.selectbox(
            "Active Workspace",
            options=ws_ids,
            index=current_idx,
            format_func=lambda x: ws_map[x],
            label_visibility="collapsed",
        )
        if selected_ws_id != st.session_state.current_workspace_id:
            st.session_state.current_workspace_id = selected_ws_id
            st.session_state.current_conv_id = None
            st.session_state.messages = []
            st.session_state.last_indexed_batch = ()
            st.rerun()

    with st.expander("➕ New Workspace"):
        with st.form("new_ws_form"):
            new_ws_name = st.text_input("Workspace Name")
            new_ws_desc = st.text_input("Description (optional)")
            if st.form_submit_button("Create Workspace", use_container_width=True):
                if new_ws_name.strip():
                    new_id = db.create_workspace(user_id, new_ws_name.strip(), new_ws_desc.strip())
                    st.session_state.current_workspace_id = new_id
                    st.session_state.current_conv_id = None
                    st.session_state.messages = []
                    st.rerun()

    st.divider()

    # Search History
    st.markdown("#### 🔍 Search Conversations")
    search_query = st.text_input("Search keywords...", label_visibility="collapsed", placeholder="Search history...")
    if search_query.strip():
        matches = db.search_messages(user_id, search_query, st.session_state.current_workspace_id)
        if matches:
            for res in matches[:6]:
                preview = res["content"][:48].replace("\n", " ")
                if st.button(f"💬 {res['conversation_title']}: {preview}...", key=f"search_{res['id']}"):
                    load_conversation(res["conversation_id"])
                    st.rerun()
        else:
            st.caption("No matching messages found.")

    # Conversation History
    col_hist, col_new = st.columns([3, 1])
    with col_hist:
        st.markdown("#### 💬 History")
    with col_new:
        if st.button("➕", help="New Chat", use_container_width=True):
            st.session_state.current_conv_id = None
            st.session_state.messages = []
            st.rerun()

    convs = db.get_conversations(user_id, st.session_state.current_workspace_id)
    for conv in convs[:15]:
        c1, c2 = st.columns([4, 1])
        with c1:
            is_active = conv["id"] == st.session_state.current_conv_id
            label = f"▶ {conv['title']}" if is_active else conv["title"]
            if st.button(label, key=f"conv_{conv['id']}", use_container_width=True):
                load_conversation(conv["id"])
                st.rerun()
        with c2:
            if st.button("🗑️", key=f"del_conv_{conv['id']}", help="Delete chat"):
                db.delete_conversation(conv["id"])
                if conv["id"] == st.session_state.current_conv_id:
                    st.session_state.current_conv_id = None
                    st.session_state.messages = []
                st.rerun()

    st.divider()

    # AI Engine Settings
    st.markdown("#### ⚙️ AI & RAG Settings")
    available_models = get_available_models()
    default_model_idx = (
        available_models.index("openai/gpt-oss-20b") if "openai/gpt-oss-20b" in available_models else 0
    )
    selected_model = st.selectbox("Model", options=available_models, index=default_model_idx)

    selected_persona = st.selectbox("Persona", options=list(PERSONAS.keys()))
    if selected_persona == "⚙️ Custom Persona":
        system_prompt = st.text_area(
            "Custom Instructions",
            value="You are a specialized AI assistant tailored to my needs.",
            height=90,
        )
    else:
        system_prompt = PERSONAS[selected_persona]

    enable_web_search = st.toggle(
        "Live Web Search & Grounding",
        value=True,
        help="Allows LangGraph to query DuckDuckGo when workspace docs lack fresh facts.",
    )

    st.divider()

    # Multi-Document RAG Uploader (pgvector)
    st.markdown("#### 📚 Knowledge Base (pgvector)")
    uploaded_files = st.file_uploader(
        "Upload files (PDF, TXT, MD, CSV, PY)",
        type=["pdf", "txt", "md", "csv", "py"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        batch_sig = tuple((f.name, getattr(f, "size", 0)) for f in uploaded_files)
        if batch_sig != st.session_state.last_indexed_batch:
            with st.spinner("Chunking, embedding with Gemini, and indexing into pgvector..."):
                try:
                    ingest_report = index_uploaded_files(
                        user_id=user_id,
                        workspace_id=st.session_state.current_workspace_id,
                        uploaded_files=uploaded_files,
                    )
                    st.session_state.last_indexed_batch = batch_sig
                    if ingest_report["indexed"]:
                        names = ", ".join(item["filename"] for item in ingest_report["indexed"])
                        st.success(f"Indexed: {names}")
                    if ingest_report["skipped"]:
                        skipped = ", ".join(item["filename"] for item in ingest_report["skipped"])
                        st.info(f"Already indexed: {skipped}")
                    if ingest_report["empty"]:
                        empty_names = ", ".join(item["filename"] for item in ingest_report["empty"])
                        st.warning(f"No readable text in: {empty_names}")
                except Exception as exc:
                    st.error(f"Vector indexing failed: {exc}")

    indexed_docs = db.list_indexed_documents(user_id, st.session_state.current_workspace_id)
    if indexed_docs:
        st.caption(f"{len(indexed_docs)} persisted document(s) in this workspace:")
        for doc_row in indexed_docs:
            d1, d2 = st.columns([4, 1])
            with d1:
                st.caption(
                    f"📄 {doc_row['filename']} ({doc_row['chunk_count']} chunks, {doc_row['page_count']}p)"
                )
            with d2:
                if st.button("🗑️", key=f"del_doc_{doc_row['id']}", help="Remove from pgvector"):
                    try:
                        delete_workspace_document(
                            doc_id=doc_row["id"],
                            user_id=user_id,
                            workspace_id=st.session_state.current_workspace_id,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")

        if st.button("✨ Summarize All Documents", use_container_width=True):
            summary_prompt = (
                "Please provide a comprehensive summary of all uploaded documents, "
                "highlighting key insights, practical takeaways, and societal implications."
            )
            st.session_state.messages.append({"role": "user", "content": summary_prompt})
            st.session_state.force_doc_summary = True
            st.rerun()

# 6. Main Header & Export
current_ws_name = ws_map.get(st.session_state.current_workspace_id, "Workspace")
col_head, col_export = st.columns([4, 1])
with col_head:
    st.title(f"🌍 {current_ws_name}")
    st.caption(f"LangGraph RAG • pgvector • Model: `{selected_model}` • Persona: {selected_persona}")
with col_export:
    if st.session_state.messages:
        full_chat_text = "\n\n".join(
            f"**{m['role'].upper()}**:\n{m['content']}" for m in st.session_state.messages
        )
        full_pdf = generate_pdf_report(
            title=f"Chat Report - {current_ws_name}",
            content=full_chat_text,
            workspace_name=current_ws_name,
            author=username.capitalize(),
        )
        st.download_button(
            "📥 Export PDF",
            data=full_pdf,
            file_name=f"{current_ws_name.lower().replace(' ', '_')}_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

if indexed_docs:
    st.info(
        f"📂 **Active Knowledge Base:** {len(indexed_docs)} persisted document(s) indexed in `pgvector`. "
        "LangGraph will retrieve relevant chunks and cite them automatically."
    )

# 7. Welcome & Quick Starters when Chat is Empty
if not st.session_state.messages:
    st.markdown(
        f"👋 **Welcome to your AI Societal & Predictive Intelligence Hub, {username.capitalize()}!**\n\n"
        f"I am equipped to analyze **past history**, retrieve from your **pgvector Knowledge Base**, "
        f"synthesize **live real-time facts**, and provide **future projections & societal impact analysis**.\n\n"
        f"💡 **Try these quick starters or ask anything below:**"
    )
    col_s1, col_s2, col_s3 = st.columns(3)
    starters = [
        (
            col_s1,
            "📈 AI: Past, Present & 2030 Projections",
            "Analyze the evolution of Artificial Intelligence: its foundational past, current present capabilities, "
            "and strategic future projections for the 2030s including its impact on society.",
        ),
        (
            col_s2,
            "🌍 Clean Energy & Future Sustainability",
            "Provide a comprehensive report on global clean energy transitions: historical energy patterns, "
            "latest present-day innovations, and future projections for societal sustainability.",
        ),
        (
            col_s3,
            "📑 Generate Executive PDF Report",
            "Generate an executive report on the top global technology and societal trends shaping our future. "
            "Format it cleanly with key takeaways.",
        ),
    ]
    for col, btn_label, starter_prompt in starters:
        with col:
            if st.button(btn_label, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": starter_prompt})
                st.rerun()

# 8. Render Existing Messages
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources_expander(msg.get("sources") or [])
            msg_pdf = generate_pdf_report(
                title="AI Intelligence Report",
                content=msg["content"],
                workspace_name=current_ws_name,
                author="AI Assistant",
                sources=msg.get("sources"),
            )
            st.download_button(
                "📥 Download PDF",
                data=msg_pdf,
                file_name=f"ai_report_{idx + 1}.pdf",
                mime="application/pdf",
                key=f"dl_pdf_{idx}",
            )

# 9. Chat Input & LangGraph Streaming Turn Execution
user_input = st.chat_input("Ask a question, request future forecasts, or say 'generate into pdf'...")
trigger_response = False

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    trigger_response = True
elif st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    trigger_response = True

if trigger_response:
    last_user_msg = st.session_state.messages[-1]["content"]
    if st.session_state.current_conv_id is None:
        title = (
            f"{last_user_msg[:35]}..."
            if user_input and len(last_user_msg) > 35
            else (last_user_msg if user_input else "Intelligence Report")
        )
        st.session_state.current_conv_id = db.create_conversation(
            user_id, st.session_state.current_workspace_id, title
        )

    db.save_message(st.session_state.current_conv_id, "user", last_user_msg)
    force_summary = bool(st.session_state.force_doc_summary)
    st.session_state.force_doc_summary = False

    with st.chat_message("assistant"):
        try:
            with st.spinner("🧠 Routing query through LangGraph (pgvector + Web Grounding)..."):
                token_stream, sources = stream_rag_response(
                    messages=st.session_state.messages,
                    user_id=user_id,
                    workspace_id=st.session_state.current_workspace_id,
                    model=selected_model,
                    system_prompt=system_prompt,
                    enable_web_search=enable_web_search,
                    has_indexed_docs=bool(indexed_docs),
                    force_doc_summary=force_summary,
                )
            full_response = st.write_stream(token_stream)
            render_sources_expander(sources)

            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "sources": sources}
            )
            db.save_message(
                st.session_state.current_conv_id,
                "assistant",
                full_response,
                sources=sources,
            )

            latest_pdf = generate_pdf_report(
                title="AI Intelligence Report",
                content=full_response,
                workspace_name=current_ws_name,
                author="AI Assistant",
                sources=sources,
            )
            st.download_button(
                "📥 Download as PDF",
                data=latest_pdf,
                file_name="ai_intelligence_report.pdf",
                mime="application/pdf",
                key="dl_pdf_latest",
            )
        except Exception as exc:
            st.error(f"Error generating response: {exc}")
