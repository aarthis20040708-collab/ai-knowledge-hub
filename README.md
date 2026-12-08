# 🤖 AI Knowledge Hub — Agentic RAG Edition

![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C?style=for-the-badge)
![pgvector](https://img.shields.io/badge/Vector%20DB-PostgreSQL%20%2B%20pgvector-336791?style=for-the-badge&logo=postgresql&logoColor=white)
![Groq](https://img.shields.io/badge/LLM%20Engine-Groq%20LPU-F55036?style=for-the-badge)
![Gemini Embeddings](https://img.shields.io/badge/Embeddings-Gemini%20001-4285F4?style=for-the-badge&logo=google&logoColor=white)

A multi-tenant **Agentic RAG Knowledge Hub & Document Assistant** rebuilt with **LangChain**, **LangGraph**, **PostgreSQL + `pgvector`**, **Gemini Embeddings (`gemini-embedding-001`)**, and **Groq LPU streaming inference**.

Instead of stuffing raw documents into the prompt on every turn, uploaded files are chunked, deduplicated, embedded, and persisted in `pgvector` per user workspace—then dynamically routed through a **LangGraph `StateGraph`** alongside live DuckDuckGo web grounding and inline source citations.

---

## 🏗️ LangGraph RAG Architecture

```mermaid
flowchart TD
    UI["Streamlit UI (web_app.py)"] --> Auth["Auth & Workspaces (auth_ui.py / database.py)"]
    UI --> Upload["Sidebar File Uploader"]
    Upload --> Chunk["Extract & Split Chunks (document_processor.py)"]
    Chunk --> Embed["Gemini gemini-embedding-001 (vector_store.py)"]
    Embed --> PGV[("PostgreSQL + pgvector")]

    UI --> Prompt["User Query / Quick Starter / Summarize Docs"]
    Prompt --> Route["LangGraph: route_query"]
    Route -->|Has workspace docs| Retrieve["LangGraph: retrieve_docs (pgvector filter: user_id, workspace_id)"]
    Route -->|No docs + Web enabled| Web["LangGraph: web_search (DuckDuckGo)"]
    Route -->|Greeting / Direct| Prepare["LangGraph: prepare_prompt"]
    Retrieve --> Assess{"assess_context: Empty or Freshness Needed?"}
    Assess -->|Yes + Web enabled| Web
    Assess -->|No| Prepare
    Web --> Prepare
    PGV --> Retrieve
    Prepare --> Stream["ChatGroq Streaming + Model Fallback (ai_engine.py)"]
    Stream --> Save["Save Chat & Sources (SQLite) + Export PDF (pdf_generator.py)"]
```

---

## 🌟 Key Features

### 1. Persistent `pgvector` Knowledge Base
- Upload **multiple files simultaneously** (`.pdf`, `.txt`, `.md`, `.csv`, `.py`).
- Automatic per-page PDF extraction (`pypdf`), SHA-256 content deduplication (`file_hash`), and `RecursiveCharacterTextSplitter` chunking (`chunk_size=1000`, `chunk_overlap=150`).
- Chunks are embedded with **Gemini `gemini-embedding-001`** (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) and persisted in PostgreSQL (`pgvector`), strictly scoped by `(user_id, workspace_id)`.
- View persisted documents across sessions and delete individual documents from both the SQLite registry and `pgvector`.

### 2. LangGraph Agentic Routing & Web Grounding
- **`route_query`**: Routes queries across document retrieval, web-only search, or direct conversation.
- **`retrieve_docs`**: Fetches top-$k$ workspace chunks (or representative multi-document chunks for **"✨ Summarize All Documents"**).
- **`assess_context` + `web_search`**: Automatically falls back to live **DuckDuckGo** results (`ddgs`) when workspace retrieval is empty or when prompts ask for current/recent facts.
- **Inline Citations (`📚 Sources Used`)**: Every assistant response displays an expandable list of retrieved document filenames/page numbers and web URLs.

### 3. Ultra-Fast Groq Streaming & Model Fallback
- Dynamically lists available Groq chat models (`get_available_models()`) while filtering out non-chat models (`whisper*`, `*guard*`, `*compound*`, `*orpheus*`).
- Streams tokens into the UI via `st.write_stream()` with automatic fallback (`openai/gpt-oss-20b` -> `qwen/qwen3.8-27b` -> non-streaming invoke).

### 4. Multi-Tenant Workspaces, Search & PDF Export
- **SQLite Persistence (`app_data.db`)**: User authentication, isolated workspaces, conversation history, source citations, and keyword search across past messages.
- **7 Built-in Personas**: Societal Impact, Future Trends, Tech-for-Good, Senior Software Architect, Research & Data Analyst, Executive Document Summarizer, and Custom Persona.
- **ReportLab PDF Export (`pdf_generator.py`)**: Export individual answers or entire conversations—including **Sources & References**—as formatted Letter-sized PDFs.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit (`>=1.35.0`) |
| **RAG & Orchestration** | LangChain (`>=0.3.0`), LangGraph (`>=0.2.0`), `langchain-text-splitters` |
| **Vector Database** | PostgreSQL + `pgvector` (`langchain-postgres`, `psycopg[binary]`, `pgvector`) |
| **Embeddings** | Google Gemini `gemini-embedding-001` (`google-genai`) |
| **LLM Inference** | Groq LPU (`langchain-groq`, `groq`) |
| **Web Grounding** | DuckDuckGo Search (`ddgs`) |
| **App & Auth Storage** | SQLite3 (`app_data.db`) |
| **Document & PDF Tools** | `pypdf`, `reportlab` |
| **Testing** | `pytest` |

---

## 💻 Local Setup & Execution

### 1. Prerequisites
- Python **3.10+**
- Local **PostgreSQL** with the **`pgvector`** extension installed
- A **Groq API key** (`GROQ_API_KEY`) and a **Google Gemini API key** (`GEMINI_API_KEY`)

### 2. Prepare PostgreSQL + `pgvector`
Create a database and enable the `vector` extension:
```sql
CREATE DATABASE ai_knowledge_hub;
\c ai_knowledge_hub
CREATE EXTENSION IF NOT EXISTS vector;
```

### 3. Clone & Install Dependencies
```bash
git clone https://github.com/aarthis20040708-collab/ai-knowledge-hub.git
cd ai-knowledge-hub

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
PGVECTOR_CONNECTION_STRING=postgresql+psycopg://postgres:postgres@localhost:5432/ai_knowledge_hub

# Optional tuning
EMBEDDING_MODEL=gemini-embedding-001
PGVECTOR_COLLECTION_NAME=ai_knowledge_chunks
RETRIEVAL_TOP_K=5
```

### 5. Run the Automated Test Suite
```bash
pytest -v
```
All unit tests run offline using temporary SQLite databases and mocked vector/LLM/web clients to verify chunking, tenant isolation, deduplication, LangGraph routing, SQLite persistence, and PDF generation.

### 6. Launch the Application
```bash
streamlit run web_app.py
```

*(Optional standalone terminal chat mode without RAG/UI: `python app.py`)*

---

## ☁️ Cloud Deployment (Streamlit Community Cloud)

1. Provision a hosted PostgreSQL database with `pgvector` enabled (for example, **Neon** or **Supabase**) and run `CREATE EXTENSION IF NOT EXISTS vector;`.
2. Push your code to GitHub (ensuring `.env` and `*.db` remain ignored by `.gitignore`).
3. Create or update your app on **Streamlit Community Cloud** with `web_app.py` as the main file.
4. Add your secrets in **Settings → Secrets** (TOML):
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   GEMINI_API_KEY = "your_gemini_api_key_here"
   PGVECTOR_CONNECTION_STRING = "postgresql+psycopg://user:password@host:5432/dbname?sslmode=require"
   EMBEDDING_MODEL = "gemini-embedding-001"
   PGVECTOR_COLLECTION_NAME = "ai_knowledge_chunks"
   RETRIEVAL_TOP_K = "5"
   ```
5. Deploy or reboot the app.

> **Note on Cloud Persistence:** Document embeddings persist in PostgreSQL (`pgvector`), while user accounts, workspaces, and chat history currently use local SQLite (`app_data.db`), which resets if an ephemeral cloud container restarts.

---

## 📁 Project Structure

```text
ai-knowledge-hub/
├── web_app.py                 # Main Streamlit application & RAG UI
├── rag_graph.py               # LangGraph StateGraph (routing, retrieval, web fallback)
├── vector_store.py            # GeminiEmbeddings + PGVector indexing & tenant search
├── document_processor.py      # PDF/text extraction, SHA-256 hashing & chunking
├── ai_engine.py               # ChatGroq client, prompt assembly & fallback streaming
├── search_service.py          # DuckDuckGo live web search grounding
├── database.py                # SQLite auth, workspaces, history & document registry
├── auth_ui.py                 # Streamlit login & signup UI
├── pdf_generator.py           # ReportLab PDF export with citations
├── app.py                     # Standalone Groq CLI chatbot
├── requirements.txt           # Python dependencies
├── pytest.ini                 # Pytest configuration
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
└── tests/
    ├── test_document_processor.py
    ├── test_vector_store.py
    ├── test_rag_graph.py
    └── test_database_and_pdf.py
```

---

## 📄 License

Distributed under the **MIT License**.
