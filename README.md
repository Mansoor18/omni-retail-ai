# 🛍️ OmniRetail AI — Multi-Agent Retail Operations & Inventory Platform

**OmniRetail AI** is an autonomous, production-grade multi-agent customer operations and inventory orchestration platform built for multi-branch consumer electronics and home appliance retail stores.

Designed with a **Hub-and-Spoke LangGraph StateGraph**, **Hybrid RAG (Dense FAISS + Sparse BM25 + Reciprocal Rank Fusion)**, **deterministic SQL tooling**, and **input PII redaction guardrails**, the system eliminates LLM arithmetic and inventory hallucinations while automating customer inquiries across WhatsApp and web channels.

## 🏗️ System Architecture

```
Customer Query (WhatsApp Webhook / REST API / Streamlit)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Input Guardrail Node (PII Redaction: Phone & IDs)     │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 2. Triage Router Node (Pydantic Structured Output)       │
└───┬───────────────────────┼──────────────────────┬───────┘
    │                       │                      │
    ▼                       ▼                      ▼
┌────────────────┐  ┌──────────────────┐  ┌────────────────┐
│ Inventory &    │  │ Trade-In         │  │ Hybrid RAG     │
│ EMI SQL Agent  │  │ Valuation Engine │  │ Policy Agent   │
└───────┬────────┘  └────────┬─────────┘  └────────┬───────┘
        │                    │                     │
        └────────────────────┼─────────────────────┘
                             ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Margin Optimizer (Contextual Bundle & Upsell Node)    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ 4. Grounded Response Synthesizer + SQLite Telemetry Log  │
└──────────────────────────────────────────────────────────┘

```

## 📂 Repository Structure

```
omni-retail-ai/
├── .env.example                 # Environment variable template
├── .gitignore                   # Git exclusion rules
├── Dockerfile                   # Multi-service Python 3.11 container image
├── docker-compose.yml           # Orchestrates FastAPI + Streamlit services
├── requirements.txt             # Python dependencies
├── README.md                    # Architecture & setup documentation
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── agent_graph.py       # LangGraph StateGraph, Guardrails, Router & Nodes
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── database.py          # SQLite multi-branch inventory & EMI engine
│   │   ├── valuation_engine.py  # Rule-based smartphone trade-in calculator
│   │   └── rag_engine.py        # Hybrid RAG (FAISS + BM25 + RRF)
│   ├── api/
│   │   ├── __init__.py
│   │   └── app.py               # FastAPI REST endpoints & WhatsApp Cloud webhook
│   └── ui/
│       ├── __init__.py
│       └── dashboard.py         # Streamlit Operations & LLMOps Console
└── tests/
    ├── __init__.py
    ├── test_graph.py            # End-to-end LangGraph integration tests
    └── evaluate_rag.py          # Golden dataset retrieval & routing benchmark

```

## ✨ Key Engineering Highlights

* **Zero-Hallucination Deterministic Tooling (`src/tools/database.py`, `src/tools/valuation_engine.py`):** Prices, branch-level stock counts (`Main Road Branch` vs. `Market Branch`), bank/NBFC No-Cost EMI schedules, and condition-based smartphone trade-in valuations are computed via deterministic SQLite queries and rule engines—never guessed by an LLM.

* **Hybrid RAG with Reciprocal Rank Fusion (`src/tools/rag_engine.py`):** Combines dense semantic retrieval (`all-MiniLM-L6-v2` + `FAISS IndexFlatIP`) with sparse lexical matching (`BM25Okapi`) fused via RRF over store warranty, 7-day DOA replacement, GST Input Tax Credit, and financing terms.

* **Shift-Left Input Guardrails (`src/core/agent_graph.py`):** Regex-based PII sanitization intercepts and masks customer mobile numbers and government IDs prior to external LLM inference.

* **Dual-Cloud LLM Portability:** Supports **Azure AI Foundry / Azure OpenAI** deployments out of the box with seamless fallback to **Groq** inference endpoints.

* **Asynchronous FastAPI + WhatsApp Cloud Webhook (`src/api/app.py`):** Production REST endpoints (`/api/v1/chat`, `/webhook/whatsapp`, `/health`) with Pydantic contracts and per-request latency telemetry.

* **Operations & LLMOps Console (`src/ui/dashboard.py`):** Interactive Streamlit dashboard featuring live chat simulation, real-time LangGraph state inspection, multi-branch stock alerts, and guardrail audit logs.

## 📊 Evaluation Benchmark (`tests/evaluate_rag.py`)

Evaluated across a golden test suite covering GST billing rules, compressor warranties, 7-day DOA policies, exchange documentation, and No-Cost EMI terms:

| Metric | Score | 
| ----- | ----- | 
| **Hybrid Retrieval Hit@1** | **100.0% (5/5)** | 
| **Hybrid Retrieval Hit@2** | **100.0% (5/5)** | 
| **Avg End-to-End Pipeline Latency** | **\~2.06s** | 

## 🚀 Quickstart

### 1. Local Setup

```
git clone https://github.com/Mansoor18/omni-retail-ai.git
cd omni-retail-ai

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env  # Add GROQ_API_KEY or AZURE_OPENAI_API_KEY

# Initialize database & run automated RAG benchmark
python3 -m src.tools.database
python3 -m tests.evaluate_rag

```

### 2. Run Services Locally

```
# Terminal 1: Start FastAPI Backend & WhatsApp Webhook
uvicorn src.api.app:app --reload --port 8000

# Terminal 2: Launch Streamlit Operations Console
streamlit run src/ui/dashboard.py

```

### 3. Run via Docker Compose

```
python3 -m src.tools.database
docker compose up --build

```

* **FastAPI Swagger Docs:** `http://localhost:8000/docs`

* **Streamlit Operations Dashboard:** `http://localhost:8501`

## 👨‍💻 Author

**Mansoor Bepar** — *Microsoft Certified: Multi-Agent AI Solutions Expert (AI-500) & Azure AI Apps and Agents Developer Associate (AI-103)*

[LinkedIn](https://www.linkedin.com/in/mansoor-bepar-224572a6/) • [GitHub](https://github.com/Mansoor18)
