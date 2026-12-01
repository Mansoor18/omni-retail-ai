# 🛍️ OmniRetail AI — Multi-Agent Retail Operations & Inventory Platform

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Azure AI](https://img.shields.io/badge/Cloud-Azure%20AI%20Foundry%20%7C%20Groq-0078D4.svg)](https://azure.microsoft.com/)

**OmniRetail AI** is an autonomous, production-grade multi-agent customer operations and inventory orchestration platform built for multi-branch consumer electronics and home appliance retail stores.

Designed with a **Hub-and-Spoke LangGraph StateGraph**, **Hybrid RAG (Dense FAISS + Sparse BM25 + Reciprocal Rank Fusion)**, **deterministic SQL tooling**, and **input PII redaction guardrails**, the system eliminates LLM arithmetic/inventory hallucinations while automating customer inquiries across WhatsApp and web channels.

---

## 🏗️ System Architecture

```text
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
