# app.py
import json
import os
import sqlite3
import time
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.tools.database import init_db, get_connection
from src.core.agent_graph import retail_agent_graph

app = FastAPI(
    title="OmniRetail AI — Multi-Agent Operations API",
    description="Asynchronous FastAPI service orchestrating LangGraph inventory, EMI, trade-in, and Hybrid RAG agents.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. Initialize Database & Telemetry Table on Startup ---
def init_telemetry_table():
    conn = get_connection()
    conn.execute("""
    CREATE TABLE IF NOT EXISTS telemetry_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        session_id TEXT,
        intent TEXT,
        pii_redacted INTEGER,
        latency_ms REAL,
        user_query TEXT,
        agent_reply TEXT
    )
    """)
    conn.commit()
    conn.close()

@app.on_event("startup")
def on_startup():
    init_db()
    init_telemetry_table()

def log_interaction(session_id: str, intent: str, pii_redacted: bool, latency_ms: float, query: str, reply: str):
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO telemetry_logs (session_id, intent, pii_redacted, latency_ms, user_query, agent_reply)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (session_id, intent, int(pii_redacted), round(latency_ms, 2), query, reply)
    )
    conn.commit()
    conn.close()

# --- 2. Pydantic Request & Response Contracts ---
class ChatRequest(BaseModel):
    session_id: str = Field(default="web-session-001", description="Unique customer session or phone identifier")
    message: str = Field(..., min_length=1, max_length=2000, description="Customer natural language query")

class ChatResponse(BaseModel):
    session_id: str
    intent: str
    pii_redacted: bool
    latency_ms: float
    extracted_entities: Dict[str, Any]
    tool_results: Dict[str, Any]
    reply: str

# --- 3. Core Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "OmniRetail AI", "engine": "LangGraph + Hybrid RAG"}

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    start_time = time.perf_counter()
    try:
        result = await retail_agent_graph.ainvoke({
            "user_query": payload.message,
            "sanitized_query": None,
            "pii_redacted": False,
            "intent": None,
            "extracted_entities": {},
            "tool_results": {},
            "upsell_recommendation": None,
            "final_response": None
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")

    latency_ms = (time.perf_counter() - start_time) * 1000
    intent = result.get("intent") or "general"
    pii_redacted = bool(result.get("pii_redacted", False))
    reply = result.get("final_response") or "Sorry, I could not process your request right now."

    log_interaction(
        session_id=payload.session_id,
        intent=intent,
        pii_redacted=pii_redacted,
        latency_ms=latency_ms,
        query=result.get("sanitized_query") or payload.message,
        reply=reply
    )

    return ChatResponse(
        session_id=payload.session_id,
        intent=intent,
        pii_redacted=pii_redacted,
        latency_ms=round(latency_ms, 2),
        extracted_entities=result.get("extracted_entities", {}),
        tool_results=result.get("tool_results", {}),
        reply=reply
    )

# --- 4. WhatsApp Cloud API Webhook Endpoints ---
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN", "omniretail_verify_2026")

@app.get("/webhook/whatsapp")
async def verify_whatsapp_webhook(
    hub_mode: Optional[str] = Query(None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(None, alias="hub.verify_token"),
    hub_challenge: Optional[str] = Query(None, alias="hub.challenge")
):
    if hub_mode == "subscribe" and hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        return int(hub_challenge) if hub_challenge and hub_challenge.isdigit() else hub_challenge
    raise HTTPException(status_code=403, detail="Invalid WhatsApp webhook verification token")

@app.post("/webhook/whatsapp")
async def receive_whatsapp_message(request: Request):
    body = await request.json()
    try:
        entry = body["entry"][0]["changes"][0]["value"]
        messages = entry.get("messages", [])
        if not messages:
            return {"status": "ignored", "reason": "No user message in payload"}

        msg = messages[0]
        sender_phone = msg.get("from", "unknown_user")
        text_body = msg.get("text", {}).get("body", "")

        chat_res = await chat_endpoint(ChatRequest(session_id=sender_phone, message=text_body))
        return {
            "status": "processed",
            "recipient": sender_phone,
            "intent": chat_res.intent,
            "latency_ms": chat_res.latency_ms,
            "reply": chat_res.reply
        }
    except (KeyError, IndexError) as e:
        raise HTTPException(status_code=400, detail=f"Malformed WhatsApp webhook payload: {str(e)}")