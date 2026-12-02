# dashboard.py
import json
import sqlite3
import time
import pandas as pd
import streamlit as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tools.database import init_db, get_connection
from src.core.agent_graph import retail_agent_graph

st.set_page_config(
    page_title="OmniRetail AI — Operations & Agent Console",
    page_icon="🛍️",
    layout="wide"
)

# Ensure DB and telemetry table exist
init_db()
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

st.title("🛍️ OmniRetail AI — Multi-Agent Operations & Inventory Platform")
st.caption("LangGraph State Orchestration • Hybrid RAG (FAISS + BM25 + RRF) • Deterministic SQL Inventory • PII Guardrails")

tab1, tab2, tab3 = st.tabs([
    "💬 Live Customer Simulator & Trace",
    "📦 Multi-Branch Inventory Monitor",
    "📊 LLMOps Telemetry & Guardrail Logs"
])

# --- TAB 1: LIVE AGENT CHAT + TRACE INSPECTOR ---
with tab1:
    col_chat, col_trace = st.columns([1.3, 1])

    with col_chat:
        st.subheader("WhatsApp / Customer Chat Simulator")

        sample_prompts = [
            "Do you have the Vivo V40 in stock? What are the Bajaj No-Cost EMI options?",
            "How much exchange value will I get for my iPhone 13 with minor screen scratches?",
            "Is the LG 260L fridge available at Main Road branch?",
            "Can I claim GST input credit on my company GSTIN? Call me at 9876543210"
        ]
        selected_sample = st.selectbox("Quick Test Prompts:", ["Custom message..."] + sample_prompts)

        default_text = "" if selected_sample == "Custom message..." else selected_sample
        user_input = st.text_area("Customer Message:", value=default_text, height=90)

        if st.button("Send to OmniRetail Agent", type="primary") and user_input.strip():
            with st.spinner("Executing LangGraph pipeline..."):
                t0 = time.perf_counter()
                result = retail_agent_graph.invoke({
                    "user_query": user_input.strip(),
                    "sanitized_query": None,
                    "pii_redacted": False,
                    "intent": None,
                    "extracted_entities": {},
                    "tool_results": {},
                    "upsell_recommendation": None,
                    "final_response": None
                })
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)

                # Save to telemetry
                conn = get_connection()
                conn.execute(
                    """
                    INSERT INTO telemetry_logs (session_id, intent, pii_redacted, latency_ms, user_query, agent_reply)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "streamlit-demo",
                        result.get("intent") or "general",
                        int(bool(result.get("pii_redacted"))),
                        latency_ms,
                        result.get("sanitized_query") or user_input.strip(),
                        result.get("final_response") or ""
                    )
                )
                conn.commit()
                conn.close()

                st.session_state["last_result"] = result
                st.session_state["last_latency"] = latency_ms

        if "last_result" in st.session_state:
            st.markdown("### Agent WhatsApp Reply")
            st.success(st.session_state["last_result"].get("final_response", ""))

    with col_trace:
        st.subheader("🔍 LangGraph Execution Trace")
        if "last_result" in st.session_state:
            res = st.session_state["last_result"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Intent Routed", res.get("intent", "N/A"))
            m2.metric("PII Redacted", "YES 🔒" if res.get("pii_redacted") else "NO")
            m3.metric("Latency", f"{st.session_state.get('last_latency', 0)} ms")

            st.markdown("**Sanitized Input (Post-Guardrail):**")
            st.code(res.get("sanitized_query", ""), language="text")

            st.markdown("**Extracted Entities:**")
            st.json(res.get("extracted_entities", {}))

            st.markdown("**Deterministic Tool / Hybrid RAG Outputs:**")
            st.json(res.get("tool_results", {}))
        else:
            st.info("Send a message on the left to inspect real-time graph state, entity extraction, and tool payloads.")

# --- TAB 2: MULTI-BRANCH INVENTORY ---
with tab2:
    st.subheader("Live Multi-Branch Stock Reconciliation")
    conn = get_connection()
    df_inv = pd.read_sql_query("""
        SELECT p.sku AS SKU, p.name AS Product, p.brand AS Brand, p.category AS Category,
               p.mrp AS MRP, p.selling_price AS Selling_Price,
               i.branch_name AS Branch, i.stock_qty AS Stock_Qty
        FROM products p
        JOIN inventory i ON p.sku = i.sku
        ORDER BY p.sku, i.branch_name
    """, conn)
    conn.close()

    st.dataframe(df_inv, use_container_width=True)

    out_of_stock = df_inv[df_inv["Stock_Qty"] == 0]
    if not out_of_stock.empty:
        st.warning(f"⚠️ Inter-Branch Replenishment Alert: {len(out_of_stock)} SKU-branch slot(s) currently at 0 stock.")
        st.dataframe(out_of_stock[["SKU", "Product", "Branch", "Stock_Qty"]], use_container_width=True)

# --- TAB 3: LLMOPS TELEMETRY ---
with tab3:
    st.subheader("Production Telemetry & Guardrail Audit Log")
    conn = get_connection()
    df_logs = pd.read_sql_query("SELECT * FROM telemetry_logs ORDER BY id DESC LIMIT 50", conn)
    conn.close()

    if not df_logs.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Queries Logged", len(df_logs))
        c2.metric("Avg Response Latency", f"{df_logs['latency_ms'].mean():.1f} ms")
        c3.metric("PII Redaction Triggers", int(df_logs["pii_redacted"].sum()))

        st.dataframe(df_logs, use_container_width=True)
    else:
        st.info("No telemetry logs yet. Run a query in Tab 1 or via the FastAPI endpoint.")