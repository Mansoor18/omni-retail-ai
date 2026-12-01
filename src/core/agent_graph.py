# agent_graph.py
import json
import os
import re
import urllib.request
from typing import TypedDict, Optional, Dict, Any
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from langchain_groq import ChatGroq

# Deterministic tools & Hybrid RAG
from src.tools.database import check_store_inventory, calculate_emi_options
from src.tools.valuation_engine import evaluate_trade_in
from src.tools.rag_engine import HybridPolicyRetriever

load_dotenv()

policy_retriever = HybridPolicyRetriever()

# --- 1. Shared Graph State ---
class AgentState(TypedDict):
    user_query: str
    sanitized_query: Optional[str]
    pii_redacted: bool
    intent: Optional[str]
    extracted_entities: Dict[str, Any]
    tool_results: Dict[str, Any]
    upsell_recommendation: Optional[str]
    final_response: Optional[str]

# --- 2. Structured Router Schema ---
class RouterDecision(BaseModel):
    intent: str = Field(
        description="Primary category: 'inventory_check', 'trade_in', 'emi_inquiry', 'policy_inquiry', or 'general'"
    )
    product_keyword: Optional[str] = Field(default=None)
    trade_in_model: Optional[str] = Field(default=None)
    screen_condition: Optional[str] = Field(default="minor_scratches")
    wants_emi: Optional[bool] = Field(default=False)

# --- 3. LLM Factory ---
def _resolve_groq_model() -> str:
    env_model = os.getenv("GROQ_MODEL_NAME")
    if env_model:
        return env_model
    return "openai/gpt-oss-120b"

def get_llm():
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        return AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o"),
            api_version=os.getenv("OPENAI_API_VERSION", "2024-08-01-preview"),
            temperature=0.0
        )
    model_name = _resolve_groq_model()
    print(f"[LLM Initialized]: Groq ({model_name})")
    return ChatGroq(
        model_name=model_name,
        temperature=0.0
    )

llm = get_llm()
structured_router_llm = llm.with_structured_output(RouterDecision, method="json_mode")

# --- 4. Graph Nodes ---
def guardrail_node(state: AgentState) -> Dict[str, Any]:
    """Input guardrail: Redacts Indian phone numbers and Aadhaar IDs before LLM processing."""
    text = state["user_query"]
    redacted = False

    new_text, count1 = re.subn(r"(\+91[\-\s]?)?[6-9]\d{9}", "[REDACTED_PHONE]", text)
    new_text, count2 = re.subn(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b", "[REDACTED_ID]", new_text)

    if (count1 + count2) > 0:
        redacted = True

    return {
        "sanitized_query": new_text,
        "pii_redacted": redacted
    }

def router_node(state: AgentState) -> Dict[str, Any]:
    """Classifies sanitized customer query and extracts structured parameters."""
    query_text = state.get("sanitized_query") or state["user_query"]

    system_prompt = (
        "You are the triage orchestrator for a multi-branch mobile phones and home appliances retail store. "
        "Classify the customer's query into one of these exact intents:\n"
        "- 'policy_inquiry': Questions about GST invoices/ITC, warranty, 7-day DOA replacement, returns, installation, or exchange rules.\n"
        "- 'trade_in': Questions asking for old phone buyback/exchange valuation.\n"
        "- 'inventory_check': Questions asking about product availability, branch stock, price, or EMI for a specific product.\n"
        "- 'emi_inquiry': General financing questions.\n"
        "- 'general': Greetings or unclear queries.\n\n"
        "Respond ONLY with a valid JSON object matching these exact keys:\n"
        '{"intent": "inventory_check" | "trade_in" | "emi_inquiry" | "policy_inquiry" | "general", '
        '"product_keyword": string or null, '
        '"trade_in_model": string or null, '
        '"screen_condition": "flawless" | "minor_scratches" | "cracked", '
        '"wants_emi": boolean}'
    )

    decision: RouterDecision = structured_router_llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=query_text)
    ])

    return {
        "intent": decision.intent,
        "extracted_entities": {
            "product_keyword": decision.product_keyword,
            "trade_in_model": decision.trade_in_model,
            "screen_condition": decision.screen_condition or "minor_scratches",
            "wants_emi": bool(decision.wants_emi)
        }
    }

def inventory_node(state: AgentState) -> Dict[str, Any]:
    """Queries multi-branch SQLite stock and optionally computes EMI options."""
    entities = state.get("extracted_entities", {})
    keyword = entities.get("product_keyword") or ""
    tool_results: Dict[str, Any] = dict(state.get("tool_results") or {})

    if not keyword:
        tool_results["inventory"] = {
            "found": False,
            "message": "No specific product model mentioned. Ask customer which phone or appliance they are looking for."
        }
        return {"tool_results": tool_results}

    inv_data = check_store_inventory(keyword)
    tool_results["inventory"] = inv_data

    if entities.get("wants_emi") and inv_data.get("found"):
        first_item = inv_data["inventory"][0]
        tool_results["emi"] = calculate_emi_options(first_item["price"])

    return {"tool_results": tool_results}

def trade_in_node(state: AgentState) -> Dict[str, Any]:
    """Computes deterministic buyback quote using rule-based depreciation."""
    entities = state.get("extracted_entities", {})
    device = entities.get("trade_in_model") or ""
    screen = entities.get("screen_condition") or "minor_scratches"
    tool_results: Dict[str, Any] = dict(state.get("tool_results") or {})

    if not device:
        tool_results["trade_in"] = {
            "eligible": False,
            "message": "Ask the customer for their exact old phone model and screen condition for an instant quote."
        }
        return {"tool_results": tool_results}

    valuation = evaluate_trade_in(
        device_model=device,
        screen_condition=screen,
        body_condition="good",
        battery_above_80=True,
        has_original_charger=True
    )
    tool_results["trade_in"] = valuation
    return {"tool_results": tool_results}

def policy_rag_node(state: AgentState) -> Dict[str, Any]:
    """Executes Hybrid RAG (FAISS + BM25 + RRF) over store warranty, return, and GST policies."""
    query = state.get("sanitized_query") or state["user_query"]
    tool_results: Dict[str, Any] = dict(state.get("tool_results") or {})
    tool_results["policies"] = policy_retriever.search(query, top_k=2)
    return {"tool_results": tool_results}

def upsell_node(state: AgentState) -> Dict[str, Any]:
    """Attaches contextual margin-boosting accessory or exchange bonus offers."""
    tool_results = state.get("tool_results", {})
    upsell = None

    if tool_results.get("inventory", {}).get("found"):
        upsell = (
            "Store Bundle Offer: Add an Original Fast Charger + Tempered Glass "
            "for ₹899 (MRP ₹1,799) when picking up your device today."
        )
    elif tool_results.get("trade_in", {}).get("eligible"):
        upsell = (
            "Upgrade Bonus: Get an extra ₹1,000 exchange bonus when upgrading "
            "to any 5G smartphone at our Main Road or Market branch this week."
        )

    return {"upsell_recommendation": upsell}

def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    """Generates a grounded, WhatsApp-formatted customer response."""
    query_text = state.get("sanitized_query") or state["user_query"]
    context = json.dumps(state.get("tool_results", {}), indent=2, ensure_ascii=False)
    upsell = state.get("upsell_recommendation") or "None"

    synthesis_prompt = f"""
You are a helpful, accurate sales assistant for a multi-branch electronics and mobile retail store.
Answer the customer's query STRICTLY using the Verified Store Data below.
- Never invent prices, specs, policies, EMI figures, or stock counts.
- If policies are returned, cite the Policy ID (e.g., [POL-05]) and state the exact rule clearly.
- Do NOT repeat any [REDACTED_PHONE] or [REDACTED_ID] placeholders back to the customer.
- Format cleanly for WhatsApp with short bullet points and clear numbers (₹).

Customer Query: "{query_text}"

Verified Store Data:
{context}

Promotional Offer to Include (if applicable):
{upsell}
"""
    response = llm.invoke([SystemMessage(content=synthesis_prompt)])
    return {"final_response": response.content}

# --- 5. Conditional Routing & Graph Compilation ---
def route_intent(state: AgentState) -> str:
    intent = state.get("intent", "general")
    entities = state.get("extracted_entities", {})

    if intent == "trade_in":
        return "trade_in_node"
    elif intent == "policy_inquiry":
        return "policy_rag_node"
    elif intent == "emi_inquiry" and not entities.get("product_keyword"):
        return "policy_rag_node"
    return "inventory_node"

builder = StateGraph(AgentState)

builder.add_node("guardrail_node", guardrail_node)
builder.add_node("router_node", router_node)
builder.add_node("inventory_node", inventory_node)
builder.add_node("trade_in_node", trade_in_node)
builder.add_node("policy_rag_node", policy_rag_node)
builder.add_node("upsell_node", upsell_node)
builder.add_node("synthesizer_node", synthesizer_node)

builder.set_entry_point("guardrail_node")
builder.add_edge("guardrail_node", "router_node")

builder.add_conditional_edges(
    "router_node",
    route_intent,
    {
        "inventory_node": "inventory_node",
        "trade_in_node": "trade_in_node",
        "policy_rag_node": "policy_rag_node"
    }
)

builder.add_edge("inventory_node", "upsell_node")
builder.add_edge("trade_in_node", "upsell_node")
builder.add_edge("policy_rag_node", "upsell_node")
builder.add_edge("upsell_node", "synthesizer_node")
builder.add_edge("synthesizer_node", END)

retail_agent_graph = builder.compile()