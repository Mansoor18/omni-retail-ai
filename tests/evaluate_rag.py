# evaluate_rag.py
import time
from src.tools.rag_engine import HybridPolicyRetriever
from src.core.agent_graph import retail_agent_graph

GOLDEN_DATASET = [
    {
        "query": "Can I claim 18% GST input credit if I give my GSTIN after billing?",
        "expected_doc_id": "POL-05",
        "expected_intent": "policy_inquiry"
    },
    {
        "query": "What is the warranty period on LG refrigerator compressors?",
        "expected_doc_id": "POL-02",
        "expected_intent": "policy_inquiry"
    },
    {
        "query": "Can I return a damaged phone after 7 days under DOA policy?",
        "expected_doc_id": "POL-01",
        "expected_intent": "policy_inquiry"
    },
    {
        "query": "What documents are needed for exchanging an old smartphone?",
        "expected_doc_id": "POL-03",
        "expected_intent": "policy_inquiry"
    },
    {
        "query": "Is there any processing fee on Bajaj No-Cost EMI?",
        "expected_doc_id": "POL-04",
        "expected_intent": "policy_inquiry"
    }
]

def run_benchmark():
    retriever = HybridPolicyRetriever()
    hit_at_1 = 0
    hit_at_2 = 0
    intent_correct = 0
    latencies = []

    print("=" * 65)
    print("OMNIRETAIL AI — HYBRID RAG & ROUTING EVALUATION BENCHMARK")
    print("=" * 65)

    for idx, item in enumerate(GOLDEN_DATASET, 1):
        # 1. Evaluate Hybrid Retriever (Hit@1 & Hit@2)
        results = retriever.search(item["query"], top_k=2)
        retrieved_ids = [r["doc_id"] for r in results]

        if retrieved_ids[0] == item["expected_doc_id"]:
            hit_at_1 += 1
        if item["expected_doc_id"] in retrieved_ids:
            hit_at_2 += 1

        # 2. Evaluate End-to-End Graph Intent Routing & Latency
        t0 = time.perf_counter()
        out = retail_agent_graph.invoke({
            "user_query": item["query"],
            "sanitized_query": None,
            "pii_redacted": False,
            "intent": None,
            "extracted_entities": {},
            "tool_results": {},
            "upsell_recommendation": None,
            "final_response": None
        })
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)

        if out.get("intent") == item["expected_intent"]:
            intent_correct += 1

        print(f"[{idx}/{len(GOLDEN_DATASET)}] Query: {item['query'][:48]}...")
        print(f"      Retrieved: {retrieved_ids} (Expected: {item['expected_doc_id']}) | Intent: {out.get('intent')} | {elapsed_ms:.0f} ms")

    total = len(GOLDEN_DATASET)
    print("-" * 65)
    print(f"Hybrid Retrieval Hit@1 : {(hit_at_1 / total) * 100:.1f}% ({hit_at_1}/{total})")
    print(f"Hybrid Retrieval Hit@2 : {(hit_at_2 / total) * 100:.1f}% ({hit_at_2}/{total})")
    print(f"Intent Routing Accuracy: {(intent_correct / total) * 100:.1f}% ({intent_correct}/{total})")
    print(f"Avg End-to-End Latency : {sum(latencies) / total:.1f} ms")
    print("=" * 65)

if __name__ == "__main__":
    run_benchmark()