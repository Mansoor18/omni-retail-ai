# test_graph.py
from src.core.agent_graph import retail_agent_graph

def run_test(query: str):
    print("\n" + "=" * 70)
    print(f"CUSTOMER: {query}")
    print("=" * 70)

    result = retail_agent_graph.invoke({
        "user_query": query,
        "intent": None,
        "extracted_entities": {},
        "tool_results": {},
        "upsell_recommendation": None,
        "final_response": None
    })

    print(f"[Intent]: {result['intent']} | [Entities]: {result['extracted_entities']}")
    print("\n[WhatsApp Reply]:\n")
    print(result["final_response"])
    print("=" * 70)

if __name__ == "__main__":
    run_test("Do you have the Vivo V40 in stock? What are the Bajaj No-Cost EMI options?")
    run_test("How much exchange value will I get for my iPhone 13 if it has minor screen scratches?")
    run_test("Is the LG 260L fridge available at Main Road branch?")