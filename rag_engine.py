# rag_engine.py
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# Store Policy & Warranty Knowledge Base
STORE_POLICIES = [
    {
        "doc_id": "POL-01",
        "title": "7-Day Dead-on-Arrival (DOA) Replacement Policy",
        "content": (
            "Smartphones and electronics purchased from Main Road or Market Branch are eligible for "
            "brand-authorized DOA replacement within 7 days of invoice date only if a hardware defect is "
            "certified by the brand's authorized service center. Physical damage, liquid ingress, or "
            "missing original box/accessories void DOA replacement."
        )
    },
    {
        "doc_id": "POL-02",
        "title": "Home Appliance Installation & Compressor Warranty",
        "content": (
            "Refrigerators (LG, Samsung) and Smart TVs (Sony, LG) include free standard wall-mount or "
            "demo installation within 48 hours of delivery by brand technicians. LG Smart Inverter "
            "compressors carry a 10-year manufacturer warranty; comprehensive product warranty is 1 year."
        )
    },
    {
        "doc_id": "POL-03",
        "title": "Trade-In & Old Device Exchange Rules",
        "content": (
            "Customers trading in old smartphones must present a valid government ID (Aadhaar/PAN) and "
            "clear all iCloud/Google FRP locks before handover. Final exchange value is locked after "
            "in-store IMEI verification and diagnostic app check. Exchange bonus applies only to select 5G models."
        )
    },
    {
        "doc_id": "POL-04",
        "title": "Bajaj Finserv & Credit Card No-Cost EMI Terms",
        "content": (
            "No-Cost EMI on Bajaj Finserv and HDFC/IDFC credit cards waives interest charges, but a one-time "
            "bank/NBFC processing fee (₹199 to ₹699) plus 18% GST on the processing fee is billed in the first "
            "statement. Minimum order value for 6-month No-Cost EMI is ₹10,000 for credit cards and ₹15,000 for Bajaj."
        )
    },
    {
        "doc_id": "POL-05",
        "title": "GST Input Tax Credit (ITC) & Corporate Billing",
        "content": (
            "B2B buyers can claim 18% GST Input Tax Credit on smartphones, laptops, and appliances by providing "
            "their active GSTIN at the time of billing. GSTIN cannot be added retroactively once the tax invoice is generated."
        )
    }
]

class HybridPolicyRetriever:
    def __init__(self, docs: List[Dict[str, str]] = STORE_POLICIES):
        self.docs = docs
        self.corpus = [f"{d['title']}: {d['content']}" for d in docs]

        # 1. Dense Vector Index (FAISS)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = self.embedder.encode(self.corpus, normalize_embeddings=True)
        self.dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        self.faiss_index.add(np.array(embeddings, dtype=np.float32))

        # 2. Sparse Keyword Index (BM25)
        tokenized_corpus = [doc.lower().split() for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 2, rrf_k: int = 60) -> List[Dict[str, Any]]:
        """Hybrid search combining Dense FAISS + Sparse BM25 via Reciprocal Rank Fusion (RRF)."""
        # Dense retrieval
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        _, dense_indices = self.faiss_index.search(np.array(q_emb, dtype=np.float32), len(self.docs))
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_indices[0])}

        # Sparse retrieval
        bm25_scores = self.bm25.get_scores(query.lower().split())
        sparse_indices = np.argsort(bm25_scores)[::-1]
        sparse_ranks = {int(idx): rank + 1 for rank, idx in enumerate(sparse_indices)}

        # Reciprocal Rank Fusion
        rrf_scores = {}
        for idx in range(len(self.docs)):
            rrf_scores[idx] = (1.0 / (rrf_k + dense_ranks[idx])) + (1.0 / (rrf_k + sparse_ranks[idx]))

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

        results = []
        for idx in ranked_indices:
            results.append({
                "doc_id": self.docs[idx]["doc_id"],
                "title": self.docs[idx]["title"],
                "content": self.docs[idx]["content"],
                "rrf_score": round(rrf_scores[idx], 4)
            })
        return results

if __name__ == "__main__":
    retriever = HybridPolicyRetriever()
    print(retriever.search("Can I claim GST input credit on my company GSTIN?"))