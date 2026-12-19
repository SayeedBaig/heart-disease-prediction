"""
RAG Retriever
Author: Akash Hiremath 
Week: 3 — RAG Implementation

Purpose:
    Builds search queries from fusion output and retrieves
    the most relevant medical guideline chunks from FAISS index.
"""

import os
import pickle
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rag.model_config import EMBEDDING_MODEL, EMBEDDING_MODEL_REVISION

# ── Configuration ─────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_STORE_DIR = Path(
    os.getenv("RAG_VECTOR_STORE_DIR", PROJECT_ROOT / "rag" / "vector_store")
).expanduser().resolve()
TOP_K = 4

# ── Query Builder ─────────────────────────────────────────────────────────────

def build_query(risk_level: str, ecg_class: str = None,
                ef_value: float = None) -> str:
    """
    Build a clinically meaningful search query from fusion output.

    Args:
        risk_level: "Low", "Medium", or "High"
        ecg_class: "NORM", "MI", "STTC", "CD", or "HYP"
        ef_value: Ejection fraction percentage

    Returns:
        A search query string for FAISS retrieval
    """
    query_parts = []

    risk_queries = {
        "Low": "primary prevention cardiovascular disease lifestyle recommendations",
        "Medium": "moderate cardiovascular risk management treatment guidelines",
        "High": "high cardiovascular risk treatment intervention guidelines"
    }
    query_parts.append(risk_queries.get(risk_level, risk_queries["Medium"]))

    if ecg_class:
        ecg_queries = {
            "NORM": "normal ECG cardiovascular risk assessment",
            "MI": "myocardial infarction ECG findings treatment",
            "STTC": "ST segment T wave changes cardiovascular management",
            "CD": "conduction disturbance bundle branch block management",
            "HYP": "cardiac hypertrophy hypertension ECG findings treatment"
        }
        if ecg_class in ecg_queries:
            query_parts.append(ecg_queries[ecg_class])

    if ef_value is not None:
        if ef_value < 40:
            query_parts.append(
                "heart failure reduced ejection fraction HFrEF management"
            )
        elif ef_value < 55:
            query_parts.append(
                "mildly reduced ejection fraction cardiac monitoring"
            )

    return " ".join(query_parts)


# ── Retriever ─────────────────────────────────────────────────────────────────

class RAGRetriever:
    """
    Retrieves relevant medical guideline chunks from FAISS index
    based on a search query built from fusion output.
    """

    def __init__(self):
        print("Initializing RAG Retriever...")
        try:
            self.model = SentenceTransformer(
                EMBEDDING_MODEL,
                revision=EMBEDDING_MODEL_REVISION,
                local_files_only=True,
            )
        except Exception:
            self.model = SentenceTransformer(
                EMBEDDING_MODEL,
                revision=EMBEDDING_MODEL_REVISION,
            )

        index_path = VECTOR_STORE_DIR / "index.faiss"
        metadata_path = VECTOR_STORE_DIR / "metadata.pkl"

        if not index_path.is_file():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}. Run index_builder.py first."
            )
        if not metadata_path.is_file():
            raise FileNotFoundError(f"FAISS metadata not found at {metadata_path}.")

        # FAISS's SWIG bindings expect a string path on Windows as well as Linux.
        self.index = faiss.read_index(str(index_path))

        with open(metadata_path, "rb") as f:
            data = pickle.load(f)
            self.chunks = data["chunks"]
            self.metadata = data["metadata"]

        expected_dimension = self.model.get_embedding_dimension()
        if not (len(self.chunks) == len(self.metadata) == self.index.ntotal):
            raise ValueError("FAISS index, chunks, and metadata entry counts do not match.")
        if self.index.d != expected_dimension:
            raise ValueError(
                f"FAISS index dimension {self.index.d} does not match embedding dimension "
                f"{expected_dimension}."
            )

        print(f"Loaded {len(self.chunks)} chunks from vector store.")
        print("RAG Retriever ready.\n")

    def retrieve(self, query: str, top_k: int = TOP_K, categories=None) -> list:
        """
        Retrieve top-k relevant chunks from FAISS index.

        Args:
            query: Search query string
            top_k: Number of chunks to return
            categories: Optional list of categories to restrict results to

        Returns:
            List of dicts with text, source, category, page
        """
        embedding = self.model.encode([query]).astype("float32")
        search_k = min(max(top_k * 25, 100), self.index.ntotal) if categories else top_k
        distances, indices = self.index.search(embedding, search_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            meta = self.metadata[idx]
            if categories and meta["category"] not in categories:
                continue
            results.append({
                "text": self.chunks[idx],
                "source": meta["source"],
                "category": meta["category"],
                "page": meta["page"],
                "score": float(distances[0][i]),
            })
            if len(results) >= top_k:
                break

        return results

    def retrieve_for_prediction(self, risk_level: str,
                                 ecg_class: str = None,
                                 ef_value: float = None) -> dict:
        """
        Full pipeline: build query from fusion output → retrieve chunks.

        Args:
            risk_level: "Low", "Medium", or "High"
            ecg_class: ECG classification string
            ef_value: Ejection fraction value

        Returns:
            dict with query and retrieved chunks
        """
        query = build_query(risk_level, ecg_class, ef_value)
        print(f"Query: {query}")

        chunks = self.retrieve(query)
        print(f"Retrieved {len(chunks)} chunks\n")

        return {
            "query": query,
            "chunks": chunks
        }


# ── Entry Point (Test) ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== RAG Retriever Test ===\n")

    retriever = RAGRetriever()

    # Test Case 1 — High risk + MI
    print("Test 1: High risk + MI")
    result = retriever.retrieve_for_prediction(
        risk_level="High",
        ecg_class="MI",
        ef_value=35.0
    )
    for i, chunk in enumerate(result["chunks"]):
        print(f"  Chunk {i+1}: [{chunk['source']} p.{chunk['page']}]")
        print(f"    {chunk['text'][:100]}...")

    print("\nTest 2: Low risk + NORM")
    result = retriever.retrieve_for_prediction(
        risk_level="Low",
        ecg_class="NORM",
        ef_value=60.0
    )
    for i, chunk in enumerate(result["chunks"]):
        print(f"  Chunk {i+1}: [{chunk['source']} p.{chunk['page']}]")
        print(f"    {chunk['text'][:100]}...")
