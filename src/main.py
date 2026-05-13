import os
import argparse
import sys
from dotenv import load_dotenv
from pathlib import Path

# Set UTF-8 output encoding to avoid Unicode errors on Windows
if sys.stdout.encoding.lower() != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Load .env from project root (one dir up from src/)
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path, override=True)

from src.pdf_loader import load_pdf_text
from src.chunker import chunk_text
from src.embeddings import Embedder
from src.vectorstore import FAISSStore
from src.agent import agent_answer_from_context
import numpy as np


def build_kb_from_pdf(pdf_path: str, model_name: str, chunk_size: int, chunk_overlap: int):
    print(f"Loading PDF: {pdf_path}")
    text = load_pdf_text(pdf_path)
    print("Chunking text...")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
    print(f"Created {len(chunks)} chunks")
    embedder = Embedder(model_name=model_name)
    print("Computing embeddings...")
    vectors = embedder.embed(chunks)
    dim = vectors.shape[1]
    store = FAISSStore(dim=dim)
    print("Adding to FAISS store...")
    store.add(vectors, chunks)
    return store, embedder


def query_loop(store: FAISSStore, embedder: Embedder, top_k: int = 4, similarity_threshold: float = 0.65):
    print("Enter queries (empty line to exit)")
    while True:
        q = input("question> ").strip()
        if not q:
            break
        q_vec = embedder.embed([q])
        results = store.search(q_vec, top_k=top_k)[0]
        if not results:
            print("No hits in KB. Calling agent...")
            agent_resp = agent_answer_from_context(q, [])
            print(agent_resp)
            continue

        # results is list of (idx, score)
        best_idx, best_score = results[0]
        print(f"Top score: {best_score:.4f}")
        retrieved_texts = [store.get_texts([idx])[0] for idx, s in results]

        if best_score >= similarity_threshold:
            # return the best matched passage as KB answer
            print("Answer from KB (high-confidence match):\n")
            print(retrieved_texts[0][:1500])
        else:
            print("Low-confidence or no exact match in KB — invoking agent to synthesize an answer using retrieved context...\n")
            agent_resp = agent_answer_from_context(q, retrieved_texts)
            print(agent_resp)


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG demo")
    parser.add_argument("--pdf", required=True, help="Path to PDF to build KB from")
    parser.add_argument("--chunk_size", type=int, default=int(os.getenv("CHUNK_SIZE", 800)))
    parser.add_argument("--chunk_overlap", type=int, default=int(os.getenv("CHUNK_OVERLAP", 150)))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    parser.add_argument("--top_k", type=int, default=int(os.getenv("TOP_K", 4)))
    parser.add_argument("--threshold", type=float, default=float(os.getenv("SIMILARITY_THRESHOLD", 0.65)))
    args = parser.parse_args()

    store, embedder = build_kb_from_pdf(args.pdf, args.model, args.chunk_size, args.chunk_overlap)
    query_loop(store, embedder, top_k=args.top_k, similarity_threshold=args.threshold)


if __name__ == "__main__":
    main()
