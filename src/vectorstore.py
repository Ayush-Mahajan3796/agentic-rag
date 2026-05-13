import faiss
import numpy as np

class FAISSStore:
    def __init__(self, dim: int):
        """Initialize FAISS vector store."""
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []
    
    def add(self, vectors: np.ndarray, texts: list):
        """Add vectors and corresponding texts to the store."""
        self.index.add(vectors.astype(np.float32))
        self.texts.extend(texts)
    
    def search(self, query_vector: np.ndarray, top_k: int = 4) -> list:
        """Search for similar vectors."""
        distances, indices = self.index.search(query_vector.astype(np.float32), top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0:
                results.append((idx, 1 - dist / 2))  # Convert distance to similarity
        return [results]
    
    def get_texts(self, indices: list) -> list:
        """Get texts by indices."""
        return [self.texts[idx] for idx in indices if idx < len(self.texts)]
