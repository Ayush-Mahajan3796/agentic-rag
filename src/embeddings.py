from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the embedder with a sentence transformer model."""
        self.model = SentenceTransformer(model_name)
    
    def embed(self, texts: list) -> list:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(texts)
        return embeddings
