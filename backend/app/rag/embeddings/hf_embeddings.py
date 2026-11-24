from sentence_transformers import SentenceTransformer


class HFEmbeddingProvider:
    """Local Hugging Face embedding provider."""

    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        device: str = "cpu",
    ):
        self.model_name = model_name

        # Load once and reuse.
        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

    def embed(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")

        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return vector.tolist()
