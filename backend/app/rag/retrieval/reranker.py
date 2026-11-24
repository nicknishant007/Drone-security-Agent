
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
        device: str = "cpu",
    ):
        self.model = CrossEncoder(
            model_name,
            device=device,
        )

    def rerank(
        self,
        question: str,
        documents: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        if not documents:
            return []

        pairs = [
            (question, doc["text"])
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            show_progress_bar=False,
        )

        ranked = []

        for doc, score in zip(documents, scores):
            ranked.append({
                **doc,
                "rerank_score": float(score),
            })

        ranked.sort(
            key=lambda item: item["rerank_score"],
            reverse=True,
        )

        return ranked[:top_k]
