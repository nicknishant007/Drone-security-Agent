from typing import Any

from app.rag.embeddings.hf_embeddings import (
    HFEmbeddingProvider,
)
from app.rag.ingestion.document_builder import (
    DocumentBuilder,
)
from app.rag.vectorstore.qdrant_store import QdrantStore


class RAGIngestionPipeline:
    """
    Summary JSON
        -> DocumentBuilder
        -> Hugging Face embedding
        -> Qdrant
    """

    def __init__(
        self,
        document_builder: DocumentBuilder,
        embeddings: HFEmbeddingProvider,
        vector_store: QdrantStore,
    ):
        self.document_builder = document_builder
        self.embeddings = embeddings
        self.vector_store = vector_store

    def run(
        self,
        summary_json: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:

        text, payload = self.document_builder.build(
            summary_json=summary_json,
            metadata=metadata,
        )

        vector = self.embeddings.embed(text)

        document_id = self.vector_store.upsert(
            text=text,
            vector=vector,
            payload=payload,
        )

        return {
            "status": "saved",
            "document_id": document_id,
            "window_id": payload["window_id"],
        }
