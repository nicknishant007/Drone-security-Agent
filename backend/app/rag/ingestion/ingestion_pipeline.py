
from typing import Any

from app.core.config import settings
from app.rag.embeddings.hf_embeddings import HFEmbeddingProvider
from app.rag.ingestion.document_builder import DocumentBuilder
from app.rag.vectorstore.qdrant_store import QdrantStore


class RAGIngestionPipeline:
    """
    Ingestion tool used by StorageAgent.

    Summary JSON + metadata
        -> DocumentBuilder
        -> Hugging Face embeddings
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
        # 1. Prepare searchable text and structured metadata.
        text, payload = self.document_builder.build(
            summary_json=summary_json,
            metadata=metadata,
        )

        # 2. Generate dense embedding.
        vector = self.embeddings.embed(text)

        # 3. Persist to Qdrant.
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


def create_ingestion_pipeline() -> RAGIngestionPipeline:
    """
    Factory function.

    Initializes the ingestion dependencies once when called.
    Reuse the returned pipeline across context windows.
    """

    embeddings = HFEmbeddingProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )

    vector_store = QdrantStore(
        url=settings.QDRANT_URL,
        collection_name=settings.QDRANT_COLLECTION,
    )

    return RAGIngestionPipeline(
        document_builder=DocumentBuilder(),
        embeddings=embeddings,
        vector_store=vector_store,
    )
