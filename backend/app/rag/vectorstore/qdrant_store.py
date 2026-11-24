from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models


class QdrantStore:
    """Qdrant storage for one summary per context window."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection_name: str = "drone_security_summaries",
    ):
        self.client = QdrantClient(url=url)
        self.collection_name = collection_name

    def ensure_collection(self, dimension: int) -> None:
        """Create or validate the vector collection."""

        if not self.client.collection_exists(
            self.collection_name
        ):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=dimension,
                        distance=models.Distance.COSINE,
                    )
                },
            )
        else:
            info = self.client.get_collection(
                self.collection_name
            )

            vectors = info.config.params.vectors

            if not isinstance(vectors, dict):
                raise ValueError(
                    "Existing collection uses unnamed vectors"
                )

            if "dense" not in vectors:
                raise ValueError(
                    "Existing collection has no 'dense' vector"
                )

            if vectors["dense"].size != dimension:
                raise ValueError(
                    "Embedding dimension mismatch. "
                    "Use a matching model or new collection."
                )

        # Index fields used in exact filtering.
        keyword_fields = [
            "window_id",
            "run_id",
            "camera_id",
            "status",
            "suggested_status",
            "risk_level",
            "object_classes",
            "event_types",
            "event_date_utc",
        ]

        integer_fields = [
            "window_start_ms",
            "window_end_ms",
            "video_start_offset_ms",
            "video_end_offset_ms",
        ]

        for field in keyword_fields:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

        for field in integer_fields:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.INTEGER,
                wait=True,
            )

    def upsert(
        self,
        text: str,
        vector: list[float],
        payload: dict,
    ) -> str:
        """Store or update one window summary."""

        if not text.strip():
            raise ValueError("Cannot store empty text")

        if not vector:
            raise ValueError("Cannot store empty embedding")

        window_id = payload.get("window_id")

        if not window_id:
            raise ValueError("Missing window_id")

        self.ensure_collection(len(vector))

        # Stable ID: retries overwrite the same point.
        document_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{self.collection_name}:{window_id}",
            )
        )

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=document_id,
                    vector={"dense": vector},
                    payload={
                        **payload,
                        "document_id": document_id,
                        "text": text,
                    },
                )
            ],
            wait=True,
        )

        return document_id

    
    def dense_search(
        self,
        vector: list[float],
        query_filter=None,
        limit: int = 20,
    ):
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            using="dense",
            query_filter=query_filter,
            with_payload=True,
            limit=limit,
        )

        return result.points

    def scroll_documents(
        self,
        query_filter=None,
        max_documents: int = 2000,
    ):
        """
        Load all matching documents for prototype BM25.

        Never silently truncate, since that would
        produce incomplete lexical search results.
        """
        if max_documents < 1:
            raise ValueError("max_documents must be positive")

        documents = []
        offset = None

        while True:
            batch, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=min(
                    100,
                    max_documents + 1 - len(documents)
                ),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            documents.extend(batch)

            if len(documents) > max_documents:
                raise RuntimeError(
                    "BM25 document limit exceeded. "
                    "Use Qdrant sparse/BM25 indexing "
                    "for larger archives."
                )

            if offset is None:
                return documents

