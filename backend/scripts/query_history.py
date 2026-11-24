import argparse

from app.rag.ingestion import OllamaEmbeddingProvider
from app.rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    GroundedAnswer,
    HybridRetriever,
)
from app.storage.qdrant_client import get_qdrant_client


def main():
    parser = argparse.ArgumentParser(
        description="Search indexed drone security history"
    )
    parser.add_argument("query")
    parser.add_argument("--camera-id")
    parser.add_argument("--status", choices=["NORMAL", "REVIEW", "ALERT"])
    parser.add_argument("--object-class")
    parser.add_argument("--start-ms", type=int)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    client = get_qdrant_client()
    embeddings = OllamaEmbeddingProvider()
    retriever = HybridRetriever(
        DenseRetriever(client, embeddings), BM25Retriever(client)
    )
    filters = {
        key: value
        for key, value in {
            "camera_id": args.camera_id,
            "status": args.status,
            "object_classes": args.object_class,
            "start_ms": args.start_ms,
            "end_ms": args.end_ms,
        }.items()
        if value is not None
    }
    results = retriever.search(args.query, limit=args.limit, filters=filters)
    print(GroundedAnswer().answer(results))


if __name__ == "__main__":
    main()
