
import json
import os

from dotenv import load_dotenv

from app.rag.embeddings.hf_embeddings import (
    HFEmbeddingProvider,
)
from app.rag.vectorstore.qdrant_store import QdrantStore

from app.rag.retrieval.query_parser import QueryParser
from app.rag.retrieval.hybrid_retriever import (
    HybridRetriever,
)
from app.rag.retrieval.reranker import (
    CrossEncoderReranker,
)

from app.rag.generation.gemini_provider import (
    GeminiProvider,
)
from app.rag.generation.generation_pipeline import (
    RAGGenerationPipeline,
)


def build_pipeline():
    load_dotenv()

    embeddings = HFEmbeddingProvider(
        model_name=(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    store = QdrantStore(
        url=os.getenv(
            "QDRANT_URL",
            "http://localhost:6333",
        ),
        collection_name=os.getenv(
            "QDRANT_COLLECTION",
            "drone_security_summaries",
        ),
    )

    llm = GeminiProvider()

    parser = QueryParser(
        llm=llm,
        timezone=os.getenv(
            "QUERY_TIMEZONE",
            "Asia/Kolkata",
        ),
    )

    retriever = HybridRetriever(
        store=store,
        embeddings=embeddings,
    )

    reranker = CrossEncoderReranker()

    return RAGGenerationPipeline(
        query_parser=parser,
        retriever=retriever,
        reranker=reranker,
        llm=llm,
    )


def main():
    pipeline = build_pipeline()

    print("Drone Security History Q&A")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()

        if question.lower() in ("exit", "quit"):
            break

        if not question:
            continue

        try:
            result = pipeline.ask(question)

            print("\nANSWER:")
            print(result["answer"])

            print("\nFILTERS:")
            print(json.dumps(
                result["filters"],
                indent=2,
            ))

            print("\nSOURCES:")
            print(json.dumps(
                result["sources"],
                indent=2,
            ))

        except Exception as exc:
            print(f"\nQuery failed: {exc}")


if __name__ == "__main__":
    main()
