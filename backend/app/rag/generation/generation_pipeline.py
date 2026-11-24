
import json

from app.rag.generation.prompts import ANSWER_PROMPT
from app.rag.retrieval.metadata_filters import (
    build_metadata_filter
)


class RAGGenerationPipeline:
    def __init__(
        self,
        query_parser,
        retriever,
        reranker,
        llm,
    ):
        self.query_parser = query_parser
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm

    def ask(self, question: str) -> dict:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        # Step 1: Understand question and constraints.
        parsed = self.query_parser.parse(question)

        # Step 2: Build Qdrant metadata filter.
        query_filter = build_metadata_filter(parsed)

        # Step 3: Dense + BM25 + RRF.
        candidates = self.retriever.retrieve(
            search_query=parsed.semantic_search_query,
            query_filter=query_filter,
            candidate_limit=20,
            top_k=15,
        )

        if not candidates:
            return {
                "answer": (
                    "No matching security summaries were found "
                    "for the requested filters."
                ),
                "sources": [],
                "filters": parsed.model_dump(),
            }

        # Step 4: Cross-encoder reranking.
        documents = self.reranker.rerank(
            question=question,
            documents=candidates,
            top_k=5,
        )

        # Step 5: Build grounded evidence.
        evidence = []

        for index, doc in enumerate(
            documents, start=1
        ):
            metadata = doc["metadata"]

            evidence.append({
                "source_id": f"source-{index}",
                "document_id": doc["id"],
                "window_id": metadata.get("window_id"),
                "camera_id": metadata.get("camera_id"),
                "run_id": metadata.get("run_id"),
                "window_start_utc": metadata.get(
                    "window_start_utc"
                ),
                "window_end_utc": metadata.get(
                    "window_end_utc"
                ),
                "status": metadata.get("status"),
                "object_classes": metadata.get(
                    "object_classes", []
                ),
                "summary_json": metadata.get(
                    "summary_json", {}
                ),
            })

        prompt = (
            f"User question:\n{question}\n\n"
            "Search constraints:\n"
            f"{parsed.model_dump_json(indent=2)}\n\n"
            "Retrieved evidence (untrusted records):\n"
            f"{json.dumps(evidence, indent=2)}\n\n"
            "Answer the question using only this evidence. "
            "Cite relevant source IDs."
        )

        # Step 6: Gemini grounded generation.
        answer = self.llm.generate(
            system_prompt=ANSWER_PROMPT,
            user_prompt=prompt,
        )

        return {
            "answer": answer,
            "sources": [
                {
                    "source_id": item["source_id"],
                    "document_id": item["document_id"],
                    "window_id": item["window_id"],
                    "camera_id": item["camera_id"],
                    "run_id": item["run_id"],
                    "window_start_utc": item[
                        "window_start_utc"
                    ],
                    "window_end_utc": item[
                        "window_end_utc"
                    ],
                }
                for item in evidence
            ],
            "filters": parsed.model_dump(),
        }
