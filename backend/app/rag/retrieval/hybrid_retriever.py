
import os
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[a-z0-9]+",
        text.lower(),
    )


class HybridRetriever:
    def __init__(
        self,
        store,
        embeddings,
        max_bm25_documents: int | None = None,
    ):
        self.store = store
        self.embeddings = embeddings
        self.max_bm25_documents = (
            max_bm25_documents
            if max_bm25_documents is not None
            else int(os.getenv(
                "RAG_BM25_MAX_DOCUMENTS", "2000"
            ))
        )

    def retrieve(
        self,
        search_query: str,
        query_filter=None,
        candidate_limit: int = 20,
        top_k: int = 15,
    ) -> list[dict]:
        if not search_query.strip():
            raise ValueError("Empty search query")

        # 1. Dense semantic retrieval
        query_vector = self.embeddings.embed(
            search_query
        )

        dense_hits = self.store.dense_search(
            vector=query_vector,
            query_filter=query_filter,
            limit=candidate_limit,
        )

        # 2. Metadata-filtered BM25
        records = self.store.scroll_documents(
            query_filter=query_filter,
            max_documents=self.max_bm25_documents,
        )

        bm25_hits = []

        if records:
            tokenized_corpus = [
                tokenize((record.payload or {}).get(
                    "text", ""
                ))
                for record in records
            ]

            if any(tokenized_corpus):
                # Remove empty documents while preserving
                # alignment between texts and records.
                nonempty = [
                    (record, tokens)
                    for record, tokens in zip(
                        records, tokenized_corpus
                    )
                    if tokens
                ]

                valid_records = [
                    record for record, _ in nonempty
                ]
                corpus = [
                    tokens for _, tokens in nonempty
                ]

                bm25 = BM25Okapi(corpus)
                scores = bm25.get_scores(
                    tokenize(search_query)
                )

                scored = sorted(
                    zip(valid_records, scores),
                    key=lambda item: float(item[1]),
                    reverse=True,
                )

                bm25_hits = [
                    record
                    for record, score in scored
                    if score > 0
                ][:candidate_limit]

        # 3. Reciprocal Rank Fusion
        rrf_scores = defaultdict(float)
        documents = {}

        for results in (dense_hits, bm25_hits):
            for rank, record in enumerate(
                results,
                start=1,
            ):
                document_id = str(record.id)

                rrf_scores[document_id] += (
                    1.0 / (60 + rank)
                )

                documents[document_id] = (
                    record.payload or {}
                )

        ranked = sorted(
            rrf_scores,
            key=rrf_scores.get,
            reverse=True,
        )

        return [
            {
                "id": doc_id,
                "text": documents[doc_id].get(
                    "text", ""
                ),
                "metadata": documents[doc_id],
                "rrf_score": rrf_scores[doc_id],
            }
            for doc_id in ranked[:top_k]
        ]
