from app.rag.retrieval import HybridRetriever, RetrievedChunk


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, query, limit):
        return self.hits


def test_hybrid_fuses_then_applies_metadata_and_overlap_filters():
    first = {
        "window_id": "a",
        "camera_id": "north",
        "status": "ALERT",
        "window_start_ms": 0,
        "window_end_ms": 100,
        "summary_text": "person by gate",
    }
    second = {
        "window_id": "b",
        "camera_id": "south",
        "status": "NORMAL",
        "window_start_ms": 50,
        "window_end_ms": 200,
        "summary_text": "truck entered",
    }
    retriever = HybridRetriever(
        FakeRetriever(
            [
                RetrievedChunk(first, 0.9, "semantic"),
                RetrievedChunk(second, 0.8, "semantic"),
            ]
        ),
        FakeRetriever(
            [RetrievedChunk(second, 3, "bm25"), RetrievedChunk(first, 1, "bm25")]
        ),
    )
    found = retriever.search(
        "truck", filters={"camera_id": "south", "start_ms": 75, "end_ms": 120}
    )
    assert [item.payload["window_id"] for item in found] == ["b"]
