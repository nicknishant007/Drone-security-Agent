# Drone Security Analyst

An offline friendly prototype that combines video detections, simulated drone telemetry, contextual summaries, rule alerts, and searchable historical evidence.

## Product requirements

- Preserve frame level provenance and exact timestamp/object lookups.
- Summarize recorded footage in event time windows without calling an LLM for every frame.
- Separate immediate deterministic rules from slower contextual model assessment.

## Architecture

```mermaid
flowchart TD
  V[VideoSource] --> P[Existing FrameProcessor: YOLO + ByteTrack + Moondream + telemetry]
  P --> I[SQLite frame and event index]
  P --> R[Deterministic security rules]
  P --> C[Five minute ContextManager]
  C --> S[Summarizer: one local Ollama call per window]
  S --> G{Validated status}
  G -->|ALERT| A[Alert stub]
  G -->|ALERT, parallel| Q[Storage and RAG ingestion]
  G -->|NORMAL or REVIEW| Q
  Q --> E[Qdrant summary vectors and metadata]
  H[Historical query] --> D[Dense search]
  H --> B[BM25 search]
  D --> F[RRF fusion then exact metadata filtering]
  B --> F
  F --> O[Grounded records with window sources]
```

The existing CV pipeline remains responsible for frame sampling, detection, tracking, caption sampling, and telemetry. `ContextManager` keeps separate, nonoverlapping half open windows by run and camera, using video offsets rather than processing time. It aggregates detections by class and track, records confidence ranges and first/last times, retains timestamped VLM captions and telemetry summaries, and explicitly flushes a short final window at EOF. `BoundedWindowQueue` supplies an async bounded handoff with backpressure for a live workflow.

SQLite stores each frame payload and normalized detection rows for exact searches. Rule events are indexed separately and carry evidence frame IDs. Qdrant stores summary documents with local embeddings and filterable run, camera, time, object class, and validated security status metadata. Raw observations are not embedded.

## Routing and trust

The shared LangGraph state transitions from `summarize` to either `storage` for NORMAL/REVIEW or parallel `alert` and `storage` branches for ALERT. The alert branch is a local stub, and branch exceptions are recorded without cancelling persistence. The summarizer's proposed status is not authoritative: confirmed ALERT requires a deterministic critical rule event with window evidence. A failed model call produces a factual fallback summary and records the model error.

Immediate rules (low drone battery and caller-configured restricted zones) run on each processed frame. The LLM performs slower window level context analysis. The two signal types remain distinct; simulated telemetry is labeled as simulated.

## RAG behavior

Short window summaries are stored as one document each. Ollama `all-minilm` is the default 384 dimensional local embedding model. Retrieval obtains dense and local BM25 candidates independently, merges them with reciprocal rank fusion, then applies exact metadata/time overlap filters. **MMR is intentionally not implemented.** Time ranges use overlap semantics: `window_start_ms < query_end_ms and window_end_ms > query_start_ms`. Results include source window IDs and timestamps. Empty results produce an explicit no evidence response. Use the SQLite index for exact frame/object/event counts; semantic retrieval is not an exact counting tool.

## Setup

Requires Python 3.11, `uv`, Docker, and local Ollama models. The working vision model remains configured independently from the summarizer and embedding models.

```powershell
cd backend
uv sync
Copy-Item .env.example .env
ollama pull moondream:latest
ollama pull qwen2.5:3b
ollama pull all-minilm
cd ..
docker compose up -d qdrant
```

Copy `.env.example` to `.env` and override model names and endpoints as needed. The environment currently has `moondream:latest`; the separate `qwen2.5:3b` summarizer and `all-minilm` embedding models must be pulled before the complete RAG path can run. Configuration includes `CONTEXT_WINDOW_SECONDS` (300), `LLM_MODEL`, `EMBEDDING_MODEL`, `QDRANT_URL`, `QDRANT_COLLECTION`, `FRAME_INDEX_DB_URL`, `LOW_BATTERY_ALERT_PCT`, and `RESTRICTED_ZONES`. Defaults use local services; no hosted or paid APIs are used.

## Run

```powershell
cd backend
uv run python scripts/process_video.py ..\data\your-video.mp4 --fps 3 --max-frames 900
uv run python scripts/query_history.py "person near the gate" --camera-id dock-camera-01
uv run python scripts/query_history.py "truck activity" --start-ms 1760000000000 --end-ms 1760000300000 --object-class truck
uv run pytest
```

Processing prints the run ID. The SQLite database defaults to `../data/drone_security.db` relative to the backend directory; set `FRAME_INDEX_DB_URL` to change it. `--max-frames` caps a run; a cap also triggers the same explicit partial flush as EOF. Query results from Qdrant are semantic historical summaries. For exact frame retrieval, use `SQLiteFrameIndex.search_frames`; for exact rule-event queries, use `search_events`.

## Tests and limitations

Unit coverage uses fake summarizers/retrievers and does not need model inference. Existing Qdrant health and frame repository tests are service integration checks and require Qdrant. The 15 second demonstration should produce one partial summary window at 3 FPS, assuming local Ollama models and Qdrant are available.

Known limitations: the alert integration intentionally does not send notifications; restricted zones must be configured in `SecurityRuleEngine`; BM25 currently scrolls the summary corpus locally and is intended for the small MVP corpus; there is no cross encoder or MMR stage; the CLI answer is a grounded record formatter rather than another LLM call. Track IDs alone do not establish real world identity.

## AI assisted development record

Fill this section with verifiable details before submitting:

- AI tools used: `[fill in]`
- Files or sections materially assisted: `[fill in]`
- Human review and changes: `[fill in]`
- Commands actually run and results: `[fill in]`
