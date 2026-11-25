# Drone Security Analyst Agent

**From raw video to searchable security events — using computer vision, contextual AI analysis, frame indexing, and retrieval-augmented question answering.**

> **Status:** Working local prototype for prerecorded videos. The computer-vision → context → LangGraph → desktop-alert → Qdrant path has been demonstrated end to end. This is an analyst-assistance system, **not** an autonomous security-enforcement or drone-flight controller.

## The problem

Manually reviewing property-surveillance footage is slow. A single frame also lacks context: one person near a gate may be routine, while a supported pattern of activity across time might deserve review.

This prototype helps an operator:

1. **Observe:** detect people and vehicles, track them over time, and describe selected frames.
2. **Understand and respond:** aggregate observations, generate structured security assessments, and request desktop alerts for concerning activity.
3. **Find evidence later:** search exact frame records and ask natural-language questions about historical video summaries.

**Current scope:** prerecorded MP4 video plus **simulated** drone telemetry. No real drone hardware, biometric identity checks, or automatic enforcement.

---

## Architecture

```mermaid
flowchart TD
    A[MP4 video] --> B[VideoSource: OpenCV sampling]
    B --> C[FrameProcessor]
    C --> D[YOLO11n + ByteTrack: detections / track IDs]
    C --> E[VLMSampler + Moondream: selected-frame captions]
    C --> F[TelemetrySimulator: synthetic readings]
    D --> G[FrameObservation]
    E --> G
    F --> G
    G --> H[(SQLite: frame / detection index)]
    G --> I[ContextManager: video-time windows]
    I -->|Completed window / EOF flush| J[WindowWorkflow: LangGraph]
    J --> K[Summarizer Agent: structured assessment]
    K --> L{Status router}
    L -->|ALERT| M[Alert Agent: Windows toast]
    L -->|Always| N[Storage Agent]
    N --> O[DocumentBuilder + MiniLM embeddings]
    O --> P[(Qdrant: searchable summaries)]
    P --> Q[Hybrid retrieval + reranking]
    Q --> R[Gemini: grounded Q&A]
    G -. Immediate rule evaluation: integration to verify .-> S[SecurityRuleEngine]
    S -. Rule event / immediate alert .-> T[Event log + Windows toast]
```

### Three processing rates, not one

| Stage | Example frequency | Why |
|---|---|---|
| YOLO + ByteTrack | **3 sampled frames/second** | Detect and track changes without analyzing all 30 source FPS. |
| Moondream VLM | **One image about every 10 video seconds** | Add scene context without running a vision model on every frame. |
| LangGraph summarizer | **Once per closed context window** | Reason over the period rather than make an LLM call for each frame. |

The **context window is measured in video time**, not model tokens or wall-clock processing time. A 59-second recording with `--window-seconds 60` produces **one partial window at EOF**. A 12-minute recording with 300-second windows produces **0–5 min**, **5–10 min**, and **10–12 min (partial)**.

---

## Why these tools?

| Component | Choice | Engineering rationale |
|---|---|---|
| Video ingestion | **OpenCV** | Reliable video decoding, frame positions and controllable sampling rate. |
| Object detection | **YOLO11n** | Lightweight pretrained detector for `person`, `car`, `truck` and similar classes; practical for CPU prototyping. |
| Object tracking | **ByteTrack** | Associate detections across nearby frames; track IDs support temporal summaries without claiming identity. |
| Image understanding | **Moondream via local Ollama** | Generate occasional visual descriptions locally; avoid per-frame paid vision API calls. |
| Drone metadata | **TelemetrySimulator** | Exercise the pipeline without drone hardware. Values are synthetic. |
| Data contracts | **Pydantic** | Validated observations, context windows and security-summary schemas. |
| Context | **ContextManager** | Collect bounded windows, aggregate tracks and captions, flush a partial window at EOF. |
| Agent workflow | **LangGraph** | Explicit state transitions and conditional alert/storage routing. |
| Exact indexing | **SQLite** | Fast, explainable lookups by time, camera, object class and track. |
| Semantic history | **MiniLM + Qdrant** | Store one searchable document per context summary with structured metadata. |
| Q&A | **Gemini + hybrid retrieval + reranker** | Parse user filters, retrieve relevant summaries, and answer from cited evidence. |
| Desktop notification | **winotify** | Native Windows toast notifications without a frontend. |
| Dependency management | **Python + uv** | Reproducible local development in one Python ecosystem. |

**Important limitations:** A YOLO detection is not proof of identity or authorization. ByteTrack IDs can switch. Moondream can hallucinate scene details. The AI assessment must be interpreted as **unverified** until a human or independent rule confirms it.

---

## Repository guide

The main demonstrated backend entry point is `backend/scripts/process_video.py`.

```text
backend/
├── app/
│   ├── core/config.py                     # Typed environment configuration
│   ├── ingestion/video_source.py          # OpenCV reader + frame sampler
│   ├── vision/
│   │   ├── tracker.py                     # YOLO11n + ByteTrack
│   │   ├── vlm_scheduler.py               # Select VLM frames by video time
│   │   └── vlm_provider.py                # Local Ollama Moondream / mock provider
│   ├── simulation/telemetry.py            # Simulated drone telemetry
│   ├── schemas/
│   │   ├── observations.py                # FrameObservation and supporting records
│   │   ├── context.py                     # ContextWindow, tracks and captions
│   │   └── summary.py                     # SummaryResult + event schema
│   ├── pipeline/
│   │   ├── frame_processor.py             # Combine vision + VLM + telemetry
│   │   └── window_workflow.py             # Build and invoke LangGraph
│   ├── context/context_manager.py         # Aggregate / close / flush windows
│   ├── agents/
│   │   ├── state.py                       # Shared AgentState
│   │   ├── graph.py                       # Graph nodes / edges
│   │   ├── router.py                      # Status-based routing
│   │   ├── summarizer_agent.py            # Compact evidence → validated JSON
│   │   ├── prompts/summarizer_prompt.py   # Drone-security reasoning rules
│   │   ├── alert_agent.py                 # Windows notification
│   │   └── storage_agent.py               # AgentState → ingestion tool
│   ├── storage/
│   │   └── frame_index.py                 # SQLite frames, detections, events
│   └── rag/
│       ├── embeddings/hf_embeddings.py    # MiniLM text embeddings
│       ├── ingestion/
│       │   ├── document_builder.py        # Text + metadata document
│       │   └── ingestion_pipeline.py      # Embed + Qdrant upsert
│       ├── vectorstore/qdrant_store.py    # Qdrant named-vector store
│       ├── retrieval/
│       │   ├── query_parser.py            # Question → structured filters
│       │   └── metadata_filter.py         # Date / object / status filters
│       └── generation/
│           ├── gemini_provider.py         # Gemini interface
│           ├── prompts.py                 # Grounded answering prompt
│           └── generation_pipeline.py     # Evidence → cited answer
├── scripts/
│   ├── process_video.py                  # Main CLI and end-to-end loop
│   ├── ask_security_history.py           # Historical question answering
│   └── seed_rag_data.py                  # Synthetic Q&A test records
└── tests/                                # Unit / integration tests
```

Other retrieval helpers implement dense + BM25 hybrid search, reciprocal-rank fusion (RRF) and CrossEncoder reranking. Their exact filenames may differ. An earlier Qdrant frame repository exists, but the **demonstrated frame-by-frame index is SQLite**.

---

## How one video is processed

### 1. Read and sample frames

`VideoSource` uses OpenCV to read the source video and produce sampled packets with offsets. `--fps 3` means about three processed frames per second of **video footage**, not three FPS of actual execution speed.

### 2. Detect objects and maintain tracks

`YoloByteTracker` produces classes, confidences and temporary IDs. For example:

```json
{"video_offset_ms": 50000, "detections": [{"class_name": "person", "track_id": 13}]}
```

*Illustrative frame record; not an exact extract of a stored frame.* Repeated detections of track `13` do **not** represent separate people.

### 3. Describe selected frames

`VLMSampler` schedules Moondream only at configured intervals. `LocalOllamaVLMProvider` JPEG-encodes the sampled frame and calls Ollama `generate()` with an image plus a short instruction. Other frames are marked `skipped` for VLM, **not** skipped by YOLO.

### 4. Combine observations and index frames

`FrameProcessor` joins YOLO, ByteTrack, VLM status, telemetry and timestamps into a Pydantic `FrameObservation`. `SQLiteFrameIndex.save_frame()` writes each processed frame and its detections. The index stores **metadata and serialized observations**, not the entire video binary.

### 5. Build time-aware context

`ContextManager.add(observation)` aggregates object counts, first/last track observations and sampled VLM captions. Closing a window returns a `ContextWindow`. `flush()` emits the last partial window when the video ends.

### 6. Run LangGraph

`WindowWorkflow.execute(window)` calls:

```python
final_state = graph.invoke({"context_window": window})
```

`SummarizerAgent` sends a **compact aggregate** to its text reasoning model, not all frame JSON. It validates the model's `SummaryResult`, including referenced track IDs and event-offset boundaries.

`AgentState` carries `context_window`, `summary_result`, `suggested_status`, `status` and the downstream results. The output schema stays consistent across agents.

### 7. Route alerts and persistence

- `NORMAL`: routine evidence, no contextual desktop alert.
- `REVIEW`: potential concern or insufficient corroboration; preserve the summary for inspection.
- `ALERT`: supported actionable concern as assessed by the model; `AlertAgent` requests a Windows notification **labeled as unverified**.

`StorageAgent` runs for every successfully summarized window, extracts JSON and metadata from `AgentState`, and calls `RAGIngestionPipeline`. The pipeline builds one document, embeds it with MiniLM, and upserts to Qdrant.

> **Real-time rule alerts:** An independent per-frame `SecurityRuleEngine` is part of the intended design for immediate predefined alerts such as a critical-battery threshold. The end-to-end log below verifies **post-window AI alerting**, not immediate rule-triggered alerting. Do not conflate them.

---

## Real input → output example

The following is a **recorded local integration result**, not a synthetic benchmark. The source was a ~59-second video at 30 FPS and 320×240; the system sampled at 3 FPS with a 60-second window.

### Command

```powershell
cd backend
uv run python -m scripts.process_video "..\data\videos\security_test.mp4" --fps 3 --window-seconds 60
```

### Observed input and aggregation

| Metric | Actual result |
|---|---:|
| Sampled frames / indexed observations | **179** |
| YOLO detections | **179** (`person`) |
| Tracked-object records | **6** |
| Successful VLM captions | **6** (at 0, 10, 20, 30, 40, 50 s) |
| Context windows | **1 partial** (0–59.3 s) |
| Graph executions | **1 successful** |
| Qdrant summaries saved | **1** |
| Frames accounted for by context | **179/179** |

**How to read these values:** 179 `person` detections means 179 detection instances across video frames, **not** 179 unique people. A 59-second video is shorter than a 60-second window, so `Partial window: True` is expected.

### Example of the visual evidence

At **50 seconds**, the VLM generated a caption describing a possible physical fight. YOLO detected people around that period, but YOLO **cannot verify that a fight occurred**. This was treated as a model-generated interpretation requiring human inspection.

### Actual structured `SummaryResult`

```json
{
  "summary": "Multiple individuals were observed on the property throughout the observation window. A VLM description at 50000ms indicated a physical altercation between a man and a woman.",
  "suggested_status": "ALERT",
  "risk_level": "high",
  "events": [
    {
      "event_type": "Human activity concern",
      "description": "VLM detected a physical altercation between a man and a woman. YOLO detected multiple persons, with track_id 13 and track_id 52 being active around the time of the VLM description.",
      "track_ids": [13, 52],
      "start_offset_ms": 50000,
      "end_offset_ms": 57000
    }
  ],
  "recommendations": [
    "Review the video footage from 50000ms to 57000ms to investigate the reported physical altercation.",
    "Assess the safety and security of the individuals involved."
  ]
}
```

This is the **observed historical model output**, not a verified finding. A subsequent drone-specific prompt was revised to avoid escalating a **single uncorroborated VLM claim** to a confirmed threat. With that conservative policy, a similar unconfirmed caption should normally lead to `REVIEW`; the outcome of that revised prompt must be tested rather than assumed.

### Actual alert and storage results

```text
[DESKTOP ALERT] Drone Security - Potential Alert
Camera: dock-camera-01
Risk: high
...Unverified AI assessment

Alert:   {'status': 'sent', 'channel': 'desktop', 'verified': False, ...}
Storage: {'status': 'saved', 'document_id': 'c0f420d8-b56a-541d-a520-f406cb71b017', ...}

Graph executions succeeded: 1
Qdrant summaries saved: 1
PASS: All windows summarized and stored.
```

`sent` means the notification library returned successfully; visible Windows popup delivery should be checked on the host desktop. `saved` means Qdrant acknowledged the upsert.

### Why the drone-specific prompt matters

`app/agents/prompts/summarizer_prompt.py` instructs the summarizer to assess **dock obstruction, restricted-zone evidence, unusual activity and actual telemetry faults**—not to flag every person as an intruder. It also forbids invented identities, locations, distances and timestamps. Missing evidence leads to conservative assessment instead of fabricated certainty.

**No changes to the output contract:** `summary`, `suggested_status`, `risk_level`, `events[]` (`event_type`, `description`, `track_ids`, `start_offset_ms`, `end_offset_ms`) and `recommendations[]`.

---

## Historical Q&A: RAG rather than guessing

A normal summarizer produces a result for **one window**. Historical Q&A searches **many stored windows**, while retaining timestamps and source references.

```mermaid
flowchart LR
    A[Question] --> B[Gemini query parser]
    B --> C[Qdrant metadata filter]
    C --> D[MiniLM dense retrieval]
    C --> E[BM25 lexical retrieval]
    D --> F[RRF fusion]
    E --> F
    F --> G[CrossEncoder reranking]
    G --> H[Gemini grounded answer]
    H --> I[Answer + cited source windows]
```

### Why hybrid retrieval?

- **Structured filters:** Exact date, camera, object class, status or run ID can restrict eligible records.
- **Dense MiniLM embeddings:** Catch semantically related wording (e.g., “vehicle at entrance” vs “truck near gate”).
- **BM25:** Preserve literal matches such as `truck`, `ALERT` and specific site labels.
- **RRF + CrossEncoder:** Combine candidate lists and rerank relevant evidence.
- **Grounded answer generation:** Return an answer with source-window references; do not invent events outside retrieved evidence.

**Retrieval granularity:** One document per context summary, **not one vector per video frame**. For exact frame-by-frame queries use SQLite. Qdrant stores summaries and metadata for semantic search. The collection uses a named `dense` vector.

### Q&A example already tested

Historical retrieval was tested using **synthetic seeded records**, not the real video, with the question:

> Find REVIEW truck activity on November 25, 2026 between 10 AM and 12 PM IST.

The query parser extracted the truck class, `REVIEW` status and time range; retrieval returned the matching seeded warehouse window `seed-window-005` and the answer cited `[source-1]`. This validates the **RAG Q&A pipeline on synthetic data**. A separate test against the actual uploaded video's saved summary is still recommended.

### Models and call budget

| Operation | Model / technique | Expected frequency |
|---|---|---|
| Frame detection | YOLO11n + ByteTrack | Every sampled frame; **no generative LLM call** |
| Frame caption | Ollama Moondream | Approximately every configured VLM interval |
| Context summary | Configured text model (latest workflow uses Gemini) | **One generative call per context window** |
| Embedding on storage | Local MiniLM | Once per saved summary; **not a generative LLM call** |
| Question parsing | Gemini | Typically one generative call per question |
| Hybrid retrieval and reranking | MiniLM + BM25 + RRF + CrossEncoder | Retrieval/scoring; **not generative LLM calls** |
| Grounded answer | Gemini | Typically one generative call per question |

For the successful 59-second example, **six VLM captions and one context summary** were generated. For an individual Q&A request, the architecture typically uses **two Gemini generation calls**: query parsing and answer generation. Exact provider/model identifiers should be confirmed from the active configuration and repository implementation.

---

## Setup and configuration

### Prerequisites

- Python environment managed by **uv**.
- **Ollama** with the configured Moondream model.
- **Qdrant** instance reachable by the backend.
- A **Gemini API key** if the configured summarizer/Q&A uses Gemini.
- Internet access for the initial Hugging Face model download.
- Windows desktop session for `winotify` notifications.

### Install and run (PowerShell)

```powershell
cd backend
uv sync
ollama list
# Pull only if missing:
ollama pull moondream:latest

# Inspect effective values
uv run python -c "from app.core.config import settings; print('Collection:', settings.QDRANT_COLLECTION)"

# Quick pipeline test: 30 sampled frames, then EOF flush
uv run python -m scripts.process_video "..\data\videos\security_test.mp4" --fps 3 --window-seconds 60 --max-frames 30

# Full 59-second video
uv run python -m scripts.process_video "..\data\videos\security_test.mp4" --fps 3 --window-seconds 60

# Exercise several windows on the same video
uv run python -m scripts.process_video "..\data\videos\security_test.mp4" --fps 3 --window-seconds 20
```

Start Ollama and Qdrant using your installed local setup before analysis. Create a `.env` from your actual application configuration; **never commit credentials**.

### Example development configuration

```dotenv
VLM_PROVIDER=ollama
VLM_MODEL=moondream:latest
OLLAMA_URL=http://127.0.0.1:11434
VLM_INTERVAL_SECONDS=10
VLM_MIN_GAP_SECONDS=5
VLM_TIMEOUT_SECONDS=120
CONTEXT_WINDOW_SECONDS=300
FRAME_INDEX_DB_URL=sqlite:///../data/drone_security.db
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=drone_security_video_summaries
# Configure the Gemini key/model using the exact names in app/core/config.py
```

These are **example values**, not a dump of private local settings. The RAG summary collection must have the **named `dense` vector** expected by `QdrantStore`; an older unnamed-vector collection cannot be reused without migration. A new collection name is the safest fix for that mismatch.

### Index and history commands

```powershell
# See Q&A CLI options
uv run python -m scripts.ask_security_history --help

# Run Python tests
uv run pytest -q
```

Query exact frame records directly in Python:

```python
from app.core.config import settings
from app.storage.frame_index import SQLiteFrameIndex

index = SQLiteFrameIndex(settings.FRAME_INDEX_DB_URL)
frames = index.search_frames(class_name="person")
for frame in frames[:5]:
    print(frame.frame_id, frame.video_offset_ms, frame.camera_id)
```

---

## Validation and limitations

| Scenario | Evidence available | State |
|---|---|---|
| One ~59-second video through all agents | 179 indexed observations, 6 captions, 1 summary, alert, Qdrant save | **Demonstrated** |
| Multi-window context accumulation | 257.3-second sample → 5 windows; 773/773 frames accounted for | **Demonstrated** |
| Partial-window EOF behavior | 59-second video with 60-second window | **Demonstrated** |
| Historical hybrid Q&A | Filtered question matched seeded truck record | **Demonstrated on synthetic records** |
| Real-video Q&A and playback links | Query actual saved run and verify sources | **Requires final verification** |
| Immediate predefined-rule alerts | Run per-frame rule engine and test controlled rule condition | **Requires final verification** |
| Telemetry aggregation | Latest logs show `telemetry_summary: {}` | **Known gap** |
| Long-running / concurrent streaming | Only offline video path exercised | **Not stress-tested** |

### Design trade-offs

- **Sampled video may miss very brief events.** Raise FPS for higher sensitivity at increased compute cost.
- **Small source footage reduces model accuracy.** The demonstrated input was 320×240.
- **VLM captions can hallucinate.** Neither a caption nor a generated ALERT is proof of a real incident.
- **Tracking IDs are ephemeral.** They cannot establish person identity, access permissions or repeat visits across days.
- **Context summaries compress evidence.** Detailed frame-level questions belong in SQLite; summaries belong in Qdrant.
- **Synthetic telemetry is not physical drone data.** Do not claim real drone telemetry monitoring.
- **Desktop toasts run on the backend Windows machine.** They do not automatically notify remote browser users.
- **Synchronous offline processing can pause at each context window** while LangGraph executes; a bounded worker queue would be a natural next step for continuous live feeds.

### Further development

Integrate and test immediate deterministic rules, populate telemetry summaries, validate the revised conservative drone-security prompt on annotated clips, add a small operator dashboard, and run long-video and concurrent-job benchmarks. These are improvements, **not claims of completed behavior**.

---

## AI-assisted development

AI assistance was used during architectural planning and implementation guidance, including the separation of OpenCV, YOLO, VLM, context windows, LangGraph and RAG, plus debugging integration issues. Examples encountered during development:

- **Missing Ollama model:** a summarizer attempted to call `qwen2.5:3b`, which was not installed.
- **Oversized context prompt:** sending all context data exceeded model context limits; switched to compact aggregated evidence.
- **Empty VLM captions:** adjusted Moondream generation settings and added response diagnostics.
- **Qdrant vector mismatch:** resolved an unnamed-vector versus named-`dense` collection conflict.
- **Premature embedding-model initialization:** moved MiniLM setup to the first storage call.

Any additional tools such as Claude Code should only be credited for work they **actually performed**. The implementation and test outcomes must be independently verified by the developer.

## Project status

The core **recorded-video → frame index → contextual summary → conditional Windows alert → RAG storage** pipeline is operational in the demonstrated local run. Historical Q&A is implemented and has been tested on synthetic records; immediate predefined-rule alerting, telemetry aggregation and real-video Q&A remain important validation tasks.

**Security principle:** This system surfaces *evidence to review*. It does not establish criminal intent, authenticate identities, or independently confirm incidents.
