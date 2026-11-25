
from app.agents.graph import build_agent_graph
from app.agents.summarizer_agent import SummarizerAgent
from app.agents.alert_agent import AlertAgent
from app.agents.storage_agent import StorageAgent

from app.llm.ollama_provider import OllamaLLMProvider
from app.core.config import settings

from app.rag.ingestion.ingestion_pipeline import (
    create_ingestion_pipeline,
)


class WindowWorkflow:
    """
    Executes the LangGraph agent workflow
    for each completed video context window.
    """

    def __init__(self):

        # 1. Use the same configured Ollama model
        # as the VLM, as requested.
        llm = OllamaLLMProvider(
            model_name=settings.VLM_MODEL,
            host=settings.OLLAMA_URL,
            timeout=180.0,
        )

        summarizer_agent = SummarizerAgent(
            llm=llm
        )

        # 2. Alert agent.
        alert_agent = AlertAgent()

        # 3. Lazy RAG ingestion.
        # No embedding model loads at graph creation.
        rag_pipeline = None

        def save_to_rag(
            *,
            summary_json,
            metadata,
        ):
            nonlocal rag_pipeline

            if rag_pipeline is None:
                print(
                    "[RAG] Initializing "
                    "Hugging Face embeddings and Qdrant..."
                )

                rag_pipeline = create_ingestion_pipeline()

            return rag_pipeline.run(
                summary_json=summary_json,
                metadata=metadata,
            )

        # 4. Storage agent receives the RAG tool.
        storage_agent = StorageAgent(
            storage_tool=save_to_rag,
        )

        # 5. Compile LangGraph once.
        self.graph = build_agent_graph(
            summarizer_agent=summarizer_agent,
            alert_agent=alert_agent,
            storage_agent=storage_agent,
        )

    def execute(self, window):
        """
        Execute LangGraph for one completed window.
        """

        print("\n" + "=" * 65)
        print("LANGGRAPH EXECUTION")
        print("=" * 65)

        print(f"Window: {window.window_id}")

        print(
            "Video interval:",
            window.video_start_offset_ms,
            "-",
            window.video_end_offset_ms,
            "ms",
        )

        final_state = self.graph.invoke({
            "context_window": window,
        })

        summary = final_state["summary_result"]

        print("\nSUMMARIZER AGENT OUTPUT:")
        print(
            summary.model_dump_json(indent=2)
        )

        print("\nAGENT STATE:")
        print(
            "Suggested status:",
            final_state["suggested_status"],
        )
        print(
            "Routing status:",
            final_state["status"],
        )

        print("\nDOWNSTREAM AGENTS:")
        print(
            "Alert:",
            final_state.get(
                "alert_result",
                "Not triggered",
            ),
        )

        print(
            "Storage:",
            final_state.get("storage_result"),
        )

        print("=" * 65)

        return final_state
