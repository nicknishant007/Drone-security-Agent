from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration.

    Values can be overridden using environment variables
    or the backend/.env file.
    """

    APP_NAME: str = "Drone Security Analyst"
    APP_ENV: str = "development"

    HOST: str = "127.0.0.1"
    PORT: int = 8000

    CORS_ORIGINS: list[str] = ["http://localhost:5173"]
    EMBEDDING_DIMENSION: int = 384
    QDRANT_URL: str = "http://localhost:6333"

    VLM_PROVIDER: str = "ollama"
    VLM_MODEL: str = "moondream:latest"
    OLLAMA_URL: str = "http://127.0.0.1:11434"

    VLM_INTERVAL_SECONDS: float = 30.0
    VLM_MIN_GAP_SECONDS: float = 5.0
    VLM_TIMEOUT_SECONDS: float = 120.0

    CONTEXT_WINDOW_SECONDS: int = 300
    FRAME_INDEX_DB_URL: str = "sqlite:///../data/drone_security.db"
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_TIMEOUT_SECONDS: float = 60.0
    EMBEDDING_MODEL: str = "all-minilm"
    QDRANT_COLLECTION: str = "activity_summaries"
    SECURITY_ALERTS_ENABLED: bool = False
    LOW_BATTERY_ALERT_PCT: float = 15.0
    RESTRICTED_ZONES: list[str] = []

    GEMINI_API_KEY: str
    GEMINI_MODEL: str = "gemini-2.5-flash"
    QUERY_TIMEZONE: str = "Asia/Kolkata"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
