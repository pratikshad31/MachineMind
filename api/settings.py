
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from machinemind.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://machinemind:CHANGE_ME@localhost:5432/machinemind"
    api_key: SecretStr | None = None
    max_upload_mb: int = 5
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    auto_create_tables: bool = False
    max_pending_investigations: int = 10
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    llm_timeout_s: float = 180.0
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
