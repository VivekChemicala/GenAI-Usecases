"""Configuration and runtime diagnostics for InsightForge."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PACKAGE_ROOT / "data" / "sales_data.csv"


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_temperature: float = 0.2
    data_path: Path = DEFAULT_DATA_PATH

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key and self.openai_api_key.strip())

    def provider_status(self) -> dict[str, str]:
        return {
            "llm_mode": f"OpenAI ({self.openai_model})" if self.has_openai_key else "Local Statistical Fallback (no OPENAI_API_KEY)",
            "embeddings_mode": f"OpenAI FAISS ({self.openai_embedding_model})" if self.has_openai_key else "Local TF-IDF Index",
            "eval_mode": "LangChain QAEvalChain (OpenAI)" if self.has_openai_key else "Local Keyword/Numeric Heuristic",
            "data_path": str(self.data_path),
        }


def load_settings(env_path: Path | None = None) -> Settings:
    """Load InsightForge settings from environment variables / optional .env file."""
    if env_path is not None:
        load_dotenv(env_path, override=False)
    else:
        default_env = PACKAGE_ROOT / ".env"
        if default_env.exists():
            load_dotenv(default_env, override=False)

    raw_data_path = os.getenv("INSIGHTFORGE_DATA_PATH", "").strip()
    if raw_data_path:
        p = Path(raw_data_path)
        data_path = p if p.is_absolute() else (PACKAGE_ROOT / p)
    else:
        data_path = DEFAULT_DATA_PATH

    try:
        temp = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
    except ValueError:
        temp = 0.2

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        openai_temperature=temp,
        data_path=data_path,
    )
