"""Application configuration loaded from environment variables and config files."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class JobBoardsConfig:
    himalayas_enabled: bool = True
    himalayas_browse_limit: int = 20
    himalayas_browse_pages: int = 1
    himalayas_search_queries: list[str] = field(default_factory=lambda: ["software engineer", "python", "intern"])
    himalayas_search_pages: int = 1
    greenhouse_boards: list[str] = field(default_factory=lambda: ["discord", "figma"])
    lever_sites: list[str] = field(default_factory=lambda: ["spotify", "palantir"])
    max_jobs_per_board: int | None = 40


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    gemini_api_key: str
    gemini_embedding_model: str
    himalayas_api_key: str
    database_path: Path
    job_boards_config_path: Path
    log_level: str
    request_timeout_seconds: float = 30.0
    max_retries: int = 2
    max_resume_bytes: int = 10 * 1024 * 1024
    max_tool_iterations: int = 5

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.database_path}"


def load_settings() -> Settings:
    """Load runtime settings from environment variables without mutating .env."""
    load_dotenv(BASE_DIR / ".env", override=False)

    db_raw = os.getenv("DATABASE_PATH", "data/job_system.db")
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = BASE_DIR / db_path

    boards_raw = os.getenv("JOB_BOARDS_CONFIG", "config/job_boards.json")
    boards_path = Path(boards_raw)
    if not boards_path.is_absolute():
        boards_path = BASE_DIR / boards_path

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile",
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001",
        himalayas_api_key=os.getenv("HIMALAYAS_API_KEY", "").strip(),
        database_path=db_path,
        job_boards_config_path=boards_path,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )


def load_job_boards_config(path: Path | None = None) -> JobBoardsConfig:
    """Read Greenhouse/Lever board identifiers and Himalayas config from JSON."""
    cfg_path = path or load_settings().job_boards_config_path
    if not cfg_path.exists():
        return JobBoardsConfig()

    data: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    him = data.get("himalayas", {})
    return JobBoardsConfig(
        himalayas_enabled=bool(him.get("enabled", True)),
        himalayas_browse_limit=int(him.get("browse_limit", 20)),
        himalayas_browse_pages=int(him.get("browse_pages", 1)),
        himalayas_search_queries=list(him.get("search_queries", ["software engineer"])),
        himalayas_search_pages=int(him.get("search_pages", 1)),
        greenhouse_boards=[str(b).strip() for b in data.get("greenhouse_boards", []) if str(b).strip()],
        lever_sites=[str(s).strip() for s in data.get("lever_sites", []) if str(s).strip()],
        max_jobs_per_board=data.get("max_jobs_per_board", 40),
    )
