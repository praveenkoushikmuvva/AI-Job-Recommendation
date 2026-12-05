"""Shared pytest fixtures, sample PDF/DOCX builders, and deterministic test doubles."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pymupdf
import numpy as np
import pytest
from docx import Document

from app.config import Settings
from app.db import create_db_engine, init_db


def make_pdf_bytes(lines: list[str]) -> bytes:
    """Create a real in-memory PDF document using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    y = 50
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 18
    buf = doc.tobytes()
    doc.close()
    return buf


def make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Create a real in-memory DOCX document using python-docx."""
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def topic_embedding(text: str, dim: int = 32) -> list[float]:
    """Deterministic semantic vector helper for offline unit tests (never used in production app code)."""
    low = text.lower()
    vec = np.zeros(dim, dtype=np.float32)
    topics = [
        ("python", 0), ("fastapi", 1), ("sql", 2), ("sqlite", 3), ("postgresql", 4),
        ("docker", 5), ("kubernetes", 6), ("aws", 7), ("react", 8), ("typescript", 9),
        ("javascript", 10), ("machine learning", 11), ("pytorch", 12), ("llm", 13),
        ("rag", 14), ("intern", 15), ("backend", 16), ("frontend", 17), ("remote", 18),
        ("london", 19), ("java", 20), ("spring", 21), ("go", 22), ("data", 23),
    ]
    for kw, idx in topics:
        if kw in low:
            vec[idx] += 1.0
    # Add stable low-magnitude hash projection for tie-breaking
    digest = hashlib.sha256(low.encode("utf-8")).digest()
    for i in range(24, dim):
        vec[i] = (digest[i] / 255.0) * 0.15
    norm = float(np.linalg.norm(vec))
    return (vec / norm if norm > 0 else vec).tolist()


class StubEmbeddingClient:
    """Offline embedding test double returning topic-consistent unit vectors."""

    def __init__(self, dim: int = 32):
        self.dim = dim
        self.calls = 0

    def embed_text(self, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
        self.calls += 1
        return topic_embedding(text, self.dim)

    def embed_batch(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", batch_size: int = 50) -> list[list[float]]:
        self.calls += 1
        return [topic_embedding(t, self.dim) for t in texts]

    def close(self) -> None:
        pass


class StubGroqClient:
    """Offline Groq test double supporting JSON extraction, RAG, and multi-turn tool calling."""

    def __init__(self, script_fn=None):
        self.api_key = "test-stub-key"
        self.model = "stub-groq-model"
        self.script_fn = script_fn
        self.calls: list[dict[str, Any]] = []

    def chat_json(self, messages: list[dict[str, Any]], **_kwargs) -> dict[str, Any]:
        self.calls.append({"type": "json", "messages": messages})
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]

        if "resume parser" in sys_msg.lower():
            return {
                "full_name": "Aarav Mehta",
                "email": "aarav@example.edu",
                "summary": "CS undergraduate seeking backend engineering internships.",
                "skills": ["Python", "SQL", "JavaScript"],
                "frameworks_tools": ["FastAPI", "SQLite", "Docker", "Git"],
                "education": [
                    {
                        "degree": "B.Tech",
                        "field_of_study": "Computer Science",
                        "institution": "NIT Trichy",
                        "graduation_year": "2027",
                        "gpa": "8.9/10",
                    }
                ],
                "experience": [
                    {
                        "title": "Software Engineering Intern",
                        "company": "FinServe Labs",
                        "duration": "May 2026 - Jul 2026",
                        "description": "Built REST APIs using FastAPI and SQLite.",
                        "is_internship": True,
                    }
                ],
                "projects": [
                    {
                        "name": "Semantic Job Matcher",
                        "description": "Implemented FTS5 and cosine similarity search.",
                        "technologies": ["Python", "FastAPI", "SQLite"],
                    }
                ],
                "certifications": ["AWS Cloud Practitioner"],
                "experience_level": "intern",
                "preferred_roles": ["Backend Software Engineer Intern"],
                "preferred_locations": ["Remote", "Bengaluru"],
            }

        if "explicit candidate job preferences" in sys_msg.lower():
            return {
                "preferred_roles": [],
                "preferred_locations": [],
                "preferred_industries": [],
                "preferred_work_modes": [],
                "preferred_experience_levels": [],
            }

        # RAG explanation stub
        return {
            "summary": "Candidate aligns strongly via Python, FastAPI, and SQLite experience at FinServe Labs. Missing Kubernetes.",
            "resume_evidence": [
                "Software Engineering Intern at FinServe Labs: Built REST APIs using FastAPI and SQLite.",
                "Project Semantic Job Matcher using Python, FastAPI, SQLite.",
            ],
            "missing_skills": ["Kubernetes"],
        }

    def chat_completion(self, messages: list[dict[str, Any]], tools=None, tool_choice="auto", **_kwargs) -> dict[str, Any]:
        self.calls.append({"type": "chat", "messages": messages, "tools": tools})
        if self.script_fn:
            return self.script_fn(messages, tools, tool_choice)
        return {"role": "assistant", "content": "Here are your matching jobs."}

    def close(self) -> None:
        pass


@pytest.fixture
def temp_settings(tmp_path: Path) -> Settings:
    boards_cfg = tmp_path / "job_boards.json"
    boards_cfg.write_text(
        json.dumps(
            {
                "himalayas": {"enabled": True, "browse_limit": 5, "browse_pages": 1, "search_queries": ["python"], "search_pages": 1},
                "greenhouse_boards": ["exampleco"],
                "lever_sites": ["examplelever"],
                "max_jobs_per_board": 10,
            }
        ),
        encoding="utf-8",
    )
    return Settings(
        groq_api_key="test-key",
        groq_model="stub-model",
        gemini_api_key="test-key",
        gemini_embedding_model="gemini-embedding-001",
        himalayas_api_key="",
        database_path=tmp_path / "test_jobs.db",
        job_boards_config_path=boards_cfg,
        log_level="WARNING",
        request_timeout_seconds=10.0,
        max_retries=0,
    )


@pytest.fixture
def db_session(temp_settings: Settings):
    engine = create_db_engine(temp_settings.database_path)
    SessionLocal = init_db(engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()
