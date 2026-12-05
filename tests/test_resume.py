"""Unit tests for PDF/DOCX resume parsing, validation, and SQLite persistence."""

from __future__ import annotations

import pytest

from app.db import Candidate, UserPreference
from app.resume import ResumeParseError, extract_resume_text, process_and_store_resume
from tests.conftest import StubGroqClient, make_docx_bytes, make_pdf_bytes


def test_extract_pdf_text():
    pdf_bytes = make_pdf_bytes([
        "Aarav Mehta - aarav@example.edu",
        "Skills: Python, FastAPI, SQLite, Docker",
        "Experience: Software Engineering Intern at FinServe Labs",
    ])
    file_type, text = extract_resume_text("resume.pdf", pdf_bytes)
    assert file_type == "pdf"
    assert "Aarav Mehta" in text
    assert "FastAPI" in text


def test_extract_docx_text_including_tables():
    docx_bytes = make_docx_bytes(
        paragraphs=["Priya Sharma", "Backend Developer seeking remote internships"],
        table_rows=[["Languages", "Python, Go, SQL"], ["Tools", "FastAPI, PostgreSQL, Git"]],
    )
    file_type, text = extract_resume_text("cv.docx", docx_bytes)
    assert file_type == "docx"
    assert "Priya Sharma" in text
    assert "Python, Go, SQL" in text
    assert "FastAPI, PostgreSQL, Git" in text


def test_reject_invalid_resume_inputs():
    with pytest.raises(ResumeParseError, match="Unsupported file format"):
        extract_resume_text("resume.txt", b"Plain text resume content that is long enough")

    with pytest.raises(ResumeParseError, match="empty"):
        extract_resume_text("resume.pdf", b"")

    with pytest.raises(ResumeParseError, match="sufficient readable text"):
        extract_resume_text("tiny.pdf", make_pdf_bytes(["Hi"]))


def test_process_and_store_resume_persists_profile_and_preferences(db_session, temp_settings):
    pdf_bytes = make_pdf_bytes([
        "Aarav Mehta | aarav@example.edu",
        "B.Tech Computer Science, NIT Trichy (2027)",
        "Skills: Python, FastAPI, SQLite, Docker, JavaScript",
        "Intern at FinServe Labs",
    ])
    candidate, profile = process_and_store_resume(
        session=db_session,
        settings=temp_settings,
        filename="aarav_resume.pdf",
        file_bytes=pdf_bytes,
        groq_client=StubGroqClient(),
    )
    assert candidate.id >= 1
    assert profile.experience_level == "intern"
    assert "Python" in profile.skills

    stored_cand = db_session.get(Candidate, candidate.id)
    assert stored_cand is not None
    assert stored_cand.resume_file_type == "pdf"

    prefs = db_session.get(UserPreference, candidate.id)
    assert prefs is not None
    assert "Remote" in prefs.preferred_locations_json
