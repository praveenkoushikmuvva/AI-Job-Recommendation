"""Resume parsing (PDF via PyMuPDF, DOCX via python-docx) and Groq profile extraction."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Candidate, UserPreference
from app.llm import ExternalAPIError, GroqClient
from app.logging_utils import get_logger, log_event
from app.schemas import CandidateStructuredProfile

RESUME_EXTRACTION_SYSTEM_PROMPT = """You are a strict, factual resume parser.
Extract structured candidate details ONLY from the provided resume text.

Rules:
1. NEVER invent, guess, or assume any skill, framework, degree, company, job title, project, certification, or location/role preference not explicitly stated in the resume.
2. If a field is not mentioned in the resume, set scalar fields to null and list fields to [].
3. Separate core programming languages & CS/technical skills into "skills", and libraries, frameworks, databases, cloud platforms, or dev tools into "frameworks_tools". Include technologies and methodologies explicitly mentioned inside Work Experience and Projects (not only the Skills section).
4. Set "experience_level" strictly to one of: "intern", "entry", "mid", "senior", "lead", "unknown":
   - "intern": current student (including expected/future graduation with academic projects or internships only) or seeking an internship
   - "entry": 0-2 years post-grad / new grad / junior roles
   - "mid": ~2-5 years professional experience
   - "senior": ~5+ years or Senior Engineer titles
   - "lead": Staff / Principal / Lead / Engineering Manager titles
   - "unknown": cannot be determined from the resume
5. Populate "preferred_roles" and "preferred_locations" ONLY if explicitly stated (e.g., objective/summary/preferences); otherwise return [].
6. Output valid JSON matching this exact schema:
{
  "full_name": string | null,
  "email": string | null,
  "summary": string | null,
  "skills": [string],
  "frameworks_tools": [string],
  "education": [{"degree": string|null, "field_of_study": string|null, "institution": string|null, "graduation_year": string|null, "gpa": string|null}],
  "experience": [{"title": string, "company": string|null, "duration": string|null, "description": string|null, "is_internship": boolean}],
  "projects": [{"name": string, "description": string|null, "technologies": [string]}],
  "certifications": [string],
  "experience_level": "intern" | "entry" | "mid" | "senior" | "lead" | "unknown",
  "preferred_roles": [string],
  "preferred_locations": [string]
}"""


class ResumeParseError(ValueError):
    """Raised when an uploaded resume file cannot be parsed or validated."""


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract clean plain text from a PDF resume using PyMuPDF."""
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:
        raise ResumeParseError(f"Failed to read PDF file: {exc}") from exc
    return _clean_extracted_text("\n".join(pages))


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract paragraphs and table content from a DOCX resume using python-docx."""
    try:
        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ResumeParseError(f"Failed to read DOCX file: {exc}") from exc

    parts: list[str] = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            parts.append(txt)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Preserve distinct cell contents without duplicating merged cells
                deduped = list(dict.fromkeys(row_cells))
                parts.append(" | ".join(deduped))

    return _clean_extracted_text("\n".join(parts))


def _clean_extracted_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def extract_resume_text(filename: str, file_bytes: bytes, max_bytes: int = 10 * 1024 * 1024) -> tuple[str, str]:
    """Validate resume upload and return (file_type, extracted_text)."""
    if not file_bytes:
        raise ResumeParseError("Uploaded file is empty.")
    if len(file_bytes) > max_bytes:
        raise ResumeParseError(f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.")

    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        text = extract_text_from_pdf(file_bytes)
        file_type = "pdf"
    elif ext == ".docx":
        text = extract_text_from_docx(file_bytes)
        file_type = "docx"
    else:
        raise ResumeParseError("Unsupported file format. Only .pdf and .docx resumes are supported.")

    if len(re.sub(r"\s+", "", text)) < 30:
        raise ResumeParseError("Could not extract sufficient readable text from the resume.")

    return file_type, text


def _dedupe_clean_list(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def _sanitize_profile_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize nulls/types returned by LLM before strict Pydantic validation."""
    sanitized = dict(raw)
    for list_key in ("skills", "frameworks_tools", "certifications", "preferred_roles", "preferred_locations"):
        sanitized[list_key] = _dedupe_clean_list(sanitized.get(list_key) or [])

    for obj_list_key in ("education", "experience", "projects"):
        val = sanitized.get(obj_list_key)
        sanitized[obj_list_key] = val if isinstance(val, list) else []

    for proj in sanitized["projects"]:
        if isinstance(proj, dict):
            proj["technologies"] = _dedupe_clean_list(proj.get("technologies") or [])

    for exp in sanitized["experience"]:
        if isinstance(exp, dict) and exp.get("is_internship") is None:
            exp["is_internship"] = "intern" in str(exp.get("title", "")).lower()

    if not sanitized.get("experience_level"):
        sanitized["experience_level"] = "unknown"

    return sanitized


def parse_resume_with_groq(resume_text: str, groq_client: GroqClient) -> CandidateStructuredProfile:
    """Use Groq LLM to extract a validated structured candidate profile."""
    messages = [
        {"role": "system", "content": RESUME_EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Extract the structured JSON profile strictly from the following resume text:\n\n"
                f"{resume_text[:14000]}"
            ),
        },
    ]
    raw_json = groq_client.chat_json(messages=messages, temperature=0.0, max_tokens=2500)
    cleaned = _sanitize_profile_payload(raw_json)
    try:
        return CandidateStructuredProfile.model_validate(cleaned)
    except ValidationError as exc:
        raise ResumeParseError(f"Extracted resume profile failed validation: {exc}") from exc


def build_candidate_embedding_text(profile: CandidateStructuredProfile) -> str:
    """Build deterministic text representation of candidate profile for embedding."""
    parts: list[str] = []
    if profile.summary:
        parts.append(f"Summary: {profile.summary}")
    parts.append(f"Experience Level: {profile.experience_level}")
    if profile.skills:
        parts.append(f"Skills: {', '.join(profile.skills)}")
    if profile.frameworks_tools:
        parts.append(f"Frameworks & Tools: {', '.join(profile.frameworks_tools)}")
    if profile.experience:
        exp_lines = [
            f"{e.title} at {e.company or 'Unknown'} ({e.duration or ''}): {e.description or ''}"
            for e in profile.experience
        ]
        parts.append("Experience: " + " | ".join(exp_lines))
    if profile.projects:
        proj_lines = [
            f"{p.name} ({', '.join(p.technologies)}): {p.description or ''}"
            for p in profile.projects
        ]
        parts.append("Projects: " + " | ".join(proj_lines))
    if profile.education:
        edu_lines = [
            f"{ed.degree or ''} {ed.field_of_study or ''} at {ed.institution or ''}".strip()
            for ed in profile.education
        ]
        parts.append("Education: " + " | ".join(edu_lines))
    if profile.preferred_roles:
        parts.append(f"Preferred Roles: {', '.join(profile.preferred_roles)}")
    if profile.preferred_locations:
        parts.append(f"Preferred Locations: {', '.join(profile.preferred_locations)}")
    return "\n".join(parts)


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def process_and_store_resume(
    session: Session,
    settings: Settings,
    filename: str,
    file_bytes: bytes,
    groq_client: GroqClient,
) -> tuple[Candidate, CandidateStructuredProfile]:
    """Parse resume file, extract structured profile via Groq, and persist to SQLite."""
    logger = get_logger("app.resume", settings.log_level)
    file_type, resume_text = extract_resume_text(
        filename=filename,
        file_bytes=file_bytes,
        max_bytes=settings.max_resume_bytes,
    )
    resume_hash = compute_sha256(resume_text)
    profile = parse_resume_with_groq(resume_text=resume_text, groq_client=groq_client)

    candidate = Candidate(
        name=profile.full_name,
        email=profile.email,
        resume_filename=Path(filename).name,
        resume_file_type=file_type,
        resume_text=resume_text,
        resume_hash=resume_hash,
        structured_profile_json=profile.model_dump_json(),
        skills_json=json.dumps(profile.skills),
        frameworks_tools_json=json.dumps(profile.frameworks_tools),
        experience_level=profile.experience_level,
    )
    session.add(candidate)
    session.flush()

    prefs = UserPreference(
        candidate_id=candidate.id,
        preferred_roles_json=json.dumps(profile.preferred_roles),
        preferred_locations_json=json.dumps(profile.preferred_locations),
        preferred_industries_json="[]",
        preferred_work_modes_json="[]",
        preferred_experience_levels_json=json.dumps(
            [profile.experience_level] if profile.experience_level != "unknown" else []
        ),
    )
    session.add(prefs)
    session.commit()
    session.refresh(candidate)

    log_event(
        logger,
        logging.INFO,
        "Stored candidate resume profile",
        candidate_id=candidate.id,
        file_type=file_type,
        skills_count=len(profile.skills),
        frameworks_count=len(profile.frameworks_tools),
        experience_level=profile.experience_level,
    )
    return candidate, profile
