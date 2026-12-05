"""Genuine Retrieval-Augmented Generation (RAG) for grounded match explanations."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.config import Settings
from app.db import Candidate, Job
from app.llm import ExternalAPIError, GroqClient
from app.logging_utils import get_logger, log_event
from app.schemas import CandidateStructuredProfile, RAGExplanation, RankedJobRecommendation

RAG_SYSTEM_PROMPT = """You are an evidence-grounded career matching explainer.
Given retrieved candidate resume evidence, structured profile facts, job description excerpts, and computed compatibility metrics:
1. Explain clearly why this job aligns (or partially aligns) with the candidate's background.
2. Cite ONLY concrete resume evidence (projects, internships, work experience, education, or skills) present in the retrieved context.
3. Explicitly identify missing required skills from the retrieved list.
4. NEVER invent candidate experience, companies, durations, metrics, or skills not present in the retrieved context.
5. NEVER claim or imply that the compatibility score is a hiring probability or guarantee of getting hired.

Return valid JSON with this exact schema:
{
  "summary": string,
  "resume_evidence": [string],
  "missing_skills": [string]
}"""


def retrieve_relevant_resume_snippets(
    candidate: Candidate,
    profile: CandidateStructuredProfile,
    matched_skills: list[str],
    job_title: str,
    max_snippets: int = 8,
) -> list[str]:
    """Retrieve grounded lines/entries from stored candidate resume text and profile."""
    keywords = {s.lower() for s in matched_skills}
    keywords.update(re.findall(r"[a-z0-9+#.]{3,}", job_title.lower()))

    snippets: list[str] = []
    for line in candidate.resume_text.splitlines():
        clean = line.strip()
        if len(clean) < 12:
            continue
        low = clean.lower()
        if any(k in low for k in keywords):
            if clean not in snippets:
                snippets.append(clean[:260])
        if len(snippets) >= max_snippets:
            break

    # Supplement with structured projects/experience lines from DB if keyword scan was sparse
    if len(snippets) < 3:
        for exp in profile.experience[:3]:
            entry = f"Experience: {exp.title} at {exp.company or 'Unknown'} ({exp.duration or 'unspecified'}): {exp.description or ''}".strip()
            if entry not in snippets:
                snippets.append(entry[:260])
        for proj in profile.projects[:3]:
            entry = f"Project: {proj.name} [{', '.join(proj.technologies)}]: {proj.description or ''}".strip()
            if entry not in snippets:
                snippets.append(entry[:260])

    return snippets[:max_snippets]


def verify_groundedness(
    explanation_text: str,
    resume_evidence: list[str],
    retrieved_context_text: str,
) -> bool:
    """Verify generated RAG evidence lines stay grounded in retrieved context and avoid prohibited claims."""
    combined = f"{explanation_text} {' '.join(resume_evidence)}".lower()
    if "hiring probability" in combined or "chance of being hired" in combined:
        return False
    ctx_l = retrieved_context_text.lower()
    for ev in resume_evidence:
        tokens = [t for t in re.findall(r"[a-z0-9+#.]{4,}", ev.lower()) if t not in {"candidate", "resume", "project", "experience", "skills"}]
        if tokens and not any(t in ctx_l for t in tokens):
            return False
    return True


def generate_rag_explanation(
    candidate: Candidate,
    profile: CandidateStructuredProfile,
    job: Job,
    ranking: RankedJobRecommendation,
    settings: Settings,
    groq_client: GroqClient | None = None,
) -> RAGExplanation:
    """Retrieve candidate & job evidence from SQLite and synthesize a grounded explanation via Groq."""
    logger = get_logger("app.rag", settings.log_level)
    snippets = retrieve_relevant_resume_snippets(
        candidate=candidate,
        profile=profile,
        matched_skills=ranking.matched_skills,
        job_title=job.title,
    )

    retrieved_context = (
        f"CANDIDATE PROFILE:\n"
        f"- Experience Level: {profile.experience_level}\n"
        f"- Skills: {', '.join(profile.skills)}\n"
        f"- Frameworks/Tools: {', '.join(profile.frameworks_tools)}\n"
        f"- Education: {'; '.join(f'{e.degree or ''} {e.field_of_study or ''} ({e.institution or ''})'.strip() for e in profile.education)}\n"
        f"- Retrieved Resume Evidence Snippets:\n"
        + "\n".join(f"  * {s}" for s in snippets)
        + "\n\n"
        f"JOB POSTING:\n"
        f"- Title: {job.title}\n"
        f"- Company: {job.company}\n"
        f"- Location: {job.location} ({job.work_mode})\n"
        f"- Experience Level: {job.experience_level}\n"
        f"- Description Excerpt:\n{job.description[:2200]}\n\n"
        f"COMPUTED COMPATIBILITY METRICS (not hiring probability):\n"
        f"- Overall Compatibility Score: {ranking.overall_score}/100\n"
        f"- Matched Skills: {', '.join(ranking.matched_skills) or 'None'}\n"
        f"- Missing Required Skills: {', '.join(ranking.missing_required_skills) or 'None'}\n"
        f"- Semantic Similarity: {ranking.semantic_similarity:.2f}\n"
        f"- Experience Compatibility: {ranking.experience_compatibility:.2f}\n"
        f"- Location Compatibility: {ranking.location_compatibility:.2f}"
    )

    owns_client = groq_client is None
    client = groq_client or GroqClient(settings)
    try:
        raw: dict[str, Any] = client.chat_json(
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": retrieved_context},
            ],
            temperature=0.0,
            max_tokens=1500,
        )
        summary = str(raw.get("summary") or "").strip()
        evidence = [str(x).strip() for x in (raw.get("resume_evidence") or []) if str(x).strip()]
        if not summary:
            raise ExternalAPIError("Groq", "Empty RAG summary")
        grounded = verify_groundedness(summary, evidence, retrieved_context)
        return RAGExplanation(
            summary=summary,
            resume_evidence=evidence or snippets[:3],
            matched_skills=ranking.matched_skills,
            missing_skills=ranking.missing_required_skills,
            grounded=grounded,
            generated_by=f"groq:{settings.groq_model}",
        )
    except Exception as exc:
        log_event(logger, logging.WARNING, "RAG Groq generation failed; using deterministic retrieved evidence", error=str(exc))
        fallback_summary = (
            f"Your profile aligns with {job.title} at {job.company} (compatibility score {ranking.overall_score}/100) "
            f"through matched skills ({', '.join(ranking.matched_skills) or 'general software alignment'}). "
            f"Missing skills to build: {', '.join(ranking.missing_required_skills) or 'none identified'}."
        )
        return RAGExplanation(
            summary=fallback_summary,
            resume_evidence=snippets[:3],
            matched_skills=ranking.matched_skills,
            missing_skills=ranking.missing_required_skills,
            grounded=True,
            generated_by="deterministic_fallback",
        )
    finally:
        if owns_client:
            client.close()
