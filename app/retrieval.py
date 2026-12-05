"""Embeddings generation (Gemini gemini-embedding-001), NumPy cosine similarity, FTS5 keyword & hybrid retrieval."""

from __future__ import annotations

import json
import logging
import re
from typing import Sequence

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Candidate, CandidateEmbedding, Job, JobEmbedding, utc_now
from app.llm import ExternalAPIError, GeminiEmbeddingClient
from app.logging_utils import get_logger, log_event
from app.resume import build_candidate_embedding_text
from app.schemas import CandidateStructuredProfile, JobSearchItem, JobSearchRequest, JobSearchResponse

_LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "us": ("united states", "usa", "u.s."),
    "usa": ("united states", "us", "u.s."),
    "united states": ("us", "usa", "u.s."),
    "uk": ("united kingdom", "britain", "england", "london"),
    "united kingdom": ("uk", "britain", "london"),
    "nyc": ("new york", "ny"),
    "new york": ("nyc", "ny"),
    "sf": ("san francisco", "bay area"),
    "san francisco": ("sf", "bay area"),
    "bangalore": ("bengaluru", "blr"),
    "bengaluru": ("bangalore", "blr"),
}


def vector_to_blob(vec: Sequence[float]) -> bytes:
    """Serialize float vector into float32 bytes for SQLite BLOB storage."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 BLOB into a 1D NumPy array."""
    return np.frombuffer(blob, dtype=np.float32)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D NumPy vectors."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0 or vec_a.shape != vec_b.shape:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def build_job_embedding_text(job: Job) -> str:
    """Build deterministic text representation of a job posting for embedding."""
    try:
        skills = json.loads(job.required_skills_json or "[]")
    except json.JSONDecodeError:
        skills = []
    parts = [
        f"Title: {job.title}",
        f"Company: {job.company}",
        f"Location: {job.location}",
        f"Work Mode: {job.work_mode}",
        f"Experience Level: {job.experience_level}",
    ]
    if job.employment_type:
        parts.append(f"Employment Type: {job.employment_type}")
    if skills:
        parts.append(f"Skills: {', '.join(skills)}")
    parts.append(f"Description: {job.description[:1800]}")
    return "\n".join(parts)


def embed_candidate_if_changed(
    session: Session,
    settings: Settings,
    candidate: Candidate,
    embedding_client: GeminiEmbeddingClient | None = None,
) -> tuple[CandidateEmbedding, bool]:
    """Generate and store candidate embedding only if absent or underlying profile changed."""
    existing = session.execute(
        select(CandidateEmbedding).where(CandidateEmbedding.candidate_id == candidate.id)
    ).scalar_one_or_none()
    if (
        existing is not None
        and existing.content_hash == candidate.resume_hash
        and existing.model_name == settings.gemini_embedding_model
    ):
        return existing, False

    profile = CandidateStructuredProfile.model_validate_json(candidate.structured_profile_json)
    emb_text = build_candidate_embedding_text(profile) or candidate.resume_text[:6000]

    owns_client = embedding_client is None
    client = embedding_client or GeminiEmbeddingClient(settings)
    try:
        vec = client.embed_text(emb_text, task_type="RETRIEVAL_QUERY")
    finally:
        if owns_client:
            client.close()

    blob = vector_to_blob(vec)
    now = utc_now()
    if existing is None:
        existing = CandidateEmbedding(
            candidate_id=candidate.id,
            model_name=settings.gemini_embedding_model,
            content_hash=candidate.resume_hash,
            dimensions=len(vec),
            embedding_blob=blob,
            updated_at=now,
        )
        session.add(existing)
    else:
        existing.model_name = settings.gemini_embedding_model
        existing.content_hash = candidate.resume_hash
        existing.dimensions = len(vec)
        existing.embedding_blob = blob
        existing.updated_at = now

    session.commit()
    session.refresh(existing)
    return existing, True


def embed_jobs_if_changed(
    session: Session,
    settings: Settings,
    only_jobs: list[Job] | None = None,
    embedding_client: GeminiEmbeddingClient | None = None,
) -> int:
    """Embed active jobs whose content_hash or model changed since last embedding."""
    logger = get_logger("app.retrieval", settings.log_level)
    target_jobs = (
        only_jobs
        if only_jobs is not None
        else session.execute(select(Job).where(Job.is_active == True)).scalars().all()  # noqa: E712
    )
    if not target_jobs:
        return 0

    existing_map = {
        je.job_id: je
        for je in session.execute(
            select(JobEmbedding).where(JobEmbedding.job_id.in_([j.id for j in target_jobs]))
        ).scalars().all()
    }

    to_embed: list[Job] = []
    for job in target_jobs:
        if not job.is_active:
            continue
        je = existing_map.get(job.id)
        if je is None or je.content_hash != job.content_hash or je.model_name != settings.gemini_embedding_model:
            to_embed.append(job)

    if not to_embed:
        return 0

    owns_client = embedding_client is None
    client = embedding_client or GeminiEmbeddingClient(settings)
    embedded_total = 0
    chunk_size = 20

    try:
        for start in range(0, len(to_embed), chunk_size):
            job_chunk = to_embed[start : start + chunk_size]
            texts = [build_job_embedding_text(job) for job in job_chunk]
            vectors = client.embed_batch(texts, task_type="RETRIEVAL_DOCUMENT", batch_size=chunk_size)
            now = utc_now()
            for job, vec in zip(job_chunk, vectors):
                blob = vector_to_blob(vec)
                je = existing_map.get(job.id)
                if je is None:
                    session.add(
                        JobEmbedding(
                            job_id=job.id,
                            model_name=settings.gemini_embedding_model,
                            content_hash=job.content_hash,
                            dimensions=len(vec),
                            embedding_blob=blob,
                            updated_at=now,
                        )
                    )
                else:
                    je.model_name = settings.gemini_embedding_model
                    je.content_hash = job.content_hash
                    je.dimensions = len(vec)
                    je.embedding_blob = blob
                    je.updated_at = now
            session.commit()
            embedded_total += len(job_chunk)
    finally:
        if owns_client:
            client.close()

    log_event(logger, logging.INFO, "Generated job embeddings", count=embedded_total)
    return embedded_total


def location_matches(job_location: str, job_work_mode: str, filter_location: str | None) -> bool:
    """Check whether a job location matches a user location filter with common aliases."""
    if not filter_location or not filter_location.strip():
        return True
    needle = filter_location.strip().lower()
    hay = (job_location or "").lower()
    if needle == "remote":
        return job_work_mode == "remote" or "remote" in hay
    if needle in hay:
        return True
    for alias in _LOCATION_ALIASES.get(needle, ()):
        if alias in hay:
            return True
    # Worldwide remote roles are compatible with country-specific searches if marked Worldwide
    if job_work_mode == "remote" and "worldwide" in hay:
        return True
    return False


def matches_job_filters(
    job: Job,
    location: str | None = None,
    work_mode: str | None = None,
    experience_level: str | None = None,
) -> bool:
    """Evaluate location, work_mode, and experience_level filters on a Job row."""
    if not job.is_active:
        return False
    if work_mode and job.work_mode != work_mode:
        return False
    if experience_level and job.experience_level != experience_level:
        return False
    if location and not location_matches(job.location, job.work_mode, location):
        return False
    return True


def _build_safe_fts_query(query: str) -> str:
    """Convert raw user query into a safe SQLite FTS5 OR expression."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query or "")
    if not tokens:
        return ""
    quoted = [f'"{tok}"' for tok in tokens[:16]]
    return " OR ".join(quoted)


def keyword_search_jobs(
    session: Session,
    query: str,
    location: str | None = None,
    work_mode: str | None = None,
    experience_level: str | None = None,
    limit: int = 50,
) -> dict[int, float]:
    """Query SQLite FTS5 using weighted BM25 and return {job_id: normalized_score [0,1]}."""
    fts_query = _build_safe_fts_query(query)
    if not fts_query:
        return {}

    sql = text(
        """
        SELECT j.id, bm25(jobs_fts, 4.0, 2.0, 1.5, 1.0, 3.0) AS rank_score
        FROM jobs_fts
        JOIN jobs j ON j.id = CAST(jobs_fts.job_id AS INTEGER)
        WHERE jobs_fts MATCH :q
          AND j.is_active = 1
        ORDER BY rank_score ASC
        LIMIT :fetch_limit
        """
    )
    rows = session.execute(sql, {"q": fts_query, "fetch_limit": max(limit * 4, 100)}).fetchall()
    if not rows:
        return {}

    raw_scores: dict[int, float] = {}
    job_ids = [int(r[0]) for r in rows]
    jobs_by_id = {
        j.id: j
        for j in session.execute(select(Job).where(Job.id.in_(job_ids))).scalars().all()
    }

    for row in rows:
        jid = int(row[0])
        bm25_val = float(row[1])
        job = jobs_by_id.get(jid)
        if not job or not matches_job_filters(job, location, work_mode, experience_level):
            continue
        # BM25 in FTS5 is negative (more negative = stronger match)
        pos_score = max(0.0, -bm25_val)
        raw_scores[jid] = pos_score

    if not raw_scores:
        return {}

    max_raw = max(raw_scores.values())
    if max_raw <= 0:
        return {jid: 0.5 for jid in raw_scores}
    return {jid: round(val / max_raw, 6) for jid, val in raw_scores.items()}


def semantic_search_jobs(
    session: Session,
    settings: Settings,
    query: str | None = None,
    query_vector: np.ndarray | None = None,
    location: str | None = None,
    work_mode: str | None = None,
    experience_level: str | None = None,
    embedding_client: GeminiEmbeddingClient | None = None,
) -> dict[int, float]:
    """Compute NumPy cosine similarity across filtered active jobs."""
    if query_vector is None:
        if not query or not query.strip():
            return {}
        owns_client = embedding_client is None
        client = embedding_client or GeminiEmbeddingClient(settings)
        try:
            vec = client.embed_text(query, task_type="RETRIEVAL_QUERY")
        finally:
            if owns_client:
                client.close()
        query_vector = np.asarray(vec, dtype=np.float32)

    q_norm = float(np.linalg.norm(query_vector))
    if q_norm == 0.0:
        return {}
    q_unit = query_vector / q_norm

    rows = session.execute(
        select(Job, JobEmbedding)
        .join(JobEmbedding, Job.id == JobEmbedding.job_id)
        .where(Job.is_active == True)  # noqa: E712
    ).all()

    filtered_ids: list[int] = []
    vectors: list[np.ndarray] = []
    for job, je in rows:
        if not matches_job_filters(job, location, work_mode, experience_level):
            continue
        vec = blob_to_vector(je.embedding_blob)
        if vec.shape == q_unit.shape:
            filtered_ids.append(job.id)
            vectors.append(vec)

    if not filtered_ids:
        return {}

    matrix = np.vstack(vectors)
    norms = np.linalg.norm(matrix, axis=1)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    sims = (matrix @ q_unit) / safe_norms

    return {
        jid: round(max(0.0, min(1.0, float(sim))), 6)
        for jid, sim in zip(filtered_ids, sims)
    }


def search_jobs(
    session: Session,
    settings: Settings,
    request: JobSearchRequest,
    embedding_client: GeminiEmbeddingClient | None = None,
) -> JobSearchResponse:
    """Execute semantic, keyword (FTS5), or hybrid retrieval with metadata filters."""
    logger = get_logger("app.retrieval", settings.log_level)

    kw_scores: dict[int, float] = {}
    sem_scores: dict[int, float] = {}

    if request.mode in ("keyword", "hybrid"):
        kw_scores = keyword_search_jobs(
            session,
            query=request.query,
            location=request.location,
            work_mode=request.work_mode,
            experience_level=request.experience_level,
            limit=max(request.limit * 3, 30),
        )

    if request.mode in ("semantic", "hybrid"):
        try:
            sem_scores = semantic_search_jobs(
                session,
                settings=settings,
                query=request.query,
                location=request.location,
                work_mode=request.work_mode,
                experience_level=request.experience_level,
                embedding_client=embedding_client,
            )
        except ExternalAPIError as exc:
            if request.mode == "semantic":
                raise
            log_event(
                logger,
                logging.WARNING,
                "Semantic search unavailable during hybrid search; falling back to keyword search",
                error=str(exc),
            )

    all_ids = set(kw_scores) | set(sem_scores)
    if not all_ids:
        return JobSearchResponse(query=request.query, mode=request.mode, total_results=0, results=[])

    jobs_by_id = {
        j.id: j
        for j in session.execute(select(Job).where(Job.id.in_(all_ids))).scalars().all()
    }

    scored: list[tuple[float, JobSearchItem]] = []
    for jid in all_ids:
        job = jobs_by_id.get(jid)
        if job is None:
            continue
        sem = sem_scores.get(jid, 0.0)
        kw = kw_scores.get(jid, 0.0)
        if request.mode == "semantic":
            final = sem
        elif request.mode == "keyword":
            final = kw
        else:
            if sem_scores and kw_scores:
                final = request.semantic_weight * sem + (1.0 - request.semantic_weight) * kw
            elif sem_scores:
                final = sem
            else:
                final = kw

        try:
            skills = json.loads(job.required_skills_json or "[]")
        except json.JSONDecodeError:
            skills = []
        snippet = " ".join(job.description.split())[:280]
        item = JobSearchItem(
            job_id=job.id,
            title=job.title,
            company=job.company,
            location=job.location,
            work_mode=job.work_mode,  # type: ignore[arg-type]
            experience_level=job.experience_level,  # type: ignore[arg-type]
            application_url=job.application_url,
            required_skills=skills,
            hybrid_score=round(final, 4),
            semantic_score=round(sem, 4),
            keyword_score=round(kw, 4),
            snippet=snippet,
        )
        scored.append((final, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_items = [item for _, item in scored[: request.limit]]
    return JobSearchResponse(
        query=request.query,
        mode=request.mode,
        total_results=len(scored),
        results=top_items,
    )
