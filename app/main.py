"""FastAPI application entrypoint exposing all job-matching and agent endpoints."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Generator

from fastapi import Body, Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from app.agent import get_candidate_preferences_response, run_agent_chat
from app.config import Settings, load_settings
from app.db import (
    Candidate,
    CandidateEmbedding,
    Feedback,
    Job,
    JobEmbedding,
    create_db_engine,
    init_db,
)
from app.ingestion import import_manual_job, run_job_ingestion
from app.llm import ExternalAPIError, GeminiEmbeddingClient, GroqClient
from app.logging_utils import get_logger, log_event
from app.ranking import rank_jobs_for_candidate
from app.resume import ResumeParseError, process_and_store_resume
from app.retrieval import embed_candidate_if_changed, search_jobs
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    CandidateDetailResponse,
    CandidateStructuredProfile,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    JobDetailResponse,
    JobIngestRequest,
    JobIngestResponse,
    JobRefreshRequest,
    JobSearchRequest,
    JobSearchResponse,
    ManualJobImportRequest,
    RecommendationRequest,
    RecommendationResponse,
    ResumeUploadResponse,
    UserPreferencesResponse,
)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Application factory enabling clean configuration for runtime and pytest."""
    settings = settings_override or load_settings()
    logger = get_logger("app.main", settings.log_level)
    engine = create_db_engine(settings.database_path)
    session_factory: sessionmaker[Session] = init_db(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.engine = engine
        app.state.session_factory = session_factory
        log_event(
            logger,
            logging.INFO,
            "Initialized Job Matching System",
            groq_model=settings.groq_model,
            embedding_model=settings.gemini_embedding_model,
        )
        yield
        engine.dispose()

    app = FastAPI(
        title="AI-Powered Job Matching & Recommendation System",
        description=(
            "End-to-end job matching engine combining resume extraction, real job ingestion, "
            "Gemini embeddings, SQLite FTS5 hybrid retrieval, explainable ranking, RAG, and "
            "conversational Groq tool-calling."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory

    static_dir = Path(__file__).resolve().parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", include_in_schema=False)
        def serve_frontend() -> FileResponse:
            return FileResponse(static_dir / "index.html")

    def get_db() -> Generator[Session, None, None]:
        db = app.state.session_factory()
        try:
            yield db
        finally:
            db.close()

    def get_settings() -> Settings:
        return app.state.settings

    def get_groq_client(cfg: Settings = Depends(get_settings)) -> Generator[GroqClient, None, None]:
        client = GroqClient(cfg)
        try:
            yield client
        finally:
            client.close()

    def get_embedding_client(cfg: Settings = Depends(get_settings)) -> Generator[GeminiEmbeddingClient, None, None]:
        client = GeminiEmbeddingClient(cfg)
        try:
            yield client
        finally:
            client.close()

    @app.exception_handler(ExternalAPIError)
    async def external_api_error_handler(_request: Request, exc: ExternalAPIError) -> JSONResponse:
        log_event(logger, logging.ERROR, "External API failure", provider=exc.provider, error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": str(exc), "provider": exc.provider},
        )

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
    def health_check(db: Session = Depends(get_db), cfg: Settings = Depends(get_settings)) -> HealthResponse:
        db_ok = False
        fts5_ok = False
        try:
            db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False
        try:
            db.execute(text("SELECT count(*) FROM jobs_fts"))
            fts5_ok = True
        except Exception:
            fts5_ok = False

        cand_count = db.execute(select(func.count(Candidate.id))).scalar() or 0
        jobs_count = db.execute(select(func.count(Job.id)).where(Job.is_active == True)).scalar() or 0  # noqa: E712
        emb_count = db.execute(select(func.count(JobEmbedding.job_id))).scalar() or 0

        return HealthResponse(
            status="ok" if (db_ok and fts5_ok) else "degraded",
            database_ok=db_ok,
            fts5_ok=fts5_ok,
            candidates_count=int(cand_count),
            active_jobs_count=int(jobs_count),
            job_embeddings_count=int(emb_count),
            groq_configured=bool(cfg.groq_api_key),
            gemini_configured=bool(cfg.gemini_api_key),
            groq_model=cfg.groq_model,
            embedding_model=cfg.gemini_embedding_model,
        )

    @app.post("/api/v1/resume/upload", response_model=ResumeUploadResponse, status_code=status.HTTP_201_CREATED, tags=["Candidates"])
    async def upload_resume(
        file: UploadFile = File(...),
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
        groq: GroqClient = Depends(get_groq_client),
        emb_client: GeminiEmbeddingClient = Depends(get_embedding_client),
    ) -> ResumeUploadResponse:
        file_bytes = await file.read()
        try:
            candidate, profile = process_and_store_resume(
                session=db,
                settings=cfg,
                filename=file.filename or "resume",
                file_bytes=file_bytes,
                groq_client=groq,
            )
        except ResumeParseError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        embedding_generated = False
        embedding_error: str | None = None
        try:
            embed_candidate_if_changed(db, cfg, candidate, embedding_client=emb_client)
            embedding_generated = True
        except ExternalAPIError as exc:
            embedding_error = str(exc)
            log_event(logger, logging.WARNING, "Candidate embedding failed after upload", candidate_id=candidate.id, error=str(exc))

        return ResumeUploadResponse(
            candidate_id=candidate.id,
            filename=candidate.resume_filename,
            file_type=candidate.resume_file_type,
            profile=profile,
            embedding_generated=embedding_generated,
            embedding_error=embedding_error,
            created_at=candidate.created_at,
        )

    @app.get("/api/v1/candidates/{candidate_id}", response_model=CandidateDetailResponse, tags=["Candidates"])
    def get_candidate(candidate_id: int, db: Session = Depends(get_db)) -> CandidateDetailResponse:
        candidate = db.get(Candidate, candidate_id)
        if candidate is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Candidate {candidate_id} not found.")
        profile = CandidateStructuredProfile.model_validate_json(candidate.structured_profile_json)
        has_emb = db.get(CandidateEmbedding, candidate.id) is not None
        return CandidateDetailResponse(
            candidate_id=candidate.id,
            name=candidate.name,
            email=candidate.email,
            resume_filename=candidate.resume_filename,
            resume_file_type=candidate.resume_file_type,
            experience_level=candidate.experience_level,  # type: ignore[arg-type]
            profile=profile,
            has_embedding=has_emb,
            created_at=candidate.created_at,
            updated_at=candidate.updated_at,
        )

    @app.post("/api/v1/jobs/ingest", response_model=JobIngestResponse, tags=["Jobs"])
    def ingest_jobs(
        payload: JobIngestRequest | None = Body(default=None),
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
    ) -> JobIngestResponse:
        req = payload or JobIngestRequest()
        return run_job_ingestion(
            session=db,
            settings=cfg,
            sources=req.sources,
            max_jobs_per_board=req.max_jobs_per_board,
            generate_embeddings=req.generate_embeddings,
        )

    @app.post("/api/v1/jobs/refresh", response_model=JobIngestResponse, tags=["Jobs"])
    def refresh_jobs(
        payload: JobRefreshRequest | None = Body(default=None),
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
    ) -> JobIngestResponse:
        req = payload or JobRefreshRequest()
        return run_job_ingestion(
            session=db,
            settings=cfg,
            sources=req.sources,
            max_jobs_per_board=req.max_jobs_per_board,
            generate_embeddings=req.generate_embeddings,
        )

    @app.post("/api/v1/jobs/import", response_model=JobDetailResponse, status_code=status.HTTP_201_CREATED, tags=["Jobs"])
    def import_job(
        payload: ManualJobImportRequest,
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
    ) -> JobDetailResponse:
        job, _ = import_manual_job(session=db, settings=cfg, payload=payload)
        return _job_to_detail_response(db, job)

    @app.post("/api/v1/jobs/search", response_model=JobSearchResponse, tags=["Jobs"])
    def search_jobs_endpoint(
        payload: JobSearchRequest,
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
        emb_client: GeminiEmbeddingClient = Depends(get_embedding_client),
    ) -> JobSearchResponse:
        return search_jobs(session=db, settings=cfg, request=payload, embedding_client=emb_client)

    @app.get("/api/v1/jobs/{job_id}", response_model=JobDetailResponse, tags=["Jobs"])
    def get_job(job_id: int, db: Session = Depends(get_db)) -> JobDetailResponse:
        job = db.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {job_id} not found.")
        return _job_to_detail_response(db, job)

    @app.post("/api/v1/recommendations", response_model=RecommendationResponse, tags=["Recommendations"])
    def recommend_jobs(
        payload: RecommendationRequest,
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
        emb_client: GeminiEmbeddingClient = Depends(get_embedding_client),
        groq: GroqClient = Depends(get_groq_client),
    ) -> RecommendationResponse:
        try:
            return rank_jobs_for_candidate(
                session=db,
                settings=cfg,
                request=payload,
                embedding_client=emb_client,
                groq_client=groq,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/v1/agent/chat", response_model=AgentChatResponse, tags=["Agent"])
    def agent_chat(
        payload: AgentChatRequest,
        db: Session = Depends(get_db),
        cfg: Settings = Depends(get_settings),
        groq: GroqClient = Depends(get_groq_client),
    ) -> AgentChatResponse:
        try:
            return run_agent_chat(session=db, settings=cfg, request=payload, groq_client=groq)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/v1/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED, tags=["Personalisation"])
    def submit_feedback(payload: FeedbackRequest, db: Session = Depends(get_db)) -> FeedbackResponse:
        if db.get(Candidate, payload.candidate_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Candidate {payload.candidate_id} not found.")
        if db.get(Job, payload.job_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job {payload.job_id} not found.")

        fb = Feedback(
            candidate_id=payload.candidate_id,
            job_id=payload.job_id,
            action=payload.action,
            notes=payload.notes,
        )
        db.add(fb)
        db.commit()
        db.refresh(fb)
        return FeedbackResponse(
            feedback_id=fb.id,
            candidate_id=fb.candidate_id,
            job_id=fb.job_id,
            action=fb.action,  # type: ignore[arg-type]
            notes=fb.notes,
            created_at=fb.created_at,
        )

    @app.get("/api/v1/preferences/{candidate_id}", response_model=UserPreferencesResponse, tags=["Personalisation"])
    def get_preferences(candidate_id: int, db: Session = Depends(get_db)) -> UserPreferencesResponse:
        try:
            return get_candidate_preferences_response(db, candidate_id)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return app


def _job_to_detail_response(db: Session, job: Job) -> JobDetailResponse:
    try:
        skills = json.loads(job.required_skills_json or "[]")
    except json.JSONDecodeError:
        skills = []
    try:
        salary = json.loads(job.salary_info_json) if job.salary_info_json else None
    except json.JSONDecodeError:
        salary = None
    has_emb = db.get(JobEmbedding, job.id) is not None
    return JobDetailResponse(
        id=job.id,
        external_id=job.external_id,
        source=job.source,
        source_board=job.source_board,
        title=job.title,
        company=job.company,
        location=job.location,
        work_mode=job.work_mode,  # type: ignore[arg-type]
        experience_level=job.experience_level,  # type: ignore[arg-type]
        employment_type=job.employment_type,
        description=job.description,
        required_skills=skills,
        application_url=job.application_url,
        salary_info=salary,
        posted_at=job.posted_at,
        source_updated_at=job.source_updated_at,
        expires_at=job.expires_at,
        is_active=job.is_active,
        has_embedding=has_emb,
        last_seen_at=job.last_seen_at,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


app = create_app()
