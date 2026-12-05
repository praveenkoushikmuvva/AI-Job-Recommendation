"""Pydantic schemas for validation, domain models, and API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ExperienceLevel = Literal["intern", "entry", "mid", "senior", "lead", "unknown"]
WorkMode = Literal["remote", "hybrid", "onsite", "unknown"]
FeedbackAction = Literal["interested", "not_interested", "saved"]
SearchMode = Literal["hybrid", "semantic", "keyword"]


# ---------------------------------------------------------------------------
# Candidate & Resume Schemas
# ---------------------------------------------------------------------------


class EducationItem(BaseModel):
    degree: str | None = None
    field_of_study: str | None = None
    institution: str | None = None
    graduation_year: str | None = None
    gpa: str | None = None


class ExperienceItem(BaseModel):
    title: str
    company: str | None = None
    duration: str | None = None
    description: str | None = None
    is_internship: bool = False


class ProjectItem(BaseModel):
    name: str
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)


class CandidateStructuredProfile(BaseModel):
    full_name: str | None = None
    email: str | None = None
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    frameworks_tools: list[str] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    experience_level: ExperienceLevel = "unknown"
    preferred_roles: list[str] = Field(default_factory=list)
    preferred_locations: list[str] = Field(default_factory=list)

    @field_validator("experience_level", mode="before")
    @classmethod
    def _normalize_experience_level(cls, v: Any) -> str:
        if not v:
            return "unknown"
        val = str(v).strip().lower()
        mapping = {
            "internship": "intern",
            "intern": "intern",
            "student": "intern",
            "entry": "entry",
            "entry-level": "entry",
            "entry_level": "entry",
            "junior": "entry",
            "new grad": "entry",
            "associate": "entry",
            "mid": "mid",
            "mid-level": "mid",
            "mid_level": "mid",
            "intermediate": "mid",
            "senior": "senior",
            "sr": "senior",
            "lead": "lead",
            "staff": "lead",
            "principal": "lead",
            "manager": "lead",
        }
        return mapping.get(val, "unknown")


class ResumeUploadResponse(BaseModel):
    candidate_id: int
    filename: str
    file_type: str
    profile: CandidateStructuredProfile
    embedding_generated: bool
    embedding_error: str | None = None
    created_at: datetime


class CandidateDetailResponse(BaseModel):
    candidate_id: int
    name: str | None = None
    email: str | None = None
    resume_filename: str
    resume_file_type: str
    experience_level: ExperienceLevel
    profile: CandidateStructuredProfile
    has_embedding: bool
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Job & Ingestion Schemas
# ---------------------------------------------------------------------------


class NormalizedJob(BaseModel):
    external_id: str
    dedup_key: str
    source: str
    source_board: str
    title: str
    company: str
    location: str = "Unspecified"
    work_mode: WorkMode = "unknown"
    experience_level: ExperienceLevel = "unknown"
    employment_type: str | None = None
    description: str
    required_skills: list[str] = Field(default_factory=list)
    application_url: str = ""
    salary_info: dict[str, Any] | None = None
    posted_at: datetime | None = None
    source_updated_at: datetime | None = None
    expires_at: datetime | None = None
    content_hash: str
    is_active: bool = True


class JobIngestRequest(BaseModel):
    sources: list[Literal["himalayas", "greenhouse", "lever"]] = Field(
        default_factory=lambda: ["himalayas", "greenhouse", "lever"]
    )
    max_jobs_per_board: int | None = Field(default=None, ge=1, le=500)
    generate_embeddings: bool = True


class JobRefreshRequest(BaseModel):
    sources: list[Literal["himalayas", "greenhouse", "lever"]] = Field(
        default_factory=lambda: ["himalayas", "greenhouse", "lever"]
    )
    max_jobs_per_board: int | None = Field(default=None, ge=1, le=500)
    generate_embeddings: bool = True


class SourceIngestionStats(BaseModel):
    source: str
    source_board: str
    status: str
    fetched: int = 0
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    duplicates_skipped: int = 0
    deactivated: int = 0
    embedded: int = 0
    error: str | None = None


class JobIngestResponse(BaseModel):
    total_fetched: int
    total_created: int
    total_updated: int
    total_deactivated: int
    total_embedded: int
    source_results: list[SourceIngestionStats]


class ManualJobImportRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=300)
    company: str = Field(..., min_length=1, max_length=200)
    description: str = Field(..., min_length=20)
    location: str = Field(default="Unspecified", max_length=255)
    work_mode: WorkMode | None = None
    experience_level: ExperienceLevel | None = None
    employment_type: str | None = None
    application_url: str = Field(default="", max_length=1024)
    required_skills: list[str] | None = None
    external_id: str | None = None
    generate_embedding: bool = True


class JobDetailResponse(BaseModel):
    id: int
    external_id: str
    source: str
    source_board: str
    title: str
    company: str
    location: str
    work_mode: WorkMode
    experience_level: ExperienceLevel
    employment_type: str | None = None
    description: str
    required_skills: list[str]
    application_url: str
    salary_info: dict[str, Any] | None = None
    posted_at: datetime | None = None
    source_updated_at: datetime | None = None
    expires_at: datetime | None = None
    is_active: bool
    has_embedding: bool
    last_seen_at: datetime
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Search, Ranking & RAG Schemas
# ---------------------------------------------------------------------------


class JobSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: SearchMode = "hybrid"
    location: str | None = None
    work_mode: WorkMode | None = None
    experience_level: ExperienceLevel | None = None
    limit: int = Field(default=10, ge=1, le=50)
    semantic_weight: float = Field(default=0.65, ge=0.0, le=1.0)


class JobSearchItem(BaseModel):
    job_id: int
    title: str
    company: str
    location: str
    work_mode: WorkMode
    experience_level: ExperienceLevel
    application_url: str
    required_skills: list[str]
    hybrid_score: float
    semantic_score: float
    keyword_score: float
    snippet: str


class JobSearchResponse(BaseModel):
    query: str
    mode: SearchMode
    total_results: int
    results: list[JobSearchItem]


class RankingWeights(BaseModel):
    skill_match: float = Field(default=0.40, ge=0.0, le=1.0)
    semantic_similarity: float = Field(default=0.20, ge=0.0, le=1.0)
    experience_compatibility: float = Field(default=0.15, ge=0.0, le=1.0)
    location_work_preference: float = Field(default=0.10, ge=0.0, le=1.0)
    role_preference: float = Field(default=0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_positive_sum(self) -> "RankingWeights":
        total = (
            self.skill_match
            + self.semantic_similarity
            + self.experience_compatibility
            + self.location_work_preference
            + self.role_preference
        )
        if total <= 0:
            raise ValueError("Ranking weights must sum to a positive value.")
        return self

    def normalized(self) -> "RankingWeights":
        total = (
            self.skill_match
            + self.semantic_similarity
            + self.experience_compatibility
            + self.location_work_preference
            + self.role_preference
        )
        return RankingWeights(
            skill_match=self.skill_match / total,
            semantic_similarity=self.semantic_similarity / total,
            experience_compatibility=self.experience_compatibility / total,
            location_work_preference=self.location_work_preference / total,
            role_preference=self.role_preference / total,
        )


class RecommendationRequest(BaseModel):
    candidate_id: int = Field(..., ge=1)
    top_k: int = Field(default=10, ge=1, le=50)
    location: str | None = None
    work_mode: WorkMode | None = None
    experience_level: ExperienceLevel | None = None
    weights: RankingWeights = Field(default_factory=RankingWeights)
    include_rag_explanations: bool = True
    rag_top_n: int = Field(default=5, ge=1, le=15)
    exclude_not_interested: bool = True


class RAGExplanation(BaseModel):
    summary: str
    resume_evidence: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    grounded: bool = True
    generated_by: str = "groq"


class RankedJobRecommendation(BaseModel):
    job_id: int
    title: str
    company: str
    location: str
    work_mode: WorkMode
    experience_level: ExperienceLevel
    source: str
    application_url: str
    overall_score: float = Field(..., description="Compatibility score out of 100 (not a hiring probability).")
    matched_skills: list[str]
    missing_required_skills: list[str]
    semantic_similarity: float
    experience_compatibility: float
    location_compatibility: float
    role_compatibility: float
    feedback_adjustment: float
    user_feedback: FeedbackAction | None = None
    score_breakdown: dict[str, float]
    explanation: str
    rag_explanation: RAGExplanation | None = None


class RecommendationResponse(BaseModel):
    candidate_id: int
    weights_used: RankingWeights
    total_candidates_evaluated: int
    recommendations: list[RankedJobRecommendation]


# ---------------------------------------------------------------------------
# Feedback, Preferences, Agent & Health Schemas
# ---------------------------------------------------------------------------


class FeedbackRequest(BaseModel):
    candidate_id: int = Field(..., ge=1)
    job_id: int = Field(..., ge=1)
    action: FeedbackAction
    notes: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    feedback_id: int
    candidate_id: int
    job_id: int
    action: FeedbackAction
    notes: str | None = None
    created_at: datetime


class UserPreferencesResponse(BaseModel):
    candidate_id: int
    preferred_roles: list[str]
    preferred_locations: list[str]
    preferred_industries: list[str]
    preferred_work_modes: list[str]
    preferred_experience_levels: list[str]
    feedback_summary: dict[str, int]
    updated_at: datetime


class AgentChatRequest(BaseModel):
    candidate_id: int = Field(..., ge=1)
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=128)


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    success: bool


class AgentChatResponse(BaseModel):
    candidate_id: int
    session_id: str
    reply: str
    tools_called: list[ToolCallTrace] = Field(default_factory=list)
    referenced_job_ids: list[int] = Field(default_factory=list)
    updated_preferences: dict[str, list[str]] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    database_ok: bool
    fts5_ok: bool
    candidates_count: int
    active_jobs_count: int
    job_embeddings_count: int
    groq_configured: bool
    gemini_configured: bool
    groq_model: str
    embedding_model: str
