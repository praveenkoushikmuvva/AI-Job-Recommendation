"""SQLite + SQLAlchemy ORM models and FTS5 keyword index setup."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    resume_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    resume_file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    resume_text: Mapped[str] = mapped_column(Text, nullable=False)
    resume_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    structured_profile_json: Mapped[str] = mapped_column(Text, nullable=False)
    skills_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    frameworks_tools_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    experience_level: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    embedding: Mapped["CandidateEmbedding | None"] = relationship(
        back_populates="candidate", uselist=False, cascade="all, delete-orphan"
    )
    preferences: Mapped["UserPreference | None"] = relationship(
        back_populates="candidate", uselist=False, cascade="all, delete-orphan"
    )
    feedback_items: Mapped[list["Feedback"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    messages: Mapped[list["ConversationMessage"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )


class CandidateEmbedding(Base):
    __tablename__ = "candidate_embeddings"

    candidate_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    candidate: Mapped["Candidate"] = relationship(back_populates="embedding")


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        UniqueConstraint("source", "external_id", name="uq_jobs_source_external_id"),
        Index("ix_jobs_active_work_exp", "is_active", "work_mode", "experience_level"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_id: Mapped[str] = mapped_column(String(512), nullable=False)
    dedup_key: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_board: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(300), nullable=False, index=True)
    company: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    location: Mapped[str] = mapped_column(String(255), nullable=False, default="Unspecified", index=True)
    work_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown", index=True)
    experience_level: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown", index=True)
    employment_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    required_skills_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    application_url: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    salary_info_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    embedding: Mapped["JobEmbedding | None"] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )
    feedback_items: Mapped[list["Feedback"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class JobEmbedding(Base):
    __tablename__ = "job_embeddings"

    job_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
    )
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    job: Mapped["Job"] = relationship(back_populates="embedding")


class UserPreference(Base):
    __tablename__ = "user_preferences"

    candidate_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True
    )
    preferred_roles_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    preferred_locations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    preferred_industries_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    preferred_work_modes_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    preferred_experience_levels_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    candidate: Mapped["Candidate"] = relationship(back_populates="preferences")


class Feedback(Base):
    __tablename__ = "feedback"
    __table_args__ = (
        Index("ix_feedback_candidate_job", "candidate_id", "job_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    job_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    action: Mapped[str] = mapped_column(String(32), nullable=False)  # interested | not_interested | saved
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    candidate: Mapped["Candidate"] = relationship(back_populates="feedback_items")
    job: Mapped["Job"] = relationship(back_populates="feedback_items")


class ConversationMessage(Base):
    __tablename__ = "conversation_history"
    __table_args__ = (
        Index("ix_conv_candidate_session_id", "candidate_id", "session_id", "id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False, index=True
    )
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default", index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)  # user | assistant | tool
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tool_calls_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    tool_call_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metadata_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    candidate: Mapped["Candidate"] = relationship(back_populates="messages")


class JobIndexingMetadata(Base):
    __tablename__ = "job_indexing_metadata"
    __table_args__ = (
        UniqueConstraint("source", "source_board", name="uq_job_indexing_source_board"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    source_board: Mapped[str] = mapped_column(String(128), nullable=False)
    last_refreshed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    fetched_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    deactivated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedded_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


def create_db_engine(database_path: Path) -> Engine:
    """Create a SQLite SQLAlchemy engine with foreign keys and WAL enabled."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.execute("PRAGMA journal_mode = WAL;")
        cursor.execute("PRAGMA busy_timeout = 5000;")
        cursor.close()

    return engine


def init_db(engine: Engine) -> sessionmaker[Session]:
    """Create relational tables and the SQLite FTS5 keyword index."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
                    job_id UNINDEXED,
                    title,
                    company,
                    location,
                    description,
                    required_skills,
                    tokenize='porter unicode61'
                );
                """
            )
        )
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def upsert_job_fts(session: Session, job_id: int, title: str, company: str, location: str, description: str, required_skills: list[str], is_active: bool) -> None:
    """Keep the FTS5 index row synchronized with the jobs table."""
    session.execute(text("DELETE FROM jobs_fts WHERE job_id = :job_id"), {"job_id": str(job_id)})
    if is_active:
        session.execute(
            text(
                """
                INSERT INTO jobs_fts(job_id, title, company, location, description, required_skills)
                VALUES (:job_id, :title, :company, :location, :description, :required_skills)
                """
            ),
            {
                "job_id": str(job_id),
                "title": title or "",
                "company": company or "",
                "location": location or "",
                "description": description or "",
                "required_skills": " ".join(required_skills),
            },
        )


def delete_job_fts(session: Session, job_id: int) -> None:
    """Remove a job from the FTS5 keyword index."""
    session.execute(text("DELETE FROM jobs_fts WHERE job_id = :job_id"), {"job_id": str(job_id)})


def get_db_dependency(session_factory: sessionmaker[Session]):
    """Yield a SQLAlchemy session for FastAPI endpoints."""

    def _get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    return _get_db
