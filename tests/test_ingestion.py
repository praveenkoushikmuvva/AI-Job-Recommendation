"""Unit tests for Himalayas, Greenhouse, Lever normalization, dedup, and dynamic refresh."""

from __future__ import annotations

import json
import httpx
from sqlalchemy import select, text

from app.db import Job, JobEmbedding, JobIndexingMetadata
from app.ingestion import (
    _normalize_greenhouse_item,
    _normalize_himalayas_item,
    _normalize_lever_item,
    import_manual_job,
    run_job_ingestion,
)
from app.retrieval import embed_jobs_if_changed
from app.schemas import ManualJobImportRequest
from tests.conftest import StubEmbeddingClient


def test_normalize_himalayas_greenhouse_lever_schemas():
    him_raw = {
        "guid": "https://himalayas.app/companies/acme/jobs/backend-intern-1",
        "title": "Backend Engineer Intern",
        "companyName": "Acme Cloud",
        "employmentType": "Internship",
        "seniority": ["Entry-level"],
        "locationRestrictions": ["United States"],
        "description": "<p>Build APIs with <b>Python</b>, FastAPI, and PostgreSQL.</p>",
        "pubDate": 1796000000,
        "expiryDate": 1900000000,
        "applicationLink": "https://himalayas.app/companies/acme/jobs/backend-intern-1?utm_source=api",
    }
    h_job = _normalize_himalayas_item(him_raw)
    assert h_job is not None
    assert h_job.source == "himalayas"
    assert h_job.work_mode == "remote"
    assert h_job.experience_level == "intern"
    assert "Python" in h_job.required_skills
    assert "FastAPI" in h_job.required_skills
    assert "PostgreSQL" in h_job.required_skills

    gh_raw = {
        "id": 98765,
        "title": "Software Engineer, Backend",
        "company_name": "ExampleCo",
        "location": {"name": "San Francisco, CA"},
        "absolute_url": "https://boards.greenhouse.io/exampleco/jobs/98765",
        "updated_at": "2026-11-20T10:00:00Z",
        "first_published": "2026-11-15T10:00:00Z",
        "content": "&lt;p&gt;We use Docker, Kubernetes, Go, and SQLite. 3 years of experience required.&lt;/p&gt;",
    }
    g_job = _normalize_greenhouse_item(gh_raw, "exampleco")
    assert g_job is not None
    assert g_job.source == "greenhouse"
    assert g_job.experience_level == "mid"
    assert "Go" in g_job.required_skills
    assert "Kubernetes" in g_job.required_skills
    assert "<p>" not in g_job.description

    lever_raw = {
        "id": "uuid-1234",
        "text": "Software Engineering Intern",
        "hostedUrl": "https://jobs.lever.co/examplelever/uuid-1234",
        "applyUrl": "https://jobs.lever.co/examplelever/uuid-1234/apply",
        "workplaceType": "hybrid",
        "createdAt": 1795000000000,
        "categories": {"commitment": "Internship", "location": "London", "department": "Engineering"},
        "openingPlain": "Join our student program.",
        "descriptionBodyPlain": "Work with Python and React.",
        "lists": [{"text": "Requirements", "content": "<ul><li>TypeScript</li><li>Git</li></ul>"}],
        "additionalPlain": "Great mentorship.",
    }
    l_job = _normalize_lever_item(lever_raw, "examplelever")
    assert l_job is not None
    assert l_job.source == "lever"
    assert l_job.work_mode == "hybrid"
    assert l_job.experience_level == "intern"
    assert "Python" in l_job.required_skills
    assert "TypeScript" in l_job.required_skills


def test_dynamic_refresh_dedup_selective_reembed_and_expiration(db_session, temp_settings):
    # Round 1: Greenhouse returns 2 jobs; Lever returns 1 job; Himalayas returns 1 job
    round_state = {"round": 1}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "himalayas.app/jobs/api/search" in url:
            return httpx.Response(200, json={"jobs": []})
        if "himalayas.app/jobs/api" in url:
            return httpx.Response(
                200,
                json={
                    "nextCursor": None,
                    "jobs": [
                        {
                            "guid": "him-1",
                            "title": "Python Backend Intern",
                            "companyName": "RemoteCorp",
                            "locationRestrictions": [],
                            "description": "<p>Python and FastAPI</p>",
                            "applicationLink": "https://himalayas.app/job/him-1",
                            "pubDate": 1796000000,
                            "expiryDate": 1950000000 if round_state["round"] == 1 else 1600000000,
                        }
                    ],
                },
            )
        if "greenhouse.io" in url:
            if round_state["round"] == 1:
                jobs = [
                    {
                        "id": 101,
                        "title": "Backend Engineer",
                        "company_name": "ExampleCo",
                        "location": {"name": "Remote"},
                        "absolute_url": "https://boards.greenhouse.io/exampleco/jobs/101",
                        "content": "<p>Python, FastAPI, Docker</p>",
                    },
                    {
                        "id": 102,
                        "title": "Frontend Engineer",
                        "company_name": "ExampleCo",
                        "location": {"name": "London"},
                        "absolute_url": "https://boards.greenhouse.io/exampleco/jobs/102",
                        "content": "<p>React, TypeScript</p>",
                    },
                ]
            else:
                # Job 101 description updated; job 102 removed from board!
                jobs = [
                    {
                        "id": 101,
                        "title": "Backend Engineer",
                        "company_name": "ExampleCo",
                        "location": {"name": "Remote"},
                        "absolute_url": "https://boards.greenhouse.io/exampleco/jobs/101",
                        "content": "<p>Python, FastAPI, Docker, Kubernetes</p>",
                    }
                ]
            return httpx.Response(200, json={"jobs": jobs})
        if "lever.co" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "lev-1",
                        "text": "Data Intern",
                        "applyUrl": "https://jobs.lever.co/examplelever/lev-1/apply",
                        "workplaceType": "onsite",
                        "categories": {"location": "New York", "commitment": "Internship"},
                        "descriptionBodyPlain": "SQL and Python",
                    }
                ],
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    res1 = run_job_ingestion(
        db_session, temp_settings, generate_embeddings=False, http_client=http_client
    )
    assert res1.total_created == 4

    stub_emb = StubEmbeddingClient()
    embedded_1 = embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)
    assert embedded_1 == 4

    # Re-running embed_jobs_if_changed without changes must embed 0 jobs
    embedded_noop = embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)
    assert embedded_noop == 0

    # Round 2 refresh: him-1 expired, gh 101 updated, gh 102 removed, lev-1 unchanged
    round_state["round"] = 2
    res2 = run_job_ingestion(
        db_session, temp_settings, generate_embeddings=False, http_client=http_client
    )
    assert res2.total_updated >= 1
    assert res2.total_deactivated == 2  # him-1 expired + gh 102 removed from full board

    # Only changed active job (gh 101) should be re-embedded
    embedded_2 = embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)
    assert embedded_2 == 1

    # FTS5 should only have 2 active jobs remaining (gh 101, lev-1)
    fts_count = db_session.execute(text("SELECT count(*) FROM jobs_fts")).scalar()
    assert fts_count == 2

    # Metadata timestamps tracked
    meta_rows = db_session.execute(select(JobIndexingMetadata)).scalars().all()
    assert len(meta_rows) == 3

    # Manual job import + deduplication test
    manual_req = ManualJobImportRequest(
        title="Backend Engineer",
        company="ExampleCo",
        description="Python, FastAPI, Docker, Kubernetes",
        location="Remote",
        application_url="https://boards.greenhouse.io/exampleco/jobs/101",
        generate_embedding=False,
    )
    dup_job, _ = import_manual_job(db_session, temp_settings, manual_req)
    assert dup_job.source == "greenhouse"  # Deduplicated to existing active job
