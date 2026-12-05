"""End-to-end FastAPI integration tests covering all 12 API endpoints and /docs."""

from __future__ import annotations

import json
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import StubEmbeddingClient, StubGroqClient, make_docx_bytes


def test_all_api_endpoints_integration(temp_settings, monkeypatch):
    # Patch external client classes inside app.main for offline deterministic FastAPI TestClient coverage
    monkeypatch.setattr("app.main.GroqClient", lambda cfg: StubGroqClient())
    monkeypatch.setattr("app.main.GeminiEmbeddingClient", lambda cfg: StubEmbeddingClient())
    monkeypatch.setattr("app.retrieval.GeminiEmbeddingClient", lambda cfg: StubEmbeddingClient())

    app = create_app(settings_override=temp_settings)
    with TestClient(app) as client:
        # 1. Frontend root, static assets, Swagger docs & health
        assert client.get("/").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/docs").status_code == 200
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["fts5_ok"] is True

        # 2. Upload DOCX resume
        docx_bytes = make_docx_bytes(
            ["Aarav Mehta - aarav@example.edu", "Python FastAPI SQLite Developer Intern"],
            [["Skills", "Python, FastAPI, SQLite, Docker"]],
        )
        up = client.post(
            "/api/v1/resume/upload",
            files={"file": ("aarav.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert up.status_code == 201
        cand_id = up.json()["candidate_id"]
        assert up.json()["embedding_generated"] is True

        # 3. Get candidate
        cand_resp = client.get(f"/api/v1/candidates/{cand_id}")
        assert cand_resp.status_code == 200
        assert cand_resp.json()["has_embedding"] is True

        # 4. Manual job import
        j_imp = client.post(
            "/api/v1/jobs/import",
            json={
                "title": "Backend Engineering Intern",
                "company": "StripeTest",
                "description": "Use Python, FastAPI, SQLite, and Docker for API services.",
                "location": "Remote",
                "work_mode": "remote",
                "experience_level": "intern",
                "application_url": "https://example.com/apply/1",
                "generate_embedding": True,
            },
        )
        assert j_imp.status_code == 201
        job_id = j_imp.json()["id"]

        # 5. Get job details
        j_get = client.get(f"/api/v1/jobs/{job_id}")
        assert j_get.status_code == 200
        assert j_get.json()["company"] == "StripeTest"

        # 6. Search jobs (keyword & hybrid)
        s_resp = client.post(
            "/api/v1/jobs/search",
            json={"query": "Python FastAPI intern", "mode": "hybrid", "work_mode": "remote"},
        )
        assert s_resp.status_code == 200
        assert s_resp.json()["total_results"] >= 1

        # 7. Recommendations with RAG
        rec_resp = client.post(
            "/api/v1/recommendations",
            json={"candidate_id": cand_id, "top_k": 5, "include_rag_explanations": True},
        )
        assert rec_resp.status_code == 200
        recs = rec_resp.json()["recommendations"]
        assert len(recs) == 1
        assert recs[0]["rag_explanation"]["grounded"] is True

        # 8. Feedback
        fb_resp = client.post(
            "/api/v1/feedback",
            json={"candidate_id": cand_id, "job_id": job_id, "action": "saved", "notes": "Great fit"},
        )
        assert fb_resp.status_code == 201
        assert fb_resp.json()["action"] == "saved"

        # 9. Agent chat
        chat_resp = client.post(
            "/api/v1/agent/chat",
            json={"candidate_id": cand_id, "session_id": "test", "message": "I prefer remote AI roles."},
        )
        assert chat_resp.status_code == 200
        assert "AI" in chat_resp.json()["updated_preferences"].get("preferred_industries", [])

        # 10. Preferences
        pref_resp = client.get(f"/api/v1/preferences/{cand_id}")
        assert pref_resp.status_code == 200
        assert pref_resp.json()["feedback_summary"]["saved"] == 1
        assert "remote" in pref_resp.json()["preferred_work_modes"]

        # 11 & 12. Ingest & Refresh endpoints with mocked httpx transport
        import httpx
        from app.ingestion import run_job_ingestion

        def _fake_transport(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if "greenhouse" in u:
                return httpx.Response(200, json={"jobs": [{"id": 777, "title": "API Intern", "company_name": "GHCo", "location": {"name": "Remote"}, "absolute_url": "https://boards.greenhouse.io/x/jobs/777", "content": "<p>Python</p>"}]})
            return httpx.Response(200, json=[])

        monkeypatch.setattr(
            "app.main.run_job_ingestion",
            lambda **kw: run_job_ingestion(**kw, http_client=httpx.Client(transport=httpx.MockTransport(_fake_transport))),
        )
        ing = client.post("/api/v1/jobs/ingest", json={"sources": ["greenhouse"], "generate_embeddings": True})
        assert ing.status_code == 200
        assert ing.json()["total_created"] == 1

        ref = client.post("/api/v1/jobs/refresh", json={"sources": ["greenhouse"], "generate_embeddings": True})
        assert ref.status_code == 200
        assert ref.json()["total_fetched"] == 1
