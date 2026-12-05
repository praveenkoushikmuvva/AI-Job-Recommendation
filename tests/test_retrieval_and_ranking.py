"""Unit tests for FTS5 keyword search, NumPy cosine semantic search, ranking, and feedback personalisation."""

from __future__ import annotations

from app.db import Feedback
from app.ingestion import import_manual_job
from app.ranking import rank_jobs_for_candidate
from app.resume import process_and_store_resume
from app.retrieval import embed_candidate_if_changed, embed_jobs_if_changed, search_jobs
from app.schemas import JobSearchRequest, ManualJobImportRequest, RankingWeights, RecommendationRequest
from tests.conftest import StubEmbeddingClient, StubGroqClient, make_pdf_bytes


def _seed_candidate_and_jobs(db_session, temp_settings):
    pdf_bytes = make_pdf_bytes([
        "Aarav Mehta - aarav@example.edu",
        "Skills: Python, FastAPI, SQLite, Docker, SQL",
        "Experience: Software Engineering Intern at FinServe Labs",
    ])
    cand, _ = process_and_store_resume(
        db_session, temp_settings, "aarav.pdf", pdf_bytes, StubGroqClient()
    )
    stub_emb = StubEmbeddingClient()
    embed_candidate_if_changed(db_session, temp_settings, cand, embedding_client=stub_emb)

    jobs_payloads = [
        ManualJobImportRequest(
            title="Backend Software Engineer Intern",
            company="CloudPay",
            description="Build REST APIs in Python and FastAPI backed by SQLite and Docker. Remote internship.",
            location="Remote - Worldwide",
            work_mode="remote",
            experience_level="intern",
            application_url="https://example.com/1",
            generate_embedding=False,
        ),
        ManualJobImportRequest(
            title="Senior C++ Systems Architect",
            company="LowLatency Corp",
            description="Design trading systems in C++ and Rust with 8 years of experience onsite in Tokyo.",
            location="Tokyo, Japan",
            work_mode="onsite",
            experience_level="lead",
            application_url="https://example.com/2",
            generate_embedding=False,
        ),
        ManualJobImportRequest(
            title="Python Backend Developer Intern",
            company="DataForge",
            description="Develop Python microservices with FastAPI, PostgreSQL, Docker, and Kubernetes.",
            location="Bengaluru, India",
            work_mode="hybrid",
            experience_level="intern",
            application_url="https://example.com/3",
            generate_embedding=False,
        ),
    ]
    created_jobs = [import_manual_job(db_session, temp_settings, req)[0] for req in jobs_payloads]
    embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)
    return cand, created_jobs, stub_emb


def test_fts5_semantic_and_hybrid_search_with_filters(db_session, temp_settings):
    _, _, stub_emb = _seed_candidate_and_jobs(db_session, temp_settings)

    # Keyword search with C++ special symbols must not raise FTS5 syntax errors
    cpp_res = search_jobs(
        db_session,
        temp_settings,
        JobSearchRequest(query="C++ Rust systems", mode="keyword"),
        embedding_client=stub_emb,
    )
    assert cpp_res.total_results >= 1
    assert cpp_res.results[0].company == "LowLatency Corp"

    # Hybrid search filtered by remote + intern
    hyb_res = search_jobs(
        db_session,
        temp_settings,
        JobSearchRequest(query="Python FastAPI backend", mode="hybrid", work_mode="remote", experience_level="intern"),
        embedding_client=stub_emb,
    )
    assert hyb_res.total_results == 1
    assert hyb_res.results[0].company == "CloudPay"
    assert hyb_res.results[0].semantic_score > 0
    assert hyb_res.results[0].keyword_score > 0


def test_ranking_weights_explainability_and_feedback_personalisation(db_session, temp_settings):
    cand, jobs, stub_emb = _seed_candidate_and_jobs(db_session, temp_settings)
    groq_stub = StubGroqClient()

    rec_resp = rank_jobs_for_candidate(
        db_session,
        temp_settings,
        RecommendationRequest(
            candidate_id=cand.id,
            top_k=5,
            weights=RankingWeights(),
            include_rag_explanations=True,
            rag_top_n=2,
        ),
        embedding_client=stub_emb,
        groq_client=groq_stub,
    )
    assert len(rec_resp.recommendations) == 3
    top = rec_resp.recommendations[0]
    assert top.company == "CloudPay"
    assert 0 <= top.overall_score <= 100
    assert "Python" in top.matched_skills
    assert "hiring probability" not in top.explanation.lower()
    assert top.rag_explanation is not None
    assert top.rag_explanation.grounded is True

    # Job 3 (DataForge) should report Kubernetes / PostgreSQL in missing_required_skills
    df_rec = next(r for r in rec_resp.recommendations if r.company == "DataForge")
    assert "Kubernetes" in df_rec.missing_required_skills

    # Submit negative feedback on top job (CloudPay) and positive feedback on DataForge
    db_session.add(Feedback(candidate_id=cand.id, job_id=jobs[0].id, action="not_interested"))
    db_session.add(Feedback(candidate_id=cand.id, job_id=jobs[2].id, action="interested"))
    db_session.commit()

    updated_recs = rank_jobs_for_candidate(
        db_session,
        temp_settings,
        RecommendationRequest(
            candidate_id=cand.id,
            top_k=5,
            include_rag_explanations=False,
            exclude_not_interested=True,
        ),
        embedding_client=stub_emb,
        groq_client=groq_stub,
    )
    assert all(r.job_id != jobs[0].id for r in updated_recs.recommendations)
    assert updated_recs.recommendations[0].company == "DataForge"
    assert updated_recs.recommendations[0].feedback_adjustment > 0


def test_eligibility_boilerplate_location_and_dedup(db_session, temp_settings):
    """Verify PhD gating, boilerplate skill isolation, project skill evidence, location realism, and dedup."""
    import json
    from app.db import Candidate, UserPreference
    from app.schemas import CandidateStructuredProfile

    profile = CandidateStructuredProfile(
        full_name="Test Student",
        skills=["Python", "GenAI", "RAG Pipelines", "PostgreSQL"],
        frameworks_tools=["PyTorch", "LangChain", "ChromaDB"],
        education=[
            {
                "degree": "B.Tech & M.Tech",
                "field_of_study": "Mechanical Engineering",
                "institution": "Indian Institute of Technology Bhubaneswar",
                "graduation_year": "2028",
            }
        ],
        experience=[
            {
                "title": "Data Science Intern",
                "company": "Dobbe AI",
                "description": "Used PostgreSQL and YOLO-Seg for medical imaging pipelines.",
                "is_internship": True,
            }
        ],
        projects=[
            {
                "name": "AI Video Assistant",
                "description": "Implemented RAG with ChromaDB, LangChain, and Mistral LLM.",
                "technologies": ["LangChain", "ChromaDB", "Mistral LLM"],
            },
            {
                "name": "Multi-Agent Research System",
                "description": "Multi-agent workflow with LangChain.",
                "technologies": ["LangChain"],
            },
        ],
        experience_level="intern",
    )
    cand = Candidate(
        name="Test Student",
        resume_filename="test.pdf",
        resume_file_type="pdf",
        resume_text="Python PostgreSQL LangChain ChromaDB RAG IIT Bhubaneswar",
        resume_hash="hash_test_5",
        structured_profile_json=profile.model_dump_json(),
        skills_json=json.dumps(profile.skills),
        frameworks_tools_json=json.dumps(profile.frameworks_tools),
        experience_level="intern",
    )
    db_session.add(cand)
    db_session.flush()
    db_session.add(UserPreference(candidate_id=cand.id))
    db_session.commit()

    stub_emb = StubEmbeddingClient()
    embed_candidate_if_changed(db_session, temp_settings, cand, embedding_client=stub_emb)

    # 1. Matching AI Intern (requires Python, SQL, LLM; bonus Agentic AI)
    j_ai, _ = import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="AI Engineering Intern",
            company="AutoAI",
            description=(
                "Internship Requirements\n- B.S., M.S., or Ph.D. student\n"
                "Technical Qualifications\n- Python\n- Strong SQL and data skills\n- Experience with LLMs\n"
                "Bonus Qualifications\n- Agentic AI workflows"
            ),
            location="Foster City, CA",
            work_mode="hybrid",
            experience_level="intern",
            application_url="https://jobs.autoai.example.org/1",
            generate_embedding=False,
        ),
    )
    # 2. PhD-only duplicate jobs across 2 cities
    import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="Research Scientist Intern - PhD, ML (London)",
            company="StreamCo",
            description="Who You Are\n- You are pursuing a PhD in Computer Science.\n- Machine Learning and LLM.",
            location="London",
            work_mode="hybrid",
            experience_level="intern",
            application_url="https://jobs.streamco.example.org/london",
            generate_embedding=False,
        ),
    )
    import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="Research Scientist Intern - PhD, ML (New York City)",
            company="StreamCo",
            description="Who You Are\n- You are pursuing a PhD in Computer Science.\n- Machine Learning and LLM.",
            location="New York, NY",
            work_mode="hybrid",
            experience_level="intern",
            application_url="https://jobs.streamco.example.org/nyc",
            generate_embedding=False,
        ),
    )
    # 3. Specialized Mechanical role with ML mentioned ONLY in company boilerplate intro
    j_mech, _ = import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="Body Structures Engineer",
            company="AutoAI",
            description=(
                "About Us\nCollaborate with engineers in areas such as machine learning and computer vision.\n"
                "Qualifications\n- GD&T, DFMEA, APQP, DFSS required."
            ),
            location="Foster City, CA",
            work_mode="onsite",
            experience_level="mid",
            application_url="https://jobs.autoai.example.org/2",
            generate_embedding=False,
        ),
    )
    # 4. India-based AI Intern for location comparison
    j_india, _ = import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="GenAI Intern",
            company="BharatAI",
            description="Technical Qualifications\n- Python, LLM, RAG, LangChain, SQL.",
            location="Bengaluru, India",
            work_mode="hybrid",
            experience_level="intern",
            application_url="https://jobs.bharatai.example.org/1",
            generate_embedding=False,
        ),
    )

    embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)
    recs = rank_jobs_for_candidate(
        db_session,
        temp_settings,
        RecommendationRequest(candidate_id=cand.id, top_k=10, include_rag_explanations=False),
        embedding_client=stub_emb,
    ).recommendations

    # Near-duplicate StreamCo PhD postings collapsed to 1 representative
    streamco_recs = [r for r in recs if r.company == "StreamCo"]
    assert len(streamco_recs) == 1
    assert streamco_recs[0].score_breakdown["eligibility_adjustment_points"] < 0

    # India GenAI Intern has higher location compatibility than international hybrid/onsite
    r_india = next(r for r in recs if r.job_id == j_india.id)
    r_ai = next(r for r in recs if r.job_id == j_ai.id)
    r_mech = next(r for r in recs if r.job_id == j_mech.id)
    assert r_india.location_compatibility > r_ai.location_compatibility > r_mech.location_compatibility

    # SQL & LLM recognized from PostgreSQL / LangChain / RAG / GenAI evidence
    assert "SQL" in r_ai.matched_skills
    assert "LLM" in r_ai.matched_skills

    # Boilerplate ML/CV did NOT match Body Structures Engineer
    assert "Machine Learning" not in r_mech.matched_skills
    assert r_ai.overall_score > r_mech.overall_score
    assert r_ai.overall_score > streamco_recs[0].overall_score
