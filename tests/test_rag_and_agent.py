"""Unit tests for RAG groundedness, agent tool calling, safety controls, and persistent memory."""

from __future__ import annotations

import json

from app.agent import (
    execute_registered_tool,
    get_candidate_preferences_response,
    run_agent_chat,
)
from app.ingestion import import_manual_job
from app.rag import verify_groundedness
from app.resume import process_and_store_resume
from app.retrieval import embed_candidate_if_changed, embed_jobs_if_changed
from app.schemas import AgentChatRequest, ManualJobImportRequest
from tests.conftest import StubEmbeddingClient, StubGroqClient, make_pdf_bytes


def test_rag_groundedness_verifier():
    ctx = "Candidate built Semantic Job Matcher with Python and FastAPI. Experience at FinServe Labs."
    assert verify_groundedness(
        "Strong Python and FastAPI match based on FinServe Labs.",
        ["Built Semantic Job Matcher with Python and FastAPI"],
        ctx,
    )
    assert not verify_groundedness(
        "This gives an 80% hiring probability.",
        ["Built Semantic Job Matcher"],
        ctx,
    )
    assert not verify_groundedness(
        "Worked at SpaceX.",
        ["Designed Falcon telemetry at SpaceX"],
        ctx,
    )


def test_tool_registry_blocks_unregistered_tools_and_isolation(db_session, temp_settings):
    pdf = make_pdf_bytes(["Aarav Mehta", "Python FastAPI intern at FinServe Labs"])
    c1, _ = process_and_store_resume(db_session, temp_settings, "c1.pdf", pdf, StubGroqClient())
    c2, _ = process_and_store_resume(db_session, temp_settings, "c2.pdf", pdf, StubGroqClient())

    ok, res = execute_registered_tool(
        "run_sql", {"query": "SELECT * FROM candidates"}, db_session, temp_settings, c1.id, []
    )
    assert not ok
    assert "not registered" in res["error"]

    # Isolation check: candidate 1 cannot query candidate 2's profile
    ok2, res2 = execute_registered_tool(
        "get_candidate_profile", {"candidate_id": c2.id}, db_session, temp_settings, c1.id, []
    )
    assert ok2 is True
    assert "isolation violation" in res2["error"].lower()


def test_agent_multiturn_tool_calling_and_persistent_memory(db_session, temp_settings):
    pdf = make_pdf_bytes(["Aarav Mehta", "Skills: Python, FastAPI, SQLite, Docker"])
    cand, _ = process_and_store_resume(db_session, temp_settings, "aarav.pdf", pdf, StubGroqClient())
    stub_emb = StubEmbeddingClient()
    embed_candidate_if_changed(db_session, temp_settings, cand, embedding_client=stub_emb)

    j1, _ = import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="Backend Intern",
            company="AlphaTech",
            description="Python, FastAPI, SQLite internship",
            location="London",
            work_mode="remote",
            experience_level="intern",
            generate_embedding=False,
        ),
    )
    j2, _ = import_manual_job(
        db_session,
        temp_settings,
        ManualJobImportRequest(
            title="ML Intern",
            company="BetaAI",
            description="Python, PyTorch, Docker internship",
            location="London",
            work_mode="remote",
            experience_level="intern",
            generate_embedding=False,
        ),
    )
    embed_jobs_if_changed(db_session, temp_settings, embedding_client=stub_emb)

    # Script Groq tool calls for Turn 1 (search_jobs) and Turn 2 ("compare the first two jobs")
    def scripted_agent(messages, tools, tool_choice):
        last_msg = messages[-1]
        if last_msg["role"] == "tool":
            return {"role": "assistant", "content": "Processed tool output cleanly."}

        user_text = last_msg["content"].lower()
        if "compare the first two" in user_text:
            # Verify system prompt injected recently_referenced_job_ids_in_order
            assert str(j1.id) in messages[0]["content"]
            assert str(j2.id) in messages[0]["content"]
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc_compare",
                        "type": "function",
                        "function": {
                            "name": "compare_jobs",
                            "arguments": json.dumps({"job_id_1": j1.id, "job_id_2": j2.id}),
                        },
                    }
                ],
            }

        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc_search",
                    "type": "function",
                    "function": {
                        "name": "search_jobs",
                        "arguments": json.dumps({"query": "Python intern", "location": "London", "work_mode": "remote"}),
                    },
                }
            ],
        }

    groq = StubGroqClient(script_fn=scripted_agent)

    # Turn 1: explicit preferences + search
    r1 = run_agent_chat(
        db_session,
        temp_settings,
        AgentChatRequest(
            candidate_id=cand.id,
            session_id="sess-1",
            message="I prefer remote backend engineer roles in London and I'm interested in fintech. Find Python intern jobs.",
        ),
        groq_client=groq,
    )
    assert any(t.tool_name == "search_jobs" and t.success for t in r1.tools_called)
    assert set(r1.referenced_job_ids) == {j1.id, j2.id}
    assert "remote" in r1.updated_preferences.get("preferred_work_modes", [])
    assert "Fintech" in r1.updated_preferences.get("preferred_industries", [])

    # Turn 2: follow-up in same session ("compare the first two jobs")
    r2 = run_agent_chat(
        db_session,
        temp_settings,
        AgentChatRequest(
            candidate_id=cand.id,
            session_id="sess-1",
            message="Compare the first two jobs.",
        ),
        groq_client=groq,
    )
    assert any(t.tool_name == "compare_jobs" and t.success for t in r2.tools_called)

    # Verify persistent preferences survive across sessions
    prefs = get_candidate_preferences_response(db_session, cand.id)
    assert "remote" in prefs.preferred_work_modes
    assert "Fintech" in prefs.preferred_industries
    assert "London" in prefs.preferred_locations
