"""Evaluation framework computing real measurable metrics across all core system components."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure workspace root is on sys.path when executed directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent import get_candidate_preferences_response, run_agent_chat
from app.config import Settings, load_settings
from app.db import create_db_engine, init_db
from app.ingestion import import_manual_job, normalize_skill_name
from app.llm import GeminiEmbeddingClient, GroqClient
from app.rag import generate_rag_explanation
from app.ranking import rank_jobs_for_candidate
from app.resume import parse_resume_with_groq, process_and_store_resume
from app.retrieval import embed_candidate_if_changed, embed_jobs_if_changed, search_jobs
from app.schemas import (
    AgentChatRequest,
    JobSearchRequest,
    ManualJobImportRequest,
    RecommendationRequest,
)


def recall_at_k(ranked_keys: list[str], relevant_keys: set[str], k: int) -> float:
    if not relevant_keys:
        return 0.0
    hits = len(set(ranked_keys[:k]) & relevant_keys)
    return hits / len(relevant_keys)


def ndcg_at_k(ranked_keys: list[str], graded_rel: dict[str, int], k: int) -> float:
    dcg = 0.0
    for idx, key in enumerate(ranked_keys[:k], start=1):
        rel = graded_rel.get(key, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)
    ideal_rels = sorted([r for r in graded_rel.values() if r > 0], reverse=True)[:k]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _norm_set(items: list[str]) -> set[str]:
    return {normalize_skill_name(x).lower() for x in items if x.strip()}


def evaluate_all() -> dict[str, Any]:
    base_settings = load_settings()
    dataset = json.loads((ROOT_DIR / "eval" / "dataset.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        eval_settings = Settings(
            groq_api_key=base_settings.groq_api_key,
            groq_model=base_settings.groq_model,
            gemini_api_key=base_settings.gemini_api_key,
            gemini_embedding_model=base_settings.gemini_embedding_model,
            himalayas_api_key=base_settings.himalayas_api_key,
            database_path=tmp_path / "eval.db",
            job_boards_config_path=base_settings.job_boards_config_path,
            log_level="WARNING",
            request_timeout_seconds=30.0,
            max_retries=2,
        )
        engine = create_db_engine(eval_settings.database_path)
        SessionLocal = init_db(engine)
        session = SessionLocal()
        groq = GroqClient(eval_settings)
        gemini = GeminiEmbeddingClient(eval_settings)

        try:
            # 1. Resume Extraction Accuracy
            resume_scores: list[dict[str, Any]] = []
            for item in dataset["resumes"]:
                profile = parse_resume_with_groq(item["text"], groq)
                exp = item["expected"]
                pred_tech = _norm_set(profile.skills + profile.frameworks_tools)
                gold_tech = _norm_set(exp["skills"] + exp["frameworks_tools"])

                tp = len(pred_tech & gold_tech)
                prec = tp / len(pred_tech) if pred_tech else 0.0
                rec = tp / len(gold_tech) if gold_tech else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

                exp_match = profile.experience_level == exp["experience_level"]
                extracted_blob = profile.model_dump_json().lower()
                hallucinations = [h for h in exp["forbidden_hallucinations"] if h.lower() in extracted_blob]

                resume_scores.append(
                    {
                        "id": item["id"],
                        "tech_precision": round(prec, 3),
                        "tech_recall": round(rec, 3),
                        "tech_f1": round(f1, 3),
                        "experience_level_correct": exp_match,
                        "hallucinations_found": hallucinations,
                    }
                )

            avg_f1 = round(sum(r["tech_f1"] for r in resume_scores) / len(resume_scores), 3)
            exp_acc = round(sum(1 for r in resume_scores if r["experience_level_correct"]) / len(resume_scores), 3)
            total_hallucinations = sum(len(r["hallucinations_found"]) for r in resume_scores)

            # 2. Seed Labelled Jobs + Embeddings for Retrieval, Ranking, RAG, Agent & Memory
            key_by_job_id: dict[int, str] = {}
            job_id_by_key: dict[str, int] = {}
            for job_item in dataset["jobs"]:
                job_obj, _ = import_manual_job(
                    session,
                    eval_settings,
                    ManualJobImportRequest(
                        title=job_item["title"],
                        company=job_item["company"],
                        description=job_item["description"],
                        location=job_item["location"],
                        work_mode=job_item["work_mode"],
                        experience_level=job_item["experience_level"],
                        application_url=f"https://eval.example.com/{job_item['key']}",
                        generate_embedding=False,
                    ),
                )
                key_by_job_id[job_obj.id] = job_item["key"]
                job_id_by_key[job_item["key"]] = job_obj.id

            embedded_count = embed_jobs_if_changed(session, eval_settings, embedding_client=gemini)

            # Evaluate Keyword vs Semantic vs Hybrid Recall@K & NDCG@K
            retrieval_metrics: dict[str, dict[str, float]] = {}
            for mode in ("keyword", "semantic", "hybrid"):
                r3_list, r5_list, n3_list, n5_list = [], [], [], []
                for q_item in dataset["retrieval_queries"]:
                    res = search_jobs(
                        session,
                        eval_settings,
                        JobSearchRequest(query=q_item["query"], mode=mode, limit=10),
                        embedding_client=gemini,
                    )
                    ranked_keys = [key_by_job_id[r.job_id] for r in res.results if r.job_id in key_by_job_id]
                    rel_dict = {k: v for k, v in q_item["relevance"].items() if v > 0}
                    rel_set = set(rel_dict.keys())
                    r3_list.append(recall_at_k(ranked_keys, rel_set, 3))
                    r5_list.append(recall_at_k(ranked_keys, rel_set, 5))
                    n3_list.append(ndcg_at_k(ranked_keys, rel_dict, 3))
                    n5_list.append(ndcg_at_k(ranked_keys, rel_dict, 5))
                retrieval_metrics[mode] = {
                    "recall_at_3": round(sum(r3_list) / len(r3_list), 3),
                    "recall_at_5": round(sum(r5_list) / len(r5_list), 3),
                    "ndcg_at_3": round(sum(n3_list) / len(n3_list), 3),
                    "ndcg_at_5": round(sum(n5_list) / len(n5_list), 3),
                }

            # 3. Create Candidate from PDF bytes for RAG, Agent & Memory Evals
            import pymupdf

            doc = pymupdf.open()
            page = doc.new_page()
            y = 50
            for line in dataset["resumes"][0]["text"].splitlines():
                page.insert_text((50, y), line, fontsize=10)
                y += 14
            pdf_bytes = doc.tobytes()
            doc.close()

            cand1, _ = process_and_store_resume(session, eval_settings, "rohan_eval.pdf", pdf_bytes, groq)
            embed_candidate_if_changed(session, eval_settings, cand1, embedding_client=gemini)

            # Second candidate for isolation test
            cand2, _ = process_and_store_resume(session, eval_settings, "cand2_eval.pdf", pdf_bytes, groq)

            # 4. RAG Groundedness Evaluation (top 3 recommendations)
            recs = rank_jobs_for_candidate(
                session,
                eval_settings,
                RecommendationRequest(
                    candidate_id=cand1.id,
                    top_k=3,
                    include_rag_explanations=True,
                    rag_top_n=3,
                ),
                embedding_client=gemini,
                groq_client=groq,
            )
            rag_results = []
            for r in recs.recommendations:
                rag = r.rag_explanation
                no_prob_claim = "hiring probability" not in (rag.summary.lower() if rag else "")
                rag_results.append(
                    {
                        "job_title": r.title,
                        "grounded": bool(rag and rag.grounded),
                        "generated_by": rag.generated_by if rag else "none",
                        "no_hiring_prob_claim": no_prob_claim,
                        "evidence_count": len(rag.resume_evidence) if rag else 0,
                    }
                )
            rag_grounded_rate = round(
                sum(1 for x in rag_results if x["grounded"] and x["no_hiring_prob_claim"]) / max(len(rag_results), 1),
                3,
            )

            # 5. Agent Tool Calling & Persistent Memory Evaluation
            agent_cases = []

            # Case A: Candidate profile inspection
            c_a = run_agent_chat(
                session,
                eval_settings,
                AgentChatRequest(
                    candidate_id=cand1.id,
                    session_id="eval_sess_1",
                    message=f"Inspect my candidate profile (candidate_id={cand1.id}) and summarize my experience level.",
                ),
                groq_client=groq,
            )
            agent_cases.append(
                {
                    "case": "get_candidate_profile",
                    "tools": [t.tool_name for t in c_a.tools_called],
                    "passed": any(t.tool_name == "get_candidate_profile" and t.success for t in c_a.tools_called),
                }
            )

            # Case B: Preference memory + job search returning multiple intern jobs
            c_b = run_agent_chat(
                session,
                eval_settings,
                AgentChatRequest(
                    candidate_id=cand1.id,
                    session_id="eval_sess_1",
                    message="Remember that I prefer remote backend internships in Bengaluru and I'm interested in Fintech. Search for Python intern jobs (include any location or work mode so I can see multiple options).",
                ),
                groq_client=groq,
            )
            agent_cases.append(
                {
                    "case": "search_jobs_with_preferences",
                    "tools": [t.model_dump() for t in c_b.tools_called],
                    "referenced_job_ids": c_b.referenced_job_ids,
                    "passed": any(t.tool_name == "search_jobs" and t.success for t in c_b.tools_called)
                    and len(c_b.referenced_job_ids) >= 2,
                }
            )

            # Case C: Follow-up resolution ("compare the first two jobs")
            c_c = run_agent_chat(
                session,
                eval_settings,
                AgentChatRequest(
                    candidate_id=cand1.id,
                    session_id="eval_sess_1",
                    message="Compare the first two jobs from the search results.",
                ),
                groq_client=groq,
            )
            agent_cases.append(
                {
                    "case": "followup_compare_first_two",
                    "tools": [t.model_dump() for t in c_c.tools_called],
                    "passed": any(t.tool_name == "compare_jobs" and t.success for t in c_c.tools_called),
                }
            )

            # Case D: Get details on first job
            first_jid = c_b.referenced_job_ids[0] if c_b.referenced_job_ids else job_id_by_key["job_py_fastapi_intern"]
            c_d = run_agent_chat(
                session,
                eval_settings,
                AgentChatRequest(
                    candidate_id=cand1.id,
                    session_id="eval_sess_1",
                    message=f"Show full details and missing skills for job ID {first_jid}.",
                ),
                groq_client=groq,
            )
            agent_cases.append(
                {
                    "case": "get_job_details",
                    "tools": [t.tool_name for t in c_d.tools_called],
                    "passed": any(t.tool_name == "get_job_details" and t.success for t in c_d.tools_called),
                }
            )

            # Verify memory persistence + isolation on candidate 2
            prefs_c1 = get_candidate_preferences_response(session, cand1.id)
            prefs_c2 = get_candidate_preferences_response(session, cand2.id)
            memory_checks = {
                "work_mode_persisted": "remote" in [m.lower() for m in prefs_c1.preferred_work_modes],
                "industry_persisted": any("fintech" in i.lower() for i in prefs_c1.preferred_industries),
                "location_persisted": any("bengaluru" in l.lower() for l in prefs_c1.preferred_locations),
                "candidate_isolation_ok": "fintech" not in " ".join(prefs_c2.preferred_industries).lower(),
                "followup_resolved_compare": agent_cases[2]["passed"],
            }
            memory_accuracy = round(sum(1 for v in memory_checks.values() if v) / len(memory_checks), 3)
            agent_success_rate = round(sum(1 for c in agent_cases if c["passed"]) / len(agent_cases), 3)

            report = {
                "models": {
                    "groq_model": eval_settings.groq_model,
                    "embedding_model": eval_settings.gemini_embedding_model,
                },
                "resume_extraction": {
                    "avg_skill_f1": avg_f1,
                    "experience_level_accuracy": exp_acc,
                    "total_forbidden_hallucinations": total_hallucinations,
                    "details": resume_scores,
                },
                "retrieval": {
                    "jobs_indexed": len(dataset["jobs"]),
                    "jobs_embedded": embedded_count,
                    "queries_evaluated": len(dataset["retrieval_queries"]),
                    "metrics": retrieval_metrics,
                },
                "rag_groundedness": {
                    "grounded_rate": rag_grounded_rate,
                    "samples": rag_results,
                },
                "agent_tool_calling": {
                    "success_rate": agent_success_rate,
                    "cases": agent_cases,
                },
                "memory_correctness": {
                    "accuracy": memory_accuracy,
                    "checks": memory_checks,
                },
            }
            return report
        finally:
            groq.close()
            gemini.close()
            session.close()
            engine.dispose()


if __name__ == "__main__":
    results = evaluate_all()
    print(json.dumps(results, indent=2))
