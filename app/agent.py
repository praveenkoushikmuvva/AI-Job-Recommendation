"""Conversational job-search agent with Groq native tool calling and persistent SQLite memory."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Candidate, ConversationMessage, Feedback, Job, UserPreference, utc_now
from app.llm import ExternalAPIError, GroqClient
from app.logging_utils import get_logger, log_event
from app.rag import retrieve_relevant_resume_snippets
from app.ranking import (
    compute_experience_compatibility,
    compute_location_compatibility,
    compute_skill_match,
)
from app.retrieval import search_jobs as run_hybrid_search
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    CandidateStructuredProfile,
    ExperienceLevel,
    JobSearchRequest,
    ToolCallTrace,
    UserPreferencesResponse,
    WorkMode,
)

# ---------------------------------------------------------------------------
# Strict Registered Tool Schemas (No arbitrary SQL, strict allowlist)
# ---------------------------------------------------------------------------


class GetCandidateProfileArgs(BaseModel):
    candidate_id: int = Field(..., ge=1)


class SearchJobsArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=400)
    location: str | None = Field(default=None, max_length=150)
    experience_level: ExperienceLevel | None = None
    work_mode: WorkMode | None = None


class GetJobDetailsArgs(BaseModel):
    job_id: int = Field(..., ge=1)


class CompareJobsArgs(BaseModel):
    job_id_1: int = Field(..., ge=1)
    job_id_2: int = Field(..., ge=1)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_candidate_profile",
            "description": "Retrieve the active candidate's structured resume profile, skills, experience level, and saved preferences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "integer", "description": "The candidate ID."},
                },
                "required": ["candidate_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search active job postings using hybrid semantic and keyword search with optional location, experience_level, and work_mode filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language or skill-based search query."},
                    "location": {"type": ["string", "null"], "description": "Location filter such as 'United States', 'London', or 'Remote'."},
                    "experience_level": {
                        "type": ["string", "null"],
                        "enum": ["intern", "entry", "mid", "senior", "lead", None],
                        "description": "Target experience level filter.",
                    },
                    "work_mode": {
                        "type": ["string", "null"],
                        "enum": ["remote", "hybrid", "onsite", None],
                        "description": "Target work mode filter.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Fetch full details for a single job posting, including matched/missing skills and resume evidence for the active candidate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "integer", "description": "Database ID of the job posting."},
                },
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_jobs",
            "description": "Compare two job postings side-by-side against the active candidate's skills, experience level, and location preferences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id_1": {"type": "integer", "description": "First job ID."},
                    "job_id_2": {"type": "integer", "description": "Second job ID."},
                },
                "required": ["job_id_1", "job_id_2"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = """You are an AI Career & Job Matching Assistant for a single authenticated candidate.
Use your registered tools to inspect the candidate's profile, search jobs, inspect full job descriptions, and compare jobs.

Strict rules:
1. NEVER invent jobs, job IDs, company names, URLs, candidate skills, or resume experiences. Only cite facts returned by your tools or stored in candidate context.
2. NEVER describe any compatibility score as a hiring probability or chance of getting hired.
3. For follow-up questions like "compare the first two jobs" or "find similar jobs", resolve job IDs from the provided recent referenced job list and invoke the appropriate tools.
4. Always identify both matched strengths and missing skills when recommending or comparing jobs.
5. Keep candidate data strictly isolated to the current candidate_id."""


# ---------------------------------------------------------------------------
# Persistent Preferences & Memory Helpers
# ---------------------------------------------------------------------------


def _load_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return [str(x).strip() for x in parsed if str(x).strip()] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _merge_unique(existing: list[str], additions: list[str]) -> list[str]:
    seen = {x.lower() for x in existing}
    merged = list(existing)
    for item in additions:
        clean = item.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            merged.append(clean)
    return merged


_KNOWN_INDUSTRIES = [
    "fintech", "ai", "artificial intelligence", "machine learning", "healthcare",
    "healthtech", "edtech", "cybersecurity", "devtools", "developer tools",
    "e-commerce", "ecommerce", "saas", "cloud", "robotics", "climate tech",
    "gaming", "biotech", "payments", "data infrastructure",
]

_KNOWN_ROLES = [
    "software engineer intern", "backend engineer", "backend intern",
    "frontend engineer", "full stack engineer", "fullstack engineer",
    "machine learning engineer", "ml engineer", "data engineer",
    "software engineer", "platform engineer", "devops engineer",
    "site reliability engineer", "sre", "systems engineer", "python developer",
]


def extract_preferences_from_message(
    message: str,
    groq_client: GroqClient | None = None,
) -> dict[str, list[str]]:
    """Extract explicit preference statements (roles, locations, industries, work modes, experience)."""
    msg_l = message.lower()
    updates: dict[str, list[str]] = {
        "preferred_roles": [],
        "preferred_locations": [],
        "preferred_industries": [],
        "preferred_work_modes": [],
        "preferred_experience_levels": [],
    }

    has_pref_cue = any(
        cue in msg_l
        for cue in (
            "prefer", "preference", "looking for", "interested in", "want ",
            "target", "targeting", "only ", "remember ", "focus on", "based in",
        )
    )
    if not has_pref_cue:
        return {}

    # Work mode cues
    for mode in ("remote", "hybrid", "onsite", "on-site"):
        if re.search(rf"\b{re.escape(mode)}\b", msg_l):
            norm_mode = "onsite" if mode == "on-site" else mode
            if norm_mode not in updates["preferred_work_modes"]:
                updates["preferred_work_modes"].append(norm_mode)

    # Experience level cues
    if re.search(r"\b(?:intern|internship|internships)\b", msg_l):
        updates["preferred_experience_levels"].append("intern")
    if re.search(r"\b(?:entry[- ]level|new grad|junior)\b", msg_l):
        updates["preferred_experience_levels"].append("entry")

    # Industries
    for ind in _KNOWN_INDUSTRIES:
        if re.search(rf"\b{re.escape(ind)}\b", msg_l):
            updates["preferred_industries"].append(ind.title() if len(ind) > 3 else ind.upper())

    # Roles
    for role in _KNOWN_ROLES:
        if re.search(rf"\b{re.escape(role)}\b", msg_l):
            updates["preferred_roles"].append(role.title())

    # Locations via explicit prepositions when preference cue is present (strictly stop at punctuation & non-place words)
    non_locations = set(_KNOWN_INDUSTRIES) | {"remote", "hybrid", "onsite", "ai", "ml", "python", "java", "backend", "frontend", "search", "jobs"}
    loc_matches = re.findall(
        r"\b(?:in|around|relocate to|locations?(?:\s+like|\s+such as|\s*:)?)\s+([A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){0,2}(?:\s*(?:,|or)\s*[A-Z][a-zA-Z\-]+(?:\s+[A-Z][a-zA-Z\-]+){0,2})*)",
        message,
    )
    for match in loc_matches:
        for piece in re.split(r"\s*(?:,|/|\bor\b|\band\b)\s*", match):
            cleaned = piece.strip(" .!?,")
            if cleaned and cleaned.lower() not in non_locations and len(cleaned) >= 2:
                updates["preferred_locations"].append(cleaned)

    # Optional LLM refinement when preference cue detected and Groq client is supplied
    if groq_client is not None and groq_client.api_key:
        try:
            llm_pref = groq_client.chat_json(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract ONLY explicit candidate job preferences stated in the user's message. "
                            "Do NOT guess or invent preferences not stated. Return JSON with keys: "
                            "preferred_roles (list[str]), preferred_locations (list[str]), "
                            "preferred_industries (list[str]), preferred_work_modes (subset of remote/hybrid/onsite), "
                            "preferred_experience_levels (subset of intern/entry/mid/senior/lead)."
                        ),
                    },
                    {"role": "user", "content": message},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            for key in updates:
                vals = llm_pref.get(key)
                if isinstance(vals, list):
                    updates[key] = _merge_unique(updates[key], [str(v) for v in vals if str(v).strip()])
        except Exception:
            pass

    return {k: v for k, v in updates.items() if v}


def apply_preference_updates(
    session: Session,
    candidate_id: int,
    updates: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Persist new preferences into SQLite user_preferences for this candidate."""
    if not updates:
        return {}

    prefs = session.get(UserPreference, candidate_id)
    if prefs is None:
        prefs = UserPreference(candidate_id=candidate_id)
        session.add(prefs)

    if updates.get("preferred_roles"):
        merged = _merge_unique(_load_list(prefs.preferred_roles_json), updates["preferred_roles"])
        prefs.preferred_roles_json = json.dumps(merged)
    if updates.get("preferred_locations"):
        merged = _merge_unique(_load_list(prefs.preferred_locations_json), updates["preferred_locations"])
        prefs.preferred_locations_json = json.dumps(merged)
    if updates.get("preferred_industries"):
        merged = _merge_unique(_load_list(prefs.preferred_industries_json), updates["preferred_industries"])
        prefs.preferred_industries_json = json.dumps(merged)
    if updates.get("preferred_work_modes"):
        valid_modes = [m.lower() for m in updates["preferred_work_modes"] if m.lower() in {"remote", "hybrid", "onsite"}]
        merged = _merge_unique(_load_list(prefs.preferred_work_modes_json), valid_modes)
        prefs.preferred_work_modes_json = json.dumps(merged)
    if updates.get("preferred_experience_levels"):
        valid_exps = [
            e.lower() for e in updates["preferred_experience_levels"] if e.lower() in {"intern", "entry", "mid", "senior", "lead"}
        ]
        merged = _merge_unique(_load_list(prefs.preferred_experience_levels_json), valid_exps)
        prefs.preferred_experience_levels_json = json.dumps(merged)

    prefs.updated_at = utc_now()
    session.commit()
    return updates


def get_candidate_preferences_response(session: Session, candidate_id: int) -> UserPreferencesResponse:
    """Load persisted preferences and feedback summary for a candidate."""
    candidate = session.get(Candidate, candidate_id)
    if candidate is None:
        raise KeyError(f"Candidate {candidate_id} not found.")

    prefs = session.get(UserPreference, candidate_id)
    if prefs is None:
        prefs = UserPreference(candidate_id=candidate_id)
        session.add(prefs)
        session.commit()
        session.refresh(prefs)

    fb_rows = session.execute(select(Feedback).where(Feedback.candidate_id == candidate_id)).scalars().all()
    latest_by_job: dict[int, str] = {}
    for row in fb_rows:
        latest_by_job[row.job_id] = row.action
    summary = {"interested": 0, "not_interested": 0, "saved": 0}
    for act in latest_by_job.values():
        if act in summary:
            summary[act] += 1

    return UserPreferencesResponse(
        candidate_id=candidate_id,
        preferred_roles=_load_list(prefs.preferred_roles_json),
        preferred_locations=_load_list(prefs.preferred_locations_json),
        preferred_industries=_load_list(prefs.preferred_industries_json),
        preferred_work_modes=_load_list(prefs.preferred_work_modes_json),
        preferred_experience_levels=_load_list(prefs.preferred_experience_levels_json),
        feedback_summary=summary,
        updated_at=prefs.updated_at,
    )


# ---------------------------------------------------------------------------
# Registered Tool Execution Handlers
# ---------------------------------------------------------------------------


def _exec_get_candidate_profile(
    session: Session,
    _settings: Settings,
    active_candidate_id: int,
    args: GetCandidateProfileArgs,
    _referenced_ids: list[int],
) -> dict[str, Any]:
    if args.candidate_id != active_candidate_id:
        return {"error": f"Candidate isolation violation: active candidate is {active_candidate_id}."}
    cand = session.get(Candidate, args.candidate_id)
    if cand is None:
        return {"error": f"Candidate {args.candidate_id} not found."}
    profile = CandidateStructuredProfile.model_validate_json(cand.structured_profile_json)
    prefs = get_candidate_preferences_response(session, args.candidate_id)
    return {
        "candidate_id": cand.id,
        "name": cand.name,
        "experience_level": profile.experience_level,
        "skills": profile.skills,
        "frameworks_tools": profile.frameworks_tools,
        "education": [e.model_dump() for e in profile.education],
        "experience": [e.model_dump() for e in profile.experience],
        "projects": [p.model_dump() for p in profile.projects],
        "certifications": profile.certifications,
        "preferences": prefs.model_dump(mode="json"),
    }


def _exec_search_jobs(
    session: Session,
    settings: Settings,
    active_candidate_id: int,
    args: SearchJobsArgs,
    referenced_ids: list[int],
) -> dict[str, Any]:
    cand = session.get(Candidate, active_candidate_id)
    profile = CandidateStructuredProfile.model_validate_json(cand.structured_profile_json) if cand else None

    res = run_hybrid_search(
        session=session,
        settings=settings,
        request=JobSearchRequest(
            query=args.query,
            mode="hybrid",
            location=args.location,
            work_mode=args.work_mode,
            experience_level=args.experience_level,
            limit=8,
        ),
    )
    jobs_map = {
        j.id: j
        for j in session.execute(select(Job).where(Job.id.in_([r.job_id for r in res.results] or [-1]))).scalars().all()
    }

    items: list[dict[str, Any]] = []
    for item in res.results:
        if item.job_id not in referenced_ids:
            referenced_ids.append(item.job_id)
        job_obj = jobs_map.get(item.job_id)
        matched, missing = [], []
        if profile is not None and job_obj is not None:
            _, matched, missing = compute_skill_match(profile, job_obj)
        items.append(
            {
                "job_id": item.job_id,
                "title": item.title,
                "company": item.company,
                "location": item.location,
                "work_mode": item.work_mode,
                "experience_level": item.experience_level,
                "application_url": item.application_url,
                "required_skills": item.required_skills,
                "matched_skills_for_candidate": matched,
                "missing_skills_for_candidate": missing,
                "hybrid_retrieval_score": item.hybrid_score,
                "snippet": item.snippet,
            }
        )

    return {"query": args.query, "total_matches": res.total_results, "jobs": items}


def _exec_get_job_details(
    session: Session,
    _settings: Settings,
    active_candidate_id: int,
    args: GetJobDetailsArgs,
    referenced_ids: list[int],
) -> dict[str, Any]:
    job = session.get(Job, args.job_id)
    if job is None or not job.is_active:
        return {"error": f"Active job {args.job_id} not found."}
    if job.id not in referenced_ids:
        referenced_ids.append(job.id)

    cand = session.get(Candidate, active_candidate_id)
    prefs = session.get(UserPreference, active_candidate_id)
    cand_fit: dict[str, Any] = {}
    if cand is not None:
        profile = CandidateStructuredProfile.model_validate_json(cand.structured_profile_json)
        skill_score, matched, missing = compute_skill_match(profile, job)
        pref_locs = _load_list(prefs.preferred_locations_json) if prefs else profile.preferred_locations
        pref_modes = _load_list(prefs.preferred_work_modes_json) if prefs else []
        cand_fit = {
            "skill_match_ratio": skill_score,
            "matched_skills": matched,
            "missing_required_skills": missing,
            "experience_compatibility": compute_experience_compatibility(profile.experience_level, job.experience_level),
            "location_compatibility": compute_location_compatibility(job, pref_locs, pref_modes),
            "resume_evidence": retrieve_relevant_resume_snippets(cand, profile, matched, job.title, max_snippets=5),
        }

    return {
        "job_id": job.id,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "work_mode": job.work_mode,
        "experience_level": job.experience_level,
        "employment_type": job.employment_type,
        "source": job.source,
        "application_url": job.application_url,
        "required_skills": _load_list(job.required_skills_json),
        "description": job.description[:3500],
        "candidate_compatibility": cand_fit,
    }


def _exec_compare_jobs(
    session: Session,
    _settings: Settings,
    active_candidate_id: int,
    args: CompareJobsArgs,
    referenced_ids: list[int],
) -> dict[str, Any]:
    job1 = session.get(Job, args.job_id_1)
    job2 = session.get(Job, args.job_id_2)
    if job1 is None or job2 is None:
        return {"error": "One or both requested job IDs were not found."}

    for j in (job1, job2):
        if j.id not in referenced_ids:
            referenced_ids.append(j.id)

    cand = session.get(Candidate, active_candidate_id)
    prefs = session.get(UserPreference, active_candidate_id)
    profile = CandidateStructuredProfile.model_validate_json(cand.structured_profile_json) if cand else None
    pref_locs = _load_list(prefs.preferred_locations_json) if prefs else (profile.preferred_locations if profile else [])
    pref_modes = _load_list(prefs.preferred_work_modes_json) if prefs else []

    def _summarize(job: Job) -> dict[str, Any]:
        req_skills = _load_list(job.required_skills_json)
        data: dict[str, Any] = {
            "job_id": job.id,
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "work_mode": job.work_mode,
            "experience_level": job.experience_level,
            "employment_type": job.employment_type,
            "application_url": job.application_url,
            "required_skills": req_skills,
        }
        if profile is not None:
            s_score, matched, missing = compute_skill_match(profile, job)
            data.update(
                {
                    "skill_match_ratio": s_score,
                    "matched_skills": matched,
                    "missing_required_skills": missing,
                    "experience_compatibility": compute_experience_compatibility(profile.experience_level, job.experience_level),
                    "location_compatibility": compute_location_compatibility(job, pref_locs, pref_modes),
                }
            )
        return data

    return {"job_1": _summarize(job1), "job_2": _summarize(job2)}


TOOL_REGISTRY: dict[str, tuple[type[BaseModel], Callable[..., dict[str, Any]]]] = {
    "get_candidate_profile": (GetCandidateProfileArgs, _exec_get_candidate_profile),
    "search_jobs": (SearchJobsArgs, _exec_search_jobs),
    "get_job_details": (GetJobDetailsArgs, _exec_get_job_details),
    "compare_jobs": (CompareJobsArgs, _exec_compare_jobs),
}


def execute_registered_tool(
    tool_name: str,
    raw_arguments: str | dict[str, Any],
    session: Session,
    settings: Settings,
    active_candidate_id: int,
    referenced_ids: list[int],
) -> tuple[bool, dict[str, Any]]:
    """Validate arguments and run only allowlisted registered Python tools."""
    if tool_name not in TOOL_REGISTRY:
        return False, {"error": f"Tool '{tool_name}' is not registered."}

    args_model, handler = TOOL_REGISTRY[tool_name]
    try:
        parsed_dict = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
        if not isinstance(parsed_dict, dict):
            raise ValueError("Tool arguments must be a JSON object.")
        validated = args_model.model_validate(parsed_dict)
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        return False, {"error": f"Invalid arguments for '{tool_name}': {exc}"}

    try:
        result = handler(session, settings, active_candidate_id, validated, referenced_ids)
        return True, result
    except Exception as exc:
        return False, {"error": f"Tool execution error: {exc}"}


# ---------------------------------------------------------------------------
# Conversational Agent Loop with Persistent Memory
# ---------------------------------------------------------------------------


def _load_recent_history(
    session: Session,
    candidate_id: int,
    session_id: str,
    limit: int = 16,
) -> tuple[list[dict[str, str]], list[int]]:
    rows = session.execute(
        select(ConversationMessage)
        .where(
            ConversationMessage.candidate_id == candidate_id,
            ConversationMessage.session_id == session_id,
            ConversationMessage.role.in_(["user", "assistant"]),
        )
        .order_by(ConversationMessage.id.desc())
        .limit(limit)
    ).scalars().all()
    rows = list(reversed(rows))

    history_msgs: list[dict[str, str]] = []
    last_referenced_ids: list[int] = []
    for row in rows:
        if row.content:
            history_msgs.append({"role": row.role, "content": row.content})
        if row.metadata_json:
            try:
                meta = json.loads(row.metadata_json)
                if isinstance(meta, dict) and isinstance(meta.get("referenced_job_ids"), list):
                    last_referenced_ids = [int(x) for x in meta["referenced_job_ids"]]
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    return history_msgs, last_referenced_ids


def run_agent_chat(
    session: Session,
    settings: Settings,
    request: AgentChatRequest,
    groq_client: GroqClient | None = None,
) -> AgentChatResponse:
    """Process one conversational agent turn with tool calling and persistent SQLite memory."""
    logger = get_logger("app.agent", settings.log_level)
    candidate = session.get(Candidate, request.candidate_id)
    if candidate is None:
        raise KeyError(f"Candidate {request.candidate_id} not found.")

    owns_client = groq_client is None
    client = groq_client or GroqClient(settings)

    try:
        # 1. Detect and persist explicit user preferences from this turn
        extracted_prefs = extract_preferences_from_message(request.message, groq_client=client)
        updated_prefs = apply_preference_updates(session, candidate.id, extracted_prefs)

        # 2. Load candidate context, persistent preferences, feedback, and recent session history
        prefs_resp = get_candidate_preferences_response(session, candidate.id)
        history_msgs, prev_referenced_ids = _load_recent_history(session, candidate.id, request.session_id)

        fb_rows = session.execute(
            select(Feedback, Job)
            .join(Job, Job.id == Feedback.job_id)
            .where(Feedback.candidate_id == candidate.id)
            .order_by(Feedback.created_at.desc())
            .limit(10)
        ).all()
        fb_lines = [f"{fb.action}: job_id={job.id} ({job.title} at {job.company})" for fb, job in fb_rows]

        context_block = (
            f"ACTIVE CANDIDATE CONTEXT:\n"
            f"- candidate_id: {candidate.id}\n"
            f"- experience_level: {candidate.experience_level}\n"
            f"- persisted_preferences: {prefs_resp.model_dump_json()}\n"
            f"- recent_feedback: {fb_lines or 'none'}\n"
            f"- recently_referenced_job_ids_in_order: {prev_referenced_ids} "
            f"(e.g., 'the first two jobs' refers to index 0 and index 1 of this list if non-empty)."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT + "\n\n" + context_block},
            *history_msgs,
            {"role": "user", "content": request.message},
        ]

        # Store user message in SQLite
        session.add(
            ConversationMessage(
                candidate_id=candidate.id,
                session_id=request.session_id,
                role="user",
                content=request.message,
            )
        )
        session.commit()

        tools_called: list[ToolCallTrace] = []
        turn_referenced_ids: list[int] = []
        final_reply = ""

        # 3. Tool-calling iteration loop bounded by max_tool_iterations
        for step in range(settings.max_tool_iterations):
            assistant_msg = client.chat_completion(
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.1,
                max_tokens=2048,
            )
            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                final_reply = (assistant_msg.get("content") or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )

            for tc in tool_calls:
                fn_info = tc.get("function") or {}
                t_name = str(fn_info.get("name") or "")
                t_raw_args = fn_info.get("arguments") or "{}"
                ok, result_dict = execute_registered_tool(
                    tool_name=t_name,
                    raw_arguments=t_raw_args,
                    session=session,
                    settings=settings,
                    active_candidate_id=candidate.id,
                    referenced_ids=turn_referenced_ids,
                )
                try:
                    parsed_args = json.loads(t_raw_args) if isinstance(t_raw_args, str) else t_raw_args
                    if not isinstance(parsed_args, dict):
                        parsed_args = {"raw": t_raw_args}
                except Exception:
                    parsed_args = {"raw": str(t_raw_args)}

                tools_called.append(ToolCallTrace(tool_name=t_name, arguments=parsed_args, success=ok))
                tool_payload = json.dumps(result_dict, default=str)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{step}_{t_name}"),
                        "content": tool_payload,
                    }
                )
                session.add(
                    ConversationMessage(
                        candidate_id=candidate.id,
                        session_id=request.session_id,
                        role="tool",
                        content=tool_payload[:4000],
                        tool_call_id=tc.get("id"),
                    )
                )
            session.commit()
        else:
            # Reached iteration cap: request final synthesis with tool_choice="none"
            final_msg = client.chat_completion(
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="none",
                temperature=0.1,
                max_tokens=1500,
            )
            final_reply = (final_msg.get("content") or "").strip()

        if not final_reply:
            final_reply = "I retrieved the requested information, but could not generate a full text summary. Please ask a follow-up question."

        merged_referenced = turn_referenced_ids if turn_referenced_ids else prev_referenced_ids
        session.add(
            ConversationMessage(
                candidate_id=candidate.id,
                session_id=request.session_id,
                role="assistant",
                content=final_reply,
                metadata_json=json.dumps({"referenced_job_ids": merged_referenced}),
            )
        )
        session.commit()

        log_event(
            logger,
            logging.INFO,
            "Completed agent chat turn",
            candidate_id=candidate.id,
            session_id=request.session_id,
            tools_count=len(tools_called),
            referenced_jobs_count=len(merged_referenced),
        )

        return AgentChatResponse(
            candidate_id=candidate.id,
            session_id=request.session_id,
            reply=final_reply,
            tools_called=tools_called,
            referenced_job_ids=merged_referenced,
            updated_preferences=updated_prefs,
        )
    except ExternalAPIError:
        raise
    finally:
        if owns_client:
            client.close()
