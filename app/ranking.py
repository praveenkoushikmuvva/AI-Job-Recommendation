"""Explainable multi-factor ranking, eligibility/location realism, and feedback personalisation."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Candidate, CandidateEmbedding, Feedback, Job, JobEmbedding, UserPreference
from app.ingestion import (
    SKILL_IMPLIED_BY,
    extract_job_skill_tiers,
    extract_skills_from_text,
    infer_experience_level,
    normalize_skill_name,
)
from app.retrieval import (
    blob_to_vector,
    cosine_similarity,
    embed_candidate_if_changed,
    location_matches,
    matches_job_filters,
    semantic_search_jobs,
)
from app.schemas import (
    CandidateStructuredProfile,
    FeedbackAction,
    RankedJobRecommendation,
    RankingWeights,
    RecommendationRequest,
    RecommendationResponse,
)

_EXP_ORDINAL: dict[str, int] = {
    "intern": 0,
    "entry": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
}

_NON_TECH_EXPERIENCE_KEYWORDS = (
    "governor",
    "dance",
    "student guide",
    "counseling",
    "club",
    "volunteer",
    "cultural",
    "coordinator",
)

_NON_SOFTWARE_JOB_TITLE_KEYWORDS = (
    "account executive",
    "business development",
    "sales",
    "commercial counsel",
    "legal",
    "strategic finance",
    "investor relations",
    "regulatory affairs",
    "administrative",
    "contador",
    "body structures",
    "cae engineer",
    "safety occupant",
)

_COUNTRY_MARKERS: dict[str, tuple[str, ...]] = {
    "india": (
        "india", "bengaluru", "bangalore", "bhubaneswar", "hyderabad", "mumbai",
        "delhi", "new delhi", "chennai", "pune", "kolkata", "noida", "gurgaon",
        "iit ", "iiit ", "nit ", "bits ",
    ),
    "us": (
        "united states", "usa", "u.s.", "california", "san francisco", "foster city",
        "new york", "nyc", "seattle", "austin", "boston", "chicago", "los angeles",
        "north america", ", ca", ", ny", ", tx", ", wa", ", ma", ", il",
    ),
    "uk": ("united kingdom", "uk", "london", "england", "manchester"),
    "eu": ("germany", "berlin", "sweden", "stockholm", "poland", "france", "europe"),
    "canada": ("canada", "toronto", "vancouver", "montreal"),
    "brazil": ("brazil", "são paulo", "sao paulo"),
    "singapore": ("singapore",),
}


def _load_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return [str(x).strip() for x in val if str(x).strip()] if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


def _extract_candidate_skill_evidence(
    candidate_profile: CandidateStructuredProfile,
) -> tuple[dict[str, str], dict[str, str]]:
    """Collect verified candidate skills from skills, projects, and internship experience plus implied basics."""
    direct_sources: list[tuple[str, str]] = []
    for s in candidate_profile.skills:
        direct_sources.append((s, "resume skills"))
    for s in candidate_profile.frameworks_tools:
        direct_sources.append((s, "frameworks & tools"))
    for proj in candidate_profile.projects:
        for t in proj.technologies:
            direct_sources.append((t, f"project '{proj.name}'"))
        for extracted in extract_skills_from_text(f"{proj.name}\n{proj.description or ''}"):
            direct_sources.append((extracted, f"project '{proj.name}'"))
    for exp in candidate_profile.experience:
        if any(k in exp.title.lower() for k in _NON_TECH_EXPERIENCE_KEYWORDS):
            continue
        for extracted in extract_skills_from_text(f"{exp.title}\n{exp.description or ''}"):
            direct_sources.append((extracted, f"experience '{exp.title}'"))

    cand_norm_map: dict[str, str] = {}
    evidence_map: dict[str, str] = {}
    for raw_skill, src in direct_sources:
        canon = normalize_skill_name(raw_skill)
        key = canon.lower()
        if key not in cand_norm_map:
            cand_norm_map[key] = canon
            evidence_map[key] = src

    # Expand well-established parent competencies strictly from verified direct skills
    for key, disp in list(cand_norm_map.items()):
        for implied in SKILL_IMPLIED_BY.get(disp, ()):
            imp_canon = normalize_skill_name(implied)
            imp_key = imp_canon.lower()
            if imp_key not in cand_norm_map:
                cand_norm_map[imp_key] = imp_canon
                evidence_map[imp_key] = f"{disp} ({evidence_map[key]})"

    return cand_norm_map, evidence_map


def compute_skill_match(
    candidate_profile: CandidateStructuredProfile,
    job: Job,
) -> tuple[float, list[str], list[str]]:
    """Compare candidate skill evidence against required vs preferred job skills."""
    cand_norm_map, _ = _extract_candidate_skill_evidence(candidate_profile)

    tiers = extract_job_skill_tiers(job.title, job.description)
    req_raw = tiers["required"]
    pref_raw = tiers["preferred"]

    # Merge explicit manually supplied required_skills if any were set outside description text
    stored_raw = _load_json_list(job.required_skills_json)
    if job.source == "manual" and stored_raw:
        req_keys_set = {normalize_skill_name(s).lower() for s in req_raw}
        for s in stored_raw:
            c = normalize_skill_name(s)
            if c.lower() not in req_keys_set:
                req_raw.append(c)
                req_keys_set.add(c.lower())

    req_norm_map: dict[str, str] = {}
    for s in req_raw:
        canon = normalize_skill_name(s)
        req_norm_map[canon.lower()] = canon

    pref_norm_map: dict[str, str] = {}
    for s in pref_raw:
        canon = normalize_skill_name(s)
        if canon.lower() not in req_norm_map:
            pref_norm_map[canon.lower()] = canon

    if not req_norm_map and not pref_norm_map:
        # Non-technical or skill-unspecified job: do not inflate non-engineering roles
        title_l = job.title.lower()
        if any(k in title_l for k in _NON_SOFTWARE_JOB_TITLE_KEYWORDS):
            return 0.08, [], []
        desc_tokens = set(re.findall(r"[a-z0-9_+#.]{2,}", f"{job.title} {job.description}".lower()))
        matched = [disp for key, disp in cand_norm_map.items() if key in desc_tokens]
        score = min(0.55, 0.20 + 0.07 * len(matched)) if matched else 0.15
        return round(score, 4), matched, []

    matched_req: list[str] = []
    missing_req: list[str] = []
    for key, disp in req_norm_map.items():
        if key in cand_norm_map:
            matched_req.append(disp)
        else:
            missing_req.append(disp)

    matched_pref = [disp for key, disp in pref_norm_map.items() if key in cand_norm_map]
    matched_all = matched_req + [s for s in matched_pref if s not in matched_req]

    if not req_norm_map:
        pref_ratio = len(matched_pref) / max(len(pref_norm_map), 1)
        return round(0.45 * pref_ratio, 4), matched_all, []

    req_ratio = len(matched_req) / len(req_norm_map)
    # Apply stronger penalty when multiple required skills exist and most are missing
    if len(req_norm_map) >= 3 and req_ratio < 0.40:
        req_component = req_ratio * 0.75
    else:
        req_component = req_ratio

    pref_bonus = (len(matched_pref) / len(pref_norm_map)) * 0.12 if pref_norm_map else 0.0
    combined = (0.88 * req_component + pref_bonus) if pref_norm_map else req_component
    return round(min(1.0, combined), 4), matched_all, missing_req


def _assess_degree_eligibility(
    candidate_profile: CandidateStructuredProfile,
    job: Job,
) -> tuple[str, float, float, str]:
    """Detect explicit degree-level eligibility requirements (e.g., PhD-only) without guessing."""
    edu_blob = " ".join(
        f"{e.degree or ''} {e.field_of_study or ''}" for e in candidate_profile.education
    ).lower()
    cand_is_phd = bool(re.search(r"\b(?:ph\.?d|doctorate|doctoral)\b", edu_blob))
    cand_has_masters = bool(re.search(r"\b(?:m\.?tech|m\.?s\.?|msc|m\.?eng|master'?s?)\b", edu_blob))

    title_l = (job.title or "").lower()
    desc_l = (job.description or "").lower()

    # Check title-level PhD requirement
    title_phd_only = bool(re.search(r"\bph\.?d\b", title_l)) and not bool(
        re.search(r"\b(?:b\.?s\.?|b\.?tech|m\.?s\.?|m\.?tech|bachelor|master)\b", title_l)
    )

    # Check explicit qualification lines for PhD-only vs BS/MS/PhD multi-degree eligibility
    phd_only_line = False
    masters_only_line = False
    for line in desc_l.splitlines():
        has_phd = bool(re.search(r"\bph\.?d\b", line))
        has_bs_ms = bool(
            re.search(r"\b(?:b\.?s\.?|b\.?tech|b\.?e\.?|bachelor'?s?|m\.?s\.?|m\.?tech|master'?s?|undergraduate)\b", line)
        )
        if has_phd and not has_bs_ms and any(
            phrase in line
            for phrase in (
                "pursuing a phd", "pursuing a ph.d", "enrolled in a phd",
                "phd candidate", "phd student", "phd in ", "ph.d. in ",
            )
        ):
            phd_only_line = True
        if (
            re.search(r"\bmaster'?s?\s+degree\b", line)
            and not re.search(r"\b(?:b\.?s\.?|b\.?tech|bachelor'?s?|or\s+bs)\b", line)
        ):
            masters_only_line = True

    if (title_phd_only or phd_only_line) and not cand_is_phd:
        return (
            "ineligible_phd_only",
            0.10,
            -0.40,
            "Explicitly requires PhD enrollment/degree; candidate profile lists B.Tech/M.Tech.",
        )
    if masters_only_line and not (cand_has_masters or cand_is_phd):
        return (
            "ineligible_masters_only",
            0.30,
            -0.15,
            "Explicitly requires a Master's degree.",
        )
    return "eligible", 1.0, 0.0, ""


def compute_experience_compatibility(candidate_level: str, job_level: str) -> float:
    """Score experience-level compatibility without penalizing unknown metadata harshly."""
    if candidate_level == "unknown" or job_level == "unknown":
        return 0.60
    c_ord = _EXP_ORDINAL.get(candidate_level)
    j_ord = _EXP_ORDINAL.get(job_level)
    if c_ord is None or j_ord is None:
        return 0.60
    diff = c_ord - j_ord
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.78
    if diff == -1:
        return 0.65
    if abs(diff) == 2:
        return 0.35
    return 0.10


def _infer_candidate_country(
    candidate_profile: CandidateStructuredProfile,
    preferred_locations: list[str],
) -> str | None:
    """Infer candidate country conservatively from explicit education or location hints."""
    clues = list(preferred_locations) + [
        f"{e.institution or ''} {e.degree or ''}" for e in candidate_profile.education
    ]
    blob = " ".join(clues).lower()
    for country, markers in _COUNTRY_MARKERS.items():
        if any(m in blob for m in markers):
            return country
    return None


def _detect_job_country(job_location: str) -> str | None:
    loc_l = (job_location or "").lower()
    for country, markers in _COUNTRY_MARKERS.items():
        if any(m in loc_l for m in markers):
            return country
    return None


def compute_location_compatibility(
    job: Job,
    preferred_locations: list[str],
    preferred_work_modes: list[str],
    candidate_country: str | None = None,
) -> float:
    """Compute location & work-mode compatibility distinguishing local, global remote, and international roles."""
    pref_modes = {m.lower() for m in preferred_work_modes if m}
    pref_locs = [loc.strip() for loc in preferred_locations if loc.strip()]

    mode_score: float | None = None
    if pref_modes:
        if job.work_mode in pref_modes:
            mode_score = 1.0
        elif job.work_mode == "unknown":
            mode_score = 0.50
        elif job.work_mode == "hybrid" and "remote" in pref_modes:
            mode_score = 0.45
        else:
            mode_score = 0.20

    loc_score: float | None = None
    if pref_locs:
        if any(location_matches(job.location, job.work_mode, loc) for loc in pref_locs):
            loc_score = 1.0
        elif job.work_mode == "remote" and "worldwide" in job.location.lower():
            loc_score = 0.85
        else:
            loc_score = 0.25

    if mode_score is not None and loc_score is not None:
        return round(0.5 * mode_score + 0.5 * loc_score, 4)
    if mode_score is not None:
        return round(mode_score, 4)
    if loc_score is not None:
        return round(loc_score, 4)

    # No explicit preference filters: apply realistic geographic & work-authorization awareness
    job_loc_l = (job.location or "").lower()
    job_country = _detect_job_country(job.location)
    desc_l = (job.description or "").lower()
    requires_auth_or_reloc = any(
        p in desc_l for p in ("valid work authorization", "work authorization to work in", "ability to relocate")
    )

    if candidate_country is not None:
        if job_country == candidate_country:
            return 0.95 if job.work_mode in ("remote", "hybrid") else 0.90
        if job.work_mode == "remote":
            if any(w in job_loc_l for w in ("worldwide", "anywhere", "global")) or job_loc_l in ("remote", "unspecified"):
                return 0.85
            # Region-restricted remote (e.g. Remote, US / Remote - Colombia / Remote, UK)
            return 0.42
        if job.work_mode == "hybrid":
            return 0.32 if requires_auth_or_reloc else 0.40
        if job.work_mode == "onsite":
            return 0.22 if requires_auth_or_reloc else 0.28
        return 0.35

    return 0.80 if job.work_mode == "remote" else 0.60


def _extract_job_role_scope(title: str, description: str) -> str:
    """Return job title + core role responsibilities, omitting company-wide boilerplate."""
    lines = [line.strip() for line in (description or "").splitlines() if line.strip()]
    kept: list[str] = []
    in_about = False
    for line in lines:
        low = line.lower().rstrip(":")
        if len(line) <= 65 and low.startswith(("about us", "about zoox", "about cloudflare", "about our internship")):
            in_about = True
            continue
        if len(line) <= 65 and any(
            k in low for k in ("in this role", "what you'll do", "what you will do", "qualifications", "requirements", "who you are", "job description", "overview")
        ):
            in_about = False
        if not in_about and "diverse backgrounds in areas such as" not in low:
            kept.append(line)
    body = " ".join(kept[:35]) if kept else description[:1800]
    return f"{title} {body}".lower()


def compute_role_compatibility(
    job: Job,
    preferred_roles: list[str],
    candidate_profile: CandidateStructuredProfile,
) -> float:
    """Score role compatibility using preferred roles, technical experience, and project domain alignment."""
    title_l = job.title.lower()
    title_tokens = set(re.findall(r"[a-z0-9]+", title_l))

    if any(k in title_l for k in _NON_SOFTWARE_JOB_TITLE_KEYWORDS):
        # Technical candidate compared to non-software / corporate / automotive mechanical roles
        if candidate_profile.skills or candidate_profile.projects:
            return 0.12

    targets = [r.strip() for r in preferred_roles if r.strip()]
    tech_exp = [
        exp for exp in candidate_profile.experience
        if exp.title.strip() and not any(k in exp.title.lower() for k in _NON_TECH_EXPERIENCE_KEYWORDS)
    ]
    if not targets:
        targets = [exp.title.strip() for exp in tech_exp]
    if not targets and candidate_profile.experience_level == "intern":
        targets = ["software engineer intern", "ai engineer intern", "data science intern", "ml engineer intern"]

    # 1. Title overlap score
    title_best = 0.0
    for role in targets:
        role_l = role.lower()
        if role_l in title_l or title_l in role_l:
            title_best = max(title_best, 1.0)
            continue
        r_tokens = set(re.findall(r"[a-z0-9]+", role_l)) - {"the", "and", "of", "for", "at"}
        if r_tokens:
            title_best = max(title_best, len(r_tokens & title_tokens) / len(r_tokens))

    # 2. Project & internship responsibility alignment against job scope
    cand_evidence_texts: list[str] = []
    for exp in tech_exp:
        cand_evidence_texts.append(f"{exp.title} {exp.description or ''}")
    for proj in candidate_profile.projects:
        cand_evidence_texts.append(f"{proj.name} {' '.join(proj.technologies)} {proj.description or ''}")

    domain_score = 0.0
    if cand_evidence_texts:
        cand_blob = " ".join(cand_evidence_texts).lower()
        cand_terms = {
            t for t in re.findall(r"[a-z0-9+#]{3,}", cand_blob)
            if t not in {"the", "and", "for", "with", "using", "from", "into", "that", "this", "built", "based", "across", "multiple"}
        }
        if any(k in cand_blob for k in ("llm", "genai", "langchain", "rag", "chromadb", "agent")):
            cand_terms.update({"ai", "llm", "llms", "agentic", "workflow", "workflows", "automation", "automate", "evaluate", "evaluation"})
        if any(k in cand_blob for k in ("pipeline", "pipelines", "postgresql", "detection", "segmentation", "pytorch")):
            cand_terms.update({"pipeline", "pipelines", "detect", "detection", "classify", "classification", "models", "model", "data"})

        job_scope = _extract_job_role_scope(job.title, job.description)
        job_terms = {
            t for t in re.findall(r"[a-z0-9+#]{3,}", job_scope)
            if t not in {"the", "and", "for", "with", "your", "that", "this", "will", "from", "work", "team", "experience", "role", "skills"}
        }
        focus_terms = (title_tokens & cand_terms) | (
            job_terms & cand_terms & {
                "ai", "ml", "llm", "llms", "rag", "langchain", "langgraph", "agent", "agents", "agentic",
                "python", "sql", "postgresql", "pipeline", "pipelines", "workflow", "workflows",
                "automation", "automate", "triage", "detection", "segmentation", "classification",
                "evaluation", "evaluate", "data", "backend", "api", "apis", "microservices",
                "pytorch", "deep", "learning", "vision", "embeddings", "docker", "intern", "internship",
            }
        )
        if focus_terms:
            domain_score = min(1.0, len(focus_terms) / 7.0)

    combined = 0.45 * title_best + 0.55 * domain_score if cand_evidence_texts else title_best
    return round(max(0.15, min(1.0, combined)), 4)


def _job_role_cluster_key(job: Job) -> str:
    """Group nearly identical multi-location postings from the same company."""
    base_title = re.sub(r"\s*\([^)]{2,45}\)\s*$", "", job.title.strip())
    base_title = re.sub(r"\s*\[[^\]]{2,35}\]\s*$", "", base_title).strip()
    comp_n = re.sub(r"[^a-z0-9]+", " ", job.company.lower()).strip()
    title_n = re.sub(r"[^a-z0-9]+", " ", base_title.lower()).strip()
    return f"{comp_n}|{title_n}"


def _load_latest_feedback(session: Session, candidate_id: int) -> dict[int, FeedbackAction]:
    rows = session.execute(
        select(Feedback)
        .where(Feedback.candidate_id == candidate_id)
        .order_by(Feedback.created_at.asc(), Feedback.id.asc())
    ).scalars().all()
    latest: dict[int, FeedbackAction] = {}
    for row in rows:
        latest[row.job_id] = row.action  # type: ignore[assignment]
    return latest


def _compute_feedback_profiles(
    session: Session,
    feedback_by_job: dict[int, FeedbackAction],
) -> tuple[np.ndarray | None, np.ndarray | None, set[str], set[str]]:
    """Build liked and disliked embedding centroids and company sets from past feedback."""
    if not feedback_by_job:
        return None, None, set(), set()

    job_ids = list(feedback_by_job.keys())
    jobs = {j.id: j for j in session.execute(select(Job).where(Job.id.in_(job_ids))).scalars().all()}
    embs = {
        je.job_id: blob_to_vector(je.embedding_blob)
        for je in session.execute(select(JobEmbedding).where(JobEmbedding.job_id.in_(job_ids))).scalars().all()
    }

    liked_vecs: list[np.ndarray] = []
    disliked_vecs: list[np.ndarray] = []
    liked_companies: set[str] = set()
    disliked_companies: set[str] = set()

    for jid, action in feedback_by_job.items():
        job = jobs.get(jid)
        vec = embs.get(jid)
        if action in ("interested", "saved"):
            if job:
                liked_companies.add(job.company.lower())
            if vec is not None:
                liked_vecs.append(vec)
        elif action == "not_interested":
            if job:
                disliked_companies.add(job.company.lower())
            if vec is not None:
                disliked_vecs.append(vec)

    liked_centroid = np.mean(liked_vecs, axis=0) if liked_vecs else None
    disliked_centroid = np.mean(disliked_vecs, axis=0) if disliked_vecs else None
    return liked_centroid, disliked_centroid, liked_companies, disliked_companies


def rank_jobs_for_candidate(
    session: Session,
    settings: Settings,
    request: RecommendationRequest,
    embedding_client=None,
    groq_client=None,
) -> RecommendationResponse:
    """Compute explainable, personalised compatibility rankings for a candidate."""
    from app.rag import generate_rag_explanation

    candidate = session.get(Candidate, request.candidate_id)
    if candidate is None:
        raise KeyError(f"Candidate {request.candidate_id} not found.")

    profile = CandidateStructuredProfile.model_validate_json(candidate.structured_profile_json)
    prefs = session.get(UserPreference, candidate.id)

    pref_roles = _load_json_list(prefs.preferred_roles_json) if prefs else list(profile.preferred_roles)
    if not pref_roles and profile.preferred_roles:
        pref_roles = list(profile.preferred_roles)

    pref_locations = _load_json_list(prefs.preferred_locations_json) if prefs else list(profile.preferred_locations)
    if not pref_locations and profile.preferred_locations:
        pref_locations = list(profile.preferred_locations)

    pref_work_modes = _load_json_list(prefs.preferred_work_modes_json) if prefs else []
    pref_exp_levels = _load_json_list(prefs.preferred_experience_levels_json) if prefs else []
    effective_cand_exp = pref_exp_levels[0] if pref_exp_levels else candidate.experience_level
    candidate_country = _infer_candidate_country(profile, pref_locations)

    cand_vec: np.ndarray | None = None
    cand_emb = session.execute(
        select(CandidateEmbedding).where(CandidateEmbedding.candidate_id == candidate.id)
    ).scalar_one_or_none()
    if cand_emb is None:
        try:
            cand_emb, _ = embed_candidate_if_changed(session, settings, candidate, embedding_client=embedding_client)
        except Exception:
            cand_emb = None
    if cand_emb is not None:
        cand_vec = blob_to_vector(cand_emb.embedding_blob)

    sem_scores: dict[int, float] = {}
    if cand_vec is not None:
        sem_scores = semantic_search_jobs(
            session,
            settings=settings,
            query_vector=cand_vec,
            location=request.location,
            work_mode=request.work_mode,
            experience_level=request.experience_level,
        )

    active_jobs = session.execute(select(Job).where(Job.is_active == True)).scalars().all()  # noqa: E712
    filtered_jobs = [
        j for j in active_jobs
        if matches_job_filters(j, request.location, request.work_mode, request.experience_level)
    ]

    feedback_by_job = _load_latest_feedback(session, candidate.id)
    liked_centroid, disliked_centroid, liked_companies, disliked_companies = _compute_feedback_profiles(
        session, feedback_by_job
    )
    job_emb_map = {
        je.job_id: blob_to_vector(je.embedding_blob)
        for je in session.execute(
            select(JobEmbedding).where(JobEmbedding.job_id.in_([j.id for j in filtered_jobs] or [-1]))
        ).scalars().all()
    }

    weights = request.weights.normalized()
    ranked_items: list[RankedJobRecommendation] = []
    job_lookup = {j.id: j for j in filtered_jobs}

    for job in filtered_jobs:
        direct_fb = feedback_by_job.get(job.id)
        if request.exclude_not_interested and direct_fb == "not_interested":
            continue

        effective_job_exp = infer_experience_level(
            job.title,
            description=job.description,
            employment_type=job.employment_type,
        )
        if effective_job_exp == "unknown":
            effective_job_exp = job.experience_level

        skill_score, matched_skills, missing_skills = compute_skill_match(profile, job)
        sem_score = sem_scores.get(job.id, 0.0)
        base_exp_score = compute_experience_compatibility(effective_cand_exp, effective_job_exp)
        elig_status, elig_cap, elig_penalty, elig_note = _assess_degree_eligibility(profile, job)
        exp_score = round(min(base_exp_score, elig_cap), 4) if elig_status != "eligible" else base_exp_score

        loc_score = compute_location_compatibility(
            job, pref_locations, pref_work_modes, candidate_country=candidate_country
        )
        role_score = compute_role_compatibility(job, pref_roles, profile)

        # Personalisation adjustment from explicit user feedback
        fb_adj = 0.0
        if direct_fb == "interested":
            fb_adj += 0.06
        elif direct_fb == "saved":
            fb_adj += 0.04
        elif direct_fb == "not_interested":
            fb_adj -= 0.25

        j_vec = job_emb_map.get(job.id)
        if j_vec is not None:
            if liked_centroid is not None and direct_fb not in ("interested", "saved"):
                sim_liked = cosine_similarity(j_vec, liked_centroid)
                if sim_liked > 0.65:
                    fb_adj += 0.07 * ((sim_liked - 0.65) / 0.35)
            if disliked_centroid is not None and direct_fb != "not_interested":
                sim_disliked = cosine_similarity(j_vec, disliked_centroid)
                if sim_disliked > 0.70:
                    fb_adj -= 0.08 * ((sim_disliked - 0.70) / 0.30)

        comp_l = job.company.lower()
        if comp_l in liked_companies and direct_fb is None:
            fb_adj += 0.02
        if comp_l in disliked_companies and direct_fb != "not_interested":
            fb_adj -= 0.04

        fb_adj = round(max(-0.25, min(0.10, fb_adj)), 4)

        weighted_base = (
            weights.skill_match * skill_score
            + weights.semantic_similarity * sem_score
            + weights.experience_compatibility * exp_score
            + weights.location_work_preference * loc_score
            + weights.role_preference * role_score
        )
        final_01 = max(0.0, min(1.0, weighted_base + elig_penalty + fb_adj))
        overall_score = round(final_01 * 100.0, 2)

        breakdown = {
            "skill_match_weighted": round(weights.skill_match * skill_score * 100.0, 2),
            "semantic_similarity_weighted": round(weights.semantic_similarity * sem_score * 100.0, 2),
            "experience_compatibility_weighted": round(weights.experience_compatibility * exp_score * 100.0, 2),
            "location_preference_weighted": round(weights.location_work_preference * loc_score * 100.0, 2),
            "role_preference_weighted": round(weights.role_preference * role_score * 100.0, 2),
            "eligibility_adjustment_points": round(elig_penalty * 100.0, 2),
            "feedback_adjustment_points": round(fb_adj * 100.0, 2),
        }

        matched_str = ", ".join(matched_skills[:6]) if matched_skills else "no direct required-skill overlap detected"
        missing_str = ", ".join(missing_skills[:5]) if missing_skills else "none detected"
        elig_msg = f" Eligibility check: {elig_note}" if elig_note else ""
        fb_note = f" Personalisation adjustment: {fb_adj * 100:+.1f} pts based on your saved/rated jobs." if fb_adj != 0 else ""
        explanation = (
            f"Profile-to-role compatibility score: {overall_score}/100 (weighted skill, semantic, experience, location, and role alignment). "
            f"Matched skills: {matched_str}. Missing required skills: {missing_str}. "
            f"Semantic similarity: {sem_score:.2f}, experience compatibility: {exp_score:.2f}, "
            f"location/work compatibility: {loc_score:.2f}, role alignment: {role_score:.2f}.{elig_msg}{fb_note}"
        )

        ranked_items.append(
            RankedJobRecommendation(
                job_id=job.id,
                title=job.title,
                company=job.company,
                location=job.location,
                work_mode=job.work_mode,  # type: ignore[arg-type]
                experience_level=effective_job_exp,  # type: ignore[arg-type]
                source=job.source,
                application_url=job.application_url,
                overall_score=overall_score,
                matched_skills=matched_skills,
                missing_required_skills=missing_skills,
                semantic_similarity=round(sem_score, 4),
                experience_compatibility=round(exp_score, 4),
                location_compatibility=round(loc_score, 4),
                role_compatibility=round(role_score, 4),
                feedback_adjustment=fb_adj,
                user_feedback=direct_fb,
                score_breakdown=breakdown,
                explanation=explanation,
                rag_explanation=None,
            )
        )

    ranked_items.sort(key=lambda r: r.overall_score, reverse=True)

    # Suppress near-identical multi-location postings from flooding the top-K recommendations
    deduped_items: list[RankedJobRecommendation] = []
    cluster_primary: dict[str, RankedJobRecommendation] = {}
    cluster_alt_locs: dict[str, list[str]] = {}
    for item in ranked_items:
        job_obj = job_lookup[item.job_id]
        ckey = _job_role_cluster_key(job_obj)
        if ckey not in cluster_primary:
            cluster_primary[ckey] = item
            cluster_alt_locs[ckey] = []
            deduped_items.append(item)
        else:
            cluster_alt_locs[ckey].append(f"{item.location} (job_id={item.job_id})")

    for ckey, primary in cluster_primary.items():
        alts = cluster_alt_locs[ckey]
        if alts:
            primary.explanation += f" Also posted for: {', '.join(alts[:3])}."

    top_recs = deduped_items[: request.top_k]

    if request.include_rag_explanations and top_recs:
        for rec in top_recs[: request.rag_top_n]:
            job_obj = job_lookup.get(rec.job_id)
            if job_obj is not None:
                rec.rag_explanation = generate_rag_explanation(
                    candidate=candidate,
                    profile=profile,
                    job=job_obj,
                    ranking=rec,
                    settings=settings,
                    groq_client=groq_client,
                )

    return RecommendationResponse(
        candidate_id=candidate.id,
        weights_used=weights,
        total_candidates_evaluated=len(filtered_jobs),
        recommendations=top_recs,
    )
