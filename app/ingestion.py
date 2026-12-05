"""Real job ingestion connectors (Himalayas, Greenhouse, Lever, manual) and normalization."""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import JobBoardsConfig, Settings, load_job_boards_config
from app.db import Job, JobIndexingMetadata, delete_job_fts, upsert_job_fts, utc_now
from app.logging_utils import get_logger, log_event
from app.schemas import (
    ExperienceLevel,
    JobIngestResponse,
    ManualJobImportRequest,
    NormalizedJob,
    SourceIngestionStats,
    WorkMode,
)

HIMALAYAS_BROWSE_URL = "https://himalayas.app/jobs/api"
HIMALAYAS_SEARCH_URL = "https://himalayas.app/jobs/api/search"
GREENHOUSE_BOARD_URL = "https://boards-api.greenhouse.io/v1/boards/{board}/jobs"
LEVER_POSTINGS_URL = "https://api.lever.co/v0/postings/{site}"
LEVER_EU_POSTINGS_URL = "https://api.eu.lever.co/v0/postings/{site}"

# Canonical tech & specialized engineering skill taxonomy for deterministic extraction & matching
CANONICAL_SKILLS: list[str] = [
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "C", "Go", "Rust",
    "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "SQL", "NoSQL", "Bash",
    "FastAPI", "Django", "Flask", "Spring Boot", "Spring", "Node.js", "Express",
    "React", "Next.js", "Vue", "Angular", "Svelte", "HTML", "CSS", "Tailwind CSS",
    "PostgreSQL", "MySQL", "SQLite", "MongoDB", "Redis", "Elasticsearch", "DynamoDB",
    "Snowflake", "BigQuery", "Databricks", "Kafka", "RabbitMQ", "Spark", "Airflow", "dbt",
    "Docker", "Kubernetes", "Terraform", "Ansible", "AWS", "GCP", "Azure",
    "Linux", "Git", "GitHub Actions", "CI/CD", "Jenkins", "Nginx",
    "GraphQL", "REST", "gRPC", "Microservices",
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "XGBoost", "Pandas", "NumPy", "Matplotlib",
    "Hugging Face", "LangChain", "LangGraph", "ChromaDB", "MONAI", "YOLO", "OpenCV",
    "Streamlit", "BeautifulSoup", "Whisper", "GenAI", "LLM", "RAG", "Agentic AI",
    "NLP", "Computer Vision", "Object Detection", "Image Segmentation", "Anomaly Detection",
    "Time Series", "Machine Learning", "Deep Learning", "Data Analysis",
    "Statistical Modeling", "A/B Testing", "Feature Engineering", "Predictive Modeling",
    "Pytest", "JUnit", "Selenium", "Playwright", "Jira", "Looker", "Tableau",
    # Domain-specific automotive, mechanical & hardware safety engineering tools/standards
    "GD&T", "DFMEA", "DFSS", "APQP", "CAE", "LS-DYNA", "BetaCAE", "Oasys",
    "FMVSS", "ISO 26262", "SOTIF", "ADAS",
]

SKILL_ALIASES: dict[str, str] = {
    "py": "Python",
    "python3": "Python",
    "js": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "golang": "Go",
    "cpp": "C++",
    "c/c++": "C++",
    "csharp": "C#",
    ".net": "C#",
    "dotnet": "C#",
    "nodejs": "Node.js",
    "node": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "nextjs": "Next.js",
    "vuejs": "Vue",
    "vue.js": "Vue",
    "angularjs": "Angular",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mongo": "MongoDB",
    "k8s": "Kubernetes",
    "amazon web services": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "microsoft azure": "Azure",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "scikit-learn": "Scikit-learn",
    "restful": "REST",
    "rest api": "REST",
    "restful apis": "REST",
    "ci cd": "CI/CD",
    "ml": "Machine Learning",
    "llms": "LLM",
    "large language models": "LLM",
    "large language model": "LLM",
    "mistral llm": "LLM",
    "mistral ai": "LLM",
    "generative ai": "GenAI",
    "rag pipeline": "RAG",
    "rag pipelines": "RAG",
    "retrieval augmented generation": "RAG",
    "retrieval-augmented generation": "RAG",
    "huggingface": "Hugging Face",
    "huggingface embeddings": "Hugging Face",
    "multi-agent": "Agentic AI",
    "ai agents": "Agentic AI",
    "agentic": "Agentic AI",
    "agentic workflows": "Agentic AI",
    "llm-based workflow": "Agentic AI",
    "yolo-seg": "YOLO",
    "dino-yolo": "YOLO",
    "yolov8": "YOLO",
    "3d u-net": "Image Segmentation",
    "dino-unet": "Image Segmentation",
    "medical image analysis": "Computer Vision",
    "out-of-distribution detection": "Anomaly Detection",
    "time-series": "Time Series",
    "ls-dyna": "LS-DYNA",
    "dfmeas": "DFMEA",
    "iso 21448": "SOTIF",
}

# Foundational parent competencies supported by concrete tools/projects on a resume
SKILL_IMPLIED_BY: dict[str, tuple[str, ...]] = {
    "PostgreSQL": ("SQL",),
    "MySQL": ("SQL",),
    "SQLite": ("SQL",),
    "Snowflake": ("SQL",),
    "BigQuery": ("SQL",),
    "GenAI": ("LLM",),
    "LangChain": ("LLM", "Agentic AI"),
    "LangGraph": ("LLM", "Agentic AI"),
    "RAG": ("LLM",),
    "ChromaDB": ("LLM", "RAG"),
    "Agentic AI": ("LLM",),
    "YOLO": ("Computer Vision", "Object Detection", "Deep Learning", "Machine Learning"),
    "MONAI": ("Computer Vision", "Image Segmentation", "Deep Learning", "Machine Learning"),
    "Object Detection": ("Computer Vision", "Machine Learning"),
    "Image Segmentation": ("Computer Vision", "Deep Learning", "Machine Learning"),
    "PyTorch": ("Deep Learning", "Machine Learning"),
    "Keras": ("Deep Learning", "Machine Learning"),
    "TensorFlow": ("Deep Learning", "Machine Learning"),
    "XGBoost": ("Machine Learning",),
    "Scikit-learn": ("Machine Learning",),
    "Deep Learning": ("Machine Learning",),
    "Pandas": ("Data Analysis",),
    "NumPy": ("Data Analysis",),
}

_CASE_SENSITIVE_SHORT = {"Go", "C", "R"}


def normalize_skill_name(skill: str) -> str:
    """Map skill variants and aliases to a canonical skill display name."""
    cleaned = " ".join(skill.strip().split())
    lower = cleaned.lower()
    if lower in SKILL_ALIASES:
        return SKILL_ALIASES[lower]
    for canon in CANONICAL_SKILLS:
        if canon.lower() == lower:
            return canon
    return cleaned


def extract_skills_from_text(text: str) -> list[str]:
    """Deterministically extract technical skills from job text using boundary matching."""
    if not text:
        return []

    found: dict[str, str] = {}

    for skill in CANONICAL_SKILLS:
        if skill in _CASE_SENSITIVE_SHORT:
            # Guard short single/two-letter languages against false positives in prose
            if skill == "Go":
                pattern = r"(?<![A-Za-z0-9_])(?:Go|Golang)(?![A-Za-z0-9_])"
                flags = 0
            elif skill == "C":
                pattern = r"(?<![A-Za-z0-9_+#.])C(?![A-Za-z0-9_+#])(?=\s*(?:,|/|and\b|or\b|\bprogramming\b|\blanguage\b|\bdeveloper\b|\bengineer\b))"
                flags = 0
            else:  # R
                pattern = r"(?<![A-Za-z0-9_])R(?=\s*(?:,|/|and\b|\bprogramming\b|\bStudio\b|\bShiny\b))"
                flags = 0
        elif skill in {"C++", "C#"}:
            escaped = re.escape(skill)
            pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
            flags = re.IGNORECASE
        elif skill in {"Node.js", "Next.js", "Scikit-learn", "Tailwind CSS", "Spring Boot", "GitHub Actions", "CI/CD", "LS-DYNA", "ISO 26262", "GD&T"}:
            escaped = re.escape(skill).replace(r"\ ", r"[\s\-]+")
            pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
            flags = re.IGNORECASE
        else:
            escaped = re.escape(skill)
            pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
            flags = re.IGNORECASE

        if re.search(pattern, text, flags):
            found[skill.lower()] = skill

    # Also match key aliases
    for alias, canonical in SKILL_ALIASES.items():
        if len(alias) <= 2 and alias not in {"go", "js", "ts", "ml"}:
            continue
        escaped = re.escape(alias)
        flags = 0 if alias in {"ml"} else re.IGNORECASE
        pattern = rf"(?<![A-Za-z0-9_]){escaped if alias != 'ml' else 'ML'}(?![A-Za-z0-9_])"
        if re.search(pattern, text, flags):
            found[canonical.lower()] = canonical

    return list(found.values())


_REQ_SECTION_RE = re.compile(
    r"^(?:technical\s+qualifications?|minimum\s+qualifications?|qualifications?|requirements?|"
    r"what\s+you(?:'ll|\s+will)\s+need|who\s+you\s+are|must\s+have|required\s+skills|"
    r"in\s+this\s+role.*|what\s+you(?:'ll|\s+will)\s+do|responsibilities|the\s+role)\s*:?$",
    re.IGNORECASE,
)
_PREF_SECTION_RE = re.compile(
    r"^(?:bonus\s+qualifications?|preferred\s+qualifications?|nice\s+to\s+have|preferred|bonus|plus(?:es)?)\s*:?$",
    re.IGNORECASE,
)
_ABOUT_SECTION_RE = re.compile(
    r"^(?:about\s+us|about\s+[a-z0-9 &.\-]+|about\s+our\s+internship.*|compensation|benefits|perks|where\s+you(?:'ll|\s+will)\s+be)\s*:?$",
    re.IGNORECASE,
)
_BOILERPLATE_LINE_RE = re.compile(
    r"(?:collaborate with a team of world-class engineers with diverse backgrounds|"
    r"^about\s+[A-Za-z0-9 &.\-]+\s+(?:is|are|has|builds|was|aims)\b|"
    r"equal opportunity employer|accommodation|compensation|salary range)",
    re.IGNORECASE,
)


_EXAMPLE_CLAUSE_RE = re.compile(
    r"(?:\(\s*e\.?g\.?,?[^)]*\)|\(\s*such\s+as[^)]*\)|\b(?:e\.?g\.?,?|such\s+as)\s+[^.;\n]+)",
    re.IGNORECASE,
)


def extract_job_skill_tiers(title: str, description: str) -> dict[str, list[str]]:
    """Split job text into required vs preferred skill lists, filtering boilerplate and illustrative examples."""
    lines = [line.strip() for line in (description or "").splitlines() if line.strip()]
    buckets: dict[str, list[str]] = {"intro": [], "required": [], "preferred": [], "ignore": []}
    current_bucket = "intro"

    for line in lines:
        clean_hdr = line.rstrip(":").strip()
        if len(line) <= 75 and _PREF_SECTION_RE.match(clean_hdr):
            current_bucket = "preferred"
            continue
        if len(line) <= 75 and _REQ_SECTION_RE.match(clean_hdr):
            current_bucket = "required"
            continue
        if len(line) <= 75 and _ABOUT_SECTION_RE.match(clean_hdr):
            current_bucket = "ignore"
            continue
        if _BOILERPLATE_LINE_RE.search(line):
            buckets["ignore"].append(line)
            continue
        if "(preferred)" in line.lower() or "nice to have" in line.lower():
            buckets["preferred"].append(line)
        else:
            buckets[current_bucket].append(line)

    raw_req_lines = buckets["intro"] + buckets["required"]
    raw_pref_lines = buckets["preferred"]

    # Move illustrative examples ("e.g. Databricks", "such as Jira") to preferred unless stated elsewhere
    core_req_lines: list[str] = []
    example_snippets: list[str] = []
    for line in raw_req_lines:
        for match in _EXAMPLE_CLAUSE_RE.findall(line):
            example_snippets.append(match)
        stripped = _EXAMPLE_CLAUSE_RE.sub("", line).strip()
        if stripped:
            core_req_lines.append(stripped)

    req_text = f"{title}\n" + "\n".join(core_req_lines)
    pref_text = "\n".join(raw_pref_lines + example_snippets)

    required_skills = extract_skills_from_text(req_text)
    req_keys = {s.lower() for s in required_skills}
    preferred_skills = [s for s in extract_skills_from_text(pref_text) if s.lower() not in req_keys]
    return {"required": required_skills, "preferred": preferred_skills}


def clean_html_to_text(raw_html: str) -> str:
    """Convert raw or HTML-escaped markup into readable plain text."""
    if not raw_html:
        return ""
    text = html.unescape(raw_html)
    if "&lt;" in text or "&gt;" in text:
        text = html.unescape(text)
    text = re.sub(r"<\s*br\s*/?\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</\s*(?:p|div|li|h[1-6]|tr|section|article)\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*li[^>]*>", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def infer_experience_level(
    title: str,
    description: str = "",
    seniority_hints: list[str] | None = None,
    employment_type: str | None = None,
) -> ExperienceLevel:
    """Infer normalized experience level from title, API seniority, commitment, and description."""
    title_l = (title or "").lower()
    emp_l = (employment_type or "").lower()
    hints_l = " ".join(seniority_hints or []).lower()

    if any(k in title_l for k in ("intern", "internship", "co-op", "coop")) or "intern" in emp_l:
        return "intern"
    if any(k in title_l for k in ("principal", "staff", "distinguished", "vp ", "head of", "director", "engineering manager", "tech lead", "team lead")) or any(
        k in hints_l for k in ("director", "executive", "manager", "lead")
    ):
        return "lead"
    if any(k in title_l for k in ("senior", "sr.", "sr ", "iii", "iv")) or "senior" in hints_l:
        return "senior"
    if any(k in title_l for k in ("junior", "jr.", "jr ", "entry", "new grad", "graduate", "associate", "apprentice")) or "entry" in hints_l:
        return "entry"
    if "mid" in hints_l or re.search(r"\b(?:ii|level 2|2)\b", title_l):
        return "mid"

    # Fall back to years-of-experience phrasing in description
    years_matches = re.findall(
        r"\b(\d{1,2})\s*(?:\+|to|\-)?\s*\d{0,2}\s*\+?\s*years?\b[^.\n]{0,85}\bexperience\b",
        description.lower(),
    )
    if years_matches:
        min_years = min(int(y) for y in years_matches)
        if min_years <= 1:
            return "entry"
        if min_years <= 4:
            return "mid"
        if min_years <= 7:
            return "senior"
        return "lead"

    if any(k in title_l for k in ("engineer", "developer", "scientist", "analyst", "architect")):
        return "mid"
    return "unknown"


def infer_work_mode(
    source: str,
    location: str,
    title: str = "",
    workplace_type: str | None = None,
    description: str = "",
) -> WorkMode:
    """Infer remote/hybrid/onsite work mode from structured metadata and text."""
    wp = (workplace_type or "").strip().lower()
    if wp in {"remote", "hybrid", "onsite", "on-site"}:
        return "onsite" if wp == "on-site" else wp  # type: ignore[return-value]

    loc_title = f"{location} {title}".lower()
    if "hybrid" in loc_title:
        return "hybrid"
    if any(k in loc_title for k in ("on-site", "onsite", "in-office", "in office")):
        return "onsite"
    if "remote" in loc_title or source == "himalayas":
        return "remote"

    desc_l = description[:1500].lower()
    if "hybrid" in desc_l:
        return "hybrid"
    if "remote" in desc_l and "not remote" not in desc_l and "no remote" not in desc_l:
        return "remote"
    if any(k in desc_l for k in ("on-site", "onsite", "in office")):
        return "onsite"
    return "unknown"


def _compute_content_hash(
    title: str,
    company: str,
    location: str,
    work_mode: str,
    experience_level: str,
    description: str,
) -> str:
    payload = "|".join([
        title.strip(),
        company.strip(),
        location.strip(),
        work_mode.strip(),
        experience_level.strip(),
        description.strip(),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compute_dedup_key(company: str, title: str, application_url: str, location: str) -> str:
    comp_n = re.sub(r"[^a-z0-9]+", " ", company.lower()).strip()
    title_n = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    parsed = urlparse(application_url or "")
    url_norm = f"{parsed.netloc.lower()}{parsed.path.rstrip('/').lower()}" if parsed.netloc else ""
    loc_n = re.sub(r"[^a-z0-9]+", " ", location.lower()).strip()
    anchor = url_norm or loc_n
    raw = f"{comp_n}|{title_n}|{anchor}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _parse_datetime(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _http_get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    max_retries: int = 2,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, params=params, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                delay = min(float(retry_after), 8.0) if retry_after and retry_after.isdigit() else 1.5 * (2**attempt)
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            last_exc = exc
            if attempt < max_retries and isinstance(exc, httpx.TransportError):
                time.sleep(1.0 * (2**attempt))
                continue
            raise
    raise RuntimeError(f"GET {url} failed: {last_exc}")


# ---------------------------------------------------------------------------
# Source Connectors
# ---------------------------------------------------------------------------


def _normalize_himalayas_item(raw: dict[str, Any]) -> NormalizedJob | None:
    guid = str(raw.get("guid") or raw.get("applicationLink") or "").strip()
    title = str(raw.get("title") or "").strip()
    company = str(raw.get("companyName") or "").strip()
    if not guid or not title or not company:
        return None

    desc_html = raw.get("description") or raw.get("excerpt") or ""
    description = clean_html_to_text(str(desc_html))
    if not description:
        description = str(raw.get("excerpt") or title).strip()

    loc_list = raw.get("locationRestrictions") or []
    location = "Remote - " + ", ".join(str(x) for x in loc_list if x) if loc_list else "Remote - Worldwide"
    seniority = [str(s) for s in (raw.get("seniority") or []) if s]
    employment_type = raw.get("employmentType")
    work_mode = infer_work_mode("himalayas", location, title=title, description=description)
    exp_level = infer_experience_level(title, description=description, seniority_hints=seniority, employment_type=employment_type)

    salary_info = None
    if raw.get("minSalary") is not None or raw.get("maxSalary") is not None:
        salary_info = {
            "min": raw.get("minSalary"),
            "max": raw.get("maxSalary"),
            "period": raw.get("salaryPeriod"),
            "currency": raw.get("currency"),
        }

    pub_dt = _parse_datetime(raw.get("pubDate"))
    exp_dt = _parse_datetime(raw.get("expiryDate"))
    now = utc_now()
    is_active = True if (exp_dt is None or exp_dt > now) else False
    app_url = str(raw.get("applicationLink") or guid)
    skills = extract_job_skill_tiers(title, description)["required"]

    return NormalizedJob(
        external_id=guid,
        dedup_key=_compute_dedup_key(company, title, app_url, location),
        source="himalayas",
        source_board="public_api",
        title=title,
        company=company,
        location=location,
        work_mode=work_mode,
        experience_level=exp_level,
        employment_type=str(employment_type) if employment_type else None,
        description=description,
        required_skills=skills,
        application_url=app_url,
        salary_info=salary_info,
        posted_at=pub_dt,
        source_updated_at=pub_dt,
        expires_at=exp_dt,
        content_hash=_compute_content_hash(title, company, location, work_mode, exp_level, description),
        is_active=is_active,
    )


def fetch_himalayas_jobs(
    client: httpx.Client,
    settings: Settings,
    board_cfg: JobBoardsConfig,
    max_override: int | None = None,
) -> tuple[list[NormalizedJob], bool]:
    """Fetch real remote jobs from Himalayas browse (cursor) and search endpoints."""
    headers = {"Authorization": f"Bearer {settings.himalayas_api_key}"} if settings.himalayas_api_key else {}
    seen_guids: set[str] = set()
    jobs: list[NormalizedJob] = []

    browse_limit = min(max_override or board_cfg.himalayas_browse_limit, 50)
    cursor: str | None = None
    for _ in range(max(board_cfg.himalayas_browse_pages, 0)):
        params: dict[str, Any] = {"limit": browse_limit}
        if cursor:
            params["cursor"] = cursor
        data = _http_get_json(client, HIMALAYAS_BROWSE_URL, params=params, headers=headers, max_retries=settings.max_retries)
        for item in data.get("jobs") or []:
            norm = _normalize_himalayas_item(item)
            if norm and norm.external_id not in seen_guids:
                seen_guids.add(norm.external_id)
                jobs.append(norm)
        cursor = data.get("nextCursor")
        if not cursor:
            break
        time.sleep(0.25)

    for query in board_cfg.himalayas_search_queries:
        for page_idx in range(max(board_cfg.himalayas_search_pages, 0)):
            params = {"q": query, "limit": browse_limit, "offset": page_idx * 20}
            data = _http_get_json(client, HIMALAYAS_SEARCH_URL, params=params, headers=headers, max_retries=settings.max_retries)
            batch = data.get("jobs") or []
            for item in batch[:browse_limit]:
                norm = _normalize_himalayas_item(item)
                if norm and norm.external_id not in seen_guids:
                    seen_guids.add(norm.external_id)
                    jobs.append(norm)
            if len(batch) < 20:
                break
            time.sleep(0.25)

    if max_override is not None:
        jobs = jobs[:max_override]
    return jobs, False


def _normalize_greenhouse_item(raw: dict[str, Any], board_token: str) -> NormalizedJob | None:
    job_id = raw.get("id")
    title = str(raw.get("title") or "").strip()
    if job_id is None or not title:
        return None

    company = str(raw.get("company_name") or board_token.replace("-", " ").title()).strip()
    loc_obj = raw.get("location") or {}
    location = str(loc_obj.get("name") or "Unspecified").strip() if isinstance(loc_obj, dict) else "Unspecified"
    description = clean_html_to_text(str(raw.get("content") or ""))
    if not description:
        depts = ", ".join(d.get("name", "") for d in (raw.get("departments") or []) if isinstance(d, dict))
        description = f"{title} at {company}. Departments: {depts}".strip()

    app_url = str(raw.get("absolute_url") or "")
    work_mode = infer_work_mode("greenhouse", location, title=title, description=description)
    exp_level = infer_experience_level(title, description=description)
    emp_type = "Internship" if exp_level == "intern" else "Full-time"
    skills = extract_job_skill_tiers(title, description)["required"]

    return NormalizedJob(
        external_id=str(job_id),
        dedup_key=_compute_dedup_key(company, title, app_url, location),
        source="greenhouse",
        source_board=board_token,
        title=title,
        company=company,
        location=location,
        work_mode=work_mode,
        experience_level=exp_level,
        employment_type=emp_type,
        description=description,
        required_skills=skills,
        application_url=app_url,
        salary_info=None,
        posted_at=_parse_datetime(raw.get("first_published")),
        source_updated_at=_parse_datetime(raw.get("updated_at")),
        expires_at=_parse_datetime(raw.get("application_deadline")),
        content_hash=_compute_content_hash(title, company, location, work_mode, exp_level, description),
        is_active=True,
    )


def fetch_greenhouse_jobs(
    client: httpx.Client,
    board_token: str,
    settings: Settings,
    max_jobs: int | None = None,
) -> tuple[list[NormalizedJob], bool]:
    """Fetch jobs from Greenhouse Job Board v1 API for a given board token."""
    url = GREENHOUSE_BOARD_URL.format(board=board_token)
    data = _http_get_json(client, url, params={"content": "true"}, max_retries=settings.max_retries)
    raw_jobs = data.get("jobs") or []
    truncated = max_jobs is not None and len(raw_jobs) > max_jobs
    selected = raw_jobs[:max_jobs] if max_jobs is not None else raw_jobs

    jobs: list[NormalizedJob] = []
    for item in selected:
        norm = _normalize_greenhouse_item(item, board_token)
        if norm:
            jobs.append(norm)
    return jobs, not truncated


def _normalize_lever_item(raw: dict[str, Any], site: str) -> NormalizedJob | None:
    job_id = str(raw.get("id") or "").strip()
    title = str(raw.get("text") or "").strip()
    if not job_id or not title:
        return None

    company = site.replace("-", " ").title()
    categories = raw.get("categories") or {}
    location = str(categories.get("location") or "").strip()
    if not location:
        all_locs = categories.get("allLocations") or []
        location = ", ".join(str(x) for x in all_locs if x) or str(raw.get("country") or "Unspecified")

    commitment = categories.get("commitment")
    desc_sections: list[str] = []
    for field_name in ("openingPlain", "descriptionBodyPlain", "descriptionPlain"):
        val = str(raw.get(field_name) or "").strip()
        if val and val not in desc_sections:
            desc_sections.append(val)
    for lst in raw.get("lists") or []:
        if isinstance(lst, dict):
            heading = str(lst.get("text") or "").strip()
            body = clean_html_to_text(str(lst.get("content") or ""))
            if heading or body:
                desc_sections.append(f"{heading}\n{body}".strip())
    add_plain = str(raw.get("additionalPlain") or "").strip()
    if add_plain:
        desc_sections.append(add_plain)

    description = "\n\n".join(s for s in desc_sections if s).strip() or title
    app_url = str(raw.get("applyUrl") or raw.get("hostedUrl") or "")
    work_mode = infer_work_mode(
        "lever",
        location,
        title=title,
        workplace_type=raw.get("workplaceType"),
        description=description,
    )
    exp_level = infer_experience_level(title, description=description, employment_type=commitment)
    skills = extract_job_skill_tiers(title, description)["required"]

    return NormalizedJob(
        external_id=job_id,
        dedup_key=_compute_dedup_key(company, title, app_url, location),
        source="lever",
        source_board=site,
        title=title,
        company=company,
        location=location,
        work_mode=work_mode,
        experience_level=exp_level,
        employment_type=str(commitment) if commitment else None,
        description=description,
        required_skills=skills,
        application_url=app_url,
        salary_info=None,
        posted_at=_parse_datetime(raw.get("createdAt")),
        source_updated_at=_parse_datetime(raw.get("createdAt")),
        expires_at=None,
        content_hash=_compute_content_hash(title, company, location, work_mode, exp_level, description),
        is_active=True,
    )


def fetch_lever_jobs(
    client: httpx.Client,
    site: str,
    settings: Settings,
    max_jobs: int | None = None,
) -> tuple[list[NormalizedJob], bool]:
    """Fetch postings from Lever Postings v0 API with skip/limit pagination."""
    page_size = min(max_jobs or 50, 50)
    skip = 0
    raw_items: list[dict[str, Any]] = []
    reached_end = False
    base_url = LEVER_POSTINGS_URL.format(site=site)

    while True:
        try:
            batch = _http_get_json(
                client,
                base_url,
                params={"mode": "json", "limit": page_size, "skip": skip},
                max_retries=settings.max_retries,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404 and skip == 0 and base_url == LEVER_POSTINGS_URL.format(site=site):
                base_url = LEVER_EU_POSTINGS_URL.format(site=site)
                batch = _http_get_json(
                    client,
                    base_url,
                    params={"mode": "json", "limit": page_size, "skip": skip},
                    max_retries=settings.max_retries,
                )
            else:
                raise

        if not isinstance(batch, list) or not batch:
            reached_end = True
            break

        raw_items.extend(batch)
        if len(batch) < page_size:
            reached_end = True
            break
        if max_jobs is not None and len(raw_items) >= max_jobs:
            raw_items = raw_items[:max_jobs]
            reached_end = False
            break
        skip += len(batch)
        time.sleep(0.2)

    jobs: list[NormalizedJob] = []
    for item in raw_items:
        norm = _normalize_lever_item(item, site)
        if norm:
            jobs.append(norm)
    return jobs, reached_end


# ---------------------------------------------------------------------------
# Persistence, Deduplication & Refresh Pipeline
# ---------------------------------------------------------------------------


def upsert_normalized_jobs(
    session: Session,
    normalized_jobs: list[NormalizedJob],
    source: str,
    source_board: str,
    is_full_snapshot: bool = False,
) -> tuple[SourceIngestionStats, list[Job]]:
    """Insert/update normalized jobs, deduplicate, expire missing jobs, and sync FTS5."""
    stats = SourceIngestionStats(
        source=source,
        source_board=source_board,
        status="ok",
        fetched=len(normalized_jobs),
    )
    now = utc_now()
    changed_or_new_jobs: list[Job] = []
    seen_external_ids: set[str] = set()

    for nj in normalized_jobs:
        seen_external_ids.add(nj.external_id)
        existing = session.execute(
            select(Job).where(Job.source == nj.source, Job.external_id == nj.external_id)
        ).scalar_one_or_none()

        if existing is None:
            # Cross-source or manual duplicate detection via dedup_key
            dup = session.execute(
                select(Job).where(Job.dedup_key == nj.dedup_key, Job.is_active == True)  # noqa: E712
            ).scalar_one_or_none()
            if dup is not None:
                stats.duplicates_skipped += 1
                dup.last_seen_at = now
                continue

            job = Job(
                external_id=nj.external_id,
                dedup_key=nj.dedup_key,
                source=nj.source,
                source_board=nj.source_board,
                title=nj.title,
                company=nj.company,
                location=nj.location,
                work_mode=nj.work_mode,
                experience_level=nj.experience_level,
                employment_type=nj.employment_type,
                description=nj.description,
                required_skills_json=json.dumps(nj.required_skills),
                application_url=nj.application_url,
                salary_info_json=json.dumps(nj.salary_info) if nj.salary_info else None,
                posted_at=nj.posted_at,
                source_updated_at=nj.source_updated_at,
                expires_at=nj.expires_at,
                content_hash=nj.content_hash,
                is_active=nj.is_active,
                last_seen_at=now,
            )
            session.add(job)
            session.flush()
            upsert_job_fts(
                session,
                job_id=job.id,
                title=job.title,
                company=job.company,
                location=job.location,
                description=job.description,
                required_skills=nj.required_skills,
                is_active=job.is_active,
            )
            stats.created += 1
            if job.is_active:
                changed_or_new_jobs.append(job)
        else:
            content_changed = existing.content_hash != nj.content_hash
            status_changed = existing.is_active != nj.is_active
            url_changed = existing.application_url != nj.application_url
            existing.last_seen_at = now
            if content_changed or status_changed or url_changed:
                existing.dedup_key = nj.dedup_key
                existing.title = nj.title
                existing.company = nj.company
                existing.location = nj.location
                existing.work_mode = nj.work_mode
                existing.experience_level = nj.experience_level
                existing.employment_type = nj.employment_type
                existing.description = nj.description
                existing.required_skills_json = json.dumps(nj.required_skills)
                existing.application_url = nj.application_url
                existing.salary_info_json = json.dumps(nj.salary_info) if nj.salary_info else None
                existing.posted_at = nj.posted_at or existing.posted_at
                existing.source_updated_at = nj.source_updated_at
                existing.expires_at = nj.expires_at
                existing.content_hash = nj.content_hash
                existing.is_active = nj.is_active
                existing.updated_at = now
                upsert_job_fts(
                    session,
                    job_id=existing.id,
                    title=existing.title,
                    company=existing.company,
                    location=existing.location,
                    description=existing.description,
                    required_skills=nj.required_skills,
                    is_active=existing.is_active,
                )
                stats.updated += 1
                if existing.is_active and content_changed:
                    changed_or_new_jobs.append(existing)
            else:
                stats.unchanged += 1

    # Deactivate jobs confirmed expired by timestamp or removed from an untruncated full board snapshot
    active_board_jobs = session.execute(
        select(Job).where(Job.source == source, Job.source_board == source_board, Job.is_active == True)  # noqa: E712
    ).scalars().all()

    for active_job in active_board_jobs:
        expired_by_date = active_job.expires_at is not None and active_job.expires_at.replace(tzinfo=timezone.utc) <= now
        removed_from_board = is_full_snapshot and (active_job.external_id not in seen_external_ids)
        if expired_by_date or removed_from_board:
            active_job.is_active = False
            active_job.updated_at = now
            delete_job_fts(session, active_job.id)
            stats.deactivated += 1

    # Update indexing metadata
    meta = session.execute(
        select(JobIndexingMetadata).where(
            JobIndexingMetadata.source == source,
            JobIndexingMetadata.source_board == source_board,
        )
    ).scalar_one_or_none()
    if meta is None:
        meta = JobIndexingMetadata(source=source, source_board=source_board)
        session.add(meta)

    meta.last_refreshed_at = now
    meta.last_success_at = now
    meta.status = "ok"
    meta.fetched_count = stats.fetched
    meta.created_count = stats.created
    meta.updated_count = stats.updated
    meta.deactivated_count = stats.deactivated
    meta.error_message = None

    session.commit()
    return stats, changed_or_new_jobs


def _record_source_error(session: Session, source: str, source_board: str, error_msg: str) -> SourceIngestionStats:
    now = utc_now()
    meta = session.execute(
        select(JobIndexingMetadata).where(
            JobIndexingMetadata.source == source,
            JobIndexingMetadata.source_board == source_board,
        )
    ).scalar_one_or_none()
    if meta is None:
        meta = JobIndexingMetadata(source=source, source_board=source_board)
        session.add(meta)
    meta.last_refreshed_at = now
    meta.status = "error"
    meta.error_message = error_msg[:1000]
    session.commit()
    return SourceIngestionStats(source=source, source_board=source_board, status="error", error=error_msg)


def run_job_ingestion(
    session: Session,
    settings: Settings,
    sources: list[str] | None = None,
    max_jobs_per_board: int | None = None,
    generate_embeddings: bool = True,
    http_client: httpx.Client | None = None,
) -> JobIngestResponse:
    """Ingest or refresh jobs from configured sources and selectively embed new/changed jobs."""
    from app.retrieval import embed_jobs_if_changed

    logger = get_logger("app.ingestion", settings.log_level)
    board_cfg = load_job_boards_config(settings.job_boards_config_path)
    target_sources = set(sources or ["himalayas", "greenhouse", "lever"])
    max_per_board = max_jobs_per_board if max_jobs_per_board is not None else board_cfg.max_jobs_per_board

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=httpx.Timeout(connect=10.0, read=settings.request_timeout_seconds, write=10.0, pool=10.0),
        headers={"User-Agent": "JobSystem-SDE-Project/1.0"},
    )

    source_results: list[SourceIngestionStats] = []
    jobs_needing_embeddings: list[Job] = []

    try:
        if "himalayas" in target_sources and board_cfg.himalayas_enabled:
            try:
                norm_jobs, full_snap = fetch_himalayas_jobs(client, settings, board_cfg, max_override=max_per_board)
                stats, changed = upsert_normalized_jobs(session, norm_jobs, "himalayas", "public_api", full_snap)
                source_results.append(stats)
                jobs_needing_embeddings.extend(changed)
            except Exception as exc:
                log_event(logger, logging.WARNING, "Himalayas ingestion failed", error=str(exc))
                source_results.append(_record_source_error(session, "himalayas", "public_api", str(exc)))

        if "greenhouse" in target_sources:
            for board in board_cfg.greenhouse_boards:
                try:
                    norm_jobs, full_snap = fetch_greenhouse_jobs(client, board, settings, max_jobs=max_per_board)
                    stats, changed = upsert_normalized_jobs(session, norm_jobs, "greenhouse", board, full_snap)
                    source_results.append(stats)
                    jobs_needing_embeddings.extend(changed)
                except Exception as exc:
                    log_event(logger, logging.WARNING, "Greenhouse ingestion failed", board=board, error=str(exc))
                    source_results.append(_record_source_error(session, "greenhouse", board, str(exc)))

        if "lever" in target_sources:
            for site in board_cfg.lever_sites:
                try:
                    norm_jobs, full_snap = fetch_lever_jobs(client, site, settings, max_jobs=max_per_board)
                    stats, changed = upsert_normalized_jobs(session, norm_jobs, "lever", site, full_snap)
                    source_results.append(stats)
                    jobs_needing_embeddings.extend(changed)
                except Exception as exc:
                    log_event(logger, logging.WARNING, "Lever ingestion failed", site=site, error=str(exc))
                    source_results.append(_record_source_error(session, "lever", site, str(exc)))
    finally:
        if owns_client:
            client.close()

    total_embedded = 0
    if generate_embeddings:
        # Also pick up any active jobs missing embeddings from earlier partial runs
        try:
            total_embedded = embed_jobs_if_changed(session, settings, only_jobs=None)
        except Exception as exc:
            log_event(logger, logging.WARNING, "Job embedding generation encountered error", error=str(exc))

    # Attribute embedded count summary across ok sources
    if total_embedded and source_results:
        for res in source_results:
            if res.status == "ok":
                res.embedded = res.created + res.updated

    return JobIngestResponse(
        total_fetched=sum(r.fetched for r in source_results),
        total_created=sum(r.created for r in source_results),
        total_updated=sum(r.updated for r in source_results),
        total_deactivated=sum(r.deactivated for r in source_results),
        total_embedded=total_embedded,
        source_results=source_results,
    )


def import_manual_job(
    session: Session,
    settings: Settings,
    payload: ManualJobImportRequest,
) -> tuple[Job, bool]:
    """Normalize and store a manually submitted job description."""
    from app.retrieval import embed_jobs_if_changed

    description = clean_html_to_text(payload.description)
    work_mode = payload.work_mode or infer_work_mode("manual", payload.location, title=payload.title, description=description)
    exp_level = payload.experience_level or infer_experience_level(
        payload.title, description=description, employment_type=payload.employment_type
    )
    skills = (
        [normalize_skill_name(s) for s in payload.required_skills if s.strip()]
        if payload.required_skills
        else extract_job_skill_tiers(payload.title, description)["required"]
    )
    ext_id = payload.external_id or (
        "manual:" + hashlib.sha256(f"{payload.company}|{payload.title}|{description[:300]}".encode("utf-8")).hexdigest()[:20]
    )
    norm = NormalizedJob(
        external_id=ext_id,
        dedup_key=_compute_dedup_key(payload.company, payload.title, payload.application_url, payload.location),
        source="manual",
        source_board="manual_import",
        title=payload.title.strip(),
        company=payload.company.strip(),
        location=payload.location.strip(),
        work_mode=work_mode,
        experience_level=exp_level,
        employment_type=payload.employment_type,
        description=description,
        required_skills=list(dict.fromkeys(skills)),
        application_url=payload.application_url.strip(),
        salary_info=None,
        posted_at=utc_now(),
        source_updated_at=utc_now(),
        expires_at=None,
        content_hash=_compute_content_hash(
            payload.title.strip(), payload.company.strip(), payload.location.strip(), work_mode, exp_level, description
        ),
        is_active=True,
    )

    stats, _ = upsert_normalized_jobs(session, [norm], "manual", "manual_import", is_full_snapshot=False)
    job = session.execute(
        select(Job).where(Job.dedup_key == norm.dedup_key).order_by(Job.id.asc())
    ).scalar_one()

    embedded = False
    if payload.generate_embedding:
        embed_jobs_if_changed(session, settings, only_jobs=[job])
        session.refresh(job)
        embedded = job.embedding is not None

    return job, embedded or (stats.unchanged > 0 and job.embedding is not None)
