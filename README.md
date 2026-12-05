# Meridian: AI-Powered Job Discovery and Recommendation System

Meridian is an end-to-end job matching and career research platform that connects candidate resumes to real job postings through structured profile extraction, hybrid semantic and keyword retrieval, explainable weighted ranking, evidence-grounded Retrieval-Augmented Generation (RAG), and a tool-calling conversational career assistant.

## Table of Contents

- [1. Problem Statement and Approach](#1-problem-statement-and-approach)
- [2. Implemented Features](#2-implemented-features)
- [3. System Architecture](#3-system-architecture)
- [4. Recommendation Methodology](#4-recommendation-methodology)
- [5. RAG Explanations and AI Career Assistant](#5-rag-explanations-and-ai-career-assistant)
- [6. Job Data Sources and Dynamic Indexing](#6-job-data-sources-and-dynamic-indexing)
- [7. Technology Stack](#7-technology-stack)
- [8. Project Structure](#8-project-structure)
- [9. Installation and Setup](#9-installation-and-setup)
- [10. Environment Variables](#10-environment-variables)
- [11. API Documentation](#11-api-documentation)
- [12. Testing and Evaluation](#12-testing-and-evaluation)
- [13. Screenshots](#13-screenshots)
- [14. Known Limitations and Future Improvements](#14-known-limitations-and-future-improvements)

---

## 1. Problem Statement and Approach

Traditional job search relies heavily on exact keyword filters and opaque recommendation feeds. Candidates with strong project or internship backgrounds frequently miss relevant roles when resumes use synonymous terminology (such as `LangChain` and `GenAI` instead of `LLM`, or `PostgreSQL` instead of `SQL`), while broad semantic similarity alone often surfaces senior, PhD-only, or non-software postings based on shared buzzwords in company descriptions.

Meridian addresses this with a transparent multi-stage pipeline backed by SQLite:

1. **Factual resume extraction**: Parses uploaded PDF and DOCX resumes locally, then uses Groq structured JSON generation with Pydantic validation to record skills, frameworks, education, work history, and projects without inventing missing facts.
2. **Dual-index retrieval**: Combines Google Gemini `gemini-embedding-001` vectors (via NumPy cosine similarity) with a SQLite FTS5 BM25 keyword index so searches capture both exact technologies and semantic context.
3. **Explainable weighted scoring**: Evaluates skill overlap (required vs. preferred), semantic similarity, experience and degree eligibility, geographic/work-mode feasibility, project-to-role alignment, and user feedback into a transparent breakdown out of 100.
4. **Grounded explanations and agent tools**: Retrieves verbatim resume evidence for RAG explanations and exposes four strictly validated Python tools to a conversational assistant with persistent memory.

---

## 2. Implemented Features

- **Resume Upload and Parsing**: Accepts `.pdf` (PyMuPDF) and `.docx` (python-docx, including table cells) uploads up to 10 MB via `POST /api/v1/resume/upload`, rejecting invalid, empty, or unreadable files.
- **Structured Profile Extraction**: Uses Groq JSON output and `CandidateStructuredProfile` validation to extract `skills`, `frameworks_tools`, `education`, `experience` (with `is_internship`), `projects`, `certifications`, `experience_level`, and explicitly stated `preferred_roles` and `preferred_locations`.
- **Gemini Semantic Embeddings**: Generates `gemini-embedding-001` vectors (`RETRIEVAL_QUERY` for candidates and search queries; `RETRIEVAL_DOCUMENT` in 20-item batches for jobs) stored as `float32` BLOBs in SQLite and recomputed only when the underlying `content_hash` or model changes.
- **SQLite Storage with FTS5 Keyword Search**: Stores candidates, jobs, embeddings, preferences, feedback, conversation history, and source indexing metadata in SQLite (`WAL` mode, foreign keys enabled) alongside a `jobs_fts` virtual table (`porter unicode61` tokenizer) supporting weighted BM25 search.
- **Semantic and Hybrid Job Retrieval**: Computes vectorized NumPy cosine similarity across active filtered jobs and fuses normalized semantic and FTS5 keyword scores in `POST /api/v1/jobs/search` with location, work-mode, and experience-level filters.
- **Explainable Job Ranking and Skill Gap Analysis**: Ranks active jobs using configurable weights (`40%` skill match, `20%` semantic similarity, `15%` experience compatibility, `10%` location/work preference, `15%` role preference), returning `matched_skills`, `missing_required_skills`, `score_breakdown`, and human-readable explanations.
- **Eligibility, Location Realism, and Near-Duplicate Suppression**: Detects explicit PhD-only and Master's-only requirements, filters company intro boilerplate during job skill extraction, distinguishes local vs. global remote vs. international hybrid/on-site postings, and collapses multi-location clones of the same role in top recommendations.
- **RAG Recommendation Explanations**: Retrieves matching resume lines, structured profile facts, job excerpts, and computed skill metrics from SQLite to generate grounded explanations via Groq (`verify_groundedness` checks against unsupported claims and prohibited hiring-probability phrasing, with deterministic fallback if Groq fails).
- **AI Career Assistant with Native Tool Calling**: Connects `POST /api/v1/agent/chat` to Groq chat completions using four allowlisted, Pydantic-validated Python tools (`get_candidate_profile`, `search_jobs`, `get_job_details`, `compare_jobs`), candidate isolation checks, and a 5-iteration execution limit.
- **Persistent Preferences and Feedback Personalisation**: Persists conversation turns, referenced job IDs (for follow-up requests such as comparing the first two jobs), explicit chat preference updates (`user_preferences`), and `interested` / `saved` / `not_interested` feedback (`feedback`) used to adjust subsequent recommendations.
- **Real Job Ingestion and Manual Import**: Fetches and normalizes active listings from Himalayas, Greenhouse, and Lever (`POST /api/v1/jobs/ingest`, `POST /api/v1/jobs/refresh`) as well as manual job imports (`POST /api/v1/jobs/import`).
- **Responsive Web Workspace**: Vanilla HTML, CSS, and JavaScript interface served by FastAPI at `/` with four views (Overview, Discover Jobs, My Profile, Career Assistant), contextual loading feedback, and desktop/mobile layouts.

---

## 3. System Architecture

### A. High-Level System Architecture

```mermaid
flowchart TB
    UI["Web Frontend (HTML, CSS, JavaScript)"] --> API["FastAPI Application (app/main.py)"]

    subgraph Services["Application Services"]
        ResumeSvc["Resume Service (app/resume.py)"]
        IngestSvc["Ingestion Service (app/ingestion.py)"]
        RetrievalSvc["Retrieval Service (app/retrieval.py)"]
        RankingSvc["Ranking & RAG Services (app/ranking.py, app/rag.py)"]
        AgentSvc["Agent & Memory Service (app/agent.py)"]
    end

    API --> ResumeSvc
    API --> IngestSvc
    API --> RetrievalSvc
    API --> RankingSvc
    API --> AgentSvc

    ResumeSvc --> Groq["Groq Chat Completions API"]
    RankingSvc --> Groq
    AgentSvc --> Groq
    AgentSvc --> RetrievalSvc
    AgentSvc --> RankingSvc

    RetrievalSvc --> Gemini["Gemini API (gemini-embedding-001)"]
    RetrievalSvc --> NumPy["NumPy Cosine Similarity"]

    IngestSvc --> Sources["External Job APIs (Himalayas, Greenhouse, Lever)"]
    IngestSvc --> RetrievalSvc

    ResumeSvc --> DB[("SQLite Database + FTS5 Virtual Table")]
    IngestSvc --> DB
    RetrievalSvc --> DB
    RankingSvc --> DB
    AgentSvc --> DB
```

### B. Resume Processing Workflow

```mermaid
flowchart LR
    Upload["PDF or DOCX Upload"] --> Extract["PyMuPDF / python-docx Text Extraction"]
    Extract --> Validate["Size & Readability Validation"]
    Validate --> GroqParse["Groq JSON Structured Extraction"]
    GroqParse --> Schema["CandidateStructuredProfile Validation"]
    Schema --> Embed["Gemini gemini-embedding-001 (RETRIEVAL_QUERY)"]
    Schema --> StoreDB[("SQLite: candidates & user_preferences")]
    Embed --> StoreVec[("SQLite: candidate_embeddings")]
```

### C. Job Recommendation and Search Workflow

```mermaid
flowchart LR
    Cand["Candidate Profile, Preferences & Feedback"] --> SkillEv["Skill Evidence Extraction (skills, projects, internships)"]
    Cand --> CandVec["Candidate Embedding Vector"]
    JobsDB[("SQLite: active jobs, job_embeddings, jobs_fts")] --> Filter["Location, Work Mode & Experience Filters"]

    subgraph SearchMode["Direct Search (/api/v1/jobs/search)"]
        FTS["SQLite FTS5 BM25 Keyword Search"] --> Hybrid["Hybrid Fusion"]
        SemQ["NumPy Cosine Similarity"] --> Hybrid
    end

    Filter --> SemRec["NumPy Cosine Similarity vs. Job Vectors"]
    CandVec --> SemRec
    SkillEv --> Scorer["Weighted Scorer (40/20/15/10/15) + Eligibility + Feedback"]
    SemRec --> Scorer
    Scorer --> Dedup["Near-Duplicate Role Clustering"]
    Dedup --> RAG["RAG Evidence Retrieval & Groq Explanation"]
    RAG --> Out["Ranked Recommendations Response"]
```

### D. AI Career Assistant Workflow

```mermaid
flowchart LR
    UserMsg["User Message (/api/v1/agent/chat)"] --> Prefs["Extract & Persist Explicit Preferences"]
    Prefs --> History["Load Session History & Referenced Job IDs"]
    History --> GroqLoop["Groq Chat Completions (tool_choice='auto')"]
    GroqLoop -->|"Tool Call Requested (max 5 iterations)"| Router["Allowlist Tool Validator (Pydantic)"]
    Router --> T1["get_candidate_profile"]
    Router --> T2["search_jobs"]
    Router --> T3["get_job_details"]
    Router --> T4["compare_jobs"]
    T1 --> DBRead[("SQLite & Hybrid Retrieval")]
    T2 --> DBRead
    T3 --> DBRead
    T4 --> DBRead
    DBRead --> GroqLoop
    GroqLoop -->|"Final Synthesis"| SaveMsg[("Save Assistant Reply & Metadata")]
    SaveMsg --> Reply["AgentChatResponse"]
```

---

## 4. Recommendation Methodology

### Retrieval Layer

1. **Keyword Retrieval (`keyword_search_jobs`)**: Sanitizes raw queries into safe `OR` expressions over alphanumeric tokens so characters like `C++` or `Node.js` do not cause FTS5 syntax errors. Queries `jobs_fts` (`porter unicode61` tokenizer) using column-weighted BM25 (`title: 4.0`, `company: 2.0`, `location: 1.5`, `description: 1.0`, `required_skills: 3.0`), filters to active matching rows, and normalizes scores to `[0, 1]`.
2. **Semantic Retrieval (`semantic_search_jobs`)**: Embeds search queries or loads stored candidate embeddings (`RETRIEVAL_QUERY`), loads active `JobEmbedding` vectors (`RETRIEVAL_DOCUMENT`) matching SQL filters, and computes vectorized cosine similarity with NumPy (`(matrix @ q_unit) / norms`).
3. **Hybrid Retrieval (`search_jobs`)**: Combines semantic and keyword scores as `semantic_weight * semantic_score + (1 - semantic_weight) * keyword_score` (default `semantic_weight = 0.65`), falling back cleanly to keyword results if semantic embeddings are unavailable.

### Ranking Formula and Weights

`POST /api/v1/recommendations` evaluates all active jobs matching optional request filters (`location`, `work_mode`, `experience_level`) using `RankingWeights` (verified in `app/schemas.py` and normalized automatically if custom weights are supplied):

| Component | Default Weight | Computation Basis |
| :--- | :---: | :--- |
| **Skill match** | **40%** | Compares normalized candidate skills, frameworks, project technologies/descriptions, and technical internship descriptions (plus verified parent competencies in `SKILL_IMPLIED_BY`, such as `PostgreSQL` implying `SQL`, or `GenAI`/`LangChain`/`RAG` implying `LLM`) against section-parsed required vs. preferred job skills. Missing multiple required skills applies a proportional penalty (`0.75` factor when `required >= 3` and coverage `< 0.40`). |
| **Semantic similarity** | **20%** | NumPy cosine similarity between the candidate embedding and each job embedding. |
| **Experience compatibility** | **15%** | Ordinal alignment across `intern`, `entry`, `mid`, `senior`, and `lead` (`1.0` exact match, `0.60` when unknown, decreasing with level distance) combined with degree eligibility gating. |
| **Location and work preference** | **10%** | Uses explicit `user_preferences` if set; otherwise compares inferred candidate country (when stated in education/preferences) against local roles (`0.90` to `0.95`), global unrestricted remote (`0.85`), region-restricted remote (`0.42`), international hybrid (`0.32` to `0.40`), and international on-site (`0.22` to `0.28`). |
| **Role preference** | **15%** | Evaluates preferred roles or technical work titles plus project/internship domain term overlap against the job title and core responsibilities (excluding company-intro boilerplate and non-software corporate/mechanical title mismatches). |

### Eligibility, Feedback Personalisation, and Deduplication

- **Degree Eligibility (`_assess_degree_eligibility`)**: Detects explicit PhD-only postings (`- PhD` in title or `pursuing a PhD` without Bachelor's/Master's alternatives). For candidates without a PhD, `experience_compatibility` is capped at `0.10` and a `-40.0` point adjustment is applied. Explicit Master's-only roles cap `experience_compatibility` at `0.30` and apply a `-15.0` point adjustment for candidates without a Master's or PhD. Degree eligibility is never inferred when unclear.
- **Feedback Personalisation**: Latest feedback per `(candidate_id, job_id)` modifies future rankings. By default (`exclude_not_interested=True`), jobs marked `not_interested` are excluded (or receive `-25.0` points if included). Additional bounded feedback adjustments (total clamped to `[-25.0, +10.0]` points) incorporate direct `interested`/`saved` boosts, cosine similarity against embedding centroids of `interested`/`saved` (`> 0.65`) and `not_interested` (`> 0.70`) postings, and company affinity.
- **Near-Duplicate Suppression (`_job_role_cluster_key`)**: Strips trailing location suffixes (such as `(London)` or `(New York City)`) to group multi-location clones from the same company, retaining the highest-scoring posting in the recommendation list while noting alternate location IDs in `explanation`.
- **Important Note**: Compatibility scores (`0` to `100`) reflect profile-to-job alignment across retrieved signals. They do not represent hiring probability or guarantee interview or job suitability.

---

## 5. RAG Explanations and AI Career Assistant

Meridian separates deterministic scoring, grounded explanation synthesis, and conversational exploration into three distinct mechanisms:

1. **Recommendation Ranking (`app/ranking.py`)**: Computes scores deterministically from SQLite data and NumPy cosine similarity without LLM calls.
2. **RAG Explanations (`app/rag.py`)**: For the top `rag_top_n` recommendations (default `5`), retrieves relevant snippets directly from `candidate.resume_text`, structured profile items, the job description excerpt, and computed `matched_skills`/`missing_required_skills`. Groq synthesizes a concise `RAGExplanation` (`summary`, `resume_evidence`, `missing_skills`), which `verify_groundedness()` checks against the retrieved context and prohibits hiring-probability claims.
3. **AI Career Assistant (`app/agent.py`)**: Provides an interactive multi-turn loop via Groq native tool calling (`tools` + `tool_choice="auto"`), bounded to `5` tool iterations, with strict Pydantic argument validation and no arbitrary SQL execution.

### Registered Agent Tools

| Tool Name | Parameters | Behavior and Safeguards |
| :--- | :--- | :--- |
| `get_candidate_profile` | `candidate_id: int` | Returns structured profile, skills, education, experience, projects, and saved preferences. Enforces strict candidate isolation (`candidate_id == active_candidate_id`). |
| `search_jobs` | `query: str`, `location: str \| null`, `experience_level: ExperienceLevel \| null`, `work_mode: WorkMode \| null` | Runs hybrid retrieval (`limit=8`), annotates `matched_skills_for_candidate` and `missing_skills_for_candidate`, and appends returned IDs to `referenced_job_ids` for follow-ups. |
| `get_job_details` | `job_id: int` | Retrieves full active job metadata, required skills, description (up to 3,500 chars), skill match ratio, compatibility scores, and retrieved resume evidence snippets. |
| `compare_jobs` | `job_id_1: int`, `job_id_2: int` | Performs a side-by-side comparison of two jobs against the active candidate's matched/missing skills, experience compatibility, location compatibility, and application links. |

---

## 6. Job Data Sources and Dynamic Indexing

Meridian ingests real postings from configured public job APIs and manual submissions (`app/ingestion.py`, `config/job_boards.json`):

- **Himalayas (`https://himalayas.app/jobs/api`)**: Uses cursor pagination on browse (`nextCursor`) and offset pagination on `https://himalayas.app/jobs/api/search` for configured search queries. Respects optional `Authorization: Bearer` header when `HIMALAYAS_API_KEY` is provided.
- **Greenhouse (`https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true`)**: Fetches published openings for configured board identifiers (`discord`, `figma`, `cloudflare`, `gitlab` by default) and unescapes HTML descriptions into clean text.
- **Lever (`https://api.lever.co/v0/postings/{site}?mode=json`)**: Paginates via `limit` and `skip` (falling back to `api.eu.lever.co` on 404) for configured sites (`spotify`, `palantir`, `zoox` by default), combining `openingPlain`, `descriptionBodyPlain`, HTML `lists`, and `additionalPlain`.
- **Manual Import (`POST /api/v1/jobs/import`)**: Allows importing individual job descriptions directly into the same normalized pipeline.

All listings are normalized into `NormalizedJob`, deduplicated by `(source, external_id)` and `dedup_key`, hashed via `content_hash` so `job_embeddings` and `jobs_fts` update only when job content changes, and tracked per source in `job_indexing_metadata`. Expired postings (`expires_at <= now` or jobs missing from an untruncated full-board snapshot) are marked `is_active = False` and removed from `jobs_fts` while preserving database history.

*Note: LinkedIn, Indeed, Naukri, Wellfound, and other restricted job sites are intentionally not scraped or integrated. Job availability, compensation accuracy, and external application URLs depend on the original posting source.*

---

## 7. Technology Stack

| Technology | Verified Role in Meridian |
| :--- | :--- |
| **Python 3.12** | Core application runtime (`app/`, `eval/`, `tests/`). |
| **FastAPI & Uvicorn** | REST API routing, Pydantic integration, Swagger UI (`/docs`), static frontend serving (`/`), and ASGI server. |
| **SQLite** | Local embedded relational persistence (`data/job_system.db`) with `WAL` journal mode and foreign keys enabled. |
| **SQLite FTS5** | `jobs_fts` virtual table (`porter unicode61`) powering BM25 full-text keyword search. |
| **SQLAlchemy 2.x** | Declarative ORM models, session management, constraints, and FTS5 synchronization helpers (`app/db.py`). |
| **Groq API (`httpx`)** | Chat completions (`app/llm.py`) for structured resume extraction, RAG explanation synthesis, preference extraction, and native tool calling. |
| **Google Gemini (`gemini-embedding-001`)** | `embedContent` and `batchEmbedContents` REST integration via `httpx` for candidate, query, and job embeddings. |
| **NumPy** | `float32` vector serialization and vectorized cosine similarity scoring (`app/retrieval.py`). |
| **PyMuPDF (`pymupdf`)** | PDF text extraction (`app/resume.py`) and PDF generation in tests/evaluation. |
| **python-docx** | DOCX paragraph and table text extraction (`app/resume.py`). |
| **Pydantic** | Request/response schemas, tool-argument validation, and LLM JSON validation (`app/schemas.py`). |
| **HTML, CSS, JavaScript** | Vanilla frontend (`app/static/`) with CSS variable design tokens and zero external JS frameworks. |
| **pytest** | Automated unit and FastAPI `TestClient` integration test suite (`tests/`). |

---

## 8. Project Structure

```text
Job_System/
├── .env.example                 # Template environment variables (safe placeholders only)
├── .gitignore                   # Excludes .env, .venv, local SQLite DBs, resumes, and caches
├── pytest.ini                   # Pytest path and discovery configuration
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── app/
│   ├── __init__.py
│   ├── config.py                # Settings and job_boards.json loaders
│   ├── logging_utils.py         # Structured JSON logging with secret/resume redaction
│   ├── db.py                    # SQLAlchemy ORM models, PRAGMAs, and FTS5 setup/sync
│   ├── schemas.py               # Pydantic request/response and ranking weight models
│   ├── llm.py                   # Groq chat/tool-calling and Gemini embedding HTTPX clients
│   ├── resume.py                # PDF/DOCX extraction and Groq structured profile parsing
│   ├── ingestion.py             # Himalayas, Greenhouse, Lever, manual import, skill tiers, refresh
│   ├── retrieval.py             # Embedding caching, NumPy cosine search, FTS5 BM25, hybrid search
│   ├── ranking.py               # Weighted ranking, eligibility, location realism, feedback, dedup
│   ├── rag.py                   # Resume evidence retrieval, Groq RAG synthesis, groundedness check
│   ├── agent.py                 # Tool registry (4 tools), Groq agent loop, persistent memory
│   ├── main.py                  # FastAPI app factory, static file mounting, and 12 API endpoints
│   └── static/
│       ├── index.html           # 4-view workspace UI (Overview, Discover, Profile, Assistant)
│       ├── styles.css           # Design tokens, typography, breakdown bars, responsive rules
│       └── app.js               # Frontend state, contextual loading indicators, API client
├── config/
│   └── job_boards.json          # Greenhouse board tokens, Lever sites, and Himalayas settings
├── docs/
│   └── screenshots/
│       └── README.md            # Screenshot naming guide for README rendering
├── eval/
│   ├── dataset.json             # Manually labelled resumes, jobs, and graded retrieval queries
│   └── run_eval.py              # Evaluation script (resume F1, Recall@K/NDCG@K, RAG, agent, memory)
└── tests/
    ├── conftest.py              # Temporary DB fixtures, PDF/DOCX helpers, offline API stubs
    ├── test_api_integration.py  # FastAPI TestClient coverage for UI routes, /docs, and API endpoints
    ├── test_ingestion.py        # Connector normalization, deduplication, refresh, and expiration tests
    ├── test_rag_and_agent.py    # Groundedness verifier, tool allowlist, isolation, memory tests
    ├── test_resume.py           # PDF/DOCX parsing, validation, and profile persistence tests
    └── test_retrieval_and_ranking.py  # FTS5, hybrid search, ranking, eligibility, location, dedup tests
```

---

## 9. Installation and Setup

### Prerequisites
- Python 3.12
- A Groq API key (`GROQ_API_KEY`)
- A Google Gemini API key (`GEMINI_API_KEY`)
- Optional: A Himalayas API key (`HIMALAYAS_API_KEY`) for higher rate limits

### macOS / Linux

```bash
git clone <your-repository-url>
cd Job_System

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your GROQ_API_KEY and GEMINI_API_KEY
```

### Windows (PowerShell)

```powershell
git clone <your-repository-url>
cd Job_System

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
# Edit .env and add your GROQ_API_KEY and GEMINI_API_KEY
```

### Running the Application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Web Application**: `http://127.0.0.1:8000/`
- **Interactive Swagger Documentation**: `http://127.0.0.1:8000/docs`
- **ReDoc Documentation**: `http://127.0.0.1:8000/redoc`

To ingest initial real jobs from the sources configured in `config/job_boards.json`, call `POST /api/v1/jobs/ingest` via `/docs` or `curl` (passing e.g. `{"max_jobs_per_board": 10}` if using free-tier embedding quotas).

---

## 10. Environment Variables

All environment variables are loaded in `app/config.py` (`load_settings()`):

| Variable | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `GROQ_API_KEY` | Yes | `""` | API key for Groq chat completions (resume extraction, RAG explanations, preference parsing, and agent tool calling). |
| `GROQ_MODEL` | No | `llama-3.3-70b-versatile` | Groq chat model identifier. |
| `GEMINI_API_KEY` | Yes | `""` | Google Gemini API key used for embedding generation. |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Gemini embedding model identifier. |
| `HIMALAYAS_API_KEY` | No | `""` | Optional bearer token for higher rate limits on `himalayas.app/jobs/api`. |
| `DATABASE_PATH` | No | `data/job_system.db` | Relative or absolute path to the SQLite database file. |
| `JOB_BOARDS_CONFIG` | No | `config/job_boards.json` | Path to JSON configuration specifying Greenhouse boards, Lever sites, and Himalayas settings. |
| `LOG_LEVEL` | No | `INFO` | Python logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## 11. API Documentation

Interactive OpenAPI schemas and request testers are served at `/docs` (`GET /docs`).

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Verifies SQLite connectivity, `jobs_fts` availability, candidate/job/embedding counts, and whether Groq/Gemini keys are configured. |
| `POST` | `/api/v1/resume/upload` | Accepts a `.pdf` or `.docx` file upload, extracts text, generates a validated structured profile via Groq, seeds `user_preferences`, and computes the candidate embedding. |
| `GET` | `/api/v1/candidates/{candidate_id}` | Retrieves stored candidate details, structured profile, and embedding status. |
| `POST` | `/api/v1/jobs/ingest` | Fetches, normalizes, deduplicates, and stores jobs from selected sources (`himalayas`, `greenhouse`, `lever`), updating FTS5 and generating missing embeddings. |
| `POST` | `/api/v1/jobs/refresh` | Refreshes configured job sources, updates changed jobs, marks expired or removed full-board postings inactive, and re-embeds only changed jobs. |
| `POST` | `/api/v1/jobs/import` | Manually normalizes, deduplicates, indexes, and optionally embeds a submitted job description. |
| `POST` | `/api/v1/jobs/search` | Executes `hybrid`, `semantic`, or `keyword` (FTS5) retrieval with optional `location`, `work_mode`, `experience_level`, `limit`, and `semantic_weight` parameters. |
| `GET` | `/api/v1/jobs/{job_id}` | Returns full metadata, required skills, description, application URL, and embedding status for a single job. |
| `POST` | `/api/v1/recommendations` | Computes weighted compatibility scores (`overall_score` out of 100), skill overlaps/gaps, eligibility/feedback adjustments, near-duplicate collapsing, and top-N RAG explanations. |
| `POST` | `/api/v1/agent/chat` | Processes a conversational turn for a candidate and `session_id` using Groq tool calling (`get_candidate_profile`, `search_jobs`, `get_job_details`, `compare_jobs`) and persistent memory. |
| `POST` | `/api/v1/feedback` | Records `interested`, `not_interested`, or `saved` feedback on a job for a candidate. |
| `GET` | `/api/v1/preferences/{candidate_id}` | Returns persisted role, location, industry, work-mode, and experience preferences along with latest feedback counts. |

---

## 12. Testing and Evaluation

### Automated Unit and Integration Suite

```bash
pytest -v
```

The test suite covers **13 automated test cases** across five test modules (verified with all tests passing):
- `tests/test_resume.py`: PDF and DOCX (including table) extraction, validation error handling, and SQLite profile/preference storage.
- `tests/test_ingestion.py`: Himalayas/Greenhouse/Lever payload normalization (`httpx.MockTransport`), deduplication, update-only re-embedding, FTS5 cleanup, and expiration.
- `tests/test_retrieval_and_ranking.py`: FTS5 special-character query safety (`C++`), hybrid search filters, ranking weights, PhD eligibility gating, boilerplate filtering, project skill evidence, location compatibility, near-duplicate collapsing, and feedback personalisation.
- `tests/test_rag_and_agent.py`: RAG groundedness checking, unregistered tool blocking, candidate isolation, multi-turn `compare_jobs` follow-up resolution, and preference persistence.
- `tests/test_api_integration.py`: FastAPI `TestClient` integration across `/`, static assets, `/docs`, and all `/api/v1/*` endpoints.

**Important distinction**: The `pytest` suite uses deterministic offline stub doubles (`StubGroqClient`, `StubEmbeddingClient`, and `httpx.MockTransport` in `tests/conftest.py`) so tests run reproducibly without consuming API credits or requiring network access. For online evaluation against real models, `eval/run_eval.py` evaluates resume extraction F1/hallucinations, retrieval `Recall@K` and `NDCG@K`, ranking, RAG explanations, and agent/memory behavior over manually labelled examples in `eval/dataset.json`:

```bash
python eval/run_eval.py
```

Running `eval/run_eval.py` requires valid `GROQ_API_KEY` and `GEMINI_API_KEY` credentials and calls external APIs directly.

---

## 13. Screenshots

Place screenshots of the running interface inside [`docs/screenshots/`](docs/screenshots/README.md) using the filenames below:

- **Overview Dashboard**: `docs/screenshots/overview.png`
- **Discover Jobs**: `docs/screenshots/discover-jobs.png`
- **Job Details and Match Breakdown**: `docs/screenshots/job-details.png`
- **Candidate Profile**: `docs/screenshots/candidate-profile.png`
- **AI Career Assistant**: `docs/screenshots/career-assistant.png`

---

## 14. Known Limitations and Future Improvements

### Current Limitations
- **Deterministic Skill Taxonomy**: Required and preferred skill extraction uses regex boundary matching (`CANONICAL_SKILLS` and `SKILL_ALIASES` in `app/ingestion.py`). Emerging or niche tools outside that taxonomy are indexed by FTS5 and Gemini embeddings but may not appear as discrete chips in `required_skills`.
- **In-Memory Vector Scan**: Cosine similarity loads active job embeddings from SQLite into NumPy in memory, which is appropriate for hundreds to low tens of thousands of jobs rather than multi-million-row corpora.
- **Conservative Location and Work-Authorization Inference**: Country inference looks only for explicit markers in candidate education or preferred locations and does not model visa sponsorship policies unless stated in the job text.
- **No Chat History Read-Back Endpoint**: `conversation_history` is persisted in SQLite per `(candidate_id, session_id)`, but no `GET /api/v1/agent/history` endpoint is currently exposed, so refreshing the browser starts a clean visual chat log in the UI while server-side preferences and session context remain stored.
- **Single-User Local Setup**: The backend relies on request-level `candidate_id` isolation without user authentication, OAuth, or role-based access control.
- **Free-Tier API Quotas**: Ingesting large job boards at once can trigger Gemini `gemini-embedding-001` or Groq `429` rate limits, requiring chunked refreshes via `/api/v1/jobs/refresh`.
- **No Browser End-to-End Automation Suite**: Backend endpoints and static asset serving are covered by `pytest`, while automated headless browser UI tests (such as Playwright) are not included.

### Planned Future Work
- Add user authentication and per-user session scoping before multi-user deployment.
- Expose a read endpoint for `conversation_history` so browser reloads restore prior assistant threads in the UI.
- Add structured UI controls for triggering `/api/v1/jobs/ingest` and `/api/v1/jobs/refresh` and configuring board identifiers.
- Expand evaluation datasets (`eval/dataset.json`) across broader engineering roles and test explicit internship/full-time contract parsing across additional ATS providers.
- Add production deployment packaging, background scheduled job refreshes, and latency/token observability.
