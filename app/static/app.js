/* ==========================================================================
   Meridian | Frontend State, Honest Activity Feedback & Backend Integration
   ========================================================================== */

(() => {
  "use strict";

  const STORAGE_CANDIDATE_KEY = "meridian_active_candidate_id";

  const state = {
    activeTab: "overview",
    candidateId: null,
    candidate: null,
    preferences: null,
    health: null,
    recommendations: [],
    recommendationWeights: null,
    searchResults: [],
    discoverMode: "recommendations", // recommendations | hybrid | semantic | keyword
    selectedJobId: null,
    selectedJobDetail: null,
    sessionId: `web-${Date.now().toString(36)}`,
    chatMessages: [],
    referencedJobIds: [],
    lastChatAttempt: null,
    busyUpload: false,
    busyDiscover: false,
    busyChat: false,
    busyFeedbackJobId: null,
  };

  // ------------------------------------------------------------------------
  // Utilities & Safe Formatting
  // ------------------------------------------------------------------------

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatSafeMarkdown(rawText) {
    const lines = String(rawText ?? "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inList = false;
    let inTable = false;
    let tableRows = [];

    const formatInline = (text) => {
      let s = escapeHtml(text);
      s = s.replace(/`([^`]+)`/g, '<code class="code-ref">$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return s;
    };

    const flushList = () => {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
    };

    const flushTable = () => {
      if (!inTable || !tableRows.length) return;
      let html = "<table>";
      tableRows.forEach((cols, idx) => {
        if (idx === 1 && cols.every((c) => /^:?-{2,}:?$/.test(c.trim()))) {
          return;
        }
        const tag = idx === 0 ? "th" : "td";
        html += "<tr>" + cols.map((c) => `<${tag}>${formatInline(c.trim())}</${tag}>`).join("") + "</tr>";
      });
      html += "</table>";
      out.push(html);
      inTable = false;
      tableRows = [];
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        flushList();
        inTable = true;
        tableRows.push(trimmed.slice(1, -1).split("|"));
        continue;
      }
      flushTable();

      if (/^[-*•]\s+/.test(trimmed)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${formatInline(trimmed.replace(/^[-*•]\s+/, ""))}</li>`);
      } else if (/^#{1,4}\s+/.test(trimmed)) {
        flushList();
        out.push(`<p style="margin:0.5rem 0 0.25rem;font-weight:600;">${formatInline(trimmed.replace(/^#{1,4}\s+/, ""))}</p>`);
      } else if (!trimmed) {
        flushList();
      } else {
        flushList();
        out.push(`<p style="margin:0.35rem 0;">${formatInline(trimmed)}</p>`);
      }
    }
    flushList();
    flushTable();
    return out.join("");
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("content-type") || "";
    let body = null;
    if (contentType.includes("application/json")) {
      body = await resp.json();
    } else {
      body = await resp.text();
    }
    if (!resp.ok) {
      const detail =
        body && typeof body === "object" && body.detail
          ? body.detail
          : typeof body === "string" && body
          ? body
          : `Request failed with status ${resp.status}`;
      throw new Error(detail);
    }
    return body;
  }

  function showBanner(message, type = "info") {
    const el = document.getElementById("global-banner");
    const txt = document.getElementById("global-banner-text");
    el.className = `banner ${type}`;
    txt.textContent = message;
  }

  function hideBanner() {
    document.getElementById("global-banner").className = "banner hidden";
  }

  function setInlineActivity(elementId, message) {
    const el = document.getElementById(elementId);
    if (!el) return;
    if (!message) {
      el.className = "activity-inline hidden";
      el.innerHTML = "";
      return;
    }
    el.className = "activity-inline";
    el.innerHTML = `<span class="activity-dot"></span><span>${escapeHtml(message)}</span>`;
  }

  function setTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".view-panel").forEach((sec) => {
      sec.classList.toggle("is-active", sec.id === `view-${tabName}`);
    });
    if (window.location.hash !== `#${tabName}`) {
      history.replaceState(null, "", `#${tabName}`);
    }
  }

  function formatDate(isoStr) {
    if (!isoStr) return "Not specified";
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return isoStr;
    return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
  }

  function skeletonListHtml(count = 4) {
    return Array.from({ length: count })
      .map(
        () => `
        <div class="skeleton-row">
          <div class="skeleton-line short"></div>
          <div class="skeleton-line med"></div>
          <div class="skeleton-line long"></div>
        </div>`
      )
      .join("");
  }

  function setUploadControlsDisabled(disabled) {
    document.getElementById("overview-choose-file").disabled = disabled;
    document.getElementById("profile-upload-btn").disabled = disabled;
    document.getElementById("candidate-lookup-btn").disabled = disabled;
    document.getElementById("overview-dropzone").classList.toggle("is-disabled", disabled);
  }

  function setDiscoverControlsDisabled(disabled) {
    document.getElementById("discover-submit-btn").disabled = disabled;
    document.getElementById("reload-discover-btn").disabled = disabled;
    document.getElementById("clear-filters-btn").disabled = disabled;
    document.getElementById("search-mode-select").disabled = disabled;
  }

  function setChatControlsDisabled(disabled) {
    document.getElementById("chat-send-btn").disabled = disabled;
    document.getElementById("chat-new-session-btn").disabled = disabled;
    document.querySelectorAll(".prompt-btn").forEach((b) => {
      b.disabled = disabled;
    });
  }

  // ------------------------------------------------------------------------
  // Health & Index Status
  // ------------------------------------------------------------------------

  async function loadHealth() {
    const dot = document.getElementById("health-dot");
    const text = document.getElementById("health-text");
    const refreshBtn = document.getElementById("refresh-health-btn");
    refreshBtn.disabled = true;
    try {
      const data = await apiFetch("/api/v1/health");
      state.health = data;
      const ok = data.status === "ok" && data.database_ok && data.fts5_ok;
      dot.className = `status-dot ${ok ? "ok" : "err"}`;
      text.textContent = `${data.active_jobs_count} active jobs, ${data.fts5_ok ? "FTS5 ready" : "FTS5 offline"}`;

      document.getElementById("stat-jobs").textContent = String(data.active_jobs_count);
      document.getElementById("stat-embeddings").textContent = String(data.job_embeddings_count);
      document.getElementById("stat-fts").textContent = data.fts5_ok ? "Ready" : "Offline";
      document.getElementById("stat-candidates").textContent = String(data.candidates_count);
    } catch (err) {
      dot.className = "status-dot err";
      text.textContent = "Index unreachable";
      document.getElementById("stat-fts").textContent = "Unavailable";
      showBanner(`Unable to reach backend health endpoint: ${err.message}`, "error");
    } finally {
      refreshBtn.disabled = false;
    }
  }

  // ------------------------------------------------------------------------
  // Candidate Loading & Resume Upload Lifecycle
  // ------------------------------------------------------------------------

  async function loadCandidateContext(candidateId, { loadRecs = true, preserveOnError = true } = {}) {
    setInlineActivity("profile-activity", `Loading candidate profile #${candidateId}...`);
    document.getElementById("profile-refresh-btn").disabled = true;

    try {
      const [cand, prefs] = await Promise.all([
        apiFetch(`/api/v1/candidates/${candidateId}`),
        apiFetch(`/api/v1/preferences/${candidateId}`),
      ]);
      state.candidateId = cand.candidate_id;
      state.candidate = cand;
      state.preferences = prefs;
      localStorage.setItem(STORAGE_CANDIDATE_KEY, String(cand.candidate_id));

      renderOverviewProfile();
      renderProfileDossier();
      updateChatHeader();
      setInlineActivity("profile-activity", "");

      if (loadRecs) {
        await loadRecommendations({ top_k: getFilterLimit(), include_rag_explanations: true, rag_top_n: 5 });
      }
      return true;
    } catch (err) {
      setInlineActivity("profile-activity", "");
      if (!preserveOnError) {
        localStorage.removeItem(STORAGE_CANDIDATE_KEY);
        state.candidateId = null;
        state.candidate = null;
        state.preferences = null;
        renderOverviewProfile();
        renderProfileDossier();
        updateChatHeader();
      }
      showBanner(`Could not load candidate #${candidateId}: ${err.message}`, "error");
      return false;
    } finally {
      document.getElementById("profile-refresh-btn").disabled = false;
    }
  }

  function showUploadProgress(stageText) {
    const card = document.getElementById("overview-upload-progress");
    const stage = document.getElementById("overview-upload-stage");
    if (!stageText) {
      card.classList.add("hidden");
      stage.textContent = "";
      return;
    }
    card.classList.remove("hidden");
    stage.textContent = stageText;
  }

  async function handleResumeUpload(file) {
    if (!file || state.busyUpload) return;

    const lowerName = file.name.toLowerCase();
    if (!lowerName.endsWith(".pdf") && !lowerName.endsWith(".docx")) {
      const msg = "Unsupported file format. Please select a PDF or DOCX resume.";
      renderUploadFeedback(msg, "error");
      showBanner(msg, "error");
      return;
    }
    if (file.size === 0) {
      const msg = "The selected file is empty.";
      renderUploadFeedback(msg, "error");
      showBanner(msg, "error");
      return;
    }

    state.busyUpload = true;
    setUploadControlsDisabled(true);
    const statusLbl = document.getElementById("upload-status-label");
    statusLbl.textContent = "Processing";
    document.getElementById("overview-upload-feedback").className = "hidden";
    showUploadProgress("Uploading resume, extracting content, and analyzing skills and experience...");
    setInlineActivity("profile-activity", "Uploading resume and generating candidate profile...");

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await apiFetch("/api/v1/resume/upload", {
        method: "POST",
        body: formData,
      });

      showUploadProgress("Generating candidate profile and loading saved preferences...");
      await loadHealth();

      showUploadProgress("Preparing recommendations for your profile...");
      const loaded = await loadCandidateContext(res.candidate_id, { loadRecs: true, preserveOnError: true });

      const embNote = res.embedding_generated
        ? "Candidate profile and vector embedding are ready."
        : `Candidate profile saved (embedding note: ${res.embedding_error || "unavailable"}).`;

      statusLbl.textContent = `Candidate #${res.candidate_id}`;
      renderUploadFeedback(`Upload completed for ${res.filename} (Candidate #${res.candidate_id}). ${embNote}`, "success");

      if (loaded) {
        showBanner(`Upload completed. Candidate #${res.candidate_id} and job recommendations are ready.`, "success");
      }
    } catch (err) {
      statusLbl.textContent = state.candidateId ? `Candidate #${state.candidateId}` : "Failed";
      renderUploadFeedback(`Upload failed: ${err.message}`, "error");
      showBanner(`Upload failed: ${err.message}`, "error");
    } finally {
      showUploadProgress("");
      setInlineActivity("profile-activity", "");
      setUploadControlsDisabled(false);
      state.busyUpload = false;
    }
  }

  function renderUploadFeedback(message, type) {
    const box = document.getElementById("overview-upload-feedback");
    box.className = `banner ${type}`;
    box.style.marginBottom = "0";
    box.textContent = message;
  }

  // ------------------------------------------------------------------------
  // Recommendations & Hybrid Search
  // ------------------------------------------------------------------------

  function getFilterLimit() {
    return parseInt(document.getElementById("filter-limit").value || "10", 10);
  }

  function getWeightsPayload() {
    return {
      skill_match: Number(document.getElementById("w-skill").value) / 100,
      semantic_similarity: Number(document.getElementById("w-sem").value) / 100,
      experience_compatibility: Number(document.getElementById("w-exp").value) / 100,
      location_work_preference: Number(document.getElementById("w-loc").value) / 100,
      role_preference: Number(document.getElementById("w-role").value) / 100,
    };
  }

  function getActiveFilters() {
    const loc = document.getElementById("filter-location").value.trim();
    const wm = document.getElementById("filter-work-mode").value;
    const exp = document.getElementById("filter-exp").value;
    return {
      location: loc || null,
      work_mode: wm || null,
      experience_level: exp || null,
    };
  }

  async function loadRecommendations(overrides = {}) {
    if (!state.candidateId) {
      renderOverviewRecommendations();
      renderDiscoverList();
      return;
    }

    if (state.busyDiscover) return;
    state.busyDiscover = true;
    setDiscoverControlsDisabled(true);

    const statusMsg = "Analyzing candidate profile, ranking opportunities, and preparing match explanations...";
    setInlineActivity("overview-recs-status", statusMsg);
    setInlineActivity("discover-activity", statusMsg);
    document.getElementById("overview-recs-container").innerHTML = skeletonListHtml(3);
    document.getElementById("jobs-list-container").innerHTML = skeletonListHtml(5);

    const filters = getActiveFilters();
    const payload = {
      candidate_id: state.candidateId,
      top_k: overrides.top_k ?? getFilterLimit(),
      location: filters.location,
      work_mode: filters.work_mode,
      experience_level: filters.experience_level,
      weights: getWeightsPayload(),
      include_rag_explanations: overrides.include_rag_explanations ?? true,
      rag_top_n: overrides.rag_top_n ?? 5,
      exclude_not_interested: true,
    };

    try {
      const data = await apiFetch("/api/v1/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.discoverMode = "recommendations";
      state.recommendations = data.recommendations || [];
      state.recommendationWeights = data.weights_used;

      document.getElementById("discover-meta-bar").textContent =
        `Recommendations ready for Candidate #${data.candidate_id}: evaluated ${data.total_candidates_evaluated} active jobs, showing top ${state.recommendations.length}.`;

      renderOverviewRecommendations();
      renderDiscoverList();

      if (state.recommendations.length > 0) {
        const keepCurrent = state.recommendations.find((r) => r.job_id === state.selectedJobId);
        await selectJob(keepCurrent ? keepCurrent.job_id : state.recommendations[0].job_id, { openMobile: false });
      } else {
        clearJobDetail("No matching jobs found for the active filters.");
      }
    } catch (err) {
      showBanner(`Unable to prepare recommendations: ${err.message}`, "error");
      document.getElementById("overview-recs-container").innerHTML =
        `<div class="empty-state"><h3>Recommendations unavailable</h3><p>${escapeHtml(err.message)}</p></div>`;
      document.getElementById("jobs-list-container").innerHTML =
        `<div class="empty-state" style="border:none;"><h3>Recommendations unavailable</h3><p>${escapeHtml(err.message)}</p></div>`;
    } finally {
      setInlineActivity("overview-recs-status", "");
      setInlineActivity("discover-activity", "");
      setDiscoverControlsDisabled(false);
      state.busyDiscover = false;
    }
  }

  async function runJobSearch() {
    if (state.busyDiscover) return;
    const query = document.getElementById("search-query-input").value.trim();
    const selectedMode = document.getElementById("search-mode-select").value;

    if (selectedMode === "recommendations" && !query) {
      await loadRecommendations();
      return;
    }

    const mode = selectedMode === "recommendations" ? "hybrid" : selectedMode;
    if (selectedMode === "recommendations" && query) {
      document.getElementById("search-mode-select").value = "hybrid";
    }

    if (!query) {
      showBanner("Enter a search query to run keyword, semantic, or hybrid search.", "info");
      return;
    }

    state.busyDiscover = true;
    setDiscoverControlsDisabled(true);
    const filters = getActiveFilters();
    const hasFilters = Boolean(filters.location || filters.work_mode || filters.experience_level);
    const searchMsg = hasFilters
      ? `Searching jobs (${mode}) and applying filters for "${query}"...`
      : `Searching jobs (${mode}) and finding relevant opportunities for "${query}"...`;

    setInlineActivity("discover-activity", searchMsg);
    document.getElementById("jobs-list-container").innerHTML = skeletonListHtml(4);

    try {
      const data = await apiFetch("/api/v1/jobs/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode,
          location: filters.location,
          work_mode: filters.work_mode,
          experience_level: filters.experience_level,
          limit: getFilterLimit(),
        }),
      });
      state.discoverMode = mode;
      state.searchResults = data.results || [];

      if (state.searchResults.length === 0) {
        document.getElementById("discover-meta-bar").textContent =
          `No matching jobs found for "${data.query}" with current filters.`;
      } else {
        document.getElementById("discover-meta-bar").textContent =
          `Found ${data.total_results} matching jobs via ${mode} search for "${data.query}" (showing ${state.searchResults.length}).`;
      }

      renderDiscoverList();
      if (state.searchResults.length > 0) {
        await selectJob(state.searchResults[0].job_id, { openMobile: false });
      } else {
        clearJobDetail("No matching jobs found for your query and filters.");
      }
    } catch (err) {
      document.getElementById("discover-meta-bar").textContent = "Search failed.";
      showBanner(`Search failed: ${err.message}`, "error");
      document.getElementById("jobs-list-container").innerHTML =
        `<div class="empty-state" style="border:none;"><h3>Search failed</h3><p>${escapeHtml(err.message)}</p></div>`;
    } finally {
      setInlineActivity("discover-activity", "");
      setDiscoverControlsDisabled(false);
      state.busyDiscover = false;
    }
  }

  async function selectJob(jobId, { openMobile = true } = {}) {
    state.selectedJobId = jobId;
    document.querySelectorAll(".job-row").forEach((el) => {
      el.classList.toggle("is-selected", Number(el.dataset.jobId) === jobId);
    });

    const panel = document.getElementById("job-detail-panel");
    const content = document.getElementById("job-detail-content");
    if (openMobile && window.innerWidth <= 1080) {
      panel.classList.add("is-open-mobile");
    }

    content.className = "";
    content.innerHTML = `
      <div class="activity-inline" style="margin-bottom:1rem;">
        <span class="activity-dot"></span>
        <span>Loading job information and preparing match analysis...</span>
      </div>
      <div class="skeleton-line med"></div>
      <div class="skeleton-line short"></div>
      <div class="skeleton-line long"></div>
    `;

    try {
      const detail = await apiFetch(`/api/v1/jobs/${jobId}`);
      state.selectedJobDetail = detail;
      renderJobDetail(detail);
    } catch (err) {
      content.innerHTML = `
        <div class="empty-state">
          <h3>Details unavailable</h3>
          <p>${escapeHtml(err.message)}</p>
          <button class="btn btn-sm" id="retry-job-detail-btn" type="button">Try again</button>
        </div>`;
      document.getElementById("retry-job-detail-btn")?.addEventListener("click", () => selectJob(jobId, { openMobile }));
    }
  }

  function clearJobDetail(message) {
    state.selectedJobId = null;
    state.selectedJobDetail = null;
    document.getElementById("job-detail-content").innerHTML = `
      <div class="detail-empty">
        <div class="section-kicker">Job details</div>
        <h3 class="heading-lg" style="margin-bottom:0.5rem;">No job selected</h3>
        <p style="font-size:0.88rem;margin:0;">${escapeHtml(message)}</p>
      </div>`;
  }

  async function submitFeedback(jobId, action) {
    if (!state.candidateId) {
      showBanner("Upload or load a candidate profile before submitting feedback.", "info");
      return;
    }
    if (state.busyFeedbackJobId !== null) return;

    state.busyFeedbackJobId = jobId;
    document.querySelectorAll(`[data-fb-job="${jobId}"]`).forEach((b) => {
      b.disabled = true;
    });
    const statusNode = document.getElementById(`fb-status-${jobId}`);
    if (statusNode) statusNode.textContent = "Saving feedback...";
    const detailStatus = document.getElementById("detail-fb-status");
    if (detailStatus) detailStatus.textContent = "Saving feedback...";

    try {
      await apiFetch("/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_id: state.candidateId,
          job_id: jobId,
          action,
        }),
      });
      if (statusNode) statusNode.textContent = "Feedback saved";
      if (detailStatus) detailStatus.textContent = "Feedback saved";
      showBanner("Feedback saved. Updating your recommendations.", "success");

      const [prefs] = await Promise.all([
        apiFetch(`/api/v1/preferences/${state.candidateId}`),
        loadRecommendations(),
      ]);
      state.preferences = prefs;
      renderOverviewProfile();
      renderProfileDossier();
    } catch (err) {
      if (statusNode) statusNode.textContent = "Could not save";
      if (detailStatus) detailStatus.textContent = "Feedback could not be saved";
      showBanner(`Feedback could not be saved: ${err.message}`, "error");
    } finally {
      state.busyFeedbackJobId = null;
      document.querySelectorAll(`[data-fb-job="${jobId}"]`).forEach((b) => {
        b.disabled = false;
      });
    }
  }

  // ------------------------------------------------------------------------
  // Rendering: Overview
  // ------------------------------------------------------------------------

  function renderOverviewProfile() {
    const box = document.getElementById("overview-profile-summary");
    const btn = document.getElementById("overview-view-profile");
    if (!state.candidate) {
      btn.classList.add("hidden");
      box.innerHTML = `
        <p style="margin:0;font-size:0.86rem;color:var(--ink-muted);">
          Upload a resume to inspect extracted skills, projects, and education.
        </p>`;
      return;
    }
    btn.classList.remove("hidden");
    const p = state.candidate.profile;
    const edu = p.education?.[0];
    const skills = [...(p.skills || []), ...(p.frameworks_tools || [])].slice(0, 8);
    const fb = state.preferences?.feedback_summary || {};
    box.innerHTML = `
      <div style="margin-bottom:0.65rem;">
        <div style="font-family:var(--font-heading);font-size:1.18rem;font-weight:600;">${escapeHtml(state.candidate.name || `Candidate #${state.candidate.candidate_id}`)}</div>
        <div class="num" style="font-size:0.8rem;color:var(--ink-muted);">
          Candidate #${state.candidate.candidate_id}, level: ${escapeHtml(state.candidate.experience_level)}, ${state.candidate.has_embedding ? "vector ready" : "no vector"}
        </div>
      </div>
      ${edu ? `<div style="font-size:0.84rem;color:var(--ink-secondary);margin-bottom:0.6rem;">${escapeHtml([edu.degree, edu.institution].filter(Boolean).join(", "))}</div>` : ""}
      <div class="skills-inline" style="margin-bottom:0.6rem;">
        ${skills.map((s) => `<span class="skill-chip">${escapeHtml(s)}</span>`).join("")}
      </div>
      <div class="num" style="font-size:0.78rem;color:var(--ink-muted);">
        Feedback: ${fb.interested || 0} interested, ${fb.saved || 0} saved, ${fb.not_interested || 0} hidden
      </div>
    `;
  }

  function renderOverviewRecommendations() {
    const container = document.getElementById("overview-recs-container");
    if (!state.candidateId) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>No candidate profile loaded yet</h3>
          <p>
            Upload your PDF or DOCX resume in the panel on the right, or load an existing candidate ID,
            to rank active roles against your skills, projects, and education.
          </p>
          <button class="btn btn-primary btn-sm" id="overview-browse-jobs-btn" type="button">
            Browse active jobs with search
          </button>
        </div>`;
      const browseBtn = document.getElementById("overview-browse-jobs-btn");
      if (browseBtn) {
        browseBtn.addEventListener("click", () => {
          document.getElementById("search-mode-select").value = "hybrid";
          setTab("discover");
        });
      }
      return;
    }

    if (!state.recommendations.length) {
      container.innerHTML = `<div class="empty-state"><h3>No matching roles found</h3><p>Try broadening filters or loading more job listings.</p></div>`;
      return;
    }

    const topFive = state.recommendations.slice(0, 5);
    container.innerHTML = `
      <div class="ledger-list">
        ${topFive
          .map(
            (r) => `
          <div class="ledger-row" data-overview-job="${r.job_id}">
            <div class="ledger-score ${r.overall_score >= 60 ? "high" : ""}">${r.overall_score.toFixed(1)}</div>
            <div>
              <div class="ledger-title">${escapeHtml(r.title)}</div>
              <div class="ledger-meta">
                ${escapeHtml(r.company)}, ${escapeHtml(r.location)} (${escapeHtml(r.work_mode)}),
                ${r.matched_skills.length} matched skills
              </div>
            </div>
            <span class="ledger-link-hint">Inspect</span>
          </div>`
          )
          .join("")}
      </div>`;

    container.querySelectorAll("[data-overview-job]").forEach((row) => {
      row.addEventListener("click", async () => {
        const jid = Number(row.dataset.overviewJob);
        setTab("discover");
        await selectJob(jid);
      });
    });
  }

  // ------------------------------------------------------------------------
  // Rendering: Discover Jobs & Job Detail Panel
  // ------------------------------------------------------------------------

  function renderDiscoverList() {
    const container = document.getElementById("jobs-list-container");

    if (state.discoverMode === "recommendations") {
      if (!state.candidateId) {
        container.innerHTML = `
          <div class="empty-state" style="border:none;">
            <h3>Upload a resume for personalised rankings</h3>
            <p>
              To rank jobs by skill overlap, experience, location, and match explanations, upload a resume on Overview.
              You can also switch the dropdown above to <strong>Hybrid search</strong> to search jobs by keyword.
            </p>
          </div>`;
        return;
      }
      if (!state.recommendations.length) {
        container.innerHTML = `<div class="empty-state" style="border:none;"><h3>No matching jobs found</h3><p>Try resetting location, work mode, or experience filters.</p></div>`;
        return;
      }

      container.innerHTML = state.recommendations
        .map((r, idx) => {
          const strong = r.overall_score >= 60;
          const selected = r.job_id === state.selectedJobId;
          const shortExp = (r.rag_explanation?.summary || r.explanation || "").slice(0, 195);
          return `
            <article class="job-row ${selected ? "is-selected" : ""}" data-job-id="${r.job_id}">
              <div class="job-score-col">
                <span class="job-rank-num">Rank ${idx + 1}</span>
                <span class="job-score-big ${strong ? "strong" : ""}">${Math.round(r.overall_score)}</span>
                <span class="job-score-unit">out of 100</span>
                <div class="score-meter">
                  <div class="score-meter-fill ${strong ? "strong" : ""}" style="width:${Math.min(100, Math.max(0, r.overall_score))}%"></div>
                </div>
              </div>

              <div>
                <div class="job-eyebrow">
                  <span class="job-company">${escapeHtml(r.company)}</span>
                  <span class="job-source-tag">${escapeHtml(r.source)}</span>
                  <span class="job-id-tag">Job #${r.job_id}</span>
                </div>
                <h3 class="job-title">${escapeHtml(r.title)}</h3>
                <div class="job-meta-line">
                  ${escapeHtml(r.location)} | ${escapeHtml(r.work_mode)} | ${escapeHtml(r.experience_level)}
                </div>

                <div class="skills-inline">
                  ${r.matched_skills.slice(0, 5).map((s) => `<span class="skill-chip matched">Matched: ${escapeHtml(s)}</span>`).join("")}
                  ${r.missing_required_skills.slice(0, 3).map((s) => `<span class="skill-chip missing">Gap: ${escapeHtml(s)}</span>`).join("")}
                </div>

                <p class="job-summary-line">${escapeHtml(shortExp)}${shortExp.length >= 195 ? "..." : ""}</p>

                <div class="job-row-actions">
                  <div class="fb-group" data-fb-stop="true">
                    <button class="fb-btn ${r.user_feedback === "interested" ? "active-interested" : ""}" data-fb-job="${r.job_id}" data-fb-act="interested" type="button">Interested</button>
                    <button class="fb-btn ${r.user_feedback === "saved" ? "active-saved" : ""}" data-fb-job="${r.job_id}" data-fb-act="saved" type="button">Save</button>
                    <button class="fb-btn" data-fb-job="${r.job_id}" data-fb-act="not_interested" type="button">Hide</button>
                    <span class="fb-status-inline" id="fb-status-${r.job_id}"></span>
                  </div>
                  ${
                    r.application_url
                      ? `<a class="btn btn-sm" href="${escapeHtml(r.application_url)}" target="_blank" rel="noopener noreferrer" data-fb-stop="true">Apply</a>`
                      : `<span class="status-pill-text">No application URL</span>`
                  }
                </div>
              </div>
            </article>`;
        })
        .join("");
    } else {
      if (!state.searchResults.length) {
        container.innerHTML = `<div class="empty-state" style="border:none;"><h3>No matching jobs found</h3><p>Try a different query or broaden your filters.</p></div>`;
        return;
      }

      container.innerHTML = state.searchResults
        .map((s, idx) => {
          const scorePct = Math.round(s.hybrid_score * 100);
          const selected = s.job_id === state.selectedJobId;
          return `
            <article class="job-row ${selected ? "is-selected" : ""}" data-job-id="${s.job_id}">
              <div class="job-score-col">
                <span class="job-rank-num">Result ${idx + 1}</span>
                <span class="job-score-big ${scorePct >= 70 ? "strong" : ""}">${s.hybrid_score.toFixed(2)}</span>
                <span class="job-score-unit">retrieval</span>
                <div class="score-meter">
                  <div class="score-meter-fill ${scorePct >= 70 ? "strong" : ""}" style="width:${Math.min(100, Math.max(0, scorePct))}%"></div>
                </div>
              </div>

              <div>
                <div class="job-eyebrow">
                  <span class="job-company">${escapeHtml(s.company)}</span>
                  <span class="job-id-tag">Semantic ${s.semantic_score.toFixed(2)}, Keyword ${s.keyword_score.toFixed(2)}</span>
                </div>
                <h3 class="job-title">${escapeHtml(s.title)}</h3>
                <div class="job-meta-line">
                  ${escapeHtml(s.location)} | ${escapeHtml(s.work_mode)} | ${escapeHtml(s.experience_level)}
                </div>
                <div class="skills-inline">
                  ${(s.required_skills || []).slice(0, 6).map((sk) => `<span class="skill-chip">${escapeHtml(sk)}</span>`).join("")}
                </div>
                <p class="job-summary-line">${escapeHtml(s.snippet)}...</p>
                <div class="job-row-actions">
                  <span class="status-pill-text">Click row to view full details</span>
                  ${
                    s.application_url
                      ? `<a class="btn btn-sm" href="${escapeHtml(s.application_url)}" target="_blank" rel="noopener noreferrer" data-fb-stop="true">Apply</a>`
                      : ""
                  }
                </div>
              </div>
            </article>`;
        })
        .join("");
    }

    container.querySelectorAll(".job-row").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest("[data-fb-stop='true']") || e.target.closest("[data-fb-job]")) {
          return;
        }
        selectJob(Number(row.dataset.jobId));
      });
    });

    container.querySelectorAll("[data-fb-job]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        submitFeedback(Number(btn.dataset.fbJob), btn.dataset.fbAct);
      });
    });
  }

  function renderJobDetail(job) {
    const content = document.getElementById("job-detail-content");
    const rec = state.recommendations.find((r) => r.job_id === job.id) || null;
    const searchHit = state.searchResults.find((s) => s.job_id === job.id) || null;

    let breakdownHtml = "";
    if (rec && rec.score_breakdown) {
      const sb = rec.score_breakdown;
      const rows = [
        ["Skill match", sb.skill_match_weighted ?? 0, 45, true],
        ["Semantic fit", sb.semantic_similarity_weighted ?? 0, 35, false],
        ["Experience and eligibility", sb.experience_compatibility_weighted ?? 0, 20, false],
        ["Location and work mode", sb.location_preference_weighted ?? 0, 15, false],
        ["Role alignment", sb.role_preference_weighted ?? 0, 20, false],
      ];
      if (sb.eligibility_adjustment_points) {
        rows.push(["Eligibility adjustment", sb.eligibility_adjustment_points, 40, false]);
      }
      if (sb.feedback_adjustment_points) {
        rows.push(["Feedback adjustment", sb.feedback_adjustment_points, 25, false]);
      }

      breakdownHtml = `
        <div class="breakdown-block">
          <div class="breakdown-title-row">
            <span class="panel-box-title">Compatibility score breakdown</span>
            <span class="breakdown-score-total">${rec.overall_score.toFixed(2)} / 100</span>
          </div>
          ${rows
            .map(([label, val, maxScale, accent]) => {
              const num = Number(val);
              const pct = Math.min(100, (Math.abs(num) / maxScale) * 100);
              const cls = num < 0 ? "neg" : accent ? "accent" : "";
              return `
                <div class="breakdown-row">
                  <span>${escapeHtml(label)}</span>
                  <div class="breakdown-track"><div class="breakdown-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
                  <span class="breakdown-val">${num > 0 && label.includes("adjustment") ? "+" : ""}${num.toFixed(1)}</span>
                </div>`;
            })
            .join("")}
          <div style="font-size:0.77rem;color:var(--ink-muted);margin-top:0.5rem;">
            Compatibility reflects alignment across retrieved profile and job signals rather than a hiring probability.
          </div>
        </div>`;
    } else if (searchHit) {
      breakdownHtml = `
        <div class="breakdown-block">
          <div class="breakdown-title-row">
            <span class="panel-box-title">Retrieval score breakdown</span>
            <span class="breakdown-score-total" style="color:var(--ink-primary);">${searchHit.hybrid_score.toFixed(4)}</span>
          </div>
          <div class="num" style="font-size:0.82rem;color:var(--ink-secondary);">
            Semantic similarity: ${searchHit.semantic_score.toFixed(4)}, FTS5 keyword score: ${searchHit.keyword_score.toFixed(4)}
          </div>
        </div>`;
    }

    let ragHtml = "";
    if (rec && rec.rag_explanation) {
      const rag = rec.rag_explanation;
      ragHtml = `
        <div class="rag-box">
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:0.35rem;gap:0.5rem;">
            <span class="panel-box-title">Match explanation (RAG)</span>
            <span class="rag-meta">${escapeHtml(rag.generated_by)} (${rag.grounded ? "grounded" : "unverified"})</span>
          </div>
          <p style="margin:0 0 0.5rem;font-size:0.86rem;line-height:1.54;">${escapeHtml(rag.summary)}</p>
          ${
            rag.resume_evidence && rag.resume_evidence.length
              ? `<div style="font-size:0.78rem;font-weight:600;color:var(--ink-secondary);">Retrieved resume evidence</div>
                 <ul class="rag-evidence-list">${rag.resume_evidence.map((ev) => `<li>${escapeHtml(ev)}</li>`).join("")}</ul>`
              : ""
          }
        </div>`;
    } else if (rec) {
      ragHtml = `
        <div class="rag-box">
          <div class="panel-box-title" style="margin-bottom:0.3rem;">Compatibility summary</div>
          <p style="margin:0;font-size:0.85rem;color:var(--ink-secondary);">${escapeHtml(rec.explanation)}</p>
        </div>`;
    }

    const matchedChips = rec
      ? rec.matched_skills.map((s) => `<span class="skill-chip matched">Matched: ${escapeHtml(s)}</span>`).join("")
      : "";
    const missingChips = rec
      ? rec.missing_required_skills.map((s) => `<span class="skill-chip missing">Missing: ${escapeHtml(s)}</span>`).join("")
      : "";
    const reqChips = !rec
      ? (job.required_skills || []).map((s) => `<span class="skill-chip">${escapeHtml(s)}</span>`).join("")
      : "";

    content.className = "";
    content.innerHTML = `
      <div class="detail-header">
        <div class="job-eyebrow">
          <span class="job-company">${escapeHtml(job.company)}</span>
          <span class="job-source-tag">${escapeHtml(job.source)} (${escapeHtml(job.source_board)})</span>
          <span class="job-id-tag">Job #${job.id}</span>
        </div>
        <h3 class="detail-title">${escapeHtml(job.title)}</h3>
        <div class="job-meta-line">
          ${escapeHtml(job.location)} | ${escapeHtml(job.work_mode)} | ${escapeHtml(job.experience_level)}
          ${job.employment_type ? ` | ${escapeHtml(job.employment_type)}` : ""}
          ${job.posted_at ? ` | Posted ${escapeHtml(formatDate(job.posted_at))}` : ""}
        </div>

        <div class="skills-inline" style="margin-top:0.7rem;">
          ${matchedChips}${missingChips}${reqChips}
        </div>

        <div class="detail-actions-row">
          ${
            job.application_url
              ? `<a class="btn btn-primary btn-sm" href="${escapeHtml(job.application_url)}" target="_blank" rel="noopener noreferrer">Apply on ${escapeHtml(job.company)}</a>`
              : `<span class="status-pill-text">No external application URL provided</span>`
          }
          ${
            state.candidateId
              ? `<button class="btn btn-sm" id="detail-fb-int" type="button">Interested</button>
                 <button class="btn btn-sm" id="detail-fb-sav" type="button">Save</button>
                 <button class="btn btn-sm" id="detail-fb-hide" type="button">Not interested</button>
                 <span class="fb-status-inline" id="detail-fb-status"></span>`
              : ""
          }
        </div>
      </div>

      ${breakdownHtml}
      ${ragHtml}

      <div>
        <div class="panel-box-title" style="margin-bottom:0.65rem;">Full job description</div>
        <div class="job-desc-body">${escapeHtml(job.description)}</div>
      </div>
    `;

    if (state.candidateId) {
      document.getElementById("detail-fb-int")?.addEventListener("click", () => submitFeedback(job.id, "interested"));
      document.getElementById("detail-fb-sav")?.addEventListener("click", () => submitFeedback(job.id, "saved"));
      document.getElementById("detail-fb-hide")?.addEventListener("click", () => submitFeedback(job.id, "not_interested"));
    }
  }

  // ------------------------------------------------------------------------
  // Rendering: My Profile
  // ------------------------------------------------------------------------

  function renderProfileDossier() {
    const heading = document.getElementById("profile-heading");
    const subline = document.getElementById("profile-subline");
    const container = document.getElementById("profile-dossier-container");

    if (!state.candidate) {
      heading.textContent = "No resume uploaded";
      subline.textContent = "Upload a PDF or DOCX resume to inspect extracted skills, experience, projects, and preferences.";
      container.innerHTML = `
        <div class="empty-state">
          <h3>Resume extraction summary</h3>
          <p>
            Once a resume is uploaded, this view displays your parsed education, core skills, frameworks,
            internships and experience, projects, and saved preferences.
          </p>
        </div>`;
      return;
    }

    const c = state.candidate;
    const p = c.profile;
    const prefs = state.preferences;

    heading.textContent = c.name || `Candidate #${c.candidate_id}`;
    subline.textContent = `Candidate #${c.candidate_id}, ${c.email || "no email extracted"}, file: ${c.resume_filename} (${c.resume_file_type.toUpperCase()}), level: ${c.experience_level}, updated ${formatDate(c.updated_at)}`;

    const eduHtml = (p.education || []).length
      ? p.education
          .map(
            (e) => `
            <div class="dossier-item">
              <div class="dossier-item-title">${escapeHtml(e.degree || e.field_of_study || "Degree")}</div>
              <div class="dossier-item-sub num">${escapeHtml([e.institution, e.graduation_year ? `Class of ${e.graduation_year}` : null, e.gpa ? `GPA ${e.gpa}` : null].filter(Boolean).join(", "))}</div>
            </div>`
          )
          .join("")
      : `<p style="margin:0;font-size:0.85rem;color:var(--ink-muted);">No education items extracted.</p>`;

    const expHtml = (p.experience || []).length
      ? p.experience
          .map(
            (ex) => `
            <div class="dossier-item">
              <div class="dossier-item-title">
                ${escapeHtml(ex.title)}
                ${ex.is_internship ? `<span class="skill-chip matched" style="margin-left:0.4rem;">Internship</span>` : ""}
              </div>
              <div class="dossier-item-sub">${escapeHtml([ex.company, ex.duration].filter(Boolean).join(", "))}</div>
              ${ex.description ? `<p class="dossier-item-desc">${escapeHtml(ex.description)}</p>` : ""}
            </div>`
          )
          .join("")
      : `<p style="margin:0;font-size:0.85rem;color:var(--ink-muted);">No work experience extracted.</p>`;

    const projHtml = (p.projects || []).length
      ? p.projects
          .map(
            (pr) => `
            <div class="dossier-item">
              <div class="dossier-item-title">${escapeHtml(pr.name)}</div>
              ${
                (pr.technologies || []).length
                  ? `<div class="skills-inline" style="margin:0.35rem 0;">${pr.technologies.map((t) => `<span class="skill-chip">${escapeHtml(t)}</span>`).join("")}</div>`
                  : ""
              }
              ${pr.description ? `<p class="dossier-item-desc">${escapeHtml(pr.description)}</p>` : ""}
            </div>`
          )
          .join("")
      : `<p style="margin:0;font-size:0.85rem;color:var(--ink-muted);">No projects extracted.</p>`;

    container.innerHTML = `
      <div class="dossier-grid">
        <div>
          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Core skills and languages</span></div>
            <div class="skills-inline">
              ${(p.skills || []).length ? p.skills.map((s) => `<span class="skill-chip matched">${escapeHtml(s)}</span>`).join("") : '<span style="font-size:0.85rem;color:var(--ink-muted);">None extracted</span>'}
            </div>
          </div>

          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Libraries, frameworks, and tools</span></div>
            <div class="skills-inline">
              ${(p.frameworks_tools || []).length ? p.frameworks_tools.map((s) => `<span class="skill-chip">${escapeHtml(s)}</span>`).join("") : '<span style="font-size:0.85rem;color:var(--ink-muted);">None extracted</span>'}
            </div>
          </div>

          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Education</span></div>
            ${eduHtml}
          </div>

          ${
            (p.certifications || []).length
              ? `<div class="dossier-section">
                   <div class="panel-box-header"><span class="panel-box-title">Certifications</span></div>
                   <ul class="rag-evidence-list">${p.certifications.map((cert) => `<li>${escapeHtml(cert)}</li>`).join("")}</ul>
                 </div>`
              : ""
          }
        </div>

        <div>
          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Technical experience and internships</span></div>
            ${expHtml}
          </div>

          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Projects</span></div>
            ${projHtml}
          </div>

          <div class="dossier-section">
            <div class="panel-box-header"><span class="panel-box-title">Saved preferences and feedback</span></div>
            ${
              prefs
                ? `<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.75rem;font-size:0.84rem;">
                     <div><div class="field-label">Preferred roles</div>${escapeHtml((prefs.preferred_roles || []).join(", ") || "Unspecified")}</div>
                     <div><div class="field-label">Preferred locations</div>${escapeHtml((prefs.preferred_locations || []).join(", ") || "Unspecified")}</div>
                     <div><div class="field-label">Preferred industries</div>${escapeHtml((prefs.preferred_industries || []).join(", ") || "Unspecified")}</div>
                     <div><div class="field-label">Work modes</div>${escapeHtml((prefs.preferred_work_modes || []).join(", ") || "Unspecified")}</div>
                   </div>
                   <div class="num" style="margin-top:0.85rem;font-size:0.8rem;color:var(--ink-muted);">
                     Feedback summary: ${prefs.feedback_summary.interested || 0} interested, ${prefs.feedback_summary.saved || 0} saved, ${prefs.feedback_summary.not_interested || 0} hidden
                   </div>`
                : ""
            }
          </div>
        </div>
      </div>
    `;
  }

  // ------------------------------------------------------------------------
  // AI Career Assistant
  // ------------------------------------------------------------------------

  function updateChatHeader() {
    document.getElementById("chat-session-label").textContent = state.sessionId;
    document.getElementById("chat-candidate-badge").textContent = state.candidateId
      ? `Candidate #${state.candidateId}`
      : "No candidate selected";
  }

  function renderChatMessages() {
    const box = document.getElementById("chat-messages");
    if (!state.chatMessages.length) {
      box.innerHTML = `
        <div class="msg assistant">
          <div class="msg-role">Career Assistant</div>
          <div class="msg-content">
            ${
              state.candidateId
                ? `Connected to Candidate #${state.candidateId}. Ask me to search roles, inspect your profile, explain a recommendation, or compare two jobs.`
                : `Upload a resume first (or load an existing candidate ID in Overview) before chatting with the assistant.`
            }
          </div>
        </div>`;
      return;
    }

    box.innerHTML = state.chatMessages
      .map((m, idx) => {
        const bodyHtml = m.role === "user" ? escapeHtml(m.content) : formatSafeMarkdown(m.content);
        const toolsHtml =
          m.tools && m.tools.length
            ? `<div class="msg-tools">
                 ${m.tools
                   .map(
                     (t) =>
                       `<span class="tool-badge" title="${escapeHtml(JSON.stringify(t.arguments))}">tool: ${escapeHtml(t.tool_name)} (${t.success ? "ok" : "error"})</span>`
                   )
                   .join("")}
               </div>`
            : "";
        const prefsNote =
          m.updatedPreferences && Object.keys(m.updatedPreferences).length
            ? `<div style="margin-top:0.5rem;font-size:0.8rem;color:var(--sage);">
                 Updated preferences saved: ${escapeHtml(JSON.stringify(m.updatedPreferences))}
               </div>`
            : "";
        const retryBtn = m.isError
          ? `<div style="margin-top:0.55rem;"><button class="btn btn-sm" data-retry-idx="${idx}" type="button">Retry last message</button></div>`
          : "";

        return `
          <div class="msg ${m.role}">
            <div class="msg-role">${m.role === "user" ? "You" : "Career Assistant"}</div>
            <div class="msg-content">${bodyHtml}</div>
            ${prefsNote}
            ${toolsHtml}
            ${retryBtn}
          </div>`;
      })
      .join("");

    box.querySelectorAll("[data-retry-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.lastChatAttempt) {
          sendChatMessage(state.lastChatAttempt);
        }
      });
    });

    box.scrollTop = box.scrollHeight;
  }

  function renderReferencedJobsShelf() {
    const shelf = document.getElementById("assistant-ref-jobs");
    if (!state.referencedJobIds.length) {
      shelf.textContent = "Jobs returned by the assistant will appear here for quick inspection.";
      return;
    }
    shelf.innerHTML = `
      <div class="skills-inline">
        ${state.referencedJobIds
          .map((jid) => `<button class="btn btn-sm" data-ref-job="${jid}" type="button">Inspect job #${jid}</button>`)
          .join("")}
      </div>`;

    shelf.querySelectorAll("[data-ref-job]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        setTab("discover");
        await selectJob(Number(btn.dataset.refJob));
      });
    });
  }

  async function sendChatMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || state.busyChat) return;
    if (!state.candidateId) {
      showBanner("Please upload a resume or load a candidate ID first to chat with the career assistant.", "info");
      return;
    }

    state.busyChat = true;
    state.lastChatAttempt = trimmed;
    setChatControlsDisabled(true);
    document.getElementById("chat-input").value = "";
    const statusText = document.getElementById("chat-status-text");

    const low = trimmed.toLowerCase();
    let activeHint = "Sending message. Assistant is thinking...";
    if (low.includes("compare")) {
      activeHint = "Sending message. Assistant is thinking and preparing job comparison...";
    } else if (low.includes("search") || low.includes("find") || low.includes("intern")) {
      activeHint = "Sending message. Assistant is thinking and searching job listings...";
    }
    statusText.textContent = "Thinking...";

    state.chatMessages.push({ role: "user", content: trimmed });
    renderChatMessages();

    const box = document.getElementById("chat-messages");
    const thinking = document.createElement("div");
    thinking.className = "activity-inline";
    thinking.style.marginTop = "0.25rem";
    thinking.innerHTML = `<span class="activity-dot"></span><span>${escapeHtml(activeHint)}</span>`;
    box.appendChild(thinking);
    box.scrollTop = box.scrollHeight;

    try {
      const resp = await apiFetch("/api/v1/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          candidate_id: state.candidateId,
          session_id: state.sessionId,
          message: trimmed,
        }),
      });

      state.chatMessages.push({
        role: "assistant",
        content: resp.reply,
        tools: resp.tools_called || [],
        updatedPreferences: resp.updated_preferences || {},
      });
      statusText.textContent = "Response ready";

      if (Array.isArray(resp.referenced_job_ids) && resp.referenced_job_ids.length) {
        state.referencedJobIds = resp.referenced_job_ids;
        renderReferencedJobsShelf();
      }
      if (resp.updated_preferences && Object.keys(resp.updated_preferences).length) {
        state.preferences = await apiFetch(`/api/v1/preferences/${state.candidateId}`);
        renderOverviewProfile();
        renderProfileDossier();
      }
    } catch (err) {
      statusText.textContent = "Request failed";
      state.chatMessages.push({
        role: "assistant",
        content: `Unable to complete assistant response: ${err.message}`,
        isError: true,
      });
    } finally {
      state.busyChat = false;
      setChatControlsDisabled(false);
      renderChatMessages();
    }
  }

  // ------------------------------------------------------------------------
  // Event Binding & Bootstrapping
  // ------------------------------------------------------------------------

  function bindEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    document.querySelectorAll("[data-nav]").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        setTab(link.dataset.nav);
      });
    });

    document.getElementById("global-banner-close").addEventListener("click", hideBanner);
    document.getElementById("refresh-health-btn").addEventListener("click", loadHealth);
    document.getElementById("overview-go-discover").addEventListener("click", () => setTab("discover"));
    document.getElementById("overview-view-profile").addEventListener("click", () => setTab("profile"));

    const dropzone = document.getElementById("overview-dropzone");
    const overviewInput = document.getElementById("overview-file-input");
    document.getElementById("overview-choose-file").addEventListener("click", () => overviewInput.click());
    overviewInput.addEventListener("change", () => {
      if (overviewInput.files?.[0]) handleResumeUpload(overviewInput.files[0]);
      overviewInput.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (!state.busyUpload) dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      if (!state.busyUpload && e.dataTransfer?.files?.[0]) handleResumeUpload(e.dataTransfer.files[0]);
    });

    const profileInput = document.getElementById("profile-file-input");
    document.getElementById("profile-upload-btn").addEventListener("click", () => profileInput.click());
    profileInput.addEventListener("change", () => {
      if (profileInput.files?.[0]) handleResumeUpload(profileInput.files[0]);
      profileInput.value = "";
    });
    document.getElementById("profile-refresh-btn").addEventListener("click", () => {
      if (state.candidateId) loadCandidateContext(state.candidateId, { loadRecs: false, preserveOnError: true });
    });

    document.getElementById("candidate-lookup-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const raw = document.getElementById("candidate-lookup-input").value.trim();
      const id = parseInt(raw, 10);
      if (!Number.isInteger(id) || id < 1) {
        showBanner("Enter a valid positive integer candidate ID.", "error");
        return;
      }
      const btn = document.getElementById("candidate-lookup-btn");
      btn.disabled = true;
      btn.textContent = "Loading...";
      const ok = await loadCandidateContext(id, { loadRecs: true, preserveOnError: true });
      btn.disabled = false;
      btn.textContent = "Load";
      if (ok) {
        document.getElementById("upload-status-label").textContent = `Candidate #${id}`;
        showBanner(`Loaded Candidate #${id} and prepared recommendations.`, "success");
      }
    });

    document.getElementById("discover-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runJobSearch();
    });
    document.getElementById("reload-discover-btn").addEventListener("click", () => runJobSearch());
    document.getElementById("search-mode-select").addEventListener("change", () => {
      const mode = document.getElementById("search-mode-select").value;
      if (mode === "recommendations") {
        loadRecommendations();
      } else if (document.getElementById("search-query-input").value.trim()) {
        runJobSearch();
      }
    });

    document.getElementById("clear-filters-btn").addEventListener("click", () => {
      document.getElementById("search-query-input").value = "";
      document.getElementById("filter-location").value = "";
      document.getElementById("filter-work-mode").value = "";
      document.getElementById("filter-exp").value = "";
      document.getElementById("search-mode-select").value = "recommendations";
      if (state.candidateId) loadRecommendations();
    });

    document.getElementById("toggle-weights-btn").addEventListener("click", () => {
      document.getElementById("weights-drawer").classList.toggle("hidden");
    });

    [["w-skill", "w-skill-val"], ["w-sem", "w-sem-val"], ["w-exp", "w-exp-val"], ["w-loc", "w-loc-val"], ["w-role", "w-role-val"]].forEach(
      ([id, lbl]) => {
        const inp = document.getElementById(id);
        inp.addEventListener("input", () => {
          document.getElementById(lbl).textContent = `${inp.value}%`;
        });
      }
    );

    document.getElementById("detail-mobile-close").addEventListener("click", () => {
      document.getElementById("job-detail-panel").classList.remove("is-open-mobile");
    });

    document.getElementById("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendChatMessage(document.getElementById("chat-input").value);
    });
    document.getElementById("chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage(document.getElementById("chat-input").value);
      }
    });
    document.querySelectorAll("[data-prompt]").forEach((btn) => {
      btn.addEventListener("click", () => sendChatMessage(btn.dataset.prompt));
    });
    document.getElementById("chat-new-session-btn").addEventListener("click", () => {
      state.sessionId = `web-${Date.now().toString(36)}`;
      state.chatMessages = [];
      state.referencedJobIds = [];
      state.lastChatAttempt = null;
      document.getElementById("chat-status-text").textContent = "";
      updateChatHeader();
      renderChatMessages();
      renderReferencedJobsShelf();
    });
  }

  async function init() {
    bindEvents();
    updateChatHeader();
    renderChatMessages();
    await loadHealth();

    const hashTab = window.location.hash.replace("#", "");
    if (["overview", "discover", "profile", "assistant"].includes(hashTab)) {
      setTab(hashTab);
    }

    const savedId = parseInt(localStorage.getItem(STORAGE_CANDIDATE_KEY) || "", 10);
    if (Number.isInteger(savedId) && savedId > 0) {
      const ok = await loadCandidateContext(savedId, { loadRecs: true, preserveOnError: false });
      if (ok) {
        document.getElementById("upload-status-label").textContent = `Candidate #${savedId}`;
      }
    } else {
      renderOverviewRecommendations();
      renderDiscoverList();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
