/**
 * SYNAPSE AI — Backend REST API Client
 * Connects all redesigned screens to the live Flask + SQLite backend.
 */
window.SynapseAPI = (function () {
  let _csrfToken = "";
  let _onAuthRequired = null;

  async function request(url, options = {}) {
    const opts = { credentials: "same-origin", ...options };
    const method = String(opts.method || "GET").toUpperCase();
    const headers = { ...(opts.headers || {}) };
    if (opts.body && !(opts.body instanceof FormData) && typeof opts.body === "object") {
      headers["Content-Type"] = headers["Content-Type"] || "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    if (_csrfToken && ["POST", "PUT", "PATCH", "DELETE"].includes(method)) {
      headers["X-CSRF-Token"] = _csrfToken;
    }
    opts.headers = headers;
    const res = await fetch(url, opts);
    let data = {};
    try {
      data = await res.json();
    } catch (_) {
      data = { error: `Unexpected server response (${res.status})` };
    }
    if (!res.ok) {
      if (res.status === 401 && data && data.auth_required && typeof _onAuthRequired === "function") {
        try {
          _onAuthRequired(data);
        } catch (_) {}
      }
      const err = new Error(data.error || `Request failed (${res.status})`);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  return {
    setCsrfToken: (token) => {
      _csrfToken = String(token || "");
    },
    setAuthHandler: (fn) => {
      _onAuthRequired = typeof fn === "function" ? fn : null;
    },
    getAuthMe: () => request("/auth/me"),
    register: (payload) => request("/auth/register", { method: "POST", body: payload }),
    login: (payload) => request("/auth/login", { method: "POST", body: payload }),
    logout: () => request("/auth/logout", { method: "POST", body: {} }),
    changePassword: (payload) => request("/auth/change-password", { method: "POST", body: payload }),

    getHealth: () => request("/health"),
    getSubjects: () => request("/subjects"),
    createSubject: (name) => request("/subjects", { method: "POST", body: { name } }),
    renameSubject: (id, name) => request(`/subjects/${encodeURIComponent(id)}`, { method: "PUT", body: { name } }),
    deleteSubject: (id) => request(`/subjects/${encodeURIComponent(id)}`, { method: "DELETE" }),
    resetSubject: (id) => request(`/reset/${encodeURIComponent(id)}`, { method: "POST" }),

    getSubjectFiles: (id) => request(`/subjects/${encodeURIComponent(id)}/files`),
    deleteSubjectFile: (id, filename) =>
      request(`/subjects/${encodeURIComponent(id)}/files/${encodeURIComponent(filename)}`, { method: "DELETE" }),
    getSubjectOutline: (id, documentName = "") => {
      const base = `/subjects/${encodeURIComponent(id)}/outline`;
      return request(documentName ? `${base}?document=${encodeURIComponent(documentName)}` : base);
    },

    uploadNotes: (formData) => request("/upload", { method: "POST", body: formData }),
    getUploadProgress: (uploadId) => request(`/upload/progress/${encodeURIComponent(uploadId)}`),

    // Official Syllabus-to-Readiness Engine
    getSyllabus: (subject) => request(`/syllabus?subject=${encodeURIComponent(subject)}`),
    uploadSyllabus: (payload) =>
      payload instanceof FormData
        ? request("/syllabus/upload", { method: "POST", body: payload })
        : request("/syllabus/upload", { method: "POST", body: payload }),
    mapNotesToSyllabus: (subject) => request("/syllabus/map-notes", { method: "POST", body: { subject } }),
    addSyllabusTopic: (payload) => request("/syllabus/topics", { method: "POST", body: payload }),
    updateSyllabusTopic: (topicId, payload) =>
      request(`/syllabus/topics/${encodeURIComponent(topicId)}`, { method: "PUT", body: payload }),
    deleteSyllabusTopic: (topicId, subject) =>
      request(`/syllabus/topics/${encodeURIComponent(topicId)}?subject=${encodeURIComponent(subject)}`, { method: "DELETE" }),

    // Previous Question Paper Intelligence
    getPapers: (subject) => request(`/papers?subject=${encodeURIComponent(subject)}`),
    uploadPaper: (formData) => request("/papers/upload", { method: "POST", body: formData }),
    updatePaperQuestion: (questionId, payload) =>
      request(`/papers/questions/${encodeURIComponent(questionId)}`, { method: "PUT", body: payload }),
    deletePaper: (paperId, subject) =>
      request(`/papers/${encodeURIComponent(paperId)}?subject=${encodeURIComponent(subject)}`, { method: "DELETE" }),
    generatePaperPractice: (payload) => request("/papers/practice", { method: "POST", body: payload }),

    // AI Tutor & Exam Answer Evaluator
    askTutor: (payload) => request("/ask", { method: "POST", body: payload }),
    getConversations: (subject) => request(`/conversations?subject=${encodeURIComponent(subject)}`),
    getConversation: (convId, subject) => request(`/conversations/${encodeURIComponent(convId)}?subject=${encodeURIComponent(subject)}`),
    deleteConversation: (convId, subject) => request(`/conversations/${encodeURIComponent(convId)}?subject=${encodeURIComponent(subject)}`, { method: "DELETE" }),
    evaluateAnswer: (payload) => request("/evaluate", { method: "POST", body: payload }),
    getEvaluationHistory: (subject) => request(`/evaluate/history?subject=${encodeURIComponent(subject)}`),

    generateQuiz: (payload) => request("/quiz", { method: "POST", body: payload }),
    generateDiagnostic: (payloadOrSubject) =>
      request("/diagnostic", {
        method: "POST",
        body: typeof payloadOrSubject === "object" && payloadOrSubject ? payloadOrSubject : { subject: payloadOrSubject },
      }),
    submitQuizAttempt: (payload) => request("/quiz/attempts", { method: "POST", body: payload }),
    getQuizAttempts: (subject, documentName = "") => {
      const qs = new URLSearchParams({ subject: subject || "" });
      if (documentName) qs.set("document", documentName);
      return request(`/quiz/attempts?${qs.toString()}`);
    },
    getQuizAttemptDetail: (attemptId) => request(`/quiz/attempts/${encodeURIComponent(attemptId)}`),
    deleteQuizAttempt: (attemptId, subject = "", documentName = "") => {
      const qs = new URLSearchParams();
      if (subject) qs.set("subject", subject);
      if (documentName) qs.set("document", documentName);
      const suffix = qs.toString() ? `?${qs.toString()}` : "";
      return request(`/quiz/attempts/${encodeURIComponent(attemptId)}${suffix}`, { method: "DELETE" });
    },
    clearQuizHistory: (payload) => request("/quiz/attempts/clear", { method: "POST", body: payload }),

    getLearningProgress: (subject, documentName = "") => {
      const qs = new URLSearchParams({ subject: subject || "" });
      if (documentName) qs.set("document", documentName);
      return request(`/learning/progress?${qs.toString()}`);
    },

    draftPlan: (payload) => request("/plan", { method: "POST", body: payload }),
    getActivePlan: (subject) => request(`/study-plan?subject=${encodeURIComponent(subject)}`),
    getStudyPlanHistory: (subject) => request(`/study-plan/history?subject=${encodeURIComponent(subject || "")}`),
    approvePlan: (payload) => request("/study-plan/approve", { method: "POST", body: payload }),
    deleteStudyPlan: (planId, payload = {}) =>
      request(`/study-plan/${encodeURIComponent(planId)}`, { method: "DELETE", body: payload }),
    clearStudyPlanHistory: (payload) => request("/study-plan/history/clear", { method: "POST", body: payload }),
    updatePlanTask: (payload) => request("/study-plan/task", { method: "POST", body: payload }),
    reschedulePlanTask: (payload) => request("/study-plan/task/reschedule", { method: "POST", body: payload }),
    revisePlan: (subjectOrPayload) =>
      request("/study-plan/revise", {
        method: "POST",
        body: typeof subjectOrPayload === "object" && subjectOrPayload ? subjectOrPayload : { subject: subjectOrPayload },
      }),
    adaptFuturePlan: (payload) => request("/study-plan/regenerate-future", { method: "POST", body: payload }),

    generateFlashcards: (payload) => request("/flashcards", { method: "POST", body: payload }),
    getFlashcards: (subject, opts = {}) => {
      const qs = new URLSearchParams({ subject: subject || "" });
      if (opts && opts.document) qs.set("document", opts.document);
      if (opts && opts.deck_id) qs.set("deck_id", opts.deck_id);
      if (opts && opts.topic) qs.set("topic", opts.topic);
      return request(`/flashcards/reviews?${qs.toString()}`);
    },
    reviewFlashcard: (card_id, outcome) => request("/flashcards/review", { method: "POST", body: { card_id, outcome } }),

    runOrchestrator: (payload) => request("/orchestrator/run", { method: "POST", body: payload }),
    getOrchestratorRuns: (subject) => request(`/orchestrator/runs?subject=${encodeURIComponent(subject)}`),

    // Phase 5 Agentic Learning Orchestrator
    getAgentTools: () => request("/agent/tools"),
    runAgentTurn: (payload) => request("/agent/run", { method: "POST", body: payload }),
    approveAgentAction: (payload) => request("/agent/approve", { method: "POST", body: payload }),
    cancelAgentAction: (payload) => request("/agent/cancel", { method: "POST", body: payload }),

    // Personal Learning Profile
    getProfile: () => request("/profile"),
    saveProfile: (payload) => request("/profile", { method: "POST", body: payload }),
    updateProfile: (payload) => request("/profile", { method: "PUT", body: payload }),

    // Phase 6A: Pomodoro Focus Timer
    getPomodoroState: (historyLimit = 30) =>
      request(`/pomodoro/state?history_limit=${encodeURIComponent(historyLimit)}`),
    getPomodoroPreferences: () => request("/pomodoro/preferences"),
    savePomodoroPreferences: (payload) =>
      request("/pomodoro/preferences", { method: "PUT", body: payload }),
    startPomodoro: (payload) => request("/pomodoro/start", { method: "POST", body: payload }),
    pausePomodoro: (payload = {}) => request("/pomodoro/pause", { method: "POST", body: payload }),
    resumePomodoro: (payload = {}) => request("/pomodoro/resume", { method: "POST", body: payload }),
    resetPomodoro: (payload = {}) => request("/pomodoro/reset", { method: "POST", body: payload }),
    cancelPomodoro: (payload = {}) => request("/pomodoro/cancel", { method: "POST", body: payload }),
    skipPomodoro: (payload = {}) => request("/pomodoro/skip", { method: "POST", body: payload }),
    completePomodoro: (payload = {}) => request("/pomodoro/complete", { method: "POST", body: payload }),
    clearPomodoroHistory: (payload) =>
      request("/pomodoro/history/clear", { method: "POST", body: payload }),
    deletePomodoroSession: (sessionId) =>
      request(`/pomodoro/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" }),

    // Phase 6B: Daily Study Streaks
    getStreaks: () => request("/streaks"),

    // Phase 7: Weekly Learning Report & Progress Insights
    getWeeklyReport: (subject = "__all__", documentName = "", weekStart = "", opts = {}) => {
      const qs = new URLSearchParams({ subject: subject || "__all__" });
      if (documentName) qs.set("document", documentName);
      if (weekStart) qs.set("week_start", weekStart);
      if (opts && opts.include_ai === false) qs.set("include_ai", "0");
      if (opts && opts.refresh) qs.set("refresh", "1");
      return request(`/reports/weekly?${qs.toString()}`);
    },
  };
})();
