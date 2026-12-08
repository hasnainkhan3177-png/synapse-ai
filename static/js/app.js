/**
 * SYNAPSE AI — Main Frontend Controller
 * Connects Dashboard, My Subjects, Subject Detail, AI Tutor, Study Planner,
 * Practice & Quizzes, Flashcards, Learning Analytics, Syllabus Explorer, and Settings.
 */

const state = {
  subjects: [],
  currentSubjectId: localStorage.getItem("synapse_subject_id") || "my-subject",
  currentScreen: "dashboard",
  explanationStyle: localStorage.getItem("synapse_style") || "learn",
  socraticMode: localStorage.getItem("synapse_socratic") === "true",
  lastTopicIndex: null,
  lastPracticeQuestion: "",
  tutorMessages: [],
  tutorConversationId:
    localStorage.getItem("synapse_conv_" + (localStorage.getItem("synapse_subject_id") || "my-subject")) ||
    ("conv_" + Date.now().toString(36)),
  tutorConversations: [],
  tutorLoadedSubject: null,
  tutorDocument: "",
  tutorFiles: [],
  pendingFiles: [],
  draftPlan: null,
  activePlan: null,
  plannerScope: "subject",
  plannerDocument: "",
  plannerFiles: [],
  plannerWeekOffset: 0,
  plannerProfileDefaults: null,
  activeQuiz: null,
  quizSubjectId: "",
  quizDocument: "",
  quizFiles: [],
  quizStartTs: null,
  quizTimerInterval: null,
  quizElapsedSec: 0,
  quizSelectedAnswers: {},
  quizSubmissionToken: "",
  quizSubmitting: false,
  quizReviewTab: "incorrect",
  lastQuizAttemptResult: null,
  flashcardsData: { cards: [], total: 0, due_count: 0, mastered_count: 0, decks: [], active_deck: null },
  currentCardIdx: 0,
  fcSubjectId: "",
  fcDocument: "",
  fcDeckId: "",
  fcFiles: [],
  fcRequestSeq: 0,
  fcSkipSavedRestore: false,
  analyticsSubjectId: "",
  analyticsDocument: null,
  analyticsFiles: [],
  subjectModalMode: "create",
  subjectModalTargetId: null,
  progressData: null,
  syllabusData: null,
  papersData: null,
  profileData: null,
  profileExists: false,
  profileStudentId: "local-student",
  profileDirty: false,
  pomodoroState: null,
  pomodoroSelectedMode: "focus",
  pomodoroSelectedTaskId: "",
  pomodoroSelectedTaskLabel: "",
  pomodoroTickTimer: null,
  pomodoroClockOffsetMs: 0,
  pomodoroCompletingId: "",
  pomodoroLastCompletedSession: null,
  pomodoroChimeEnabled: localStorage.getItem("synapse_pomo_chime") === "true",
  streakData: null,
  memoryGame: null,
  memoryGameOpen: false,
  memoryGameDiff: "easy",
  memoryGameDismissedSessionId: "",
  memoryGameClosedOnBreakEnd: false,
  memoryGameMismatchTimer: null,
  analyticsViewTab: "mastery",
  weeklyReportWeekStart: "",
  weeklyReportData: null,
  authUser: null,
  authRequired: false,
  allowDevBypass: false,
};

const SCREEN_TITLES = {
  dashboard: "Dashboard",
  profile: "Learning Profile",
  subjects: "My Subjects",
  "subject-detail": "Subject Notes & Files",
  tutor: "AI Tutor",
  papers: "Question Papers",
  evaluator: "Exam Answer Evaluator",
  planner: "Study Planner",
  pomodoro: "Focus Timer",
  quiz: "Practice & Quizzes",
  flashcards: "Flashcards",
  analytics: "My Progress",
  syllabus: "Syllabus Explorer",
  settings: "Settings & Privacy",
};

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(msg, duration = 3200) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.remove("show"), duration);
}

function statusBadgeHtml(status) {
  if (status === "Strong") return `<span class="badge badge-strong">✓ Strong</span>`;
  if (status === "Improving") return `<span class="badge badge-improving">↗ Improving</span>`;
  if (status === "Needs Revision" || status === "Needs attention") return `<span class="badge badge-weak">! Needs Revision</span>`;
  if (status === "Insufficient Evidence") return `<span class="badge badge-neutral">◔ Insufficient Evidence</span>`;
  return `<span class="badge badge-neutral">○ Not Assessed</span>`;
}

function unescapeHtmlEntities(str) {
  return String(str || "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, "&");
}

function isEscapedAt(str, pos) {
  let backslashes = 0;
  let i = pos - 1;
  while (i >= 0 && str[i] === "\\") {
    backslashes += 1;
    i -= 1;
  }
  return backslashes % 2 === 1;
}

function looksLikeCurrencyOrNonMath(inner) {
  const t = String(inner || "").trim();
  if (!t) return true;
  // Pure monetary values like $10 or $1,250.50
  if (/^\d[\d,.]*$/.test(t)) return true;
  // Two currency values on the same line, e.g. "$10 and $20"
  if (!t.includes("\\") && !/[=^_{}+*/<>|()\[\]]/.test(t) && (/\s/.test(t) || /^\d/.test(t))) {
    return true;
  }
  return false;
}

function renderLatexHtml(tex, displayMode) {
  const cleaned = String(tex || "").trim();
  if (!cleaned) return "";
  if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
    try {
      const rendered = window.katex.renderToString(cleaned, {
        displayMode: Boolean(displayMode),
        throwOnError: false,
        strict: false,
        trust: false,
        output: "htmlAndMathml",
      });
      return displayMode
        ? `<div class="math-display">${rendered}</div>`
        : `<span class="math-inline">${rendered}</span>`;
    } catch (_err) {
      // Fall back to safe escaped display below
    }
  }
  const delim = displayMode ? `\\[\n${cleaned}\n\\]` : `\\(${cleaned}\\)`;
  return displayMode
    ? `<div class="math-display"><code>${esc(delim)}</code></div>`
    : `<span class="math-inline"><code>${esc(delim)}</code></span>`;
}

function extractInlineDollars(text, onMatch) {
  let out = "";
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "$" && !isEscapedAt(text, i) && text[i + 1] !== "$") {
      // Scan until next unescaped non-double $ on the same line
      let j = i + 1;
      let foundClose = -1;
      while (j < text.length) {
        if (text[j] === "\n") break;
        if (text[j] === "$" && !isEscapedAt(text, j) && text[j + 1] !== "$") {
          foundClose = j;
          break;
        }
        j += 1;
      }
      if (foundClose !== -1) {
        const inner = text.slice(i + 1, foundClose);
        if (!looksLikeCurrencyOrNonMath(inner)) {
          out += onMatch(inner);
          i = foundClose + 1;
          continue;
        }
      }
    }
    out += ch;
    i += 1;
  }
  return out;
}

function extractMathTokens(text, unescapeHtml = false) {
  const mathBlockTokens = [];
  const mathInlineTokens = [];
  const decode = (s) => (unescapeHtml ? unescapeHtmlEntities(s) : s);

  const pushBlock = (rawTex) => {
    const idx = mathBlockTokens.length;
    mathBlockTokens.push(renderLatexHtml(decode(rawTex), true));
    return `\u0001MB${idx}\u0001`;
  };

  const pushInline = (rawTex) => {
    const idx = mathInlineTokens.length;
    mathInlineTokens.push(renderLatexHtml(decode(rawTex), false));
    return `\u0001MT${idx}\u0001`;
  };

  // 1. Display math first: $$...$$, \[...\], and standalone LaTeX math environments
  let s = String(text || "").replace(
    /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\begin\{(aligned|align\*?|gather\*?|equation\*?|cases)\}([\s\S]*?)\\end\{\3\}/g,
    (full, dollarTex, bracketTex, envName, envBody, offset, src) => {
      if (isEscapedAt(src, offset)) return full;
      if (dollarTex !== undefined) return pushBlock(dollarTex);
      if (bracketTex !== undefined) return pushBlock(bracketTex);
      if (envName !== undefined) return pushBlock(`\\begin{${envName}}${envBody || ""}\\end{${envName}}`);
      return full;
    }
  );

  // 2. Inline math \(...\)
  s = s.replace(/\\\(([\s\S]+?)\\\)/g, (full, inner, offset, src) => {
    if (isEscapedAt(src, offset)) return full;
    return pushInline(inner);
  });

  // 3. Inline math $...$ (ignoring escaped \$ and currency amounts)
  s = extractInlineDollars(s, (inner) => pushInline(inner));

  return { text: s, mathBlockTokens, mathInlineTokens };
}

function renderMathInContainer(container) {
  if (!container || typeof window === "undefined") return;
  if (typeof window.renderMathInElement === "function") {
    try {
      window.renderMathInElement(container, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
          { left: "$", right: "$", display: false },
        ],
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
        ignoredClasses: ["md-code", "md-inline-code", "katex"],
        throwOnError: false,
        strict: false,
      });
    } catch (_err) {
      // KaTeX errors never crash UI rendering
    }
  }
}

function renderMarkdownInto(container, rawText) {
  if (!container) return;
  container.innerHTML = formatMarkdownLite(rawText || "");
  renderMathInContainer(container);
}

function restoreInlineTokens(html, codeTokens, mathBlockTokens, mathInlineTokens) {
  let res = html;
  if (mathBlockTokens && mathBlockTokens.length) {
    res = res.replace(/\u0001MB(\d+)\u0001/g, (_, idx) => mathBlockTokens[Number(idx)] || "");
  }
  if (mathInlineTokens && mathInlineTokens.length) {
    res = res.replace(/\u0001MT(\d+)\u0001/g, (_, idx) => mathInlineTokens[Number(idx)] || "");
  }
  if (codeTokens && codeTokens.length) {
    res = res.replace(/\u0001IC(\d+)\u0001/g, (_, idx) => codeTokens[Number(idx)] || "");
  }
  return res;
}

const _BARE_LATEX_MACRO_SRC =
  "(?:\\\\(?:[cd]?frac|sqrt|cbrt|sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|sinh|cosh|tanh|ln|log|lim|sum|prod|int|theta|alpha|beta|gamma|delta|epsilon|zeta|eta|iota|kappa|lambda|mu|nu|xi|rho|sigma|tau|phi|chi|psi|omega|pi|Theta|Delta|Sigma|Omega|Phi|Psi|Lambda|Pi|times|cdot|div|pm|mp|leq|geq|neq|approx|equiv|propto|infty|vec|hat|bar|overline|underline|partial|nabla|mathrm|text|textbf|quad|qquad)\\b|\\\\[;,!:])";
const _BARE_LATEX_HAS_MACRO_RE = new RegExp(_BARE_LATEX_MACRO_SRC);

function _isPureBareLatexLine(line) {
  const s = String(line || "").trim();
  if (!s || !_BARE_LATEX_HAS_MACRO_RE.test(s)) return false;
  let stripped = s
    .replace(/\\(?:text|mathrm|textbf)\s*\{[^}]*\}/g, " ")
    .replace(/\\[a-zA-Z]+/g, " ")
    .replace(/\\[;,!: ]/g, " ");
  // Allow common units like m/s, km/h, deg alongside formula symbols
  stripped = stripped.replace(/\b(?:m\/s|km\/h|rad\/s|deg|kg|Hz)\b/g, " ");
  // Check for prose words of 3+ letters outside commands
  const proseWords = stripped.match(/[A-Za-z]{3,}/g) || [];
  return proseWords.length === 0;
}

function _wrapBareMathInPlainLine(line) {
  const s = String(line || "");
  if (!s || !_BARE_LATEX_HAS_MACRO_RE.test(s)) return s;
  if (_isPureBareLatexLine(s)) {
    return `\\(${s.trim()}\\)`;
  }
  // Scan inside prose lines for math clauses containing LaTeX macros
  const macroRe = new RegExp(_BARE_LATEX_MACRO_SRC, "g");
  const spans = [];
  let m;
  while ((m = macroRe.exec(s)) !== null) {
    spans.push([m.index, m.index + m[0].length]);
  }
  if (!spans.length) return s;

  const isMathLeftToken = (tok) =>
    /^(?:[=+\-*/^_<>|()\[\].,°]+|\d+(?:\.\d+)?|[A-Za-z](?:_[A-Za-z0-9{}]+|\^[A-Za-z0-9{}]+)?|\\[a-zA-Z]+|\\[;,!:])$/.test(tok);
  const proseStopWords = new Set([
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "equal", "equals",
    "for", "from", "gives", "has", "have", "her", "his", "if", "in", "into", "is", "it",
    "its", "not", "of", "on", "or", "per", "so", "than", "that", "the", "then", "this",
    "to", "was", "were", "what", "when", "where", "which", "while", "with", "would",
  ]);

  const expanded = [];
  for (const [mStart, mEnd] of spans) {
    let left = mStart;
    // Consume glued variable/prefix right before backslash (e.g. V\cos\theta)
    while (left > 0 && /[A-Za-z0-9_^{}()\[\].°]/.test(s[left - 1])) {
      left -= 1;
    }
    // Check if an English word >1 letter got glued without space; keep only if math prefix
    let probeLeft = left;
    while (probeLeft > 0) {
      const sliceLeft = s.slice(0, probeLeft);
      const matchPrev = sliceLeft.match(/([ \t]+)([A-Za-z0-9_^{}()\[\]=+\-*/<>|°.,\\]+)$/);
      if (!matchPrev) break;
      const tok = matchPrev[2];
      const lowerTok = tok.toLowerCase();
      if (proseStopWords.has(lowerTok) || (/^[A-Za-z]{2,}$/.test(tok) && !/^[A-Za-z](?:_[A-Za-z0-9]+)?$/.test(tok))) {
        break;
      }
      if (!isMathLeftToken(tok) && !/[=+\-*/^_{}\\]/.test(tok)) break;
      probeLeft -= matchPrev[0].length;
      left = probeLeft;
    }

    let right = mEnd;
    const n = s.length;
    while (right < n) {
      const ch = s[right];
      if (ch === "{" || ch === "(" || ch === "[") {
        const openCh = ch;
        const closeCh = ch === "{" ? "}" : ch === "(" ? ")" : "]";
        let depth = 1;
        let k = right + 1;
        while (k < n && depth > 0) {
          if (s[k] === "\\" && k + 1 < n) {
            k += 2;
            continue;
          }
          if (s[k] === openCh) depth += 1;
          else if (s[k] === closeCh) depth -= 1;
          k += 1;
        }
        right = k;
        continue;
      }
      if (ch === "\\") {
        const nextCmd = s.slice(right).match(/^\\(?:[a-zA-Z]+|[;,!: ])/);
        if (nextCmd) {
          right += nextCmd[0].length;
          continue;
        }
        break;
      }
      if (/[0-9A-Za-z_^°+\-*/=<>|]/.test(ch)) {
        // Stop before a 2+ letter prose word following whitespace
        right += 1;
        continue;
      }
      if (ch === " " || ch === "\t") {
        const rest = s.slice(right).match(/^([ \t]+)([^\s;,?!]+)/);
        if (!rest) break;
        const nextTok = rest[2].replace(/[.;:,!?]+$/, "");
        if (!nextTok || proseStopWords.has(nextTok.toLowerCase())) break;
        if (/^[A-Za-z]{3,}$/.test(nextTok) && !nextTok.startsWith("\\")) break;
        if (/^(?:[A-Za-z0-9_^{}()\[\]\\=+\-*/<>|°.,]+)$/.test(nextTok) && (nextTok.includes("\\") || /[=+\-*/^_0-9(){}]/.test(nextTok) || nextTok.length === 1)) {
          right += rest[1].length + nextTok.length;
          continue;
        }
        break;
      }
      break;
    }
    while (right > left && /[.,;:\s]/.test(s[right - 1])) {
      right -= 1;
    }
    if (expanded.length && left <= expanded[expanded.length - 1][1] + 2) {
      const between = s.slice(expanded[expanded.length - 1][1], left);
      if (/^[ \t=+\-*/^_0-9A-Za-z\\;,]*$/.test(between) && !/\b(?:and|or|gives|is|where)\b/i.test(between)) {
        expanded[expanded.length - 1][1] = Math.max(expanded[expanded.length - 1][1], right);
        continue;
      }
    }
    expanded.push([left, right]);
  }

  let res = "";
  let cursor = 0;
  for (const [st, en] of expanded) {
    if (st < cursor) continue;
    res += s.slice(cursor, st);
    const expr = s.slice(st, en).trim();
    if (expr) res += `\\(${expr}\\)`;
    cursor = en;
  }
  res += s.slice(cursor);
  return res;
}

function normalizeBareLatexOutsideCode(text) {
  const raw = String(text || "");
  if (!raw || !_BARE_LATEX_HAS_MACRO_RE.test(raw)) return raw;
  const protectedChunks = [];
  const hold = (chunk) => {
    const idx = protectedChunks.length;
    protectedChunks.push(chunk);
    return `\u0002NP${idx}\u0002`;
  };
  // Protect fenced code, inline code, and existing math delimiters first
  let s = raw
    .replace(/```[\w+-]*\n[\s\S]*?```/g, hold)
    .replace(/`[^`\n]+`/g, hold)
    .replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\begin\{(aligned|align\*?|gather\*?|equation\*?|cases)\}[\s\S]*?\\end\{\1\}|\\\([\s\S]+?\\\)/g, hold);
  s = extractInlineDollars(s, (inner) => hold(`$${inner}$`));
  s = s.split("\n").map(_wrapBareMathInPlainLine).join("\n");
  return s.replace(/\u0002NP(\d+)\u0002/g, (_, idx) => protectedChunks[Number(idx)] || "");
}

function formatQuizTextHtml(rawText) {
  const normalized = normalizeBareLatexOutsideCode(String(rawText || ""));
  if (normalized.includes("```")) {
    return formatMarkdownLite(normalized);
  }
  return formatInlineMd(esc(normalized), null, true);
}

function formatInlineMd(escapedText, externalTokens = null, convertNewlines = false) {
  let html = String(escapedText || "");
  const codeTokens = [];
  let mathBlockTokens = externalTokens ? externalTokens.mathBlockTokens : [];
  let mathInlineTokens = externalTokens ? externalTokens.mathInlineTokens : [];

  html = html.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code class='mono md-inline-code'>${code}</code>`);
    return `\u0001IC${idx}\u0001`;
  });

  // When called standalone outside formatMarkdownLite, also render inline/display LaTeX safely
  if (!externalTokens) {
    const normalizedStandalone = normalizeBareLatexOutsideCode(unescapeHtmlEntities(html));
    const mathRes = extractMathTokens(esc(normalizedStandalone), true);
    html = mathRes.text;
    mathBlockTokens = mathRes.mathBlockTokens;
    mathInlineTokens = mathRes.mathInlineTokens;
  }

  // Allow LLM-emitted line breaks inside cells/lines safely without unescaping any other HTML
  html = html.replace(/&lt;br\s*\/?&gt;/gi, "<br>");
  if (convertNewlines) {
    html = html.replace(/\n/g, "<br>");
  }
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|[^\w*])\*([^*\n]+?)\*(?=[^\w*]|$)/g, "$1<em>$2</em>");

  return restoreInlineTokens(html, codeTokens, mathBlockTokens, mathInlineTokens);
}

function formatMarkdownLite(text) {
  const raw = String(text || "").replace(/\r\n/g, "\n");
  // 1. Extract fenced code blocks before inline code and math so LaTeX inside code blocks stays literal
  const codeBlocks = [];
  let staged = raw.replace(/```([\w+-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre class="md-code"><code>${esc(code.replace(/\n$/, ""))}</code></pre>`);
    return `\n\u0001CB${idx}\u0001\n`;
  });

  // 2. Extract inline backtick spans before math so `$x$` or `\frac{a}{b}` inside backticks stays literal
  const inlineCodes = [];
  staged = staged.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code class='mono md-inline-code'>${esc(code)}</code>`);
    return `\u0001IC${idx}\u0001`;
  });

  // 2b. Normalize genuine bare LaTeX equations outside code blocks/inline code
  staged = normalizeBareLatexOutsideCode(staged);

  // 3. Extract & KaTeX-render math expressions BEFORE esc() and Markdown block/table/list parsing
  const { text: withMathPlaceholders, mathBlockTokens, mathInlineTokens } = extractMathTokens(staged, false);
  const inlineTokens = { mathBlockTokens, mathInlineTokens };

  const lines = esc(withMathPlaceholders).split("\n");
  const out = [];
  let i = 0;
  let lastNormHeading = "";

  const isTableSeparator = (line) => {
    const t = (line || "").trim();
    if (!t || !t.includes("-")) return false;
    // Supports single/multi-column GFM separators like |---|---|, | - | - |, :---:|---:
    return /^\|?\s*:?-{1,}:?\s*(?:\|\s*:?-{1,}:?\s*)*\|?$/.test(t) && (t.includes("|") || /^-{3,}$/.test(t));
  };

  const findTableSepIdx = (idx) => {
    if (idx + 1 < lines.length && isTableSeparator(lines[idx + 1])) return idx + 1;
    // Recover cleanly if LLM inserted a single blank line between header and separator
    if (idx + 2 < lines.length && !lines[idx + 1].trim() && isTableSeparator(lines[idx + 2])) return idx + 2;
    return -1;
  };

  const splitTableCells = (line, targetLen = 0) => {
    let trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    const cells = trimmed
      .split(/(?<!\\)\|/)
      .map((cell) => formatInlineMd(cell.replace(/\\\|/g, "|").trim(), inlineTokens));
    while (targetLen > 0 && cells.length < targetLen) cells.push("");
    return targetLen > 0 && cells.length > targetLen ? cells.slice(0, targetLen) : cells;
  };

  const parseListBlock = (startIdx) => {
    const getListMatch = (rawLine) => {
      const m = rawLine.match(/^(\s*)(?:([-*+])|(\d+)\.)\s+(.+)$/);
      if (!m) return null;
      return {
        indent: m[1].length,
        type: m[2] ? "ul" : "ol",
        num: m[3] ? Number(m[3]) : null,
        content: m[4],
      };
    };

    const nextNonBlankIdx = (fromIdx) => {
      let j = fromIdx;
      while (j < lines.length && !lines[j].trim()) j += 1;
      return j;
    };

    const hasUpcomingListItem = (fromIdx, baseIndent, listType) => {
      let j = fromIdx;
      while (j < lines.length) {
        const raw = lines[j];
        const tr = raw.trim();
        if (!tr) {
          j += 1;
          continue;
        }
        if (/^(?:#{1,4}\s+|---|\*\*\*|___|\u0001(?:CB|MB)\d+\u0001)/.test(tr)) return false;
        const lm = getListMatch(raw);
        if (lm) {
          if (lm.indent === baseIndent && lm.type === listType) return true;
          if (lm.indent > baseIndent || (listType === "ol" && lm.type === "ul" && lm.indent === baseIndent)) {
            j += 1;
            continue;
          }
          return false;
        }
        j += 1;
      }
      return false;
    };

    const first = getListMatch(lines[startIdx]);
    if (!first) return { html: "", nextIdx: startIdx };

    const buildLevel = (idx, baseIndent, listType) => {
      const firstMatch = getListMatch(lines[idx]);
      const startNum = listType === "ol" && firstMatch && firstMatch.num && firstMatch.num > 1 ? firstMatch.num : 1;
      const items = [];
      let cur = idx;
      while (cur < lines.length) {
        const raw = lines[cur];
        const tr = raw.trim();
        if (!tr) {
          const nb = nextNonBlankIdx(cur + 1);
          if (nb >= lines.length) break;
          const nbMatch = getListMatch(lines[nb]);
          if (
            nbMatch
            && (
              (nbMatch.indent === baseIndent && nbMatch.type === listType)
              || nbMatch.indent > baseIndent
              || (listType === "ol" && items.length && hasUpcomingListItem(nb, baseIndent, "ol"))
            )
          ) {
            cur = nb;
            continue;
          }
          break;
        }
        if (/^(?:#{1,4}\s+|---|\*\*\*|___|\u0001(?:CB|MB)\d+\u0001)/.test(tr)) break;

        const m = getListMatch(raw);
        if (!m) {
          if (items.length && (raw.search(/\S/) > baseIndent || hasUpcomingListItem(cur + 1, baseIndent, listType))) {
            items[items.length - 1] += `<br>${formatInlineMd(tr, inlineTokens)}`;
            cur += 1;
            continue;
          }
          break;
        }
        if (m.indent < baseIndent) break;
        if (m.indent === baseIndent && m.type !== listType) {
          if (listType === "ol" && items.length && m.type === "ul" && hasUpcomingListItem(cur + 1, baseIndent, "ol")) {
            const sub = buildLevel(cur, m.indent, m.type);
            items[items.length - 1] += sub.html;
            cur = sub.nextIdx;
            continue;
          }
          break;
        }

        if (m.indent > baseIndent) {
          if (items.length) {
            const sub = buildLevel(cur, m.indent, m.type);
            items[items.length - 1] += sub.html;
            cur = sub.nextIdx;
            continue;
          }
          baseIndent = m.indent;
        }
        items.push(formatInlineMd(m.content, inlineTokens));
        cur += 1;
      }
      const liHtml = items.map((inner) => `<li>${inner}</li>`).join("");
      const startAttr = listType === "ol" && startNum > 1 ? ` start="${startNum}"` : "";
      return { html: `<${listType} class="md-list"${startAttr}>${liHtml}</${listType}>`, nextIdx: cur };
    };

    return buildLevel(startIdx, first.indent, first.type);
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const cbMatch = trimmed.match(/^\u0001CB(\d+)\u0001$/);
    if (cbMatch) {
      out.push(codeBlocks[Number(cbMatch[1])] || "");
      lastNormHeading = "";
      i += 1;
      continue;
    }

    const mbMatch = trimmed.match(/^\u0001MB(\d+)\u0001$/);
    if (mbMatch) {
      out.push(mathBlockTokens[Number(mbMatch[1])] || "");
      lastNormHeading = "";
      i += 1;
      continue;
    }

    if (/^(?:---|\*\*\*|___)$/.test(trimmed)) {
      out.push(`<hr class="md-hr">`);
      lastNormHeading = "";
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const headingText = headingMatch[2].trim();
      const normHeading = headingText.replace(/[*`_:()\[\]\s]+/g, "").toLowerCase();
      if (normHeading && normHeading === lastNormHeading) {
        i += 1;
        continue;
      }
      lastNormHeading = normHeading;
      const tag = level <= 2 ? "h3" : level === 3 ? "h4" : "h5";
      out.push(`<${tag} class="md-h md-h${level}">${formatInlineMd(headingText, inlineTokens)}</${tag}>`);
      i += 1;
      continue;
    }

    // Markdown table: header line with pipes followed by GFM separator row
    const sepIdx = trimmed.includes("|") ? findTableSepIdx(i) : -1;
    if (sepIdx !== -1) {
      lastNormHeading = "";
      const headers = splitTableCells(line);
      i = sepIdx + 1;
      const bodyRows = [];
      while (i < lines.length) {
        const rowTrim = lines[i].trim();
        if (!rowTrim || !rowTrim.includes("|")) break;
        if (/^(?:#{1,4}\s|\u0001(?:CB|MB)\d+\u0001$)/.test(rowTrim)) break;
        if (/^(?:[-*+]\s|\d+\.\s)/.test(rowTrim) && !rowTrim.startsWith("|")) break;
        bodyRows.push(splitTableCells(lines[i], headers.length));
        i += 1;
      }
      const thHtml = headers.map((h) => `<th>${h}</th>`).join("");
      const trHtml = bodyRows
        .map((cells) => `<tr>${cells.map((c) => `<td>${c}</td>`).join("")}</tr>`)
        .join("");
      out.push(
        `<div class="md-table-wrap"><table class="data-table md-table"><thead><tr>${thHtml}</tr></thead><tbody>${trHtml}</tbody></table></div>`
      );
      continue;
    }

    // Nested unordered or ordered list
    if (/^\s*(?:[-*+]|\d+\.)\s+(.+)$/.test(line)) {
      lastNormHeading = "";
      const res = parseListBlock(i);
      out.push(res.html);
      i = res.nextIdx;
      continue;
    }

    // Paragraph (stop before headings, lists, tables, hr, blank line, code block, or standalone math block)
    lastNormHeading = "";
    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curTrim = cur.trim();
      if (!curTrim) break;
      if (/^(#{1,4}\s+|[-*+]\s+|\d+\.\s+|(?:---|\*\*\*|___)$|\u0001(?:CB|MB)\d+\u0001$)/.test(curTrim)) break;
      if (curTrim.includes("|") && findTableSepIdx(i) !== -1) break;
      paraLines.push(formatInlineMd(curTrim, inlineTokens));
      i += 1;
    }
    out.push(`<p class="md-p">${paraLines.join("<br>")}</p>`);
  }

  return restoreInlineTokens(out.join(""), inlineCodes, mathBlockTokens, mathInlineTokens);
}

/* --------------------------------------------------------------------------
   Theme & Navigation
   -------------------------------------------------------------------------- */

function applyTheme(theme) {
  const t = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem("synapse_theme", t);
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");
  const nextLabel = document.getElementById("settings-next-theme");
  if (icon) icon.textContent = t === "dark" ? "☀" : "☾";
  if (label) label.textContent = t === "dark" ? "Light" : "Dark";
  if (nextLabel) nextLabel.textContent = t === "dark" ? "Light" : "Dark";
}

function toggleTheme() {
  const curr = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(curr === "dark" ? "light" : "dark");
}

function toggleSidebar(open) {
  const sb = document.getElementById("sidebar");
  const bd = document.getElementById("sidebar-backdrop");
  if (!sb || !bd) return;
  sb.classList.toggle("open", open);
  bd.classList.toggle("open", open);
}

function navigateTo(screen) {
  if (state.currentScreen === "profile" && screen !== "profile" && state.profileDirty) {
    if (!confirm("You have unsaved changes in your Learning Profile. Discard changes and leave this page?")) {
      return;
    }
    state.profileDirty = false;
  }
  state.currentScreen = screen;
  document.querySelectorAll(".screen").forEach((el) => {
    el.classList.toggle("active", el.id === `screen-${screen}`);
  });
  document.querySelectorAll(".nav-item, .mobile-nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.screen === screen);
  });
  const bcScreen = document.getElementById("breadcrumb-screen");
  if (bcScreen) bcScreen.textContent = SCREEN_TITLES[screen] || screen;
  toggleSidebar(false);

  if (screen === "dashboard") loadDashboardScreen();
  else if (screen === "subjects") renderSubjectsScreen();
  else if (screen === "subject-detail") loadSubjectDetailScreen();
  else if (screen === "tutor") renderTutorInit();
  else if (screen === "papers") loadPapersScreen();
  else if (screen === "evaluator") loadEvaluatorScreen();
  else if (screen === "planner") loadPlannerScreen();
  else if (screen === "pomodoro") loadPomodoroScreen();
  else if (screen === "quiz") loadQuizScreen();
  else if (screen === "flashcards") loadFlashcardsScreen();
  else if (screen === "analytics") loadAnalyticsScreen();
  else if (screen === "syllabus") loadSyllabusScreen();
  else if (screen === "profile") loadProfileScreen();
}

/* --------------------------------------------------------------------------
   Subjects & Global Top Bar State
   -------------------------------------------------------------------------- */

function getCurrentSubject() {
  return state.subjects.find((s) => s.id === state.currentSubjectId) || state.subjects[0] || null;
}

async function refreshSubjects() {
  try {
    state.subjects = await SynapseAPI.getSubjects();
    if (!state.subjects.some((s) => s.id === state.currentSubjectId) && state.subjects.length > 0) {
      state.currentSubjectId = state.subjects[0].id;
    }
    localStorage.setItem("synapse_subject_id", state.currentSubjectId);
    renderSubjectSelector();
  } catch (err) {
    showToast(err.message || "Failed to load subjects");
  }
}

function renderSubjectSelector() {
  const sel = document.getElementById("subject-selector");
  const sub = getCurrentSubject();
  if (sel) {
    sel.innerHTML = state.subjects
      .map((s) => `<option value="${esc(s.id)}" ${s.id === state.currentSubjectId ? "selected" : ""}>${esc(s.name)}</option>`)
      .join("");
  }
  const bcSub = document.getElementById("breadcrumb-subject");
  if (bcSub && sub) bcSub.textContent = sub.name;

  const pill = document.getElementById("topbar-chunks-pill");
  if (pill && sub) {
    pill.textContent = `${sub.chunks_count || 0} chunks`;
    pill.className = `badge ${sub.chunks_count > 0 ? "badge-info" : "badge-neutral"}`;
  }

  const dueBadge = document.getElementById("nav-due-badge");
  if (dueBadge && sub) {
    const due = sub.due_flashcards_count || 0;
    dueBadge.textContent = due;
    dueBadge.hidden = due <= 0;
  }

  const detailName = document.getElementById("detail-subject-name");
  if (detailName && sub) detailName.textContent = sub.name;
}

function makeConversationId() {
  return "conv_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 6);
}

function getSavedConvId(subjectId) {
  return localStorage.getItem("synapse_conv_" + subjectId) || "";
}

function saveConvId(subjectId, convId) {
  if (subjectId && convId) {
    localStorage.setItem("synapse_conv_" + subjectId, convId);
  }
}

function _resolveDefaultDocumentSelection(files, currentSelection, allowAll = true) {
  const list = Array.isArray(files) ? files : [];
  if (!list.length) return "";
  if (currentSelection && list.some((f) => f.name === currentSelection)) {
    return currentSelection;
  }
  if (list.length === 1) {
    return list[0].name;
  }
  return allowAll ? "" : "";
}

function _populateDocumentSelect(selectEl, files, { includeAll = true, selectedValue = "", emptyLabel = "-- Select source document --" } = {}) {
  if (!selectEl) return "";
  const list = Array.isArray(files) ? files : [];
  const options = [];
  if (includeAll) {
    options.push(`<option value="">All documents</option>`);
  } else {
    options.push(`<option value="">${esc(emptyLabel)}</option>`);
  }
  list.forEach((f) => {
    const st = String(f.extraction_status || "");
    const warn = (st.includes("warning") || st.includes("low_conf") || st.includes("unprocessed")) ? " [Low OCR]" : "";
    options.push(`<option value="${esc(f.name)}">${esc(f.name)} (${f.pages || 0}p, ${f.chunks || 0} chunks)${warn}</option>`);
  });
  selectEl.innerHTML = options.join("");
  const resolved = selectedValue && list.some((f) => f.name === selectedValue) ? selectedValue : "";
  selectEl.value = resolved;
  return resolved;
}

function _populateSubjectSelectEl(selectEl, activeSubjectId, { includeAll = false, allLabel = "All Subjects (Grouped)" } = {}) {
  if (!selectEl) return activeSubjectId || "";
  const subs = state.subjects || [];
  let chosen = activeSubjectId;
  if (includeAll && chosen === "__all__") {
    chosen = "__all__";
  } else if (!chosen || !subs.some((s) => s.id === chosen)) {
    chosen = state.currentSubjectId || (subs[0] && subs[0].id) || "";
  }
  const opts = [];
  if (includeAll) {
    opts.push(`<option value="__all__"${chosen === "__all__" ? " selected" : ""}>${esc(allLabel)}</option>`);
  }
  subs.forEach((s) => {
    opts.push(`<option value="${esc(s.id)}"${s.id === chosen ? " selected" : ""}>${esc(s.name)}</option>`);
  });
  selectEl.innerHTML = opts.join("");
  if (chosen) selectEl.value = chosen;
  return chosen;
}

async function onSubjectChanged(newId) {
  state.currentSubjectId = newId;
  state.tutorDocument = "";
  state.tutorFiles = [];
  state.quizSubjectId = newId;
  state.quizDocument = "";
  state.quizFiles = [];
  state.fcSubjectId = newId;
  state.fcDocument = "";
  state.fcDeckId = "";
  state.fcFiles = [];
  state.fcRequestSeq = (state.fcRequestSeq || 0) + 1;
  state.fcSkipSavedRestore = false;
  _clearFlashcardsStageState({ clearDecks: true, clearDeckId: true });
  state.analyticsSubjectId = newId;
  state.analyticsDocument = null;
  state.analyticsFiles = [];
  state.quizSubmissionToken = "";
  state.quizSubmitting = false;
  state.lastQuizAttemptResult = null;
  state.quizReviewTab = "incorrect";
  localStorage.removeItem("synapse_fc_selection");
  state.lastTopicIndex = null;
  state.lastPracticeQuestion = "";
  state.tutorMessages = [];
  state.tutorConversations = [];
  state.tutorLoadedSubject = null;
  state.tutorConversationId = getSavedConvId(newId) || makeConversationId();
  saveConvId(newId, state.tutorConversationId);
  state.draftPlan = null;
  state.activeQuiz = null;
  localStorage.setItem("synapse_subject_id", newId);
  renderSubjectSelector();
  await populateTopicSuggestions("");
  navigateTo(state.currentScreen);
}

async function populateTopicSuggestions(documentName = "") {
  const dl = document.getElementById("outline-topic-suggestions");
  if (!dl) return;
  dl.innerHTML = "";
  try {
    const data = await SynapseAPI.getSubjectOutline(state.currentSubjectId, documentName || "");
    const topics = Array.isArray(data.outline) ? data.outline : [];
    dl.innerHTML = topics
      .map((item) => `<option value="${esc(item.title || item.topic)}"></option>`)
      .join("");
  } catch (_) {
    dl.innerHTML = "";
  }
}

/* --------------------------------------------------------------------------
   1. DASHBOARD & STUDY ORCHESTRATOR
   -------------------------------------------------------------------------- */

async function loadDashboardScreen() {
  const sub = getCurrentSubject();
  const nextBox = document.getElementById("dash-next-action");
  const planBox = document.getElementById("dash-today-plan");
  const weakBox = document.getElementById("dash-weak-topics");
  const subBox = document.getElementById("dash-subjects-list");
  const actBox = document.getElementById("dash-recent-activity");

  if (!sub) return;
  try {
    const [progress, planRes, streakRes] = await Promise.all([
      SynapseAPI.getLearningProgress(state.currentSubjectId),
      SynapseAPI.getActivePlan(state.currentSubjectId),
      SynapseAPI.getStreaks().catch(() => null),
    ]);
    state.progressData = progress;
    state.activePlan = planRes.plan || null;
    if (streakRes) {
      state.streakData = streakRes;
      renderStreakCard(streakRes);
    }

    const dashSubLabel = document.getElementById("dash-subject-label");
    if (dashSubLabel) dashSubLabel.textContent = sub.name;

    const counts = progress.summary_counts;
    const hasData = Boolean(progress.has_sufficient_data);
    const sylPct = progress.readiness.syllabus_completion_pct ?? 0;
    document.getElementById("dash-syllabus-val").textContent = hasData ? `${sylPct}%` : "Not enough data";
    document.getElementById("dash-assessed-sub").textContent = `${counts.topics_with_notes ?? 0} notes · ${counts.studied ?? 0} studied · ${counts.assessed} assessed`;

    const gdDash = progress.gap_detector || {};
    const strongKpiCount = Array.isArray(gdDash.strong_topics) ? gdDash.strong_topics.length : counts.strong;
    const weakKpiCount = Array.isArray(gdDash.needs_revision_topics) ? gdDash.needs_revision_topics.length : counts.needs_attention;
    document.getElementById("dash-sw-val").textContent = hasData ? `${strongKpiCount} / ${weakKpiCount}` : "Not enough data yet.";
    document.getElementById("dash-readiness-sub").textContent = hasData
      ? `Est. Readiness: ${progress.readiness.score}%`
      : "Complete a quiz to assess mastery";

    const ps = progress.plan_summary;
    const examLabel = ps.exam_date ? `${ps.exam_date}${ps.days_to_exam !== null ? ` (${ps.days_to_exam}d)` : ""}` : "Not set";
    document.getElementById("dash-exam-val").textContent = examLabel;
    document.getElementById("dash-plan-sub").textContent = `Plan: ${ps.completed_tasks} / ${ps.total_tasks} tasks`;
    document.getElementById("dash-cards-val").textContent = progress.flashcards_summary.due_count;

    // Prominent Next Best Action Hero Card
    const rec = progress.recommended_next_action;
    const stepsList = (rec.steps || []).length
      ? `<ul style="margin:6px 0 0;padding-left:18px;font-size:12.5px;color:var(--text-secondary);">${rec.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`
      : "";
    nextBox.innerHTML = `
      <div class="card-header" style="margin-bottom:4px;">
        <div>
          <span class="badge badge-info" style="margin-bottom:6px;">Next Best Action</span>
          <h2 style="margin:0;font-size:18px;">${esc(rec.title)}</h2>
          <div style="margin-top:4px;color:var(--text-secondary);font-size:13.5px;">${esc(rec.reason)}</div>
          ${stepsList}
        </div>
        <button class="btn btn-primary" onclick="handleRecommendedAction()">Start Next Action →</button>
      </div>
    `;

    // Today's Plan Widget
    if (state.activePlan && state.activePlan.tasks && state.activePlan.tasks.length > 0) {
      const todayIso = new Date().toISOString().slice(0, 10);
      const actionable = state.activePlan.tasks.filter((t) => t.status !== "completed" && t.status !== "skipped");
      const todayPending = actionable.filter((t) => (t.scheduled_date || "").slice(0, 10) === todayIso);
      const nextTasks = (todayPending.length > 0 ? todayPending : actionable).slice(0, 3);
      if (nextTasks.length === 0) {
        planBox.innerHTML = `<div class="alert alert-success">All scheduled tasks in your active plan are completed or accounted for!</div>`;
      } else {
        planBox.innerHTML = `<div class="stack-sm">${nextTasks
          .map((t) => {
            const durText = t.duration_minutes ? `${t.duration_minutes}m` : `${t.hours}h`;
            const subLabel = t.subject_name ? `${esc(t.subject_name)} · ` : "";
            const actLabel = esc((t.activity_type || "revision").toUpperCase());
            return `
          <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border:1px solid var(--border);border-radius:8px;gap:8px;">
            <div>
              <div style="font-weight:600;font-size:13px;">Day ${t.day}: ${esc(t.topic)}</div>
              <div style="font-size:12px;color:var(--text-muted);">${subLabel}${actLabel} · ${durText}${t.source_file ? ` · ${esc(t.source_file)}` : ""}</div>
            </div>
            <button class="btn btn-sm" onclick="quickCompleteTask(${t.id})">Mark Done</button>
          </div>`;
          })
          .join("")}</div>`;
      }
    } else {
      planBox.innerHTML = `<div class="empty-state" style="padding:20px;"><h3>No approved study plan yet</h3><p style="margin:0 0 10px;">Set your available hours in Study Planner to build a realistic schedule.</p><button class="btn btn-sm btn-primary" onclick="navigateTo('planner')">Create Plan</button></div>`;
    }

    // Weak & Priority Topics
    const priority = (progress.topic_stats || []).filter((t) => {
      const ms = t.mastery_status || t.status;
      return ms === "Needs Revision" || ms === "Needs attention" || ms === "Improving";
    });
    if (priority.length > 0) {
      weakBox.innerHTML = `<div class="stack-sm">${priority
        .slice(0, 5)
        .map(
          (t) => `
        <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border:1px solid var(--border);border-radius:8px;">
          <div>
            <div style="font-weight:600;font-size:13px;">${esc(t.topic)}</div>
            <div style="font-size:12px;color:var(--text-muted);">${t.accuracy_pct ?? 0}% (${t.correct}/${t.total}) · ${t.attempt_count || 1} attempt(s)</div>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            ${statusBadgeHtml(t.mastery_status || t.status)}
            <button class="btn btn-sm" onclick="openGapAction('${esc((t.recommended_action && t.recommended_action.type) || "tutor")}', '${esc(t.topic)}', '${esc(t.file || "")}')">Review</button>
          </div>
        </div>`
        )
        .join("")}</div>`;
    } else {
      weakBox.innerHTML = `<div class="empty-state" style="padding:20px;"><h3>No weak topics flagged yet</h3><div>Take a Diagnostic Quiz so SYNAPSE AI can diagnose topic-level strengths and gaps.</div></div>`;
    }

    // Active Subjects Summary
    subBox.innerHTML = `<div class="stack-sm">${state.subjects
      .map(
        (s) => `
      <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border:1px solid var(--border);border-radius:8px;">
        <div>
          <div style="font-weight:600;font-size:13px;">${esc(s.name)}</div>
          <div style="font-size:12px;color:var(--text-muted);">${s.files_count} file(s) · ${s.chunks_count} chunks · ${s.has_sufficient_data ? `Readiness est: ${s.readiness_score}%` : "Not assessed yet"}</div>
        </div>
        <button class="btn btn-sm" onclick="selectAndOpenSubject('${esc(s.id)}')">Open</button>
      </div>`
      )
      .join("")}</div>`;

    // Recent Activity (Quiz Attempts & Orchestrator Runs)
    const runs = progress.agent_runs || [];
    const attempts = progress.recent_attempts || [];
    const items = [
      ...runs.slice(0, 3).map((r) => ({
        title: `Orchestrator: ${r.goal}`,
        meta: `${r.status.toUpperCase()} · ${r.steps.length} tool step(s)`,
        ts: r.created_at,
      })),
      ...attempts.slice(0, 3).map((a) => ({
        title: `${a.is_diagnostic ? "Diagnostic" : "Quiz"}: ${a.topic}`,
        meta: `Score: ${a.score}/${a.total}`,
        ts: a.created_at,
      })),
    ].sort((a, b) => (b.ts || "").localeCompare(a.ts || ""));

    actBox.innerHTML = items.length
      ? `<div class="stack-sm">${items
          .slice(0, 5)
          .map(
            (i) => `
          <div style="padding:8px 10px;border:1px solid var(--border);border-radius:8px;">
            <div style="font-weight:600;font-size:13px;">${esc(i.title)}</div>
            <div style="font-size:12px;color:var(--text-muted);">${esc(i.meta)}</div>
          </div>`
          )
          .join("")}</div>`
      : `<div class="empty-state" style="padding:20px;"><h3>No recent activity</h3><div>Run a study workflow, ask the AI Tutor, or complete a quiz.</div></div>`;
  } catch (err) {
    showToast(err.message || "Error loading dashboard");
  }
}

function handleRecommendedAction() {
  const rec = state.progressData && state.progressData.recommended_next_action;
  if (!rec) return;
  if (rec.type === "diagnostic") {
    runQuickDiagnostic();
  } else if (rec.type === "review_topic" && rec.topic) {
    openTopicInTutor(rec.topic);
  } else {
    navigateTo(rec.target_screen || "dashboard");
  }
}

function fillOrchestratorPreset(goalText) {
  document.getElementById("orch-goal-input").value = goalText;
}

async function handleRunOrchestrator() {
  const goal = document.getElementById("orch-goal-input").value.trim();
  const examDate = document.getElementById("orch-exam-date").value;
  const dailyHours = document.getElementById("orch-daily-hours").value;
  const btn = document.getElementById("orch-run-btn");
  const out = document.getElementById("orch-result-container");

  if (!goal) {
    showToast("Enter a study goal first.");
    return;
  }

  btn.disabled = true;
  btn.textContent = "Running Workflow...";
  out.hidden = false;
  out.innerHTML = `<div class="stack-sm"><div class="skeleton" style="width:65%;"></div><div class="skeleton" style="width:90%;"></div></div>`;

  try {
    const res = await SynapseAPI.runOrchestrator({
      subject: state.currentSubjectId,
      goal,
      exam_date: examDate || undefined,
      daily_hours: dailyHours ? Number(dailyHours) : undefined,
      explanation_style: state.explanationStyle,
    });
    renderOrchestratorResult(res);
    loadDashboardScreen();
  } catch (err) {
    out.innerHTML = `<div class="alert alert-danger"><div><strong>Workflow Stopped:</strong> ${esc(err.message)}</div></div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Study Workflow";
  }
}

function renderOrchestratorResult(res) {
  const out = document.getElementById("orch-result-container");
  out.hidden = false;

  const badgeClass =
    res.status === "completed" || res.status === "awaiting_approval"
      ? "badge-strong"
      : res.status === "needs_input"
      ? "badge-improving"
      : "badge-weak";

  const stepsHtml = (res.steps || [])
    .map(
      (s) => `
    <li class="step-trace-item">
      <span class="badge ${s.status === "completed" ? "badge-strong" : "badge-weak"}">${s.status === "completed" ? "✓" : "✕"} Step ${s.step}</span>
      <div style="flex:1;">
        <div><strong class="mono">${esc(s.tool)}</strong> <span style="color:var(--text-muted);font-size:11.5px;">(${s.duration_ms}ms)</span></div>
        <div style="color:var(--text-secondary);margin-top:2px;">${esc(s.output_summary || s.error)}</div>
      </div>
    </li>`
    )
    .join("");

  let actionButtons = "";
  const artifacts = res.artifacts || {};

  if (artifacts.diagnostic_quiz && artifacts.diagnostic_quiz.quiz && artifacts.diagnostic_quiz.quiz.length) {
    state.activeQuiz = artifacts.diagnostic_quiz;
    actionButtons += `<button class="btn btn-primary btn-sm" onclick="openLoadedQuiz()">Start Prepared Diagnostic Quiz (${artifacts.diagnostic_quiz.quiz.length} Qs)</button>`;
  }

  if (artifacts.draft_plan) {
    state.draftPlan = artifacts.draft_plan;
    actionButtons += `<button class="btn btn-primary btn-sm" onclick="approveOrchestratorDraftPlan()">Approve &amp; Save Draft Plan</button>`;
    actionButtons += `<button class="btn btn-sm" onclick="navigateTo('planner')">Inspect Plan Details</button>`;
  }

  if (artifacts.explanation && artifacts.explanation.answer) {
    actionButtons += `<button class="btn btn-sm" onclick="navigateTo('tutor')">Continue in AI Tutor</button>`;
  }

  if (res.missing_inputs && res.missing_inputs.includes("upload_notes")) {
    actionButtons += `<button class="btn btn-primary btn-sm" onclick="navigateTo('subject-detail')">Upload Notes</button>`;
  }

  let explanationPreview = "";
  if (artifacts.explanation && artifacts.explanation.answer) {
    explanationPreview = `<div class="card" style="margin-top:10px;background:var(--bg-subtle);">${formatMarkdownLite(artifacts.explanation.answer)}</div>`;
  }

  out.innerHTML = `
    <div style="border-top:1px solid var(--border);padding-top:14px;margin-top:8px;" class="stack-sm">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
        <div style="font-weight:600;">${esc(res.summary || "")}</div>
        <span class="badge ${badgeClass}">${esc(res.status)}</span>
      </div>
      ${actionButtons ? `<div style="display:flex;gap:8px;flex-wrap:wrap;">${actionButtons}</div>` : ""}
      ${explanationPreview}
      <details>
        <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--text-muted);">View Orchestrator Tool Trace (${(res.steps || []).length} steps)</summary>
        <ul class="step-trace">${stepsHtml}</ul>
      </details>
    </div>
  `;
}

async function approveOrchestratorDraftPlan() {
  if (!state.draftPlan) return;
  try {
    await SynapseAPI.approvePlan({
      subject: state.draftPlan.subject_id || state.currentSubjectId,
      plan: state.draftPlan.plan,
      days: state.draftPlan.days,
      hours_per_day: state.draftPlan.hours_per_day,
      exam_date: state.draftPlan.exam_date || "",
      assumptions: state.draftPlan.assumptions || {},
      scope_mode: state.draftPlan.scope_mode || "subject",
      scope_document: state.draftPlan.scope_document || "",
      is_starter_plan: Boolean(state.draftPlan.is_starter_plan),
      deferred_topics: state.draftPlan.deferred_topics || [],
    });
    state.draftPlan = null;
    state.plannerWeekOffset = 0;
    showToast("Study plan approved and saved.");
    navigateTo("planner");
  } catch (err) {
    showToast(err.message || "Failed to approve plan");
  }
}

/* --------------------------------------------------------------------------
   2. MY SUBJECTS
   -------------------------------------------------------------------------- */

function renderSubjectsScreen() {
  const grid = document.getElementById("subjects-grid");
  if (!state.subjects.length) {
    grid.innerHTML = `<div class="empty-state"><h3>No subjects yet</h3><button class="btn btn-primary" onclick="openSubjectModal('create')">Create Subject</button></div>`;
    return;
  }

  grid.innerHTML = state.subjects
    .map(
      (s) => `
    <div class="card stack-md" style="${s.id === state.currentSubjectId ? "border-color:var(--primary);" : ""}">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
        <div>
          <h3 style="margin:0;font-size:16px;">${esc(s.name)}</h3>
          <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">${s.files_count} file(s) · ${s.chunks_count} chunks · ${s.topics_count || 0} topics</div>
        </div>
        <span class="badge ${s.readiness_score >= 70 ? "badge-strong" : "badge-info"}">${s.readiness_score || 0}% est.</span>
      </div>

      <div>
        <div style="display:flex;justify-content:space-between;font-size:12px;color:var(--text-muted);margin-bottom:4px;">
          <span>Readiness Estimate</span>
          <span>${s.weak_topics_count || 0} weak topic(s)</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${s.readiness_score || 0}%"></div></div>
      </div>

      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" onclick="selectAndOpenSubject('${esc(s.id)}')">Open Workspace</button>
        <button class="btn btn-sm" onclick="openSubjectModal('rename', '${esc(s.id)}', '${esc(s.name)}')">Rename</button>
        ${state.subjects.length > 1 ? `<button class="btn btn-sm btn-danger" onclick="handleDeleteSubject('${esc(s.id)}', '${esc(s.name)}')">Delete</button>` : ""}
      </div>
    </div>`
    )
    .join("");
}

async function selectAndOpenSubject(subjectId) {
  await onSubjectChanged(subjectId);
  navigateTo("subject-detail");
}

function renameActiveSubject() {
  const curr = (state.subjects || []).find((s) => s.id === state.currentSubjectId);
  if (!curr) {
    showToast("Select a subject first.");
    return;
  }
  openSubjectModal("rename", curr.id, curr.name || "");
}

function openSubjectModal(mode, id = null, currentName = "") {
  state.subjectModalMode = mode;
  state.subjectModalTargetId = id;
  document.getElementById("subject-modal-title").textContent = mode === "rename" ? "Rename Subject" : "Create New Subject";
  document.getElementById("subject-modal-input").value = currentName;
  document.getElementById("subject-modal").classList.add("open");
  document.getElementById("subject-modal-input").focus();
}

function closeSubjectModal() {
  document.getElementById("subject-modal").classList.remove("open");
}

async function saveSubjectModal() {
  const name = document.getElementById("subject-modal-input").value.trim();
  if (!name) {
    showToast("Subject name is required.");
    return;
  }
  try {
    if (state.subjectModalMode === "rename" && state.subjectModalTargetId) {
      await SynapseAPI.renameSubject(state.subjectModalTargetId, name);
      showToast("Subject renamed.");
    } else {
      const created = await SynapseAPI.createSubject(name);
      state.currentSubjectId = created.id;
      showToast(`Created '${created.name}'.`);
    }
    closeSubjectModal();
    await refreshSubjects();
    renderSubjectsScreen();
    if (typeof loadTutorConversations === "function") loadTutorConversations({ skipRestore: true });
    if (state.currentScreen === "dashboard" && typeof loadDashboardScreen === "function") loadDashboardScreen();
    if (state.currentScreen === "subject-detail" && typeof loadSubjectDetailScreen === "function") loadSubjectDetailScreen();
    if (state.currentScreen === "analytics" && typeof refreshActiveAnalyticsView === "function") refreshActiveAnalyticsView();
    if (typeof loadPlannerScreen === "function" && document.getElementById("screen-planner")?.classList.contains("active")) {
      loadPlannerScreen();
    }
  } catch (err) {
    showToast(err.message || "Subject action failed");
  }
}

async function handleDeleteSubject(id, name) {
  if (!confirm(`Delete subject "${name}" and all its stored notes and learning records?`)) return;
  try {
    await SynapseAPI.deleteSubject(id);
    showToast(`Deleted '${name}'.`);
    await refreshSubjects();
    renderSubjectsScreen();
  } catch (err) {
    showToast(err.message || "Could not delete subject");
  }
}

/* --------------------------------------------------------------------------
   3. SUBJECT DETAIL (UPLOAD, FILES, EXTRACTION STATUS)
   -------------------------------------------------------------------------- */

function initUploadDropzone() {
  const dz = document.getElementById("upload-dropzone");
  const inp = document.getElementById("file-input");
  if (!dz || !inp) return;

  dz.addEventListener("click", () => inp.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inp.click();
    }
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    state.pendingFiles = Array.from(e.dataTransfer.files || []);
    renderSelectedFiles();
  });
  inp.addEventListener("change", () => {
    state.pendingFiles = Array.from(inp.files || []);
    renderSelectedFiles();
  });
}

function renderSelectedFiles() {
  const el = document.getElementById("selected-files-list");
  if (!state.pendingFiles.length) {
    el.innerHTML = "";
    return;
  }
  el.innerHTML = `Selected (${state.pendingFiles.length}): ${state.pendingFiles.map((f) => `<strong>${esc(f.name)}</strong>`).join(", ")}`;
}

async function handleUpload() {
  if (!state.pendingFiles.length) {
    showToast("Choose at least one PDF or TXT file first.");
    return;
  }
  const btn = document.getElementById("upload-submit-btn");
  const progBox = document.getElementById("upload-progress-box");
  const progFill = document.getElementById("upload-progress-fill");
  const progMsg = document.getElementById("upload-progress-msg");
  const progPct = document.getElementById("upload-progress-pct");
  const feedback = document.getElementById("upload-feedback");

  const uploadId = "upl_" + Date.now();
  const fd = new FormData();
  fd.append("subject", state.currentSubjectId);
  fd.append("upload_id", uploadId);
  fd.append("reset", document.getElementById("upload-reset-checkbox").checked ? "true" : "false");
  state.pendingFiles.forEach((f) => fd.append("files", f));

  btn.disabled = true;
  progBox.hidden = false;
  feedback.innerHTML = "";

  const poll = setInterval(async () => {
    try {
      const p = await SynapseAPI.getUploadProgress(uploadId);
      if (p.total > 0) {
        const pct = Math.min(100, Math.round((p.page / p.total) * 100));
        progFill.style.width = `${pct}%`;
        progPct.textContent = `${pct}%`;
        progMsg.textContent = p.message || "Reading pages...";
      }
    } catch (_) {}
  }, 600);

  try {
    const res = await SynapseAPI.uploadNotes(fd);
    progFill.style.width = "100%";
    progPct.textContent = "100%";
    progMsg.textContent = "Done!";
    state.pendingFiles = [];
    document.getElementById("file-input").value = "";
    renderSelectedFiles();

    const skippedNote =
      res.skipped_files && res.skipped_files.length
        ? `<div style="margin-top:4px;font-size:12px;">Skipped files: ${res.skipped_files.map((s) => `${esc(s.file)} (${esc(s.reason)})`).join("; ")}</div>`
        : "";
    const lowConfList = res.low_confidence_pages || [];
    const unprocList = res.unprocessed_pages || [];
    const textPages = Number(res.pages_read_as_text || 0);
    const ocrPages = Number(res.pages_used_ocr || 0);
    const lowConfCnt = Number(res.pages_low_confidence || lowConfList.length || 0);
    const unprocCnt = Number(res.pages_empty || unprocList.length || 0);
    const totalPages = Math.max(textPages + ocrPages + unprocCnt, Number(res.pages_total || 0));
    const okPages = Math.max(0, textPages + ocrPages - lowConfCnt);
    const isCriticalUpload = Number(res.new_chunks_added || 0) === 0 && okPages === 0 && totalPages > 0;
    const isPartialUpload = !isCriticalUpload && (lowConfCnt > 0 || unprocCnt > 0);
    const unprocNote = unprocList.length
      ? `<div style="margin-top:4px;font-size:12px;"><strong>Unprocessed pages:</strong> ${unprocList.map((u) => `Page ${u.page} (${esc(u.reason || u.status)})`).join("; ")}</div>`
      : "";
    const lowConfNote = lowConfList.length
      ? `<div style="margin-top:4px;font-size:12px;"><strong>Low OCR confidence pages (excluded from AI retrieval):</strong> ${lowConfList.map((u) => `${esc(u.file || "")} Page ${u.page}${typeof u.ocr_confidence === "number" ? ` (${u.ocr_confidence.toFixed(1)}%)` : ""}`).join("; ")}</div>`
      : "";
    const alertClass = isCriticalUpload ? "alert-danger" : (isPartialUpload ? "alert-partial" : "alert-success");
    const uploadHeadline = isPartialUpload
      ? "File uploaded successfully — Partial extraction"
      : (isCriticalUpload ? "File uploaded — No readable text extracted" : (res.message || "Notes uploaded successfully"));
    const uploadSub = isPartialUpload
      ? "Some pages could not be extracted reliably. AI answers based on this document may not cover those pages."
      : "";
    feedback.innerHTML = `
      <div class="alert ${alertClass}">
        <div>
          <strong>${esc(uploadHeadline)}</strong>${uploadSub ? `<div>${esc(uploadSub)}</div>` : ""}
          <div style="margin-top:4px;font-size:12.5px;">
            ${totalPages} page(s) uploaded · ${okPages} processed successfully · ${lowConfCnt} low OCR confidence · ${unprocCnt} could not be processed · Added ${res.new_chunks_added} reliable chunk(s) &amp; ${res.total_topics} topics.
          </div>
          ${skippedNote}
          ${unprocNote}
          ${lowConfNote}
        </div>
      </div>
    `;
    await refreshSubjects();
    await populateTopicSuggestions();
    await loadSubjectDetailScreen();
  } catch (err) {
    feedback.innerHTML = `<div class="alert alert-danger"><div>${esc(err.message)}</div></div>`;
  } finally {
    clearInterval(poll);
    btn.disabled = false;
  }
}

function _formatFileExtractionRowHtml(f) {
  const pq = Array.isArray(f.page_quality) ? f.page_quality : [];
  const pagesTotal = Number(f.pages_total ?? f.pages ?? 0);
  const lowConfCnt = Number(f.low_confidence_count ?? 0);
  const unprocCnt = Number(f.unprocessed_count ?? f.pages_empty ?? 0);
  const processedCnt = Number(
    f.processed_pages !== undefined ? f.processed_pages : Math.max(0, pagesTotal - lowConfCnt - unprocCnt)
  );
  const health =
    f.extraction_health ||
    (f.extraction_status === "failed" || (pagesTotal > 0 && processedCnt === 0 && Number(f.chunks || 0) === 0)
      ? "critical"
      : (lowConfCnt > 0 || unprocCnt > 0 || f.extraction_status === "completed_with_warnings" || f.extraction_status === "low_confidence_ocr"
          ? "partial"
          : "good"));

  let badgeHtml = `<span class="badge badge-info">${f.pages_used_ocr > 0 ? `OCR Verified (${processedCnt}p)` : "Processed"}</span>`;
  let summaryNote = "";
  if (health === "partial") {
    badgeHtml = `<span class="badge badge-partial">Partial Extraction</span>`;
    summaryNote = `
      <div class="alert alert-partial" style="margin-top:6px;padding:8px 10px;font-size:12px;display:block;">
        <div><strong>File uploaded successfully — Partial extraction</strong></div>
        <div style="margin-top:2px;">Some pages could not be extracted reliably. AI answers based on this document may not cover those pages.</div>
        <div style="margin-top:4px;font-weight:600;">
          ${pagesTotal} pages uploaded · ${processedCnt} processed successfully · ${lowConfCnt} low OCR confidence · ${unprocCnt} could not be processed
        </div>
      </div>
    `;
  } else if (health === "critical") {
    badgeHtml = `<span class="badge badge-weak">Extraction Failed</span>`;
    summaryNote = f.error_message
      ? `<div style="font-size:11.5px;color:var(--danger);margin-top:4px;">${esc(f.error_message)}</div>`
      : `<div style="font-size:11.5px;color:var(--danger);margin-top:4px;">No readable text could be extracted from this file.</div>`;
  }

  const pageChips = pq.length
    ? `<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:6px;">
        ${pq
          .slice(0, 16)
          .map((p) => {
            const pg = p.page || "?";
            const conf = typeof p.ocr_confidence === "number" ? ` ${Math.round(p.ocr_confidence)}%` : "";
            const qst = p.quality_status || (p.is_unreliable ? "low_confidence" : "good");
            const cls =
              qst === "good"
                ? "badge-strong"
                : qst === "low_confidence"
                ? "badge-partial"
                : qst === "ocr_no_text" || qst === "ocr_failed"
                ? "badge-neutral"
                : "badge-info";
            const label = qst === "good" ? `p.${pg}${conf || " text"}` : qst === "low_confidence" ? `p.${pg}${conf} low` : `p.${pg} skipped`;
            return `<span class="badge ${cls}" style="font-size:10.5px;padding:1px 6px;" title="${esc(p.reason || qst)}">${esc(label)}</span>`;
          })
          .join("")}
        ${pq.length > 16 ? `<span style="font-size:11px;color:var(--text-muted);">+${pq.length - 16} more pages</span>` : ""}
      </div>`
    : "";

  return `
    <tr>
      <td>
        <strong>${esc(f.name)}</strong>
        ${summaryNote}
        ${pageChips}
      </td>
      <td>${pagesTotal || f.pages} pg · ${f.chunks} reliable chunk(s)</td>
      <td>${badgeHtml}</td>
      <td><button class="btn btn-sm btn-danger" onclick="handleDeleteFile('${esc(f.name)}')">Delete</button></td>
    </tr>`;
}

async function loadSubjectDetailScreen() {
  renderSubjectSelector();
  const filesBox = document.getElementById("subject-files-container");
  const outBox = document.getElementById("detail-outline-preview");
  filesBox.innerHTML = `<div class="skeleton"></div>`;
  try {
    const [files, outlineRes] = await Promise.all([
      SynapseAPI.getSubjectFiles(state.currentSubjectId),
      SynapseAPI.getSubjectOutline(state.currentSubjectId),
    ]);
    if (!files.length) {
      filesBox.innerHTML = `<div class="empty-state" style="padding:20px;"><h3>No files uploaded yet</h3><div>Upload a PDF or TXT lecture file to begin.</div></div>`;
    } else {
      filesBox.innerHTML = `
        <div class="table-scroll-wrap"><table class="data-table">
          <thead><tr><th>File &amp; Extraction Breakdown</th><th>Pages / Chunks</th><th>Status</th><th></th></tr></thead>
          <tbody>
            ${files.map(_formatFileExtractionRowHtml).join("")}
          </tbody>
        </table></div>
      `;
    }

    const confirmed = outlineRes.confirmed_topics || (outlineRes.outline || []).filter((t) => t.certainty !== "uncertain");
    const uncertain = outlineRes.uncertain_topics || (outlineRes.outline || []).filter((t) => t.certainty === "uncertain");
    const unrelPages = outlineRes.unreliable_pages || [];
    const legacyBanner = outlineRes.has_legacy_documents
      ? `<div class="alert alert-partial" style="margin-bottom:8px;font-size:12.5px;"><strong>Update available:</strong> ${(outlineRes.legacy_documents || []).map(esc).join(", ")} was uploaded before OCR quality checks. Re-upload to inspect per-page confidence.</div>`
      : "";
    const unrelBanner =
      outlineRes.has_unreliable_pages && unrelPages.length
        ? `<div class="alert alert-partial" style="margin-bottom:10px;font-size:12.5px;"><div><strong>Partial extraction info (${unrelPages.length} page(s) excluded from AI answers):</strong> ${unrelPages.slice(0, 8).map((u) => `${esc(u.file)} p.${u.page}${typeof u.ocr_confidence === "number" ? ` (${u.ocr_confidence.toFixed(1)}%)` : ""}`).join(", ")}</div></div>`
        : "";
    const confHtml = confirmed.length
      ? `<div><div style="font-size:12px;font-weight:700;color:var(--text-secondary);margin-bottom:6px;">Confirmed Topics</div><div style="display:flex;gap:8px;flex-wrap:wrap;">${confirmed
          .slice(0, 14)
          .map((t) => `<button class="chip" onclick="openTopicInTutor('${esc(t.title || t.topic)}')">${esc(t.title || t.topic)} (p.${t.page})</button>`)
          .join("")}</div></div>`
      : "";
    const uncHtml = uncertain.length
      ? `<div style="margin-top:10px;"><div style="font-size:12px;font-weight:700;color:#b45309;margin-bottom:6px;">Uncertain Topic Candidates (verify against source page)</div><div style="display:flex;gap:8px;flex-wrap:wrap;">${uncertain
          .slice(0, 10)
          .map((t) => `<button class="chip" style="border-color:#d97706;color:#92400e;" onclick="openTopicInTutor('${esc(t.title || t.topic)}')">${esc(t.title || t.topic)} (p.${t.page} · Uncertain)</button>`)
          .join("")}</div></div>`
      : "";
    outBox.innerHTML =
      legacyBanner +
      unrelBanner +
      (confHtml || uncHtml
        ? confHtml + uncHtml
        : `<div class="empty-state" style="padding:18px;">${outlineRes.has_unreliable_pages ? "No reliable topics could be extracted from low-confidence pages." : "No extracted syllabus topics yet."}</div>`);
  } catch (err) {
    filesBox.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

async function handleDeleteFile(filename) {
  if (!confirm(`Remove "${filename}" and its extracted chunks from this subject?`)) return;
  try {
    await SynapseAPI.deleteSubjectFile(state.currentSubjectId, filename);
    showToast(`Deleted ${filename}.`);
    await refreshSubjects();
    await loadSubjectDetailScreen();
  } catch (err) {
    showToast(err.message || "Delete failed");
  }
}

async function handleResetSubject() {
  const sub = getCurrentSubject();
  if (!confirm(`Clear all uploaded notes and outline from "${sub ? sub.name : state.currentSubjectId}"?`)) return;
  try {
    await SynapseAPI.resetSubject(state.currentSubjectId);
    showToast("Subject notes cleared.");
    await refreshSubjects();
    if (state.currentScreen === "subject-detail") loadSubjectDetailScreen();
    if (state.currentScreen === "dashboard") loadDashboardScreen();
  } catch (err) {
    showToast(err.message || "Reset failed");
  }
}

/* --------------------------------------------------------------------------
   4. AI TUTOR (Adaptive Styles + Socratic Coach + Dedicated Source Panel)
   -------------------------------------------------------------------------- */

function renderTutorWelcome(box) {
  box.innerHTML = `
    <div class="msg-bubble msg-assistant">
      <div class="msg-meta">SYNAPSE AI Tutor · 5 Learning Modes</div>
      <div>Ask anything about your uploaded syllabus &amp; notes. Choose a mode: <strong>Learn</strong> (basics), <strong>Understand</strong> (examples &amp; analogies), <strong>Practise</strong> (interactive Q&amp;A check), <strong>Exam Mode</strong> (structured university answer), or <strong>Evaluate</strong> (rubric grading).</div>
    </div>
  `;
}

function _updateTutorDocBadge() {
  const badge = document.getElementById("tutor-active-doc-badge");
  if (!badge) return;
  const sub = getCurrentSubject();
  const subName = sub ? sub.name : state.currentSubjectId;
  if (!state.tutorFiles || !state.tutorFiles.length) {
    badge.textContent = `Subject: ${subName} · No uploaded notes yet`;
    return;
  }
  if (state.tutorDocument) {
    const fMeta = state.tutorFiles.find((f) => f.name === state.tutorDocument);
    const extra = fMeta ? ` (${fMeta.pages || 0}p, ${fMeta.chunks || 0} chunks)` : "";
    badge.textContent = `Subject: ${subName} · Source: ${state.tutorDocument}${extra}`;
  } else {
    badge.textContent = `Subject: ${subName} · Source: All documents (${state.tutorFiles.length})`;
  }
}

async function loadTutorDocuments() {
  const subId = state.currentSubjectId;
  const sel = document.getElementById("tutor-document-select");
  let files = [];
  try {
    files = await SynapseAPI.getSubjectFiles(subId);
  } catch (_) {
    files = [];
  }
  if (state.currentSubjectId !== subId) return;
  state.tutorFiles = Array.isArray(files) ? files : [];
  state.tutorDocument = _resolveDefaultDocumentSelection(state.tutorFiles, state.tutorDocument, true);
  _populateDocumentSelect(sel, state.tutorFiles, {
    includeAll: true,
    selectedValue: state.tutorDocument,
  });
  _updateTutorDocBadge();
  await populateTopicSuggestions(state.tutorDocument);
}

async function onTutorDocumentChange(docName) {
  state.tutorDocument = docName || "";
  state.tutorMessages = [];
  state.lastTopicIndex = null;
  state.lastPracticeQuestion = "";
  state.tutorConversationId = makeConversationId();
  saveConvId(state.currentSubjectId, state.tutorConversationId);
  _updateTutorDocBadge();
  const box = document.getElementById("tutor-messages");
  if (box) renderTutorWelcome(box);
  renderTutorConversationSelect();
  const srcPanel = document.getElementById("tutor-sources-panel");
  if (srcPanel) {
    const label = state.tutorDocument || "All documents";
    srcPanel.innerHTML = `<div class="empty-state" style="padding:20px;"><h3>Source: ${esc(label)}</h3><div>Ask a question to retrieve citations from ${esc(label)}.</div></div>`;
  }
  const sigBadge = document.getElementById("tutor-signal-badge");
  if (sigBadge) {
    sigBadge.textContent = "Waiting";
    sigBadge.className = "badge badge-neutral";
  }
  await populateTopicSuggestions(state.tutorDocument);
}

function renderTutorConversationSelect() {
  const sel = document.getElementById("tutor-conversation-select");
  if (!sel) return;
  const list = state.tutorConversations || [];
  const activeId = state.tutorConversationId;
  const hasActiveInList = list.some((c) => c.id === activeId);
  const opts = [];
  if (!hasActiveInList) {
    opts.push(`<option value="${esc(activeId)}" selected>New Chat</option>`);
  }
  for (const c of list) {
    const baseLabel = (c.title || "Untitled conversation").slice(0, 38);
    const staleTag = c.stale_document ? " [Outdated notes]" : (c.source_file ? ` [${c.source_file}]` : "");
    const cnt = c.message_count ? ` (${c.message_count})` : "";
    opts.push(
      `<option value="${esc(c.id)}" ${c.id === activeId ? "selected" : ""}>${esc(baseLabel)}${esc(staleTag)}${cnt}</option>`
    );
  }
  sel.innerHTML = opts.join("");
}

function safeExternalHref(rawUrl) {
  const s = String(rawUrl || "").trim();
  if (!s) return "";
  try {
    const parsed = new URL(s);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch (_) {}
  return "";
}

function _sourceModeBannerHtml(sourceMode) {
  const mode = String(sourceMode || "notes_only").toLowerCase();
  if (mode === "web_only") {
    return `<div class="source-provenance-row"><span class="badge badge-warning">NOT COVERED IN YOUR NOTES</span><span class="badge badge-info">ANSWER FROM ONLINE RESEARCH</span></div>`;
  }
  if (mode === "general_ai") {
    return `<div class="source-provenance-row"><span class="badge badge-warning">NOT COVERED IN YOUR NOTES</span><span class="badge badge-ai-fallback">ANSWER FROM GENERAL AI KNOWLEDGE</span></div>`;
  }
  if (mode === "combined") {
    return `<div class="source-provenance-row"><span class="badge badge-partial">COMBINED ANSWER — YOUR NOTES + ONLINE RESEARCH</span></div>`;
  }
  if (mode === "combined_general_ai") {
    return `<div class="source-provenance-row"><span class="badge badge-partial">COMBINED ANSWER — YOUR NOTES + GENERAL AI KNOWLEDGE</span></div>`;
  }
  if (mode === "web_unavailable") {
    return `<div class="source-provenance-row"><span class="badge badge-weak">NOT COVERED IN YOUR NOTES</span><span class="badge badge-neutral">Verified Source Unavailable</span></div>`;
  }
  return `<div class="source-provenance-row"><span class="badge badge-strong">FROM YOUR NOTES</span></div>`;
}

window._tutorGeneratedQuizzes = window._tutorGeneratedQuizzes || {};
window._tutorGeneratedFlashcardTargets = window._tutorGeneratedFlashcardTargets || {};

function _renderTutorAgentMetaHtml(agentMeta) {
  if (!agentMeta || typeof agentMeta !== "object") return "";
  const actions = Array.isArray(agentMeta.actions) ? agentMeta.actions : [];
  const summary = String(agentMeta.action_summary || "").trim();
  const quizArt = agentMeta.quiz_artifact;
  const fcSummary = agentMeta.flashcards_summary;
  const appr = agentMeta.pending_approval;

  const parts = [];

  if (actions.length || summary) {
    const itemsHtml = actions
      .map((a) => {
        const st = String(a.status || "completed");
        const icon = st === "failed" ? "✗" : st === "awaiting_approval" ? "⏳" : "✓";
        const cls = st === "failed" ? "agent-step-failed" : st === "awaiting_approval" ? "agent-step-pending" : "agent-step-done";
        return `<li class="${cls}"><span class="agent-step-icon">${icon}</span><span>${esc(a.label || a.tool || "Step")}${a.detail ? ` — ${esc(a.detail)}` : ""}</span></li>`;
      })
      .join("");
    parts.push(`
      <details class="agent-activity-card">
        <summary class="agent-activity-summary">Agent Activity: ${esc(summary || `${actions.length} step(s)`)}</summary>
        ${itemsHtml ? `<ul class="agent-activity-list">${itemsHtml}</ul>` : ""}
      </details>
    `);
  }

  if (quizArt && Array.isArray(quizArt.quiz) && quizArt.quiz.length) {
    const qKey = String(quizArt.quiz_id || `tquiz_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`);
    window._tutorGeneratedQuizzes[qKey] = quizArt;
    const docTag = quizArt.source_document ? ` · ${esc(quizArt.source_document)}` : "";
    parts.push(`
      <div class="agent-quiz-card">
        <div class="agent-card-info">
          <div class="agent-card-title">Practice Quiz Ready — ${esc(quizArt.topic || "Selected Topic")}</div>
          <div class="agent-card-sub">${quizArt.quiz.length} ${esc(quizArt.difficulty || "medium")} MCQ(s)${docTag} · Not auto-submitted</div>
        </div>
        <button type="button" class="btn btn-primary btn-sm" onclick="openGeneratedQuizFromTutor('${esc(qKey)}')">Open &amp; Solve Quiz</button>
      </div>
    `);
  }

  if (fcSummary && fcSummary.count) {
    const fcKey = String(fcSummary.deck_id || `tfc_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`);
    window._tutorGeneratedFlashcardTargets[fcKey] = fcSummary;
    parts.push(`
      <div class="agent-quiz-card">
        <div class="agent-card-info">
          <div class="agent-card-title">Flashcards Saved — ${esc(fcSummary.topic || "Topic")}</div>
          <div class="agent-card-sub">${Number(fcSummary.count)} card(s)${fcSummary.source_document ? ` · ${esc(fcSummary.source_document)}` : ""}</div>
        </div>
        <button type="button" class="btn btn-outline btn-sm" onclick="openGeneratedFlashcardsFromTutor('${esc(fcKey)}')">Open Flashcards</button>
      </div>
    `);
  }

  if (appr && appr.id) {
    const st = String(appr.status || "pending").toLowerCase();
    const isDestructive = String(appr.action_type || "").startsWith("clear_");
    const approveLabel = isDestructive ? "Confirm Delete" : "Approve &amp; Save Plan";
    const approveClass = isDestructive ? "btn btn-danger btn-sm" : "btn btn-primary btn-sm";
    let statusCtrl = "";
    if (st === "pending") {
      statusCtrl = `
        <div class="agent-approval-actions">
          <button type="button" class="${approveClass}" onclick="approveTutorAgentAction('${esc(appr.id)}', this)">${approveLabel}</button>
          <button type="button" class="btn btn-outline btn-sm" onclick="cancelTutorAgentAction('${esc(appr.id)}', this)">Cancel</button>
        </div>
      `;
    } else if (st === "approved") {
      statusCtrl = `<span class="badge badge-strong">Approved &amp; Applied</span>`;
    } else if (st === "cancelled") {
      statusCtrl = `<span class="badge badge-neutral">Cancelled</span>`;
    } else {
      statusCtrl = `<span class="badge badge-warning">Expired</span>`;
    }
    parts.push(`
      <div class="agent-approval-card ${isDestructive ? "agent-approval-destructive" : ""}" data-approval-id="${esc(appr.id)}">
        <div class="agent-approval-text">
          <div class="agent-card-title">${isDestructive ? "Confirmation Required" : "Pending Study Plan Approval"}</div>
          <div class="agent-card-sub">${esc(appr.proposal_summary || "")}</div>
        </div>
        <div class="agent-approval-controls">${statusCtrl}</div>
      </div>
    `);
  }

  return parts.length ? `<div class="agent-meta-stack">${parts.join("")}</div>` : "";
}

function openGeneratedQuizFromTutor(quizKey) {
  const qData = window._tutorGeneratedQuizzes && window._tutorGeneratedQuizzes[quizKey];
  if (!qData || !Array.isArray(qData.quiz) || !qData.quiz.length) {
    showToast("Quiz data is no longer loaded. Ask the tutor to generate a fresh quiz.", "error");
    return;
  }
  state.quizSubjectId = qData.subject_id || state.currentSubjectId;
  state.quizDocument = qData.source_document || "";
  state.activeQuiz = qData;
  state.lastQuizAttemptResult = null;
  openLoadedQuiz();
}

async function openGeneratedFlashcardsFromTutor(fcKey) {
  const fcData = window._tutorGeneratedFlashcardTargets && window._tutorGeneratedFlashcardTargets[fcKey];
  if (!fcData) {
    await navigateTo("flashcards");
    return;
  }
  const targetSub = fcData.subject_id || state.currentSubjectId;
  if (targetSub && targetSub !== state.currentSubjectId) {
    state.currentSubjectId = targetSub;
    localStorage.setItem("synapse_subject_id", targetSub);
    renderSubjectSelector();
  }
  state.fcSubjectId = targetSub;
  state.fcDocument = fcData.source_document || "";
  state.fcDeckId = fcData.deck_id || "";
  state.fcSkipSavedRestore = true;
  _clearFlashcardsStageState({ clearDecks: false, clearDeckId: false });
  const topicInp = document.getElementById("fc-topic-input");
  if (topicInp) topicInp.value = fcData.topic || "";
  await navigateTo("flashcards");
}

async function approveTutorAgentAction(approvalId, btn) {
  const card = btn ? btn.closest(".agent-approval-card") : null;
  const ctrl = card ? card.querySelector(".agent-approval-controls") : null;
  if (card) {
    card.querySelectorAll("button").forEach((b) => { b.disabled = true; });
  }
  try {
    const res = await SynapseAPI.approveAgentAction({ approval_id: approvalId });
    if (ctrl) {
      ctrl.innerHTML = `<span class="badge badge-strong">Approved &amp; Applied</span>`;
    }
    showToast(res.message || "Action approved and applied.", "success");
    if (res.action_type === "approve_study_plan" && typeof loadPlannerScreen === "function") {
      loadPlannerScreen();
    } else if (res.action_type === "clear_quiz_history") {
      if (typeof refreshLearningProgress === "function") refreshLearningProgress();
      if (typeof loadQuizHistory === "function") loadQuizHistory();
    }
  } catch (err) {
    if (card) {
      card.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
    showToast(err.message || "Approval failed.", "error");
  }
}

async function cancelTutorAgentAction(approvalId, btn) {
  const card = btn ? btn.closest(".agent-approval-card") : null;
  const ctrl = card ? card.querySelector(".agent-approval-controls") : null;
  if (card) {
    card.querySelectorAll("button").forEach((b) => { b.disabled = true; });
  }
  try {
    const res = await SynapseAPI.cancelAgentAction({ approval_id: approvalId });
    if (ctrl) {
      ctrl.innerHTML = `<span class="badge badge-neutral">Cancelled</span>`;
    }
    showToast(res.message || "Cancelled.", "info");
  } catch (err) {
    if (card) {
      card.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
    showToast(err.message || "Could not cancel action.", "error");
  }
}

function applyRestoredConversation(conv) {
  const box = document.getElementById("tutor-messages");
  if (!conv || !Array.isArray(conv.messages) || !conv.messages.length) {
    state.tutorMessages = [];
    state.lastTopicIndex = null;
    if (box) renderTutorWelcome(box);
    return;
  }
  state.tutorConversationId = conv.id;
  saveConvId(state.currentSubjectId, conv.id);
  state.lastTopicIndex = conv.last_topic_index !== undefined ? conv.last_topic_index : null;
  state.tutorMessages = conv.messages.slice(-16).map((m) => ({
    role: m.role,
    text: m.content || "",
    source_mode: m.source_mode || "notes_only",
  }));

  if (box) {
    box.innerHTML = conv.messages
      .map((m) => {
        if (m.role === "user") {
          return `<div class="msg-bubble msg-user"><div class="msg-meta">You</div><div>${esc(m.content || "")}</div></div>`;
        }
        const mMode = m.source_mode || "notes_only";
        const modeRow = (m.sources && m.sources.length) || (m.web_sources && m.web_sources.length) || mMode !== "notes_only"
          ? _sourceModeBannerHtml(mMode)
          : "";
        const agentMetaHtml = typeof _renderTutorAgentMetaHtml === "function"
          ? _renderTutorAgentMetaHtml(m.agent_meta)
          : "";
        return `
          <div class="msg-bubble msg-assistant">
            <div class="msg-meta">SYNAPSE AI Tutor</div>
            ${modeRow}
            <div class="tutor-ans-body">${formatMarkdownLite(m.content || "")}</div>
            ${agentMetaHtml}
            <div class="msg-actions">
              <button class="btn btn-sm" onclick="copyText(this)">Copy</button>
              <button class="btn btn-sm" onclick="speakAnswer(this)">Listen</button>
            </div>
          </div>
        `;
      })
      .join("");
    renderMathInContainer(box);
    box.scrollTop = box.scrollHeight;
  }

  let latestSources = [];
  let latestWebSources = [];
  let latestMode = conv.last_source_mode || "notes_only";
  let foundAssistantMsg = false;
  for (let idx = conv.messages.length - 1; idx >= 0; idx -= 1) {
    const m = conv.messages[idx];
    if (m.role === "assistant") {
      foundAssistantMsg = true;
      latestSources = Array.isArray(m.sources) ? m.sources : [];
      latestWebSources = Array.isArray(m.web_sources) ? m.web_sources : [];
      latestMode = m.source_mode || latestMode;
      break;
    }
  }
  if (!foundAssistantMsg) {
    if (latestMode !== "web_only" && Array.isArray(conv.last_sources)) {
      latestSources = conv.last_sources;
    }
    if (Array.isArray(conv.last_web_sources)) {
      latestWebSources = conv.last_web_sources;
    }
  }
  renderTutorSourcesPanel(latestSources, null, latestMode === "web_unavailable", null, null, latestMode, latestWebSources);
}

async function loadTutorConversations(opts = {}) {
  const subjectId = state.currentSubjectId;
  if (!subjectId) return;
  const skipRestore = Boolean(opts.skipRestore);
  try {
    const data = await SynapseAPI.getConversations(subjectId);
    if (state.currentSubjectId !== subjectId) return;
    state.tutorConversations = data.conversations || [];
    state.tutorLoadedSubject = subjectId;

    if (!skipRestore && !state.tutorMessages.length) {
      const savedId = getSavedConvId(subjectId);
      const isCompatibleConv = (c) => {
        if (!c || c.stale_document) return false;
        if (!state.tutorDocument) return true;
        const refs = Array.isArray(c.referenced_files) ? c.referenced_files : [];
        if (c.source_file && c.source_file !== state.tutorDocument) return false;
        if (refs.length && !refs.includes(state.tutorDocument)) return false;
        return true;
      };
      let targetId = "";
      const savedMatch = savedId ? state.tutorConversations.find((c) => c.id === savedId && isCompatibleConv(c)) : null;
      if (savedMatch) {
        targetId = savedMatch.id;
      } else {
        const latestCompat = state.tutorConversations.find((c) => isCompatibleConv(c));
        if (latestCompat) {
          targetId = latestCompat.id;
        } else if (savedId && !state.tutorConversations.some((c) => c.id === savedId && c.stale_document)) {
          targetId = "";
        }
      }
      if (targetId) {
        const detail = await SynapseAPI.getConversation(targetId, subjectId);
        if (state.currentSubjectId === subjectId && detail && detail.conversation && !detail.conversation.stale_document) {
          applyRestoredConversation(detail.conversation);
        }
      } else {
        // Ensure stale saved conversation ID does not block fresh New Chat
        state.tutorConversationId = makeConversationId();
        saveConvId(subjectId, state.tutorConversationId);
      }
    }
    renderTutorConversationSelect();
  } catch (_) {
    renderTutorConversationSelect();
  }
}

async function switchTutorConversation(convId) {
  if (!convId || !state.currentSubjectId) return;
  if (!state.tutorConversations.some((c) => c.id === convId)) {
    startNewTutorConversation();
    return;
  }
  try {
    const detail = await SynapseAPI.getConversation(convId, state.currentSubjectId);
    if (detail && detail.conversation) {
      const conv = detail.conversation;
      if (conv.stale_document) {
        showToast("This older chat references removed notes; start New Chat to ask from current notes.");
      } else if (conv.source_file && state.tutorFiles.some((f) => f.name === conv.source_file)) {
        state.tutorDocument = conv.source_file;
        const docSel = document.getElementById("tutor-document-select");
        if (docSel) docSel.value = state.tutorDocument;
        _updateTutorDocBadge();
        await populateTopicSuggestions(state.tutorDocument);
      }
      state.lastPracticeQuestion = "";
      applyRestoredConversation(conv);
      renderTutorConversationSelect();
    }
  } catch (err) {
    showToast(err.message || "Could not load conversation");
  }
}

function startNewTutorConversation() {
  state.tutorMessages = [];
  state.lastTopicIndex = null;
  state.lastPracticeQuestion = "";
  state.tutorConversationId = makeConversationId();
  saveConvId(state.currentSubjectId, state.tutorConversationId);
  const box = document.getElementById("tutor-messages");
  if (box) renderTutorWelcome(box);
  renderTutorConversationSelect();
  document.getElementById("tutor-sources-panel").innerHTML = `<div class="empty-state" style="padding:20px;"><h3>New Chat</h3><div>Ask a question grounded in your notes.</div></div>`;
  document.getElementById("tutor-signal-badge").textContent = "Waiting";
  document.getElementById("tutor-signal-badge").className = "badge badge-neutral";
}

async function renderTutorInit() {
  document.querySelectorAll(".style-chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.style === state.explanationStyle);
  });
  const soc = document.getElementById("socratic-toggle");
  if (soc) soc.checked = state.socraticMode;

  const box = document.getElementById("tutor-messages");
  if (!state.tutorMessages.length) {
    renderTutorWelcome(box);
  }
  await loadTutorDocuments();
  if (state.tutorLoadedSubject !== state.currentSubjectId) {
    await loadTutorConversations();
  } else {
    renderTutorConversationSelect();
  }
  updateProfileBadges();
}

function setExplanationStyle(style) {
  state.explanationStyle = style;
  if (style !== "practise") state.lastPracticeQuestion = "";
  localStorage.setItem("synapse_style", style);
  document.querySelectorAll(".style-chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.style === style);
  });
  const inputEl = document.getElementById("tutor-input");
  if (inputEl) {
    if (style === "practise") {
      inputEl.placeholder = "Ask a topic to practice, or type your answer to the active question...";
    } else if (style === "evaluate") {
      inputEl.placeholder = "Paste the question and your written answer to evaluate against your notes...";
    } else if (style === "exam_mode") {
      inputEl.placeholder = "Enter a topic or exam question for a structured university-exam answer...";
    } else {
      inputEl.placeholder = "Ask a question, request an exam answer, or submit a practice response...";
    }
  }
}

function handleTutorEvaluateShortcut() {
  setExplanationStyle("evaluate");
  navigateTo("evaluator");
}

function toggleSocraticMode() {
  state.socraticMode = document.getElementById("socratic-toggle").checked;
  localStorage.setItem("synapse_socratic", String(state.socraticMode));
}

async function clearTutorChat() {
  const prevId = state.tutorConversationId;
  const subId = state.currentSubjectId;
  if (prevId && subId && (state.tutorConversations || []).some((c) => c.id === prevId)) {
    try {
      await SynapseAPI.deleteConversation(prevId, subId);
    } catch (_) {}
  }
  state.tutorMessages = [];
  state.tutorConversationId = makeConversationId();
  saveConvId(subId, state.tutorConversationId);
  state.lastTopicIndex = null;
  state.lastPracticeQuestion = "";
  renderTutorWelcome(document.getElementById("tutor-messages"));
  document.getElementById("tutor-sources-panel").innerHTML = `<div class="empty-state" style="padding:20px;"><h3>Cleared</h3><div>Ask a new question to view citations.</div></div>`;
  document.getElementById("tutor-signal-badge").textContent = "Waiting";
  document.getElementById("tutor-signal-badge").className = "badge badge-neutral";
  await loadTutorConversations({ skipRestore: true });
}

function openTopicInTutor(topic) {
  navigateTo("tutor");
  sendTutorPrompt(`Explain ${topic}`);
}

function sendTutorPrompt(text) {
  document.getElementById("tutor-input").value = text;
  handleTutorSubmit();
}

function compactHistoryText(raw, maxLen) {
  const s = String(raw || "").trim();
  if (s.length <= maxLen) return s;
  const head = Math.max(120, Math.floor(maxLen * 0.56));
  const tail = Math.max(120, maxLen - head - 7);
  return s.slice(0, head).trimEnd() + "\n...\n" + s.slice(-tail).trimStart();
}

async function handleTutorSubmit() {
  const input = document.getElementById("tutor-input");
  const q = input.value.trim();
  if (!q) return;
  input.value = "";

  const box = document.getElementById("tutor-messages");
  const sendBtn = document.getElementById("tutor-send-btn");
  if (!state.tutorMessages.length) box.innerHTML = "";

  // Capture bounded recent turns (preserving both head concepts and tail Study tips/recommendations)
  const historyPayload = state.tutorMessages.slice(-8).map((m) => ({
    role: m.role,
    content: compactHistoryText(m.text || m.content || "", m.role === "user" ? 500 : 2400),
  }));

  state.tutorMessages.push({ role: "user", text: q });
  box.insertAdjacentHTML(
    "beforeend",
    `<div class="msg-bubble msg-user"><div class="msg-meta">You</div><div>${esc(q)}</div></div>`
  );

  const loadingId = "loading-" + Date.now();
  box.insertAdjacentHTML(
    "beforeend",
    `<div id="${loadingId}" class="msg-bubble msg-assistant"><div class="msg-meta">SYNAPSE AI Tutor</div><div class="skeleton" style="width:220px;"></div></div>`
  );
  box.scrollTop = box.scrollHeight;
  sendBtn.disabled = true;

  const reqConvId = state.tutorConversationId;
  const reqSubjectId = state.currentSubjectId;

  try {
    saveConvId(reqSubjectId, reqConvId);
    const turnToken = "turn_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
    const payload = {
      question: q,
      subject: reqSubjectId,
      document: state.tutorDocument || "",
      last_topic_index: state.lastTopicIndex,
      mode: state.socraticMode ? "socratic" : "direct",
      explanation_style: state.explanationStyle,
      conversation_id: reqConvId,
      turn_token: turnToken,
      history: historyPayload,
    };
    if (state.explanationStyle === "practise" && state.lastPracticeQuestion) {
      payload.practice_question = state.lastPracticeQuestion;
    }

    const res = await SynapseAPI.askTutor(payload);
    if (state.tutorConversationId !== reqConvId || state.currentSubjectId !== reqSubjectId) {
      return;
    }
    if (res.conversation_id) {
      state.tutorConversationId = res.conversation_id;
      saveConvId(state.currentSubjectId, res.conversation_id);
    }
    if (res.last_topic_index !== undefined) state.lastTopicIndex = res.last_topic_index;
    if (res.answer) {
      state.tutorMessages.push({ role: "assistant", text: res.answer });
      if (state.tutorMessages.length > 16) {
        state.tutorMessages = state.tutorMessages.slice(-16);
      }
    }

    if (state.explanationStyle === "practise" && !res.not_found) {
      state.lastPracticeQuestion = res.answer || "";
    } else if (state.explanationStyle !== "practise") {
      state.lastPracticeQuestion = "";
    }

    const srcMode = res.source_mode || "notes_only";
    const webSources = Array.isArray(res.web_sources) ? res.web_sources : [];
    const el = document.getElementById(loadingId);
    const metaLabel = `SYNAPSE AI · ${state.socraticMode ? "Socratic Coach" : state.explanationStyle.replace("_", " ")}`;
    const hasCitationBar = (res.sources && res.sources.length) || webSources.length || srcMode !== "notes_only";
    const provenanceRow = hasCitationBar ? _sourceModeBannerHtml(srcMode) : "";
    const notFoundNotice = res.not_found && srcMode !== "web_unavailable"
      ? `<div class="alert alert-warning" style="margin-bottom:8px;">Not covered in the uploaded notes for this subject.</div>`
      : "";
    const formulaWarnings = Array.isArray(res.formula_warnings) ? res.formula_warnings : [];
    const formulaNotice = formulaWarnings.length
      ? `<div class="alert alert-warning formula-accuracy-alert"><strong>Formula accuracy note:</strong> ${esc(formulaWarnings.join(" "))}</div>`
      : "";
    const clarifyOpts = res.needs_clarification && Array.isArray(res.clarification_options) ? res.clarification_options : [];
    const clarifyHtml = clarifyOpts.length
      ? `<div class="quick-chips clarification-pills" style="margin-top:8px;">${clarifyOpts
          .map((opt) => `<button type="button" class="chip clarification-pill" data-clarify-option="${esc(opt)}" onclick="selectClarificationOption(this)">${esc(opt)}</button>`)
          .join("")}</div>`
      : "";
    const agentMetaHtml = _renderTutorAgentMetaHtml(res.agent);

    el.innerHTML = `
      <div class="msg-meta">${esc(metaLabel)}</div>
      ${provenanceRow}
      ${notFoundNotice}
      ${formulaNotice}
      <div class="tutor-ans-body">${formatMarkdownLite(res.answer || "")}</div>
      ${clarifyHtml}
      ${agentMetaHtml}
      <div class="msg-actions">
        <button class="btn btn-sm" onclick="copyText(this)">Copy</button>
        <button class="btn btn-sm" onclick="speakAnswer(this)">Listen</button>
      </div>
    `;
    renderMathInContainer(el.querySelector(".tutor-ans-body"));
    renderTutorSourcesPanel(
      res.sources || [],
      res.retrieval_signals,
      res.not_found,
      res.unreliable_page_warning ? (res.unreliable_pages || []) : null,
      res.insufficient_source_detail || null,
      srcMode,
      webSources
    );
    await loadTutorConversations({ skipRestore: true });
  } catch (err) {
    const el = document.getElementById(loadingId);
    el.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  } finally {
    sendBtn.disabled = false;
    box.scrollTop = box.scrollHeight;
  }
}

function selectClarificationOption(btn) {
  const opt = btn?.dataset?.clarifyOption || btn?.textContent || "";
  const input = document.getElementById("tutor-input");
  if (!opt.trim() || !input) return;
  input.value = opt.trim();
  handleTutorSubmit();
}
window.selectClarificationOption = selectClarificationOption;

function renderTutorSourcesPanel(
  sources,
  signals,
  notFound,
  unreliablePages = null,
  insufficientDetail = null,
  sourceMode = "notes_only",
  webSources = []
) {
  const panel = document.getElementById("tutor-sources-panel");
  const badge = document.getElementById("tutor-signal-badge");
  const notesArr = Array.isArray(sources) ? sources : [];
  const webArr = Array.isArray(webSources) ? webSources : [];
  const effMode = String(sourceMode || "notes_only").toLowerCase();

  if (effMode === "general_ai" && !notesArr.length && !webArr.length) {
    badge.textContent = "General AI Knowledge";
    badge.className = "badge badge-ai-fallback";
    const ocrExtra = (unreliablePages && unreliablePages.length)
      ? `<span style="font-size:0.84em;opacity:0.88;">Low-OCR note page(s) (${unreliablePages.slice(0, 6).map((u) => `${esc(u.file)} p.${u.page}`).join(", ")}) were excluded from note matching.</span>`
      : "";
    panel.innerHTML = `<div class="alert alert-info" style="flex-direction:column;gap:6px;">
      <strong>Not in uploaded notes · Unverified external sources</strong>
      <span>External online sources could not be verified for this turn. The explanation was generated from the AI model's general educational knowledge (never from your PDF) — use it as a learning reference and verify important details when needed.</span>
      ${ocrExtra}
    </div>`;
    return;
  }

  if (insufficientDetail && !notesArr.length && !webArr.length) {
    badge.textContent = unreliablePages && unreliablePages.length ? "Insufficient / Low OCR" : "Insufficient Notes";
    badge.className = "badge badge-warning";
    panel.innerHTML = `<div class="alert alert-warning" style="flex-direction:column;gap:6px;">${formatMarkdownLite(insufficientDetail)}</div>`;
    return;
  }
  if (unreliablePages && unreliablePages.length && !notesArr.length && !webArr.length) {
    badge.textContent = "Low OCR quality";
    badge.className = "badge badge-warning";
    panel.innerHTML = `<div class="alert alert-warning">Referenced page(s) (${unreliablePages.slice(0, 6).map((u) => `${esc(u.file)} p.${u.page}`).join(", ")}) had low OCR confidence and could not be verified as reliable source passages.</div>`;
    return;
  }

  if (effMode === "web_unavailable" || (notFound && !webArr.length && !notesArr.length)) {
    badge.textContent = "Not in notes";
    badge.className = "badge badge-weak";
    panel.innerHTML = `<div class="alert alert-warning">Not covered in your selected notes. No verified external source was retrieved for this reply.</div>`;
    return;
  }

  if (!notesArr.length && !webArr.length) {
    badge.textContent = "0 sources";
    badge.className = "badge badge-neutral";
    panel.innerHTML = `<div class="empty-state" style="padding:18px;">No external source passages needed for this reply.</div>`;
    return;
  }

  if (effMode === "combined") {
    badge.textContent = `Notes (${notesArr.length}) + Web (${webArr.length})`;
    badge.className = "badge badge-partial";
  } else if (effMode === "combined_general_ai") {
    badge.textContent = `Notes (${notesArr.length}) + General AI`;
    badge.className = "badge badge-partial";
  } else if (effMode === "web_only" || (!notesArr.length && webArr.length)) {
    badge.textContent = `${webArr.length} web source(s)`;
    badge.className = "badge badge-info";
  } else {
    badge.textContent = `${notesArr.length} note(s)${signals && signals.max_score ? ` · rel ${signals.max_score}` : ""}`;
    badge.className = "badge badge-strong";
  }

  const sectionsHtml = [];
  if (notesArr.length) {
    sectionsHtml.push(`<div class="source-group-heading">From Your Notes</div>`);
    sectionsHtml.push(
      notesArr
        .map((s, i) => {
          const methodTag = s.extraction_method === "ocr"
            ? ` · OCR${typeof s.ocr_confidence === "number" ? ` ${Math.round(s.ocr_confidence)}%` : ""}`
            : (s.extraction_method === "native_text" ? " · Text" : "");
          return `
      <details class="source-item" ${i === 0 ? "open" : ""}>
        <summary>${esc(s.file)} · Page ${esc(s.page)}${esc(methodTag)}</summary>
        <div class="source-passage">${esc(s.passage || "")}</div>
      </details>`;
        })
        .join("")
    );
  }

  if (webArr.length) {
    sectionsHtml.push(`<div class="source-group-heading">From Online Research (External)</div>`);
    sectionsHtml.push(
      webArr
        .map((w, idx) => {
          const safeHref = safeExternalHref(w.url);
          const extTag = w.extraction_status === "verified_article"
            ? "Verified article"
            : (w.extraction_status === "rss_excerpt" ? "Feed excerpt only" : "");
          const pubLine = [w.publisher, w.trust_tier, extTag].filter(Boolean).join(" · ");
          const pubDateDisplay = w.published_datetime || w.published_date || "";
          const datesLine = [
            pubDateDisplay ? `Published: ${pubDateDisplay}` : "Date not listed",
            w.retrieved_date ? `Retrieved: ${w.retrieved_date}` : "",
          ]
            .filter(Boolean)
            .join(" · ");
          return `
      <div class="web-source-card">
        <div class="web-source-title">[Web ${idx + 1}] ${esc(w.title || w.publisher || "Online Source")}</div>
        ${pubLine ? `<div class="web-source-meta">${esc(pubLine)}</div>` : ""}
        ${safeHref ? `<a class="web-source-url" href="${esc(safeHref)}" target="_blank" rel="noopener noreferrer">${esc(safeHref)}</a>` : ""}
        ${datesLine ? `<div class="web-source-meta">${esc(datesLine)}</div>` : ""}
      </div>`;
        })
        .join("")
    );
  }

  if (effMode === "combined_general_ai" && !webArr.length) {
    sectionsHtml.push(`<div class="source-group-heading">Supplementary Explanation (Unverified)</div>`);
    sectionsHtml.push(
      `<div class="alert alert-info" style="flex-direction:column;gap:4px;">` +
      `<strong>General AI Knowledge Fallback</strong>` +
      `<span>The additional explanation beyond your notes was generated from general AI knowledge because external sources could not be verified.</span>` +
      `</div>`
    );
  }

  panel.innerHTML = sectionsHtml.join("");
}

function copyText(btn) {
  const body = btn.closest(".msg-bubble").querySelector(".tutor-ans-body");
  if (!body) return;
  navigator.clipboard.writeText(body.innerText || "");
  showToast("Copied answer.");
}

function speakAnswer(btn) {
  if (!("speechSynthesis" in window)) {
    showToast("Speech synthesis not supported in this browser.");
    return;
  }
  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
    btn.textContent = "Listen";
    return;
  }
  const body = btn.closest(".msg-bubble").querySelector(".tutor-ans-body");
  if (!body) return;
  const utter = new SpeechSynthesisUtterance(body.innerText);
  utter.onend = () => (btn.textContent = "Listen");
  btn.textContent = "Stop";
  window.speechSynthesis.speak(utter);
}

/* --------------------------------------------------------------------------
   5. STUDY PLANNER (Draft -> Approve -> Complete / Missed -> Revise)
   -------------------------------------------------------------------------- */

function _localIsoDate(d = new Date()) {
  const yr = d.getFullYear();
  const mo = String(d.getMonth() + 1).padStart(2, "0");
  const da = String(d.getDate()).padStart(2, "0");
  return `${yr}-${mo}-${da}`;
}

function _addDaysIso(baseIso, offsetDays) {
  const [y, m, d] = (baseIso || _localIsoDate()).split("-").map(Number);
  const dt = new Date(y, (m || 1) - 1, d || 1);
  dt.setDate(dt.getDate() + offsetDays);
  return _localIsoDate(dt);
}

function _formatReadableDate(isoStr) {
  if (!isoStr) return "";
  const [y, m, d] = isoStr.slice(0, 10).split("-").map(Number);
  if (!y || !m || !d) return isoStr;
  const dt = new Date(y, m - 1, d);
  return dt.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
}

function _formatDurationText(t) {
  const mins = Number(t.duration_minutes || Math.round((Number(t.hours) || 0.5) * 60));
  if (mins >= 60 && mins % 60 === 0) return `${mins / 60}h (${mins} min)`;
  return `${mins} min`;
}

function _activityLabel(act) {
  const map = {
    tutor: "AI Tutor",
    quiz: "Practice Quiz",
    flashcards: "Flashcards",
    notes: "Review Notes",
    revision: "Revision",
  };
  return map[(act || "revision").toLowerCase()] || "Revision";
}

function _priorityBadgeHtml(tierLabel) {
  const t = String(tierLabel || "Not Assessed");
  if (t === "Needs Revision" || t === "Needs attention") return `<span class="badge badge-weak">${esc(t)}</span>`;
  if (t === "Insufficient Evidence") return `<span class="badge badge-partial">${esc(t)}</span>`;
  if (t === "Improving") return `<span class="badge badge-improving">${esc(t)}</span>`;
  if (t === "Strong") return `<span class="badge badge-strong">${esc(t)}</span>`;
  return `<span class="badge badge-neutral">${esc(t)}</span>`;
}

function _taskStatusBadgeHtml(status) {
  const st = String(status || "pending").toLowerCase();
  if (st === "completed") return `<span class="badge badge-strong">✓ Completed</span>`;
  if (st === "skipped") return `<span class="badge badge-neutral">↷ Skipped</span>`;
  if (st === "missed") return `<span class="badge badge-weak">! Missed</span>`;
  if (st === "rescheduled") return `<span class="badge badge-info">↻ Rescheduled</span>`;
  return `<span class="badge badge-neutral">○ Pending</span>`;
}

function _updatePlannerScopeControls() {
  const scopeSel = document.getElementById("plan-scope-select");
  const docGroup = document.getElementById("plan-document-group");
  const docSel = document.getElementById("plan-document-select");
  if (scopeSel) scopeSel.value = state.plannerScope || "subject";
  if (docGroup) docGroup.hidden = state.plannerScope === "all";
  if (docSel) {
    _populateDocumentSelect(docSel, state.plannerFiles || [], {
      includeAll: true,
      selectedValue: state.plannerDocument || "",
    });
  }
}

async function onPlannerScopeChange() {
  const sel = document.getElementById("plan-scope-select");
  state.plannerScope = sel ? sel.value : "subject";
  if (state.plannerScope === "all") state.plannerDocument = "";
  _updatePlannerScopeControls();
}

async function onPlannerDocumentChange() {
  const sel = document.getElementById("plan-document-select");
  state.plannerDocument = sel ? sel.value : "";
}

async function loadPlannerScreen() {
  const activeBox = document.getElementById("plan-active-container");
  try {
    const [res, files, histRes] = await Promise.all([
      SynapseAPI.getActivePlan(state.currentSubjectId),
      SynapseAPI.getSubjectFiles(state.currentSubjectId).catch(() => []),
      SynapseAPI.getStudyPlanHistory(state.currentSubjectId).catch(() => ({ plans: [], summary: {} })),
    ]);
    state.activePlan = res.plan;
    state.plannerFiles = Array.isArray(files) ? files : [];
    state.plannerProfileDefaults = res.profile_defaults || null;
    state.plannerHistoryPlans = Array.isArray(histRes && histRes.plans) ? histRes.plans : [];
    state.plannerHistorySummary = (histRes && histRes.summary) || {};

    if (state.plannerDocument && !state.plannerFiles.some((f) => f.name === state.plannerDocument)) {
      state.plannerDocument = "";
    }
    _updatePlannerScopeControls();

    // Pre-fill daily hours & optional exam date cleanly from Learning Profile without inventing missing exam dates
    const hoursEl = document.getElementById("plan-hours-input");
    const examEl = document.getElementById("plan-exam-date");
    const hintEl = document.getElementById("plan-profile-hint");
    const profDef = res.profile_defaults || {};
    if (hoursEl && !hoursEl.dataset.userModified) {
      if (profDef.daily_study_hours) {
        hoursEl.value = profDef.daily_study_hours;
      } else if (res.plan && res.plan.hours_per_day) {
        hoursEl.value = res.plan.hours_per_day;
      }
    }
    if (examEl && !examEl.dataset.userModified) {
      if (res.plan && res.plan.exam_date) {
        examEl.value = res.plan.exam_date;
      } else if (Array.isArray(profDef.upcoming_exam_dates) && profDef.upcoming_exam_dates.length > 0) {
        const sortedExams = profDef.upcoming_exam_dates
          .filter((e) => e && e.date && e.date >= _localIsoDate())
          .sort((a, b) => a.date.localeCompare(b.date));
        examEl.value = sortedExams.length ? sortedExams[0].date : "";
      } else {
        examEl.value = "";
      }
    }
    if (hintEl) {
      if (profDef.has_profile) {
        const exText = (profDef.upcoming_exam_dates && profDef.upcoming_exam_dates.length)
          ? `${profDef.upcoming_exam_dates.length} saved exam date(s)`
          : "no exam date set";
        hintEl.textContent = `Profile synced: ${profDef.daily_study_hours || 2}h/day · ${profDef.preferred_explanation_style || "Detailed"} · ${exText}`;
      } else {
        hintEl.textContent = "Tip: Set your Learning Profile to auto-sync daily hours and exam dates.";
      }
    }

    renderActivePlan();
    if (state.draftPlan && (state.draftPlan.subject_id === state.currentSubjectId || state.draftPlan.scope_mode === "all")) {
      renderDraftPlan();
    } else {
      document.getElementById("plan-draft-container").hidden = true;
    }
    renderPlanHistory();
  } catch (err) {
    activeBox.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

async function handleGenerateDraftPlan() {
  const examDate = document.getElementById("plan-exam-date").value;
  const days = document.getElementById("plan-days-input").value;
  const hours = document.getElementById("plan-hours-input").value;
  const scope = (document.getElementById("plan-scope-select") || {}).value || state.plannerScope || "subject";
  const docName = scope === "all" ? "" : ((document.getElementById("plan-document-select") || {}).value || state.plannerDocument || "");
  const btn = document.getElementById("plan-generate-btn");

  btn.disabled = true;
  btn.textContent = "Generating...";
  try {
    const payload = {
      adaptive: true,
      scope,
      document: docName,
      subject: state.currentSubjectId,
      hours_per_day: Number(hours) || 2,
    };
    if (days) payload.days = Number(days);
    if (examDate) payload.exam_date = examDate;

    state.draftPlan = await SynapseAPI.draftPlan(payload);
    renderDraftPlan();
    renderPlanHistory();
    showToast("Adaptive draft ready. Review priorities and click Approve & Save.");
  } catch (err) {
    showToast(err.message || "Failed to generate draft plan");
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Adaptive Draft";
  }
}

function renderDraftPlan() {
  const box = document.getElementById("plan-draft-container");
  const d = state.draftPlan;
  if (!d) {
    box.hidden = true;
    if (typeof renderPlanHistory === "function") renderPlanHistory();
    return;
  }
  box.hidden = false;
  const deferred = d.deferred_topics || [];
  const starterNotice = d.is_starter_plan ? (d.assumptions && d.assumptions.starter_notice) : "";
  const budgetWarning = (d.assumptions && d.assumptions.budget_warning) || "";
  box.innerHTML = `
    <div class="card stack-md" style="border-color:var(--primary);">
      <div class="alert alert-warning" style="margin:0;">
        <div>
          <strong>Draft Adaptive Study Plan — Approval Required</strong>
          <div style="font-size:12.5px;margin-top:4px;">
            ${d.days} day(s) · Available max: ${d.hours_per_day} hrs/day (${d.daily_minutes_budget || Math.round(d.hours_per_day * 60)} min cap) · Scheduled: ${d.scheduled_minutes_per_day || 0} min/day · Remaining: ${d.remaining_minutes_per_day != null ? d.remaining_minutes_per_day : Math.max(0, (d.daily_minutes_budget || 120) - (d.scheduled_minutes_per_day || 0))} min/day · Target exam: ${esc(d.exam_date || "None specified")}
          </div>
          ${starterNotice ? `<div style="font-size:12px;margin-top:4px;">${esc(starterNotice)}</div>` : ""}
          ${budgetWarning ? `<div style="font-size:12px;margin-top:4px;">${esc(budgetWarning)}</div>` : ""}
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" onclick="approveOrchestratorDraftPlan()">Approve &amp; Save Plan</button>
          <button class="btn btn-sm" onclick="handleGenerateDraftPlan()">Regenerate</button>
          <button class="btn btn-sm btn-danger" type="button" onclick="promptDiscardDraftPlan()">Discard Draft</button>
        </div>
      </div>

      <div class="table-scroll-wrap"><table class="data-table">
        <thead><tr><th>Date / Day</th><th>Subject &amp; Topic</th><th>Activity &amp; Duration</th><th>Priority &amp; Reason</th></tr></thead>
        <tbody>
          ${(d.plan || [])
            .map(
              (r) => `
            <tr>
              <td><strong>Day ${r.day}</strong><div style="font-size:11px;color:var(--text-muted);">${esc(_formatReadableDate(r.scheduled_date || ""))}</div></td>
              <td>
                ${r.subject_name ? `<span class="badge badge-neutral">${esc(r.subject_name)}</span> ` : ""}
                <strong>${esc(r.topic)}</strong>
                ${r.source_file ? `<div style="font-size:11.5px;color:var(--text-muted);">${esc(r.source_file)}</div>` : ""}
              </td>
              <td>
                <span class="badge badge-info">${esc(_activityLabel(r.activity_type))}</span>
                <strong>${esc(_formatDurationText(r))}</strong>
                <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">${esc(r.active_recall_task || "")}</div>
              </td>
              <td>
                ${_priorityBadgeHtml(r.priority_tier)}
                <div style="font-size:12px;color:var(--text-secondary);margin-top:4px;">${esc(r.priority_reason || "")}</div>
              </td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table></div>
      ${deferred.length ? `<div style="font-size:12px;color:var(--text-muted);">Deferred beyond this window (${deferred.length}): ${esc(deferred.slice(0, 6).map((x) => x.topic).join(", "))}${deferred.length > 6 ? "…" : ""}</div>` : ""}
    </div>
  `;
}

function launchPlannerActivity(taskId) {
  const p = state.activePlan;
  const t = p && (p.tasks || []).find((x) => x.id === taskId);
  if (!t) return;
  const act = (t.activity_type || "tutor").toLowerCase();
  const mappedAct = act === "quiz" ? "quiz" : act === "flashcards" ? "flashcards" : "tutor";
  // Launches tool directly WITHOUT marking the task complete automatically
  openGapAction(mappedAct, t.topic || "", t.source_file || "", t.subject_id || "");
}

function changePlannerWeek(delta) {
  if (delta === 0) state.plannerWeekOffset = 0;
  else state.plannerWeekOffset = (state.plannerWeekOffset || 0) + delta;
  renderActivePlan();
}

function _renderTaskCardHtml(t) {
  const stClass =
    t.status === "completed" ? "is-completed" : t.status === "skipped" ? "is-skipped" : t.status === "missed" ? "is-missed" : "";
  const durText = _formatDurationText(t);
  const manualTag = t.manually_edited ? `<span class="badge badge-neutral">Edited</span>` : "";
  return `
    <div class="planner-task-card ${stClass}" data-task-id="${t.id}">
      <div class="planner-task-top">
        <div>
          <div class="planner-task-meta">
            ${t.subject_name ? `<span class="badge badge-neutral">${esc(t.subject_name)}</span>` : ""}
            <span class="badge badge-info">${esc(_activityLabel(t.activity_type))} · ${esc(durText)}</span>
            ${_priorityBadgeHtml(t.priority_tier)}
            ${_taskStatusBadgeHtml(t.status)}
            ${manualTag}
          </div>
          <div style="font-weight:700;font-size:14px;margin-top:6px;">${esc(t.topic)}${t.source_file ? ` <span style="font-weight:400;font-size:12px;color:var(--text-muted);">(${esc(t.source_file)})</span>` : ""}</div>
        </div>
        <div class="planner-task-actions">
          <button class="btn btn-sm btn-primary" type="button" onclick="launchPlannerActivity(${t.id})">Open ${_activityLabel(t.activity_type)}</button>
          <button class="btn btn-sm" type="button" onclick="startFocusForPlannerTask(${t.id})">⏱ Focus</button>
          ${t.status !== "completed" ? `<button class="btn btn-sm" type="button" onclick="setTaskStatus(${t.id}, 'completed')">Complete</button>` : `<button class="btn btn-sm" type="button" onclick="setTaskStatus(${t.id}, 'pending')">Undo</button>`}
          ${t.status !== "skipped" && t.status !== "completed" ? `<button class="btn btn-sm" type="button" onclick="setTaskStatus(${t.id}, 'skipped')">Skip</button>` : ""}
          ${t.status !== "missed" && t.status !== "completed" ? `<button class="btn btn-sm" type="button" onclick="setTaskStatus(${t.id}, 'missed')">Missed</button>` : ""}
          <button class="btn btn-sm" type="button" onclick="quickRescheduleTask(${t.id}, 1)">+1 Day</button>
          <button class="btn btn-sm" type="button" onclick="openTaskEditModal(${t.id})">Edit</button>
        </div>
      </div>
      ${t.active_recall_task ? `<div style="font-size:12.5px;color:var(--text-main);">${esc(t.active_recall_task)}</div>` : ""}
      ${t.priority_reason ? `<div class="planner-task-reason">Why scheduled: ${esc(t.priority_reason)}</div>` : ""}
    </div>
  `;
}

function renderActivePlan() {
  const box = document.getElementById("plan-active-container");
  const p = state.activePlan;
  if (!p || !p.tasks || !p.tasks.length) {
    box.innerHTML = `<div class="empty-state"><h3>No approved study plan yet</h3><div>Generate an adaptive draft above and click <strong>Approve &amp; Save Plan</strong> to track Today's sessions and your 7-day weekly view.</div></div>`;
    return;
  }

  const todayIso = _localIsoDate();
  const budgetMin = Number(p.daily_minutes_budget || Math.round((Number(p.hours_per_day) || 2) * 60));
  const tasks = p.tasks || [];
  const total = tasks.length;
  const done = tasks.filter((t) => t.status === "completed").length;
  const skipped = tasks.filter((t) => t.status === "skipped").length;
  const missed = tasks.filter((t) => t.status === "missed").length;
  const pct = total ? Math.round((done / total) * 100) : 0;

  const todayTasks = tasks.filter((t) => (t.scheduled_date || "").slice(0, 10) === todayIso);
  const todayPlannedMin = todayTasks
    .filter((t) => t.status !== "skipped")
    .reduce((acc, t) => acc + Number(t.duration_minutes || Math.round((Number(t.hours) || 0.5) * 60)), 0);
  const todayDoneMin = todayTasks
    .filter((t) => t.status === "completed")
    .reduce((acc, t) => acc + Number(t.duration_minutes || Math.round((Number(t.hours) || 0.5) * 60)), 0);

  // Weekly 7-day window starting from today + offset * 7 days (or anchor min plan date when viewing historical/future)
  const weekOffset = state.plannerWeekOffset || 0;
  const weekStartIso = _addDaysIso(todayIso, weekOffset * 7);
  const weekDates = Array.from({ length: 7 }, (_, i) => _addDaysIso(weekStartIso, i));
  const weekTasks = tasks.filter((t) => weekDates.includes((t.scheduled_date || "").slice(0, 10)));
  const weekPlannedMin = weekTasks
    .filter((t) => t.status !== "skipped")
    .reduce((acc, t) => acc + Number(t.duration_minutes || Math.round((Number(t.hours) || 0.5) * 60)), 0);
  const weekCompleted = weekTasks.filter((t) => t.status === "completed").length;
  const weekPending = weekTasks.filter((t) => t.status === "pending" || t.status === "rescheduled").length;

  const adaptBanner = p.adaptation_needed
    ? `
      <div class="alert alert-warning">
        <div>
          <strong>Schedule Adaptation Available</strong>
          <div style="font-size:12.5px;margin-top:2px;">${esc(p.adaptation_reason || "Your mastery evidence or profile hours updated. Adapt upcoming tasks without affecting completed or edited work.")}</div>
        </div>
        <button class="btn btn-primary btn-sm" type="button" onclick="handleAdaptFuturePlan()">Adapt Future Tasks</button>
      </div>`
    : "";

  const starterBanner = p.is_starter_plan
    ? `<div class="alert alert-info"><div><strong>Starter Study Plan</strong><div style="font-size:12.5px;margin-top:2px;">${esc((p.assumptions && p.assumptions.starter_notice) || "No quiz history yet — baseline exploration and diagnostic checks scheduled first.")}</div></div></div>`
    : "";

  const deferredList = p.deferred_topics || [];
  const deferredNote = deferredList.length
    ? `<div class="alert alert-partial"><div><strong>Realistic Load Guardrail:</strong> ${deferredList.length} topic(s) remain deferred beyond this window so each day respects your ${budgetMin} min/day budget.</div></div>`
    : "";

  const weekCardsHtml = weekDates
    .map((dIso) => {
      const dayList = tasks.filter((t) => (t.scheduled_date || "").slice(0, 10) === dIso);
      const dayMin = dayList
        .filter((t) => t.status !== "skipped")
        .reduce((acc, t) => acc + Number(t.duration_minutes || Math.round((Number(t.hours) || 0.5) * 60)), 0);
      const dayDone = dayList.filter((t) => t.status === "completed").length;
      const isToday = dIso === todayIso;
      return `
        <div class="planner-day-card ${isToday ? "is-today" : ""}">
          <div class="planner-day-header">
            <div>
              <strong>${esc(_formatReadableDate(dIso))}${isToday ? " — Today" : ""}</strong>
              <span style="font-size:12px;color:var(--text-muted);margin-left:8px;">${esc(dIso)}</span>
            </div>
            <div style="display:flex;gap:8px;align-items:center;font-size:12px;">
              <span class="badge ${dayMin > budgetMin ? "badge-weak" : "badge-neutral"}">${dayMin} / ${budgetMin} min</span>
              <span class="badge badge-info">${dayDone}/${dayList.length} done</span>
            </div>
          </div>
          ${
            dayList.length
              ? `<div class="planner-today-list">${dayList.map(_renderTaskCardHtml).join("")}</div>`
              : `<div style="font-size:12.5px;color:var(--text-muted);">No tasks scheduled for this date.</div>`
          }
        </div>
      `;
    })
    .join("");

  box.innerHTML = `
    <div class="stack-md">
      ${adaptBanner}
      ${starterBanner}
      ${deferredNote}

      <!-- Today's Plan -->
      <div id="plan-today-section" class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <div>
            <h2 class="card-title">Today's Study Plan · ${esc(_formatReadableDate(todayIso))}</h2>
            <div class="planner-budget-bar">
              <span>Planned: <strong>${todayPlannedMin} min</strong> / ${budgetMin} min available (${p.hours_per_day}h cap) · Completed today: ${todayDoneMin} min</span>
              <span>Overall plan: ${done}/${total} completed (${pct}%)${skipped ? ` · ${skipped} skipped` : ""}${missed ? ` · <strong>${missed} missed</strong>` : ""}${p.exam_date ? ` · Exam: ${esc(p.exam_date)}` : ""}</span>
            </div>
          </div>
          ${missed > 0 ? `<button class="btn btn-primary btn-sm" type="button" onclick="handleReviseActivePlan()">Reschedule ${missed} Missed Task(s)</button>` : ""}
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
        <div class="planner-today-list">
          ${
            todayTasks.length
              ? todayTasks.map(_renderTaskCardHtml).join("")
              : `<div class="empty-state" style="padding:20px;"><h3>No tasks scheduled for today</h3><div>Check your Weekly Plan below or reschedule an upcoming task to today if you have extra study time.</div></div>`
          }
        </div>
      </div>

      <!-- Weekly 7-Day Plan -->
      <div id="plan-weekly-section" class="card stack-md">
        <div class="planner-week-nav">
          <div>
            <h2 class="card-title" style="margin:0;">Weekly Study Plan</h2>
            <div style="font-size:12.5px;color:var(--text-muted);margin-top:2px;">
              ${esc(_formatReadableDate(weekDates[0]))} – ${esc(_formatReadableDate(weekDates[6]))} · ${weekPlannedMin} min planned · ${weekCompleted} completed · ${weekPending} pending
            </div>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button id="plan-prev-week-btn" class="btn btn-sm" type="button" onclick="changePlannerWeek(-1)">← Prev Week</button>
            <button id="plan-this-week-btn" class="btn btn-sm" type="button" onclick="changePlannerWeek(0)">This Week</button>
            <button id="plan-next-week-btn" class="btn btn-sm" type="button" onclick="changePlannerWeek(1)">Next Week →</button>
          </div>
        </div>
        <div class="planner-week-days">${weekCardsHtml}</div>
      </div>
    </div>
  `;
}

let _pendingConfirmCallback = null;

function openConfirmModal(opts = {}) {
  const modal = document.getElementById("confirm-action-modal");
  const titleEl = document.getElementById("confirm-modal-title");
  const bodyEl = document.getElementById("confirm-modal-body");
  const cbRow = document.getElementById("confirm-modal-checkbox-row");
  const cbEl = document.getElementById("confirm-modal-checkbox");
  const cbLbl = document.getElementById("confirm-modal-checkbox-label");
  const errEl = document.getElementById("confirm-modal-error");
  const cancelBtn = document.getElementById("confirm-modal-cancel-btn");
  const confirmBtn = document.getElementById("confirm-modal-confirm-btn");
  if (!modal || !titleEl || !bodyEl || !confirmBtn) return;

  titleEl.textContent = opts.title || "Confirm Deletion";
  bodyEl.innerHTML = opts.bodyHtml || "<p>Are you sure you want to proceed?</p>";
  if (cbRow && cbEl && cbLbl) {
    if (opts.checkboxLabel) {
      cbRow.hidden = false;
      cbEl.checked = Boolean(opts.checkboxDefault);
      cbLbl.textContent = opts.checkboxLabel;
    } else {
      cbRow.hidden = true;
      cbEl.checked = false;
      cbLbl.textContent = "";
    }
  }
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
  confirmBtn.disabled = false;
  confirmBtn.textContent = opts.confirmLabel || "Confirm Delete";
  confirmBtn.dataset.defaultLabel = confirmBtn.textContent;
  if (cancelBtn) cancelBtn.disabled = false;
  _pendingConfirmCallback = typeof opts.onConfirm === "function" ? opts.onConfirm : null;
  modal.classList.add("open");
}

function closeConfirmModal() {
  const modal = document.getElementById("confirm-action-modal");
  if (modal) modal.classList.remove("open");
  _pendingConfirmCallback = null;
}

async function executeConfirmModalAction() {
  if (!_pendingConfirmCallback) {
    closeConfirmModal();
    return;
  }
  const confirmBtn = document.getElementById("confirm-modal-confirm-btn");
  const cancelBtn = document.getElementById("confirm-modal-cancel-btn");
  const errEl = document.getElementById("confirm-modal-error");
  const cbEl = document.getElementById("confirm-modal-checkbox");
  const isChecked = Boolean(cbEl && !cbEl.closest("#confirm-modal-checkbox-row")?.hidden && cbEl.checked);
  if (confirmBtn) {
    confirmBtn.disabled = true;
    confirmBtn.textContent = "Deleting...";
  }
  if (cancelBtn) cancelBtn.disabled = true;
  if (errEl) {
    errEl.textContent = "";
    errEl.hidden = true;
  }
  try {
    await _pendingConfirmCallback({ checked: isChecked });
    closeConfirmModal();
  } catch (err) {
    if (errEl) {
      errEl.textContent = (err && err.message) || "Deletion failed. Please try again.";
      errEl.hidden = false;
    }
    if (confirmBtn) {
      confirmBtn.disabled = false;
      confirmBtn.textContent = confirmBtn.dataset.defaultLabel || "Confirm Delete";
    }
    if (cancelBtn) cancelBtn.disabled = false;
  }
}

window.openConfirmModal = openConfirmModal;
window.closeConfirmModal = closeConfirmModal;
window.executeConfirmModalAction = executeConfirmModalAction;

function _planStatusBadgeHtml(status) {
  const st = String(status || "active").toLowerCase();
  if (st === "active") return `<span class="badge badge-strong">Active</span>`;
  if (st === "completed") return `<span class="badge badge-info">Completed</span>`;
  if (st === "draft") return `<span class="badge badge-partial">Draft</span>`;
  return `<span class="badge badge-neutral">Archived</span>`;
}

function renderPlanHistory() {
  const box = document.getElementById("plan-history-container");
  if (!box) return;
  const savedPlans = Array.isArray(state.plannerHistoryPlans) ? state.plannerHistoryPlans : [];
  const hasDraft = Boolean(
    state.draftPlan
    && (state.draftPlan.subject_id === state.currentSubjectId || state.draftPlan.scope_mode === "all")
  );
  const summary = state.plannerHistorySummary || {};
  const draftCount = hasDraft ? 1 : Number(summary.draft_count || 0);
  const totalVisible = savedPlans.length + (hasDraft ? 1 : 0);

  const headerHtml = `
    <div class="history-header-bar">
      <div>
        <h2 class="card-title" style="margin:0;">Study Plan History Management</h2>
        <div class="history-stats-row" style="margin-top:4px;">
          <span class="badge badge-strong">${Number(summary.active_count || 0)} Active</span>
          <span class="badge badge-info">${Number(summary.completed_count || 0)} Completed</span>
          <span class="badge badge-neutral">${Number(summary.archived_count || 0)} Archived</span>
          ${draftCount ? `<span class="badge badge-partial">${draftCount} Draft</span>` : ""}
          <span>· ${Number(summary.completed_tasks || 0)}/${Number(summary.total_tasks || 0)} saved tasks done</span>
        </div>
      </div>
      <div class="history-header-actions">
        <button id="plan-clear-history-btn" class="btn btn-sm btn-danger" type="button" ${totalVisible === 0 ? "disabled" : ""} onclick="promptClearPlanHistory()">Clear All Planner History</button>
      </div>
    </div>
  `;

  if (!totalVisible) {
    box.innerHTML = `
      <div class="card stack-md">
        ${headerHtml}
        <div class="empty-state" style="padding:20px;">
          <h3>No study planner history yet</h3>
          <div>Generate an adaptive draft or approve a study plan above to view, manage, or delete planner history here.</div>
        </div>
      </div>
    `;
    return;
  }

  const rowsHtml = [];
  if (hasDraft) {
    const d = state.draftPlan;
    const dTasks = Array.isArray(d.plan) ? d.plan : [];
    rowsHtml.push(`
      <div class="plan-history-item" data-plan-status="draft">
        <div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            ${_planStatusBadgeHtml("draft")}
            <strong>${esc(d.scope_mode === "all" ? "All Subjects" : (state.currentSubjectName || state.currentSubjectId))}</strong>
            ${d.scope_document ? `<span class="badge badge-neutral">${esc(d.scope_document)}</span>` : ""}
          </div>
          <div class="history-breakdown" style="margin-top:4px;">
            Unsaved draft · ${d.days || dTasks.length} day(s) · ${d.hours_per_day || 2}h/day · ${dTasks.length} session(s)${d.exam_date ? ` · Exam: ${esc(d.exam_date)}` : ""}
          </div>
        </div>
        <div class="history-row-actions">
          <button class="btn btn-sm" type="button" onclick="document.getElementById('plan-draft-container').scrollIntoView({behavior:'smooth'})">View Draft</button>
          <button class="btn btn-sm btn-danger" type="button" onclick="promptDiscardDraftPlan()">Delete Draft</button>
        </div>
      </div>
    `);
  }

  for (const p of savedPlans) {
    const st = p.display_status || p.status || "archived";
    const sc = p.summary_counts || {};
    const dt = p.approved_at || p.created_at ? new Date(p.approved_at || p.created_at).toLocaleString() : "";
    rowsHtml.push(`
      <div class="plan-history-item ${st === "active" ? "is-active" : ""}" data-plan-id="${esc(p.id)}" data-plan-status="${esc(st)}">
        <div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            ${_planStatusBadgeHtml(st)}
            <strong>${esc(p.subject_name || p.subject_id || "Study Plan")}</strong>
            ${p.scope_document ? `<span class="badge badge-neutral">${esc(p.scope_document)}</span>` : ""}
            ${p.is_starter_plan ? `<span class="badge badge-neutral">Starter Plan</span>` : ""}
          </div>
          <div class="history-breakdown" style="margin-top:4px;">
            ${dt ? `Saved ${esc(dt)} · ` : ""}${p.days} day(s) · ${p.hours_per_day}h/day · Tasks: ${Number(sc.completed || 0)}/${Number(sc.total || 0)} completed${p.exam_date ? ` · Exam: ${esc(p.exam_date)}` : ""}
          </div>
        </div>
        <div class="history-row-actions">
          <button class="btn btn-sm btn-danger" type="button" data-delete-plan-id="${esc(p.id)}" onclick="promptDeleteStudyPlan('${esc(p.id)}')">🗑 Delete</button>
        </div>
      </div>
    `);
  }

  box.innerHTML = `
    <div class="card stack-md">
      ${headerHtml}
      <div class="plan-history-list">${rowsHtml.join("")}</div>
    </div>
  `;
}

function promptDiscardDraftPlan() {
  if (!state.draftPlan) return;
  openConfirmModal({
    title: "Discard Draft Study Plan?",
    confirmLabel: "Discard Draft",
    bodyHtml: `
      <p>This will remove the unsaved <strong>Draft</strong> study plan from your workspace.</p>
      <p style="margin-top:8px;color:var(--text-muted);font-size:12.5px;">Your active saved plan, quiz history, topic mastery, Learning Profile, and uploaded notes will remain untouched.</p>
    `,
    onConfirm: async () => {
      state.draftPlan = null;
      renderDraftPlan();
      renderPlanHistory();
      showToast("Draft study plan discarded.");
    },
  });
}

function promptDeleteStudyPlan(planId) {
  const plan = (state.plannerHistoryPlans || []).find((p) => p.id === planId);
  const isActive = Boolean(plan && (plan.status === "active" || plan.display_status === "active"));
  const label = plan ? `${plan.subject_name || plan.subject_id} (${plan.days} day(s))` : planId;
  openConfirmModal({
    title: isActive ? "Delete Active Study Plan?" : "Delete Study Plan?",
    confirmLabel: isActive ? "Delete Active Plan" : "Delete Plan",
    bodyHtml: `
      <p>${isActive ? "<strong style='color:var(--danger);'>Warning: This is your currently ACTIVE study plan.</strong> " : ""}Deleting <strong>${esc(label)}</strong> will permanently remove this plan and its scheduled study tasks.</p>
      <p style="margin-top:8px;color:var(--text-muted);font-size:12.5px;">Your Learning Profile, quiz attempts, topic mastery evidence, uploaded documents, flashcards, and AI Tutor chats will NOT be deleted.</p>
    `,
    onConfirm: async () => {
      const res = await SynapseAPI.deleteStudyPlan(planId, {
        confirm_active: isActive,
        subject: state.currentSubjectId,
      });
      state.plannerHistoryPlans = Array.isArray(res.plans) ? res.plans : [];
      state.plannerHistorySummary = res.summary || {};
      state.activePlan = res.active_plan || null;
      renderActivePlan();
      renderPlanHistory();
      showToast(`Deleted study plan (${res.deleted_tasks_count || 0} task(s) removed).`);
    },
  });
}

function promptClearPlanHistory() {
  const savedPlans = Array.isArray(state.plannerHistoryPlans) ? state.plannerHistoryPlans : [];
  const hasActive = savedPlans.some((p) => p.status === "active");
  const hasDraft = Boolean(state.draftPlan);
  if (!savedPlans.length && !hasDraft) {
    showToast("No study planner history to clear.");
    return;
  }
  openConfirmModal({
    title: "Clear Study Planner History?",
    confirmLabel: "Clear Planner History",
    bodyHtml: `
      <p>This will permanently delete your archived/completed study plans${hasDraft ? " and current unsaved draft" : ""} for this subject.</p>
      <p style="margin-top:8px;color:var(--text-muted);font-size:12.5px;">Your Learning Profile, quiz attempts, topic mastery evidence, uploaded documents, flashcards, and tutor chats will NOT be affected.</p>
    `,
    checkboxLabel: hasActive
      ? "Also delete the currently ACTIVE study plan and all its scheduled tasks (uncheck to preserve active plan)"
      : "",
    checkboxDefault: false,
    onConfirm: async ({ checked }) => {
      state.draftPlan = null;
      renderDraftPlan();
      const res = await SynapseAPI.clearStudyPlanHistory({
        confirm: true,
        include_active: Boolean(checked),
        subject: state.currentSubjectId,
      });
      state.plannerHistoryPlans = Array.isArray(res.plans) ? res.plans : [];
      state.plannerHistorySummary = res.summary || {};
      state.activePlan = res.active_plan || null;
      renderActivePlan();
      renderPlanHistory();
      showToast(
        res.deleted_plans
          ? `Cleared ${res.deleted_plans} study plan(s) and ${res.deleted_tasks || 0} task(s).`
          : "Historical planner records cleared."
      );
    },
  });
}

window.promptDiscardDraftPlan = promptDiscardDraftPlan;
window.promptDeleteStudyPlan = promptDeleteStudyPlan;
window.promptClearPlanHistory = promptClearPlanHistory;

async function quickCompleteTask(taskId) {
  await setTaskStatus(taskId, "completed");
  loadDashboardScreen();
}

async function setTaskStatus(taskId, status) {
  try {
    await SynapseAPI.updatePlanTask({ task_id: taskId, status });
    showToast(`Task marked ${status}.`);
    if (state.currentScreen === "planner") await loadPlannerScreen();
  } catch (err) {
    showToast(err.message || "Update failed");
  }
}

async function quickRescheduleTask(taskId, shiftDays = 1) {
  try {
    await SynapseAPI.reschedulePlanTask({ task_id: taskId, shift_days: shiftDays });
    showToast(`Task moved by +${shiftDays} day(s).`);
    if (state.currentScreen === "planner") await loadPlannerScreen();
  } catch (err) {
    showToast(err.message || "Could not reschedule task");
  }
}

async function handleAdaptFuturePlan() {
  if (!state.activePlan) {
    showToast("Generate and approve a study plan first.");
    return;
  }
  const ok = window.confirm(
    "Adapt future unstarted tasks using your latest quiz mastery and Learning Profile?\n\nCompleted tasks, manually edited tasks, and today's schedule will be preserved."
  );
  if (!ok) return;
  const examDate = document.getElementById("plan-exam-date").value;
  const days = document.getElementById("plan-days-input").value;
  const hours = document.getElementById("plan-hours-input").value;
  try {
    const res = await SynapseAPI.adaptFuturePlan({
      subject: state.currentSubjectId,
      hours_per_day: Number(hours) || state.activePlan.hours_per_day,
      days: Number(days) || state.activePlan.days,
      exam_date: examDate || state.activePlan.exam_date || "",
      preserve_today: true,
    });
    state.activePlan = res.plan;
    renderActivePlan();
    showToast(res.summary || "Future plan adapted.");
  } catch (err) {
    showToast(err.message || "Could not adapt future plan");
  }
}

async function handleReviseActivePlan() {
  try {
    const res = await SynapseAPI.revisePlan({ subject: state.currentSubjectId, include_skipped: false });
    state.activePlan = res.plan;
    renderActivePlan();
    showToast(res.summary || "Missed tasks rescheduled.");
  } catch (err) {
    showToast(err.message || "Could not revise plan");
  }
}

function openTaskEditModal(taskId) {
  const t = state.activePlan && state.activePlan.tasks.find((x) => x.id === taskId);
  if (!t) return;
  document.getElementById("task-edit-id").value = t.id;
  document.getElementById("task-edit-topic").value = t.topic;
  document.getElementById("task-edit-subtopic").value = t.subtopic || t.source_file || "";
  const dtEl = document.getElementById("task-edit-date");
  if (dtEl) dtEl.value = (t.scheduled_date || "").slice(0, 10);
  const actEl = document.getElementById("task-edit-activity");
  if (actEl) actEl.value = (t.activity_type || "revision").toLowerCase();
  document.getElementById("task-edit-hours").value = t.hours;
  document.getElementById("task-edit-modal").classList.add("open");
}

function closeTaskEditModal() {
  document.getElementById("task-edit-modal").classList.remove("open");
}

async function saveTaskEditModal() {
  const taskId = Number(document.getElementById("task-edit-id").value);
  const topic = document.getElementById("task-edit-topic").value.trim();
  const subtopic = document.getElementById("task-edit-subtopic").value.trim();
  const scheduled_date = (document.getElementById("task-edit-date") || {}).value || "";
  const activity_type = (document.getElementById("task-edit-activity") || {}).value || "";
  const hours = Number(document.getElementById("task-edit-hours").value);
  try {
    await SynapseAPI.updatePlanTask({
      task_id: taskId,
      topic,
      subtopic,
      hours,
      scheduled_date: scheduled_date || undefined,
      activity_type: activity_type || undefined,
    });
    closeTaskEditModal();
    await loadPlannerScreen();
    showToast("Task updated and locked from future overwrites.");
  } catch (err) {
    showToast(err.message || "Could not update task");
  }
}

function exportPlanICS() {
  const rows = (state.activePlan && state.activePlan.tasks) || (state.draftPlan && state.draftPlan.plan) || [];
  if (!rows.length) {
    showToast("Generate or approve a plan first.");
    return;
  }
  const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//SYNAPSE AI//Study Planner//EN"];
  rows.forEach((r, idx) => {
    const dt = (r.scheduled_date || new Date().toISOString().slice(0, 10)).replace(/-/g, "");
    lines.push("BEGIN:VEVENT");
    lines.push(`UID:synapse-day-${r.day}-${idx}@local`);
    lines.push(`DTSTART;VALUE=DATE:${dt}`);
    lines.push(`SUMMARY:Study ${r.topic} (${r.hours}h)`);
    lines.push(`DESCRIPTION:${(r.active_recall_task || "").replace(/\n/g, " ")}`);
    lines.push("END:VEVENT");
  });
  lines.push("END:VCALENDAR");
  const blob = new Blob([lines.join("\r\n")], { type: "text/calendar" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `synapse_study_plan_${state.currentSubjectId}.ics`;
  a.click();
}

function exportPlanPDF() {
  const rows = (state.activePlan && state.activePlan.tasks) || (state.draftPlan && state.draftPlan.plan) || [];
  if (!rows.length || !window.jspdf) {
    showToast("Generate or approve a plan first.");
    return;
  }
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF();
  doc.setFontSize(15);
  doc.text(`SYNAPSE AI Study Plan (${state.currentSubjectId})`, 14, 18);
  doc.setFontSize(10);
  let y = 28;
  rows.forEach((r) => {
    if (y > 270) {
      doc.addPage();
      y = 20;
    }
    doc.text(`Day ${r.day} (${r.hours}h): ${r.topic} — ${r.subtopic || ""}`, 14, y);
    y += 6;
    doc.text(`Task: ${(r.active_recall_task || "").slice(0, 85)}`, 18, y);
    y += 8;
  });
  doc.save(`synapse_study_plan_${state.currentSubjectId}.pdf`);
}

/* --------------------------------------------------------------------------
   6. PRACTICE & DIAGNOSTIC QUIZZES + LEARNING GAP DETECTOR
   -------------------------------------------------------------------------- */

async function loadQuizFilesForSubject(subjectId) {
  const docSel = document.getElementById("quiz-document-select");
  let files = [];
  try {
    files = await SynapseAPI.getSubjectFiles(subjectId);
  } catch (_) {
    files = [];
  }
  if ((state.quizSubjectId || state.currentSubjectId) !== subjectId) return;
  state.quizFiles = Array.isArray(files) ? files : [];
  state.quizDocument = _resolveDefaultDocumentSelection(state.quizFiles, state.quizDocument, true);
  _populateDocumentSelect(docSel, state.quizFiles, {
    includeAll: true,
    selectedValue: state.quizDocument,
  });
  _updateQuizSourceInfo();
  await populateTopicSuggestions(state.quizDocument);
}

function _updateQuizSourceInfo() {
  const infoEl = document.getElementById("quiz-selected-source-info");
  if (!infoEl) return;
  const subId = state.quizSubjectId || state.currentSubjectId;
  const subj = (state.subjects || []).find((s) => s.id === subId);
  const subjLabel = subj ? subj.name : subId || "—";
  if (!state.quizFiles || !state.quizFiles.length) {
    infoEl.textContent = `Subject: ${subjLabel} · No uploaded notes yet.`;
    return;
  }
  if (state.quizDocument) {
    const fMeta = state.quizFiles.find((f) => f.name === state.quizDocument);
    const extra = fMeta
      ? ` (${fMeta.pages || 0} page${fMeta.pages === 1 ? "" : "s"}, ${fMeta.chunks || 0} chunk${fMeta.chunks === 1 ? "" : "s"}${
          fMeta.chunks === 0 ? " · no reliable text" : ""
        })`
      : "";
    infoEl.textContent = `Subject: ${subjLabel} · Active quiz source: ${state.quizDocument}${extra}`;
  } else {
    infoEl.textContent = `Subject: ${subjLabel} · Active quiz source: All documents (${state.quizFiles.length})`;
  }
}

function _saveLastCompletedAttemptLocal(subjectId, documentName, attemptId) {
  try {
    localStorage.setItem(
      "synapse_last_quiz_attempt",
      JSON.stringify({ subjectId: subjectId || "", document: documentName || "", attemptId: attemptId || "" })
    );
  } catch (_) {}
}

function _getLastCompletedAttemptLocal(subjectId) {
  try {
    const raw = localStorage.getItem("synapse_last_quiz_attempt");
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || parsed.subjectId !== subjectId || !parsed.attemptId) return null;
    return parsed;
  } catch (_) {
    return null;
  }
}

function _clearLastCompletedAttemptLocal(attemptId = "") {
  try {
    if (!attemptId) {
      localStorage.removeItem("synapse_last_quiz_attempt");
      return;
    }
    const raw = localStorage.getItem("synapse_last_quiz_attempt");
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (parsed && parsed.attemptId === attemptId) {
      localStorage.removeItem("synapse_last_quiz_attempt");
    }
  } catch (_) {}
}

async function loadQuizHistory(subjectId, documentName = "") {
  const histBox = document.getElementById("quiz-history-stage");
  if (!histBox) return;
  try {
    const data = await SynapseAPI.getQuizAttempts(subjectId, documentName || "");
    const attempts = (data && Array.isArray(data.attempts)) ? data.attempts : [];
    const summary = (data && data.summary) || {};
    state.quizHistoryAttempts = attempts;
    const headerHtml = `
      <div class="history-header-bar">
        <div>
          <h3 class="card-title" style="font-size:15px;margin:0;">Quiz History &amp; Management (${attempts.length})</h3>
          <div class="history-stats-row" style="margin-top:4px;">
            <span>Avg Score: <strong>${Number(summary.avg_accuracy_pct || 0)}%</strong></span>
            <span>· Questions Answered: <strong>${Number(summary.total_questions || 0)}</strong></span>
            <span>· Saved in SQLite</span>
          </div>
        </div>
        <div class="history-header-actions">
          <button id="quiz-clear-history-btn" class="btn btn-sm btn-danger" type="button" ${attempts.length === 0 ? "disabled" : ""} onclick="promptClearQuizHistory()">Clear All Quiz History</button>
        </div>
      </div>
    `;
    if (!attempts.length) {
      histBox.innerHTML = `
        <div class="card stack-sm">
          ${headerHtml}
          <div class="empty-state" style="padding:18px;">
            <h3>No quiz attempts recorded yet</h3>
            <div>Generate and submit a quiz or diagnostic above to track attempt history and topic mastery.</div>
          </div>
        </div>
      `;
      return;
    }
    histBox.innerHTML = `
      <div class="card stack-sm">
        ${headerHtml}
        <div class="table-scroll-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Topic / Quiz</th><th>Subject &amp; Document</th><th>Score &amp; Answers</th><th>Date &amp; Time</th><th>Actions</th></tr>
            </thead>
            <tbody>
              ${attempts
                .map((a) => {
                  const pct = a.total > 0 ? Math.round((a.score / a.total) * 100) : 0;
                  const dt = a.created_at ? new Date(a.created_at).toLocaleString() : "";
                  const corr = a.correct_count !== undefined ? a.correct_count : a.score;
                  const inc = a.incorrect_count !== undefined ? a.incorrect_count : Math.max(0, (a.total || 0) - corr);
                  return `
                  <tr data-attempt-id="${esc(a.id)}">
                    <td>
                      <strong>${esc(a.topic || "Quiz")}</strong>
                      ${a.is_diagnostic ? ` <span class="badge badge-info">Diagnostic</span>` : ""}
                      <div class="history-breakdown"><span class="badge badge-neutral">${esc(a.difficulty || "medium")}</span></div>
                    </td>
                    <td>
                      <div style="font-size:12.5px;font-weight:600;">${esc(a.subject_name || subjectId)}</div>
                      <div class="history-breakdown">${esc(a.source_file || "All documents")}</div>
                    </td>
                    <td>
                      <strong>${a.score}/${a.total}</strong> (${pct}%)
                      <div class="history-breakdown">✓ ${corr} correct · ✗ ${inc} incorrect</div>
                    </td>
                    <td style="font-size:12px;color:var(--text-muted);">${esc(dt)}</td>
                    <td>
                      <div class="history-row-actions">
                        <button class="btn btn-sm" type="button" onclick="openSavedQuizResult('${esc(a.id)}')">View Result</button>
                        <button class="btn btn-sm btn-danger" type="button" data-delete-attempt-id="${esc(a.id)}" onclick="promptDeleteQuizAttempt('${esc(a.id)}')">🗑 Delete</button>
                      </div>
                    </td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
  } catch (err) {
    histBox.innerHTML = `<div class="alert alert-danger">${esc((err && err.message) || "Could not load quiz history.")}</div>`;
  }
}

function promptDeleteQuizAttempt(attemptId) {
  const att = (state.quizHistoryAttempts || []).find((a) => a.id === attemptId);
  const label = att ? `${att.topic || "Quiz"} (${att.score}/${att.total})` : attemptId;
  const subId = state.quizSubjectId || state.currentSubjectId;
  const docScope = state.quizDocument || "";
  openConfirmModal({
    title: "Delete Quiz Attempt?",
    confirmLabel: "Delete Attempt",
    bodyHtml: `
      <p>This will permanently delete the quiz attempt <strong>${esc(label)}</strong> and its saved answer records, then recalculate your topic mastery and recommendations from remaining evidence.</p>
      <p style="margin-top:8px;color:var(--text-muted);font-size:12.5px;">Other quiz attempts, uploaded PDF/TXT documents, Learning Profile settings, and study plans will NOT be affected.</p>
    `,
    onConfirm: async () => {
      const res = await SynapseAPI.deleteQuizAttempt(attemptId, subId, docScope);
      if (state.lastQuizAttemptResult && state.lastQuizAttemptResult.attempt_id === attemptId) {
        state.lastQuizAttemptResult = null;
        const rBox = document.getElementById("quiz-results-stage");
        if (rBox) rBox.innerHTML = "";
      } else if (state.lastQuizAttemptResult && res && res.gap_detector) {
        state.lastQuizAttemptResult.topic_stats = res.topic_stats || [];
        state.lastQuizAttemptResult.weak_topics = res.weak_topics || [];
        state.lastQuizAttemptResult.gap_detector = res.gap_detector || {};
        state.lastQuizAttemptResult.readiness = res.readiness || {};
        renderCompletedQuizResults(state.lastQuizAttemptResult);
      }
      _clearLastCompletedAttemptLocal(attemptId);
      if (res && res.streak) {
        state.streakData = res.streak;
        renderStreakCard(res.streak);
      } else {
        refreshStreakSummary();
      }
      await loadQuizHistory(subId, docScope);
      if (state.currentScreen === "analytics" && state.analyticsViewTab !== "report") {
        await loadAnalyticsScreen();
      }
      showToast("Quiz attempt deleted and topic mastery recalculated.");
    },
  });
}

function promptClearQuizHistory() {
  const attempts = Array.isArray(state.quizHistoryAttempts) ? state.quizHistoryAttempts : [];
  if (!attempts.length) {
    showToast("No quiz history to clear.");
    return;
  }
  const subId = state.quizSubjectId || state.currentSubjectId;
  const docScope = state.quizDocument || "";
  const scopeDesc = docScope ? `document <strong>${esc(docScope)}</strong>` : "the selected subject scope";
  openConfirmModal({
    title: "Clear All Quiz History?",
    confirmLabel: "Clear All Quiz History",
    bodyHtml: `
      <p>This will permanently delete all <strong>${attempts.length}</strong> recorded quiz attempt(s) and answer breakdown rows under ${scopeDesc}, resetting topic mastery for those topics to <em>Not Assessed</em>.</p>
      <p style="margin-top:8px;color:var(--text-muted);font-size:12.5px;">Your uploaded notes/documents, Learning Profile, flashcards, tutor chats, and study plans will NOT be deleted.</p>
    `,
    onConfirm: async () => {
      const res = await SynapseAPI.clearQuizHistory({
        confirm: true,
        subject: subId,
        document: docScope,
      });
      state.lastQuizAttemptResult = null;
      _clearLastCompletedAttemptLocal("");
      const rBox = document.getElementById("quiz-results-stage");
      if (rBox) rBox.innerHTML = "";
      if (res && res.streak) {
        state.streakData = res.streak;
        renderStreakCard(res.streak);
      } else {
        refreshStreakSummary();
      }
      await loadQuizHistory(subId, docScope);
      if (state.currentScreen === "analytics" && state.analyticsViewTab !== "report") {
        await loadAnalyticsScreen();
      }
      showToast(`Cleared ${res.deleted_attempts || 0} quiz attempt(s) and updated mastery.`);
    },
  });
}

window.promptDeleteQuizAttempt = promptDeleteQuizAttempt;
window.promptClearQuizHistory = promptClearQuizHistory;

async function openSavedQuizResult(attemptId) {
  const resultsBox = document.getElementById("quiz-results-stage");
  if (!attemptId || !resultsBox) return;
  resultsBox.innerHTML = `<div class="card"><div class="skeleton" style="width:65%;"></div></div>`;
  try {
    const detail = await SynapseAPI.getQuizAttemptDetail(attemptId);
    state.lastQuizAttemptResult = detail;
    state.quizReviewTab = (detail.mistakes && detail.mistakes.length) ? "incorrect" : "all";
    renderCompletedQuizResults(detail);
    resultsBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    if (err && err.status === 404) {
      _clearLastCompletedAttemptLocal(attemptId);
      resultsBox.innerHTML = "";
      return;
    }
    resultsBox.innerHTML = `<div class="alert alert-danger">${esc(err.message || "Could not load saved quiz result.")}</div>`;
  }
}

async function loadQuizScreen() {
  state.quizSubjectId = _populateSubjectSelectEl(
    document.getElementById("quiz-subject-select"),
    state.quizSubjectId || state.currentSubjectId
  );
  await loadQuizFilesForSubject(state.quizSubjectId);
  if (state.activeQuiz) {
    renderActiveQuiz();
  } else {
    document.getElementById("quiz-stage").innerHTML = `<div class="empty-state"><h3>Ready to test your understanding</h3><div>Select a syllabus topic for a targeted quiz, or run a <strong>Topic-Balanced Diagnostic</strong> using the selected source document.</div></div>`;
    if (state.lastQuizAttemptResult && state.lastQuizAttemptResult.subject_id === state.quizSubjectId) {
      renderCompletedQuizResults(state.lastQuizAttemptResult);
    } else {
      const savedRef = _getLastCompletedAttemptLocal(state.quizSubjectId);
      if (savedRef && (!state.quizDocument || !savedRef.document || savedRef.document === state.quizDocument)) {
        openSavedQuizResult(savedRef.attemptId);
      }
    }
  }
  loadQuizHistory(state.quizSubjectId, state.quizDocument || "");
}

async function onQuizSubjectChange(newSubjectId) {
  if (!newSubjectId) return;
  state.quizSubjectId = newSubjectId;
  state.quizDocument = "";
  state.quizFiles = [];
  state.activeQuiz = null;
  state.lastQuizAttemptResult = null;
  document.getElementById("quiz-results-stage").innerHTML = "";
  if (newSubjectId !== state.currentSubjectId) {
    await onSubjectChanged(newSubjectId);
    return;
  }
  await loadQuizScreen();
}

async function onQuizDocumentChange(docName) {
  state.quizDocument = docName || "";
  state.activeQuiz = null;
  state.lastQuizAttemptResult = null;
  clearInterval(state.quizTimerInterval);
  document.getElementById("quiz-results-stage").innerHTML = "";
  _updateQuizSourceInfo();
  await populateTopicSuggestions(state.quizDocument);
  loadQuizScreen();
}

async function handleStartTopicQuiz() {
  const subjectId = document.getElementById("quiz-subject-select")?.value || state.quizSubjectId || state.currentSubjectId;
  const docSel = document.getElementById("quiz-document-select");
  const documentName = (docSel && docSel.value !== undefined ? docSel.value : state.quizDocument) || "";
  const topic = document.getElementById("quiz-topic-input").value.trim();
  const difficulty = document.getElementById("quiz-difficulty-select").value || "medium";
  const numQuestions = Number(document.getElementById("quiz-count-select")?.value || 5);
  const questionStyle = document.getElementById("quiz-style-select")?.value || "mixed";
  if (!topic) {
    showToast("Enter a topic or click Topic-Balanced Diagnostic.");
    return;
  }
  const fMeta = documentName ? (state.quizFiles || []).find((f) => f.name === documentName) : null;
  const stage = document.getElementById("quiz-stage");
  if (fMeta && Number(fMeta.chunks || 0) <= 0) {
    stage.innerHTML = `<div class="alert alert-warning">Selected document <strong>${esc(documentName)}</strong> has no reliable text chunks (e.g. low OCR confidence or empty pages). Please select another document or upload clearer notes.</div>`;
    return;
  }
  stage.innerHTML = `<div class="card stack-sm"><div class="skeleton" style="width:50%;"></div><div class="skeleton" style="width:90%;"></div></div>`;
  document.getElementById("quiz-results-stage").innerHTML = "";
  state.lastQuizAttemptResult = null;
  try {
    const res = await SynapseAPI.generateQuiz({
      subject: subjectId,
      document: documentName,
      topic,
      difficulty,
      num_questions: numQuestions,
      question_style: questionStyle,
    });
    if (!res.quiz || !res.quiz.length) {
      stage.innerHTML = `<div class="alert alert-warning">${esc(res.message || "Topic not covered in the notes.")}</div>`;
      return;
    }
    state.activeQuiz = res;
    openLoadedQuiz();
  } catch (err) {
    stage.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

async function runQuickDiagnostic() {
  if (state.currentScreen !== "quiz") {
    navigateTo("quiz");
  }
  const subjectId = document.getElementById("quiz-subject-select")?.value || state.quizSubjectId || state.currentSubjectId;
  const docSel = document.getElementById("quiz-document-select");
  const documentName = (docSel && docSel.value !== undefined ? docSel.value : state.quizDocument) || "";
  const stage = document.getElementById("quiz-stage");
  const fMeta = documentName ? (state.quizFiles || []).find((f) => f.name === documentName) : null;
  if (fMeta && Number(fMeta.chunks || 0) <= 0) {
    stage.innerHTML = `<div class="alert alert-warning">Selected document <strong>${esc(documentName)}</strong> has no reliable text chunks for a diagnostic quiz.</div>`;
    return;
  }
  stage.innerHTML = `<div class="card stack-sm"><div class="skeleton" style="width:60%;"></div><div class="skeleton" style="width:85%;"></div></div>`;
  document.getElementById("quiz-results-stage").innerHTML = "";
  state.lastQuizAttemptResult = null;
  try {
    const res = await SynapseAPI.generateDiagnostic({ subject: subjectId, document: documentName });
    if (!res.quiz || !res.quiz.length) {
      stage.innerHTML = `<div class="alert alert-warning">${esc(res.message || "No reliable notes available for a diagnostic quiz.")}</div>`;
      return;
    }
    state.activeQuiz = res;
    openLoadedQuiz();
  } catch (err) {
    stage.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

function openLoadedQuiz() {
  navigateTo("quiz");
  state.quizSelectedAnswers = {};
  state.quizElapsedSec = 0;
  state.quizSubmitting = false;
  state.quizSubmissionToken = "sub_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
  clearInterval(state.quizTimerInterval);
  state.quizTimerInterval = setInterval(() => {
    state.quizElapsedSec += 1;
    const tEl = document.getElementById("quiz-timer-label");
    if (tEl) tEl.textContent = `${state.quizElapsedSec}s`;
  }, 1000);
  renderActiveQuiz();
}

function renderActiveQuiz() {
  const stage = document.getElementById("quiz-stage");
  const qData = state.activeQuiz;
  if (!qData || !qData.quiz || !qData.quiz.length) return;

  const answeredCount = Object.keys(state.quizSelectedAnswers).length;
  const total = qData.quiz.length;
  const styleLabel = qData.question_style && qData.question_style !== "mixed" ? ` · ${qData.question_style}` : "";
  const uniqNotice = qData.uniqueness_note
    ? `<div class="alert alert-partial" style="font-size:12.5px;"><div>${esc(qData.uniqueness_note)}</div></div>`
    : "";

  stage.innerHTML = `
    <div class="card stack-md">
      <div class="card-header" style="margin-bottom:0;">
        <div>
          <h2 class="card-title">${esc(qData.topic || "Quiz")} (${total} MCQs · ${esc(qData.difficulty || "medium")}${esc(styleLabel)})</h2>
          <div style="font-size:12px;color:var(--text-muted);">${answeredCount} of ${total} answered · Quiz ID: ${esc(qData.quiz_id || "live")} · Timer: <span id="quiz-timer-label">${state.quizElapsedSec}s</span></div>
        </div>
        <span class="badge badge-info">${qData.is_diagnostic ? "Diagnostic" : "Topic Quiz"}</span>
      </div>
      ${uniqNotice}
      <div class="progress-track"><div class="progress-fill" style="width:${Math.round((answeredCount / total) * 100)}%"></div></div>

      <div class="stack-lg">
        ${qData.quiz
          .map((q, idx) => {
            const sel = state.quizSelectedAnswers[idx];
            return `
            <div style="border:1px solid var(--border);border-radius:10px;padding:14px;" class="stack-sm">
              <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;align-items:flex-start;">
                <div style="font-weight:700;flex:1;min-width:220px;">Q${idx + 1}. ${formatQuizTextHtml(q.question)}</div>
                <span class="badge badge-neutral">${esc(q.topic_tag || qData.topic)} · ${esc(q.file || "notes")} p.${q.page || 1}</span>
              </div>
              <div class="stack-sm">
                ${(q.options || [])
                  .map(
                    (opt, oIdx) => `
                  <button class="quiz-option ${sel === oIdx ? "selected" : ""}" type="button" onclick="selectQuizAnswer(${idx}, ${oIdx})">
                    <span class="mono">${String.fromCharCode(65 + oIdx)}.</span>
                    <span style="flex:1;text-align:left;">${formatQuizTextHtml(opt)}</span>
                  </button>`
                  )
                  .join("")}
              </div>
            </div>`;
          })
          .join("")}
      </div>

      <div style="display:flex;justify-content:flex-end;">
        <button id="quiz-submit-btn" class="btn btn-primary" type="button" onclick="handleSubmitQuiz()">${qData._submitted ? "Submitted" : "Submit &amp; Analyze Learning Gaps"}</button>
      </div>
    </div>
  `;
  if (qData._submitted) {
    const subBtn = document.getElementById("quiz-submit-btn");
    if (subBtn) subBtn.disabled = true;
  }
  if (typeof renderMathInContainer === "function") {
    renderMathInContainer(stage);
  }
}

function selectQuizAnswer(qIdx, optIdx) {
  if (state.activeQuiz && state.activeQuiz._submitted) return;
  state.quizSelectedAnswers[qIdx] = optIdx;
  renderActiveQuiz();
}

function setQuizReviewTab(tabName) {
  state.quizReviewTab = tabName === "all" ? "all" : "incorrect";
  if (state.lastQuizAttemptResult) {
    renderCompletedQuizResults(state.lastQuizAttemptResult);
  }
}

function _formatReviewOptionLabel(options, idxVal) {
  if (idxVal === undefined || idxVal === null || idxVal < 0) return "Unanswered";
  const letter = String.fromCharCode(65 + Number(idxVal));
  const txt = Array.isArray(options) && options[idxVal] !== undefined ? options[idxVal] : `Option ${letter}`;
  return `${letter}. ${formatQuizTextHtml(txt)}`;
}

function renderCompletedQuizResults(res) {
  const resultsBox = document.getElementById("quiz-results-stage");
  if (!resultsBox || !res) return;

  const rawReview = Array.isArray(res.question_review) && res.question_review.length ? res.question_review : [];
  const seenIdx = new Set();
  const reviewAll = [];
  rawReview.forEach((item, pos) => {
    const qIdx = item.question_index !== undefined ? item.question_index : pos;
    if (seenIdx.has(qIdx)) return;
    seenIdx.add(qIdx);
    reviewAll.push(item);
  });

  const mistakes = Array.isArray(res.mistakes) ? res.mistakes : reviewAll.filter((r) => r.status === "incorrect");
  const total = Number(res.total ?? reviewAll.length ?? 0);
  const correctCount = Number(res.correct_count ?? res.score ?? 0);
  const incorrectCount = Number(res.incorrect_count ?? mistakes.length ?? 0);
  const unansweredCount = Number(res.unanswered_count ?? Math.max(0, total - correctCount - incorrectCount));
  const pct = Number(res.accuracy_pct ?? (total > 0 ? Math.round((correctCount / total) * 100) : 0));

  const activeTab = state.quizReviewTab === "all" ? "all" : "incorrect";

  const incorrectHtml = mistakes.length
    ? `<div class="stack-sm">${mistakes
        .map(
          (m) => `
        <div class="alert alert-danger" style="flex-direction:column;align-items:stretch;">
          <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <strong>Q${Number(m.question_index ?? 0) + 1}. ${formatQuizTextHtml(m.question)}</strong>
            <span class="badge badge-weak">${esc(m.topic_tag || res.topic)} · Incorrect</span>
          </div>
          <div style="font-size:12.5px;margin-top:4px;">
            <div><strong>Your answer:</strong> ${_formatReviewOptionLabel(m.options, m.selected_index)}</div>
            <div><strong>Correct answer:</strong> ${_formatReviewOptionLabel(m.options, m.correct_index)}</div>
            <div style="margin-top:4px;"><strong>Explanation:</strong> ${formatQuizTextHtml(m.explanation || "")}</div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;font-size:12px;">
            <span>Source: ${esc(m.file || res.source_file || "notes")} (Page ${m.page || 1})</span>
            <button class="btn btn-sm" type="button" onclick="openTopicInTutor('${esc(m.topic_tag || res.topic)}')">Ask AI Tutor about this</button>
          </div>
        </div>`
        )
        .join("")}</div>`
    : `<div class="alert alert-success"><div>Zero incorrect answers on this attempt!${unansweredCount > 0 ? ` (${unansweredCount} question(s) left unanswered — switch to Review All Questions to inspect them.)` : ""}</div></div>`;

  const allHtml = reviewAll.length
    ? `<div class="stack-sm">${reviewAll
        .map((item) => {
          const st = item.status || (item.is_correct ? "correct" : item.selected_index === -1 ? "unanswered" : "incorrect");
          const cardCls = st === "correct" ? "alert-success" : st === "unanswered" ? "alert-partial" : "alert-danger";
          const stBadge =
            st === "correct"
              ? `<span class="badge badge-strong">✓ Correct</span>`
              : st === "unanswered"
              ? `<span class="badge badge-partial">○ Unanswered</span>`
              : `<span class="badge badge-weak">✕ Incorrect</span>`;
          const optsHtml = Array.isArray(item.options) && item.options.length
            ? `<div style="display:grid;gap:4px;margin-top:6px;font-size:12.5px;">
                ${item.options
                  .map((o, oIdx) => {
                    const isSel = Number(item.selected_index) === oIdx;
                    const isCorr = Number(item.correct_index) === oIdx;
                    const marker = isCorr ? "✓" : isSel ? "✕" : "•";
                    const style = isCorr
                      ? "font-weight:600;"
                      : isSel
                      ? "text-decoration:line-through;opacity:0.85;"
                      : "opacity:0.85;";
                    return `<div style="${style}">${marker} ${String.fromCharCode(65 + oIdx)}. ${formatQuizTextHtml(o)}${isCorr ? " <em>(Correct)</em>" : ""}${isSel && !isCorr ? " <em>(Your choice)</em>" : ""}</div>`;
                  })
                  .join("")}
              </div>`
            : "";
          return `
          <div class="alert ${cardCls}" style="flex-direction:column;align-items:stretch;">
            <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <strong>Q${Number(item.question_index ?? 0) + 1}. ${formatQuizTextHtml(item.question)}</strong>
              <div style="display:flex;gap:6px;align-items:center;">
                <span class="badge badge-neutral">${esc(item.topic_tag || res.topic)}</span>
                ${stBadge}
              </div>
            </div>
            ${optsHtml}
            <div style="font-size:12.5px;margin-top:4px;">
              <div><strong>Your answer:</strong> ${_formatReviewOptionLabel(item.options, item.selected_index)} · <strong>Correct answer:</strong> ${_formatReviewOptionLabel(item.options, item.correct_index)}</div>
              <div style="margin-top:4px;"><strong>Explanation:</strong> ${formatQuizTextHtml(item.explanation || "")}</div>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:6px;font-size:12px;">
              <span>Source: ${esc(item.file || res.source_file || "notes")} (Page ${item.page || 1})</span>
              <button class="btn btn-sm" type="button" onclick="openTopicInTutor('${esc(item.topic_tag || res.topic)}')">Ask AI Tutor about this</button>
            </div>
          </div>`;
        })
        .join("")}</div>`
    : `<div class="empty-state">No question details available for this attempt.</div>`;

  const statsHtml = (res.topic_stats || [])
    .filter((t) => t.total > 0)
    .map(
      (t) => `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:8px 10px;border:1px solid var(--border);border-radius:8px;">
      <div>
        <strong>${esc(t.topic)}</strong>
        <span style="font-size:12px;color:var(--text-muted);">(${t.correct}/${t.total} · ${t.accuracy_pct}% · ${t.attempt_count || 1} attempt(s))</span>
        ${t.evidence_note ? `<div style="font-size:11.5px;color:var(--text-muted);">${esc(t.evidence_note)}</div>` : ""}
      </div>
      ${statusBadgeHtml(t.mastery_status || t.status)}
    </div>`
    )
    .join("");

  const adaptHtml = res.plan_adaptation_recommended
    ? `<div class="alert alert-warning">
         <div><strong>Study Plan Update Suggested:</strong> ${esc(res.plan_adaptation_reason)}</div>
         <button class="btn btn-primary btn-sm" onclick="handleReviseAfterQuiz()">Adapt Plan Now</button>
       </div>`
    : "";

  const readinessScore = res.readiness && res.readiness.score !== undefined ? res.readiness.score : 0;
  const recTitle = res.recommended_next_action && res.recommended_next_action.title ? res.recommended_next_action.title : "Review results";

  resultsBox.innerHTML = `
    <div class="card stack-md">
      <div class="card-header" style="margin-bottom:0;">
        <div>
          <h2 class="card-title">Quiz Results: ${correctCount} / ${total} (${pct}%)</h2>
          <div style="font-size:12.5px;color:var(--text-muted);">
            Topic: ${esc(res.topic || "Quiz")} · Updated Readiness Estimate: ${readinessScore}% · Next: ${esc(recTitle)}
          </div>
        </div>
        <button class="btn btn-primary btn-sm" onclick="navigateTo('analytics')">View My Progress</button>
      </div>

      <div class="gap-summary-grid">
        <div class="stat-card"><div class="stat-label">Total Questions</div><div class="stat-value">${total}</div></div>
        <div class="stat-card"><div class="stat-label">Correct</div><div class="stat-value" style="color:var(--success);">${correctCount}</div></div>
        <div class="stat-card"><div class="stat-label">Incorrect</div><div class="stat-value" style="color:var(--danger);">${incorrectCount}</div></div>
        <div class="stat-card"><div class="stat-label">Unanswered</div><div class="stat-value" style="color:var(--partial);">${unansweredCount}</div></div>
      </div>

      ${adaptHtml}

      ${statsHtml ? `<h3 style="margin:4px 0 0;font-size:14px;">Topic Mastery &amp; Gap Status</h3><div class="stack-sm">${statsHtml}</div>` : ""}

      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;border-bottom:1px solid var(--border);padding-bottom:10px;margin-top:4px;">
        <button type="button" class="btn btn-sm ${activeTab === "incorrect" ? "btn-primary" : ""}" onclick="setQuizReviewTab('incorrect')">
          Review Incorrect Answers (${incorrectCount})
        </button>
        <button type="button" class="btn btn-sm ${activeTab === "all" ? "btn-primary" : ""}" onclick="setQuizReviewTab('all')">
          Review All Questions (${reviewAll.length})
        </button>
      </div>

      ${activeTab === "all" ? allHtml : incorrectHtml}
    </div>
  `;
  if (typeof renderMathInContainer === "function") {
    renderMathInContainer(resultsBox);
  }
}

async function handleSubmitQuiz() {
  const qData = state.activeQuiz;
  if (!qData) return;
  if (state.quizSubmitting || qData._submitted) {
    showToast("This quiz attempt has already been submitted.");
    return;
  }
  const answeredCount = Object.keys(state.quizSelectedAnswers).length;
  if (answeredCount === 0) {
    showToast("Answer at least one question before submitting.");
    return;
  }
  clearInterval(state.quizTimerInterval);
  state.quizSubmitting = true;
  const subBtn = document.getElementById("quiz-submit-btn");
  if (subBtn) {
    subBtn.disabled = true;
    subBtn.textContent = "Submitting...";
  }

  const answersPayload = qData.quiz.map((q, idx) => ({
    question_id: q.question_id || `${qData.quiz_id || "q"}_${idx}`,
    question: q.question,
    options: q.options || [],
    topic_tag: q.topic_tag || qData.topic,
    selected_index: state.quizSelectedAnswers[idx] !== undefined ? state.quizSelectedAnswers[idx] : -1,
    correct_index: q.answer_index,
    explanation: q.explanation,
    file: q.file,
    page: q.page,
  }));

  try {
    const subjectId = state.quizSubjectId || state.currentSubjectId;
    const docName = qData.source_document || state.quizDocument || "";
    const res = await SynapseAPI.submitQuizAttempt({
      subject: subjectId,
      document: docName,
      quiz_id: qData.quiz_id,
      topic: qData.topic,
      difficulty: qData.difficulty,
      is_diagnostic: Boolean(qData.is_diagnostic),
      duration_seconds: state.quizElapsedSec,
      submission_token: state.quizSubmissionToken || "",
      answers: answersPayload,
    });
    qData._submitted = true;
    if (subBtn) {
      subBtn.disabled = true;
      subBtn.textContent = "Submitted";
    }
    state.lastQuizAttemptResult = res;
    state.quizReviewTab = (res.mistakes && res.mistakes.length) ? "incorrect" : "all";
    _saveLastCompletedAttemptLocal(subjectId, docName, res.attempt_id);
    if (res && res.streak) {
      state.streakData = res.streak;
      renderStreakCard(res.streak);
    } else {
      refreshStreakSummary();
    }
    renderCompletedQuizResults(res);
    loadQuizHistory(subjectId, state.quizDocument || "");
    showToast(`Saved attempt: ${res.score}/${res.total}`);
  } catch (err) {
    showToast(err.message || "Failed to save quiz attempt");
    if (subBtn && !(err && err.data && err.data.duplicate)) {
      subBtn.disabled = false;
      subBtn.textContent = "Submit & Analyze Learning Gaps";
    }
  } finally {
    state.quizSubmitting = false;
  }
}

async function handleReviseAfterQuiz() {
  try {
    const res = await SynapseAPI.revisePlan(state.currentSubjectId);
    showToast(res.summary || "Study plan adapted to new quiz results.");
    navigateTo("planner");
  } catch (err) {
    showToast(err.message || "Could not adapt plan");
  }
}

/* --------------------------------------------------------------------------
   7. FLASHCARDS & SPACED REVISION
   -------------------------------------------------------------------------- */

function _getSavedFlashcardSelection() {
  try {
    const raw = localStorage.getItem("synapse_fc_selection");
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    return null;
  }
}

function _saveFlashcardSelection() {
  try {
    if (!state.fcSubjectId || (!state.fcDocument && !state.fcDeckId)) {
      localStorage.removeItem("synapse_fc_selection");
      return;
    }
    localStorage.setItem(
      "synapse_fc_selection",
      JSON.stringify({
        subjectId: state.fcSubjectId,
        document: state.fcDocument || "",
        deckId: state.fcDeckId || "",
      })
    );
  } catch (_) {
    // Ignore storage quota errors
  }
}

function _normalizeFlashcardTopicKey(topic) {
  return String(topic || "")
    .trim()
    .replace(/^\d+[\.\)]\s*/, "")
    .trim()
    .replace(/\s+/g, " ")
    .toLowerCase() || "general";
}

function _clearFlashcardsStageState({ clearDecks = false, clearDeckId = true } = {}) {
  state.currentCardIdx = 0;
  if (clearDeckId) {
    state.fcDeckId = "";
  }
  const existingDecks = clearDecks
    ? []
    : (Array.isArray(state.flashcardsData && state.flashcardsData.decks) ? state.flashcardsData.decks : []);
  state.flashcardsData = {
    cards: [],
    total: 0,
    due_count: 0,
    mastered_count: 0,
    decks: existingDecks,
    active_deck: null,
  };
}

function _sanitizeFlashcardsSummaryForSelection(data, subjectId, documentName = "", topic = "") {
  const safeData = data && typeof data === "object" ? data : {};
  const decks = Array.isArray(safeData.decks) ? safeData.decks : [];
  const ad = safeData.active_deck || null;
  if (!ad || !ad.source_file) {
    return {
      ...safeData,
      decks,
      active_deck: null,
      cards: [],
      total: 0,
      due_count: 0,
      mastered_count: 0,
    };
  }
  if (subjectId && ad.subject_id && ad.subject_id !== subjectId) {
    return { ...safeData, decks, active_deck: null, cards: [], total: 0, due_count: 0, mastered_count: 0 };
  }
  if (documentName && ad.source_file !== documentName) {
    return { ...safeData, decks, active_deck: null, cards: [], total: 0, due_count: 0, mastered_count: 0 };
  }
  if (topic && _normalizeFlashcardTopicKey(ad.topic || "") !== _normalizeFlashcardTopicKey(topic)) {
    return { ...safeData, decks, active_deck: null, cards: [], total: 0, due_count: 0, mastered_count: 0 };
  }
  const expectedFile = documentName || ad.source_file;
  const rawCards = Array.isArray(safeData.cards) ? safeData.cards : [];
  const scopedCards = rawCards.filter((c) => c && (!expectedFile || c.source_file === expectedFile) && (!ad.id || !c.deck_id || c.deck_id === ad.id));
  if (!scopedCards.length) {
    return { ...safeData, decks, active_deck: null, cards: [], total: 0, due_count: 0, mastered_count: 0 };
  }
  return {
    ...safeData,
    decks,
    active_deck: ad,
    cards: scopedCards,
    total: scopedCards.length,
  };
}

function _showFlashcardsError(msg) {
  const banner = document.getElementById("fc-error-banner");
  if (!banner) return;
  if (msg) {
    banner.textContent = msg;
    banner.hidden = false;
  } else {
    banner.textContent = "";
    banner.hidden = true;
  }
}

function _renderFlashcardSubjectSelect() {
  const sel = document.getElementById("fc-subject-select");
  if (!sel) return;
  const subs = state.subjects || [];
  if (!state.fcSubjectId || !subs.some((s) => s.id === state.fcSubjectId)) {
    state.fcSubjectId = state.currentSubjectId || (subs[0] && subs[0].id) || "";
  }
  sel.innerHTML = subs
    .map((s) => `<option value="${esc(s.id)}"${s.id === state.fcSubjectId ? " selected" : ""}>${esc(s.name)}</option>`)
    .join("");
  if (state.fcSubjectId) {
    sel.value = state.fcSubjectId;
  }
}

function _updateFlashcardSourceInfo() {
  const infoEl = document.getElementById("fc-selected-source-info");
  if (!infoEl) return;
  const subj = (state.subjects || []).find((s) => s.id === state.fcSubjectId);
  const subjLabel = subj ? subj.name : state.fcSubjectId || "—";
  if (state.fcDocument) {
    const fMeta = (state.fcFiles || []).find((f) => f.name === state.fcDocument);
    const extra = fMeta
      ? ` (${fMeta.pages || 0} page${fMeta.pages === 1 ? "" : "s"}, ${fMeta.chunks || 0} chunk${fMeta.chunks === 1 ? "" : "s"}${
          fMeta.extraction_health === "partial" ? " · partial extraction" : fMeta.extraction_health === "critical" ? " · extraction failed" : ""
        })`
      : "";
    infoEl.textContent = `Subject: ${subjLabel} · Active source: ${state.fcDocument}${extra}`;
  } else if (state.fcDeckId && state.flashcardsData && state.flashcardsData.active_deck) {
    const dk = state.flashcardsData.active_deck;
    infoEl.textContent = `Subject: ${subjLabel} · Viewing saved deck from ${dk.source_file || "saved notes"} (choose a Source Document above to generate a new deck)`;
  } else {
    infoEl.textContent = `Subject: ${subjLabel} · Select a source document above before generating flashcards.`;
  }
}

async function loadFlashcardFilesForSubject(subjectId) {
  const docSel = document.getElementById("fc-document-select");
  const topicList = document.getElementById("fc-topic-suggestions");
  let files = [];
  try {
    files = await SynapseAPI.getSubjectFiles(subjectId);
  } catch (_) {
    files = [];
  }
  state.fcFiles = Array.isArray(files) ? files : [];

  if (docSel) {
    const options = [`<option value="">-- Select source document --</option>`];
    state.fcFiles.forEach((f) => {
      const h = String(f.extraction_health || "");
      const warn = h === "partial" ? " [Partial OCR]" : h === "critical" ? " [No Text]" : "";
      options.push(`<option value="${esc(f.name)}">${esc(f.name)} (${f.pages || 0}p, ${f.chunks || 0} chunks)${warn}</option>`);
    });
    docSel.innerHTML = options.join("");
    if (state.fcDocument && state.fcFiles.some((f) => f.name === state.fcDocument)) {
      docSel.value = state.fcDocument;
    } else {
      state.fcDocument = "";
      docSel.value = "";
    }
  }

  if (topicList) {
    try {
      const out = await SynapseAPI.getSubjectOutline(subjectId, state.fcDocument || "");
      const topics = Array.isArray(out.confirmed_topics) && out.confirmed_topics.length
        ? out.confirmed_topics
        : (out.outline || []);
      topicList.innerHTML = topics
        .map((t) => `<option value="${esc(typeof t === "string" ? t : t.title || "")}"></option>`)
        .join("");
    } catch (_) {
      topicList.innerHTML = "";
    }
  }

  _updateFlashcardSourceInfo();
}

function renderFlashcardDeckSelector(decks, activeDeck) {
  const bar = document.getElementById("fc-saved-decks-bar");
  const sel = document.getElementById("fc-deck-select");
  if (!bar || !sel) return;

  const allDecks = Array.isArray(decks) ? decks : [];
  const list = state.fcDocument
    ? allDecks.filter((dk) => (dk.source_file || "") === state.fcDocument)
    : allDecks;
  if (!list.length) {
    bar.hidden = true;
    sel.innerHTML = "";
    return;
  }

  bar.hidden = false;
  const activeId = (activeDeck && activeDeck.id) || state.fcDeckId || "";
  const opts = [`<option value="">-- Select a saved deck --</option>`];
  list.forEach((dk) => {
    const topicLabel = dk.topic ? dk.topic : "All Topics";
    const srcLabel = dk.source_file || "Uploaded Notes";
    const isArchived = dk.source_file && Array.isArray(state.fcFiles) && state.fcFiles.length > 0 && !state.fcFiles.some((f) => f.name === dk.source_file);
    const archivedTag = isArchived ? " [Archived]" : "";
    const countLabel = `${dk.card_count || 0} card${dk.card_count === 1 ? "" : "s"}`;
    const dueLabel = dk.due_count ? ` · ${dk.due_count} due` : "";
    opts.push(
      `<option value="${esc(dk.id)}"${dk.id === activeId ? " selected" : ""}>${esc(srcLabel)}${archivedTag} — ${esc(topicLabel)} (${countLabel}${dueLabel})</option>`
    );
  });
  sel.innerHTML = opts.join("");
  sel.value = activeId && list.some((d) => d.id === activeId) ? activeId : "";
}

async function loadFlashcardsScreen() {
  const reqSeq = ++state.fcRequestSeq;
  _showFlashcardsError("");
  _renderFlashcardSubjectSelect();

  const skipRestore = Boolean(state.fcSkipSavedRestore);
  state.fcSkipSavedRestore = false;
  const saved = _getSavedFlashcardSelection();
  if (
    !skipRestore &&
    saved &&
    saved.subjectId &&
    saved.subjectId === state.fcSubjectId &&
    !state.fcDocument &&
    !state.fcDeckId
  ) {
    state.fcDocument = saved.document || "";
    state.fcDeckId = saved.deckId || "";
  }

  await loadFlashcardFilesForSubject(state.fcSubjectId);
  if (reqSeq !== state.fcRequestSeq) return;

  try {
    const validFileSet = new Set((state.fcFiles || []).map((f) => f.name));
    const topicInput = document.getElementById("fc-topic-input");
    const activeTopicFilter = skipRestore && topicInput ? topicInput.value.trim() : "";
    const opts = {};
    if (state.fcDocument) opts.document = state.fcDocument;
    if (state.fcDeckId) opts.deck_id = state.fcDeckId;
    if (activeTopicFilter) opts.topic = activeTopicFilter;

    let data = await SynapseAPI.getFlashcards(state.fcSubjectId, opts);
    if (reqSeq !== state.fcRequestSeq) return;

    let ad = data && data.active_deck;
    const deckMatchesScope = Boolean(
      ad &&
      ad.source_file &&
      validFileSet.has(ad.source_file) &&
      (!state.fcDocument || ad.source_file === state.fcDocument) &&
      (!activeTopicFilter || _normalizeFlashcardTopicKey(ad.topic || "") === _normalizeFlashcardTopicKey(activeTopicFilter))
    );

    if (state.fcDeckId && !deckMatchesScope) {
      // Stale saved deckId from a removed or mismatched file (e.g. JAVA_Module_1.pdf): clear and reload safely
      state.fcDeckId = "";
      _saveFlashcardSelection();
      const reloadOpts = {};
      if (state.fcDocument) reloadOpts.document = state.fcDocument;
      if (activeTopicFilter) reloadOpts.topic = activeTopicFilter;
      data = await SynapseAPI.getFlashcards(state.fcSubjectId, reloadOpts);
      if (reqSeq !== state.fcRequestSeq) return;
      ad = data && data.active_deck;
    }

    const sanitized = _sanitizeFlashcardsSummaryForSelection(
      data,
      state.fcSubjectId,
      state.fcDocument,
      activeTopicFilter
    );
    const activeValid = Boolean(
      sanitized.active_deck &&
      sanitized.active_deck.source_file &&
      validFileSet.has(sanitized.active_deck.source_file) &&
      sanitized.cards.length
    );

    if (!activeValid || (skipRestore && !state.fcDocument && !state.fcDeckId)) {
      state.fcDeckId = "";
      state.flashcardsData = {
        ...sanitized,
        cards: [],
        total: 0,
        due_count: 0,
        mastered_count: 0,
        active_deck: null,
      };
    } else {
      state.flashcardsData = sanitized;
      state.fcDeckId = sanitized.active_deck.id;
      if (!state.fcDocument && sanitized.active_deck.source_file) {
        state.fcDocument = sanitized.active_deck.source_file;
        const docSel = document.getElementById("fc-document-select");
        if (docSel) docSel.value = state.fcDocument;
      }
      _saveFlashcardSelection();
    }

    state.currentCardIdx = 0;
    renderFlashcardDeckSelector(state.flashcardsData.decks, state.flashcardsData.active_deck);
    _updateFlashcardSourceInfo();
    renderFlashcardsDeck();
  } catch (err) {
    if (reqSeq !== state.fcRequestSeq) return;
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    renderFlashcardDeckSelector(state.flashcardsData.decks, null);
    renderFlashcardsDeck();
    showToast(err.message || "Failed to load flashcards");
  }
}

async function onFlashcardSubjectChange(newSubjectId) {
  if (!newSubjectId) return;
  state.fcRequestSeq++;
  _showFlashcardsError("");
  state.fcSubjectId = newSubjectId;
  state.fcDocument = "";
  const topicInp = document.getElementById("fc-topic-input");
  if (topicInp) topicInp.value = "";
  _clearFlashcardsStageState({ clearDecks: true, clearDeckId: true });
  localStorage.removeItem("synapse_fc_selection");
  renderFlashcardDeckSelector([], null);
  renderFlashcardsDeck();

  if (newSubjectId !== state.currentSubjectId) {
    await onSubjectChanged(newSubjectId);
    return;
  }
  await loadFlashcardsScreen();
}

async function onFlashcardDocumentChange(docName) {
  const reqSeq = ++state.fcRequestSeq;
  _showFlashcardsError("");
  state.fcDocument = docName || "";
  _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
  _saveFlashcardSelection();
  _updateFlashcardSourceInfo();
  renderFlashcardDeckSelector(state.flashcardsData.decks, null);
  renderFlashcardsDeck();

  const topicList = document.getElementById("fc-topic-suggestions");
  if (topicList) {
    try {
      const out = await SynapseAPI.getSubjectOutline(state.fcSubjectId, state.fcDocument);
      if (reqSeq !== state.fcRequestSeq) return;
      const topics = Array.isArray(out.confirmed_topics) && out.confirmed_topics.length
        ? out.confirmed_topics
        : (out.outline || []);
      topicList.innerHTML = topics
        .map((t) => `<option value="${esc(typeof t === "string" ? t : t.title || "")}"></option>`)
        .join("");
    } catch (_) {
      if (reqSeq !== state.fcRequestSeq) return;
      topicList.innerHTML = "";
    }
  }

  try {
    const topicInp = document.getElementById("fc-topic-input");
    const topicVal = topicInp ? topicInp.value.trim() : "";
    const opts = state.fcDocument ? { document: state.fcDocument } : {};
    if (state.fcDocument && topicVal) opts.topic = topicVal;
    const data = await SynapseAPI.getFlashcards(state.fcSubjectId, opts);
    if (reqSeq !== state.fcRequestSeq) return;

    if (!state.fcDocument) {
      state.flashcardsData = {
        ...data,
        cards: [],
        total: 0,
        due_count: 0,
        mastered_count: 0,
        active_deck: null,
      };
    } else {
      const sanitized = _sanitizeFlashcardsSummaryForSelection(data, state.fcSubjectId, state.fcDocument, topicVal);
      state.flashcardsData = sanitized;
      if (sanitized.active_deck && sanitized.active_deck.id) {
        state.fcDeckId = sanitized.active_deck.id;
        _saveFlashcardSelection();
      }
    }
    state.currentCardIdx = 0;
    renderFlashcardDeckSelector(state.flashcardsData.decks, state.flashcardsData.active_deck);
    renderFlashcardsDeck();
  } catch (err) {
    if (reqSeq !== state.fcRequestSeq) return;
    showToast(err.message || "Failed to load decks for selected document");
  }
}

async function onFlashcardDeckSelected(deckId) {
  const reqSeq = ++state.fcRequestSeq;
  _showFlashcardsError("");
  state.fcDeckId = deckId || "";
  state.currentCardIdx = 0;
  if (!state.fcDeckId) {
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    _saveFlashcardSelection();
    renderFlashcardDeckSelector(state.flashcardsData.decks, null);
    _updateFlashcardSourceInfo();
    renderFlashcardsDeck();
    return;
  }
  try {
    const opts = { deck_id: state.fcDeckId };
    if (state.fcDocument) opts.document = state.fcDocument;
    const data = await SynapseAPI.getFlashcards(state.fcSubjectId, opts);
    if (reqSeq !== state.fcRequestSeq) return;
    const sanitized = _sanitizeFlashcardsSummaryForSelection(data, state.fcSubjectId, state.fcDocument);
    state.flashcardsData = sanitized;
    if (sanitized.active_deck && sanitized.active_deck.source_file) {
      const docSel = document.getElementById("fc-document-select");
      if (state.fcFiles.some((f) => f.name === sanitized.active_deck.source_file)) {
        state.fcDocument = sanitized.active_deck.source_file;
        if (docSel) docSel.value = state.fcDocument;
      } else {
        state.fcDocument = "";
        if (docSel) docSel.value = "";
      }
      state.fcDeckId = sanitized.active_deck.id;
    } else {
      state.fcDeckId = "";
    }
    _saveFlashcardSelection();
    renderFlashcardDeckSelector(state.flashcardsData.decks, state.flashcardsData.active_deck);
    _updateFlashcardSourceInfo();
    renderFlashcardsDeck();
  } catch (err) {
    if (reqSeq !== state.fcRequestSeq) return;
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    renderFlashcardDeckSelector(state.flashcardsData.decks, null);
    renderFlashcardsDeck();
    showToast(err.message || "Failed to switch flashcard deck");
  }
}

async function handleGenerateFlashcards() {
  const reqSeq = ++state.fcRequestSeq;
  _showFlashcardsError("");
  const subjectSelect = document.getElementById("fc-subject-select");
  const docSelect = document.getElementById("fc-document-select");
  const subjectId = (subjectSelect && subjectSelect.value) || state.fcSubjectId || state.currentSubjectId;
  const documentName = docSelect ? String(docSelect.value || "") : (state.fcDocument || "");
  const topic = document.getElementById("fc-topic-input").value.trim();
  const count = Number(document.getElementById("fc-count-input").value || 5);

  if (!documentName) {
    const msg = "Please select a Source Document before generating a flashcard deck.";
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    renderFlashcardDeckSelector(state.flashcardsData.decks, null);
    renderFlashcardsDeck();
    _showFlashcardsError(msg);
    showToast(msg);
    if (docSelect) docSelect.focus();
    return;
  }

  state.fcSubjectId = subjectId;
  state.fcDocument = documentName;
  _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
  _saveFlashcardSelection();
  _updateFlashcardSourceInfo();
  renderFlashcardDeckSelector(state.flashcardsData.decks, null);
  const stage = document.getElementById("fc-deck-stage");
  if (stage) {
    stage.innerHTML = `<div class="empty-state"><h3>Generating flashcards...</h3><div>Creating up to ${esc(count)} grounded card(s) from ${esc(documentName)}${topic ? ` on "${esc(topic)}"` : ""}.</div></div>`;
  }

  const btn = document.getElementById("fc-gen-btn");
  btn.disabled = true;
  btn.textContent = "Generating...";
  try {
    const res = await SynapseAPI.generateFlashcards({
      subject: subjectId,
      document: documentName,
      topic,
      count,
    });
    if (reqSeq !== state.fcRequestSeq) return;

    state.fcSubjectId = subjectId;
    state.fcDocument = documentName;
    let rawSummary = res && res.summary ? res.summary : null;
    if (!rawSummary) {
      rawSummary = await SynapseAPI.getFlashcards(subjectId, {
        document: documentName,
        deck_id: (res && res.deck && res.deck.id) || "",
        topic,
      });
      if (reqSeq !== state.fcRequestSeq) return;
    }

    const sanitized = _sanitizeFlashcardsSummaryForSelection(rawSummary, subjectId, documentName, topic);
    if (!sanitized.active_deck || !sanitized.cards.length) {
      throw new Error(`Generated flashcards did not match selected document '${documentName}'. Please try again.`);
    }

    state.flashcardsData = sanitized;
    state.fcDeckId = sanitized.active_deck.id;
    state.currentCardIdx = 0;
    _saveFlashcardSelection();
    renderFlashcardDeckSelector(state.flashcardsData.decks, state.flashcardsData.active_deck);
    _updateFlashcardSourceInfo();
    renderFlashcardsDeck();
    await refreshSubjects();
    showToast(`Generated ${state.flashcardsData.cards.length} flashcard(s) from ${documentName}.`);
  } catch (err) {
    if (reqSeq !== state.fcRequestSeq) return;
    const errMsg = err.message || "Failed to generate flashcards";
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    renderFlashcardDeckSelector(state.flashcardsData.decks, null);
    renderFlashcardsDeck();
    _showFlashcardsError(errMsg);
    showToast(errMsg);
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Deck";
  }
}

function renderFlashcardsDeck() {
  const stage = document.getElementById("fc-deck-stage");
  const d = state.flashcardsData || { cards: [], total: 0, due_count: 0, mastered_count: 0 };
  if (!d.cards || !d.cards.length) {
    stage.innerHTML = `<div class="empty-state"><h3>No flashcards in this view yet</h3><div>Select a source document above and generate a deck, or choose a saved deck if available.</div></div>`;
    return;
  }

  const card = d.cards[state.currentCardIdx % d.cards.length];
  const dueStr = card.due_at ? new Date(card.due_at).toLocaleString() : "Now";
  const dk = d.active_deck || {};
  const deckSource = dk.source_file || card.source_file || "Uploaded Notes";
  const deckTopic = dk.topic || card.topic || "All Topics";
  const limitNote = dk.limitation_note ? `<div class="alert alert-warning" style="margin-bottom:4px;">${esc(dk.limitation_note)}</div>` : "";
  const pageText = card.source_page ? ` · Page ${card.source_page}` : "";

  stage.innerHTML = `
    <div class="card stack-md">
      ${limitNote}
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>
          <span class="badge badge-info">${esc(deckSource)}</span>
          <span class="badge" style="margin-left:4px;">${esc(deckTopic)}</span>
          <span style="margin-left:8px;"><strong>Total: ${d.total}</strong> · Due now: <strong>${d.due_count}</strong> · Mastered: <strong>${d.mastered_count}</strong></span>
        </div>
        <div style="font-size:12px;color:var(--text-muted);">Card ${(state.currentCardIdx % d.cards.length) + 1} of ${d.cards.length} · Next due: ${esc(dueStr)}</div>
      </div>

      <div class="flashcard-stage">
        <div id="fc-inner" class="flashcard-inner" onclick="this.classList.toggle('flipped')" role="button" tabindex="0" aria-label="Flip flashcard">
          <div class="flashcard-face">
            <span class="badge badge-info" style="margin-bottom:10px;">${esc(card.topic || deckTopic || "Concept")}</span>
            <div class="fc-math-content" style="font-size:17px;font-weight:600;">${esc(card.front)}</div>
            <div style="font-size:11.5px;color:var(--text-muted);margin-top:12px;">Source: ${esc(card.source_file || deckSource)}${esc(pageText)} · Click card to flip</div>
          </div>
          <div class="flashcard-face flashcard-back">
            <div class="fc-math-content" style="font-size:15px;">${esc(card.back)}</div>
            <div style="font-size:11.5px;color:var(--text-muted);margin-top:12px;">Interval: ${card.interval_days || 0} day(s) · Reps: ${card.repetitions || 0}${esc(pageText)}</div>
          </div>
        </div>
      </div>

      <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">
        <button class="btn" onclick="stepFlashcard(-1)">← Prev</button>
        <button class="btn btn-danger" onclick="reviewCurrentFlashcard('${esc(card.id)}', 'review_again')">Review again (soon)</button>
        <button class="btn btn-primary" onclick="reviewCurrentFlashcard('${esc(card.id)}', 'know_it')">Know it (schedule later)</button>
        <button class="btn" onclick="stepFlashcard(1)">Next →</button>
      </div>
    </div>
  `;

  if (typeof renderMathInContainer === "function") {
    renderMathInContainer(stage);
  }
}

function stepFlashcard(delta) {
  const n = state.flashcardsData.cards.length;
  if (!n) return;
  state.currentCardIdx = (state.currentCardIdx + delta + n) % n;
  renderFlashcardsDeck();
}

async function reviewCurrentFlashcard(cardId, outcome) {
  try {
    const res = await SynapseAPI.reviewFlashcard(cardId, outcome);
    const updatedCard = res && res.card;
    if (res && res.summary && Array.isArray(res.summary.cards) && res.summary.cards.length) {
      state.flashcardsData = res.summary;
    } else if (updatedCard && Array.isArray(state.flashcardsData.cards)) {
      const idx = state.flashcardsData.cards.findIndex((c) => c.id === updatedCard.id);
      if (idx >= 0) {
        state.flashcardsData.cards[idx] = updatedCard;
      }
    }
    renderFlashcardDeckSelector(state.flashcardsData.decks, state.flashcardsData.active_deck);
    stepFlashcard(1);
    await refreshSubjects();
    showToast(outcome === "know_it" ? `Scheduled for ${res.card.interval_days} day(s).` : "Marked for quick re-review (~15 min).");
  } catch (err) {
    showToast(err.message || "Could not save review");
  }
}

/* --------------------------------------------------------------------------
   8. MY PROGRESS — LEARNING-GAP DETECTOR & TOPIC MASTERY
   -------------------------------------------------------------------------- */

function _formatTrendLabel(trend, delta) {
  if (trend === "improving") {
    const val = typeof delta === "number" ? `+${Math.round(delta)}%` : "";
    return `<span class="badge badge-strong">↑ Improving ${esc(val)}</span>`;
  }
  if (trend === "declining") {
    const val = typeof delta === "number" ? `${Math.round(delta)}%` : "";
    return `<span class="badge badge-weak">↓ Declined ${esc(val)}</span>`;
  }
  if (trend === "stable") {
    return `<span class="badge badge-neutral">→ Stable</span>`;
  }
  if (trend === "no_history") {
    return `<span style="font-size:12px;color:var(--text-muted);">No history</span>`;
  }
  return `<span style="font-size:12px;color:var(--text-muted);">1 attempt</span>`;
}

async function openGapAction(actionType, topic, docName, subjectId = "") {
  const targetSub = subjectId && subjectId !== "__all__" ? subjectId : state.currentSubjectId;
  if (targetSub && targetSub !== state.currentSubjectId) {
    state.currentSubjectId = targetSub;
    localStorage.setItem("synapse_subject_id", targetSub);
    renderSubjectSelector();
  }
  const cleanDoc = docName || state.analyticsDocument || "";
  if (actionType === "quiz") {
    state.quizSubjectId = targetSub;
    state.quizDocument = cleanDoc;
    state.activeQuiz = null;
    await navigateTo("quiz");
    const inp = document.getElementById("quiz-topic-input");
    if (inp && topic) inp.value = topic;
    const docSel = document.getElementById("quiz-document-select");
    if (docSel && cleanDoc && state.quizFiles.some((f) => f.name === cleanDoc)) {
      docSel.value = cleanDoc;
      state.quizDocument = cleanDoc;
    }
    return;
  }
  if (actionType === "flashcards") {
    state.fcSubjectId = targetSub;
    state.fcDocument = cleanDoc;
    state.fcDeckId = "";
    state.fcSkipSavedRestore = true;
    _clearFlashcardsStageState({ clearDecks: false, clearDeckId: true });
    const topicInp = document.getElementById("fc-topic-input");
    if (topicInp) topicInp.value = topic || "";
    await navigateTo("flashcards");
    return;
  }
  state.tutorDocument = cleanDoc;
  await navigateTo("tutor");
  const docSel = document.getElementById("tutor-document-select");
  if (docSel && cleanDoc && state.tutorFiles.some((f) => f.name === cleanDoc)) {
    docSel.value = cleanDoc;
    state.tutorDocument = cleanDoc;
    _updateTutorDocBadge();
  }
  if (topic) {
    sendTutorPrompt(`Explain ${topic}`);
  }
}

async function onAnalyticsSubjectChange(newSubjectId) {
  if (!newSubjectId) return;
  state.analyticsSubjectId = newSubjectId;
  state.analyticsDocument = null;
  state.analyticsFiles = [];
  if (newSubjectId !== "__all__" && newSubjectId !== state.currentSubjectId) {
    await onSubjectChanged(newSubjectId);
    return;
  }
  await loadAnalyticsScreen();
}

async function onAnalyticsDocumentChange(docName) {
  state.analyticsDocument = docName || "";
  await loadAnalyticsScreen();
}

function _buildGapGroupCardsFallback(topics, fallbackSubjectName, fallbackDoc) {
  const byKey = new Map();
  (topics || []).forEach((t) => {
    const sid = t.subject_id || state.analyticsSubjectId || state.currentSubjectId || "";
    const sname = t.subject_name || fallbackSubjectName || sid || "Subject";
    const doc = t.file || fallbackDoc || "Unscoped Notes";
    const key = `${sid}::${doc}`;
    if (!byKey.has(key)) {
      byKey.set(key, {
        subject_id: sid,
        subject_name: sname,
        document: doc,
        total_topics: 0,
        strong_count: 0,
        improving_count: 0,
        needs_revision_count: 0,
        insufficient_evidence_count: 0,
        not_assessed_count: 0,
        questions_attempted: 0,
        questions_correct: 0,
        topics: [],
      });
    }
    const g = byKey.get(key);
    g.topics.push(t);
    g.total_topics += 1;
    g.questions_attempted += Number(t.total || 0);
    g.questions_correct += Number(t.correct || 0);
    const ms = t.mastery_status || t.status || "Not Assessed";
    if (ms === "Strong") g.strong_count += 1;
    else if (ms === "Improving") g.improving_count += 1;
    else if (ms === "Needs Revision" || ms === "Needs attention") g.needs_revision_count += 1;
    else if (ms === "Insufficient Evidence") g.insufficient_evidence_count += 1;
    else g.not_assessed_count += 1;
  });
  return Array.from(byKey.values());
}

async function loadAnalyticsScreen() {
  const box = document.getElementById("analytics-container");
  const subSel = document.getElementById("analytics-subject-select");
  const docSel = document.getElementById("analytics-document-select");
  const scopeInfo = document.getElementById("analytics-scope-info");

  state.analyticsSubjectId = _populateSubjectSelectEl(
    subSel,
    state.analyticsSubjectId || state.currentSubjectId,
    { includeAll: true, allLabel: "All Subjects (Grouped)" }
  );

  const isAllSubjects = state.analyticsSubjectId === "__all__";
  let files = [];
  if (!isAllSubjects) {
    try {
      files = await SynapseAPI.getSubjectFiles(state.analyticsSubjectId);
    } catch (_) {
      files = [];
    }
    state.analyticsFiles = Array.isArray(files) ? files : [];
    if (state.analyticsDocument === null) {
      const activeDoc = state.quizDocument || state.tutorDocument || state.fcDocument || "";
      if (activeDoc && state.analyticsFiles.some((f) => f.name === activeDoc)) {
        state.analyticsDocument = activeDoc;
      } else if (state.analyticsFiles.length === 1) {
        state.analyticsDocument = state.analyticsFiles[0].name;
      } else {
        state.analyticsDocument = "";
      }
    } else if (state.analyticsDocument && !state.analyticsFiles.some((f) => f.name === state.analyticsDocument)) {
      state.analyticsDocument = state.analyticsFiles.length === 1 ? state.analyticsFiles[0].name : "";
    }
    if (docSel) docSel.disabled = false;
    _populateDocumentSelect(docSel, state.analyticsFiles, {
      includeAll: true,
      selectedValue: state.analyticsDocument || "",
    });
    if (docSel && docSel.options && docSel.options[0]) {
      docSel.options[0].textContent = `All documents (${state.analyticsFiles.length}, grouped)`;
    }
  } else {
    state.analyticsFiles = [];
    state.analyticsDocument = "";
    if (docSel) {
      docSel.innerHTML = `<option value="">All documents (grouped by subject & PDF)</option>`;
      docSel.value = "";
      docSel.disabled = true;
    }
  }

  const subjObj = (state.subjects || []).find((s) => s.id === state.analyticsSubjectId);
  const subjLabel = isAllSubjects ? "All Subjects" : (subjObj ? subjObj.name : state.analyticsSubjectId);
  if (scopeInfo) {
    if (isAllSubjects) {
      scopeInfo.textContent = "Showing quiz evidence across all your active subjects, separated cleanly by Subject and Document.";
    } else if (state.analyticsDocument) {
      scopeInfo.textContent = `Showing quiz evidence strictly for Subject: ${subjLabel} · Document: ${state.analyticsDocument}`;
    } else {
      scopeInfo.textContent = `Showing Subject: ${subjLabel} across ${state.analyticsFiles.length} active document(s), grouped separately below.`;
    }
  }

  _syncAnalyticsViewTabsUI();
  if (state.analyticsViewTab === "report") {
    await loadWeeklyReportScreen();
    return;
  }

  box.innerHTML = `<div class="card"><div class="skeleton" style="width:70%;"></div></div>`;
  try {
    const p = await SynapseAPI.getLearningProgress(state.analyticsSubjectId, isAllSubjects ? "" : (state.analyticsDocument || ""));
    const gap = p.gap_detector || {};
    const rules = gap.mastery_rules || {};
    const expl = gap.metric_explanations || {};
    const topics = Array.isArray(p.topic_stats) ? p.topic_stats : [];
    const groups = Array.isArray(p.document_groups) && p.document_groups.length
      ? p.document_groups
      : _buildGapGroupCardsFallback(topics, p.subject_name || subjLabel, state.analyticsDocument || "");
    const totalTopics = topics.length;
    const strongList = Array.isArray(gap.strong_topics) ? gap.strong_topics : [];
    const improvingList = Array.isArray(gap.improving_topics) ? gap.improving_topics : [];
    const needsRevList = Array.isArray(gap.needs_revision_topics) ? gap.needs_revision_topics : [];
    const insuffList = Array.isArray(gap.insufficient_evidence_topics) ? gap.insufficient_evidence_topics : [];
    const notAssessedList = Array.isArray(gap.not_assessed_topics) ? gap.not_assessed_topics : [];
    const overallPct = gap.overall_progress_pct ?? 0;
    const assessedPct = gap.assessed_coverage_pct ?? 0;

    const noEvidenceNotice = !p.has_sufficient_data
      ? `<div class="alert alert-warning"><strong>Not enough quiz evidence yet.</strong> Complete Practice Quizzes or a Diagnostic Quiz for this selection so SYNAPSE AI can diagnose topic mastery from real answers.</div>`
      : "";

    const renderSummaryCard = ({ label, count, meaning, list, emptyText, isUnassessed = false, badgeClass = "badge-neutral" }) => {
      const items = Array.isArray(list) ? list : [];
      let previewHtml = "";
      if (!items.length) {
        previewHtml = `<div style="font-size:12px;color:var(--text-muted);margin-top:6px;">${esc(emptyText)}</div>`;
      } else if (isUnassessed) {
        const docCounts = new Map();
        items.forEach((t) => {
          const docLabel = t.file || p.source_document || "Notes";
          docCounts.set(docLabel, (docCounts.get(docLabel) || 0) + 1);
        });
        const entries = Array.from(docCounts.entries());
        const shown = entries.slice(0, 3);
        previewHtml = `
          <ul style="margin:8px 0 0;padding-left:16px;font-size:12px;color:var(--text-secondary);display:grid;gap:3px;">
            ${shown.map(([docName, n]) => `<li>${esc(docName)}: <strong>${n}</strong> topic(s)</li>`).join("")}
          </ul>
          ${entries.length > 3 ? `<div style="font-size:11.5px;color:var(--text-muted);margin-top:4px;">+ ${entries.length - 3} more document(s) below</div>` : ""}
        `;
      } else {
        const shown = items.slice(0, 3);
        const multiScope = groups.length > 1;
        previewHtml = `
          <div style="display:grid;gap:5px;margin-top:8px;min-width:0;">
            ${shown
              .map((t) => {
                const ev = t.total > 0 ? `${t.correct}/${t.total}` : "0 attempts";
                const src = multiScope && t.file ? ` · ${t.file}` : "";
                return `<div style="font-size:12px;display:flex;justify-content:space-between;gap:6px;align-items:center;min-width:0;">
                  <span style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(t.topic + src)}">${esc(t.topic)}${src ? `<span style="color:var(--text-muted);font-size:11px;">${esc(src)}</span>` : ""}</span>
                  <span class="badge ${badgeClass}" style="font-size:11px;flex-shrink:0;">${esc(ev)}</span>
                </div>`;
              })
              .join("")}
          </div>
          ${items.length > 3 ? `<div style="font-size:11.5px;color:var(--text-muted);margin-top:5px;">+ ${items.length - 3} more shown below</div>` : ""}
        `;
      }
      return `
        <div class="stat-card">
          <div class="stat-label">${esc(label)}</div>
          <div class="stat-value">${count}</div>
          <div style="font-size:11.5px;color:var(--text-muted);line-height:1.35;margin-top:3px;">${esc(meaning)}</div>
          ${previewHtml}
        </div>
      `;
    };

    const renderHistoryGroupRows = (groupTopics, grp) =>
      groupTopics
        .map((t) => {
          const pct = t.accuracy_pct !== null && t.accuracy_pct !== undefined ? t.accuracy_pct : 0;
          const mStatus = t.mastery_status || t.status || "Insufficient Evidence";
          const rec = t.recommended_action || { type: "quiz", label: "Practice Quiz", document: grp.document || t.file || "" };
          const barColor =
            mStatus === "Strong"
              ? "#16a34a"
              : mStatus === "Needs Revision"
              ? "#dc2626"
              : mStatus === "Improving"
              ? "#2563eb"
              : "#94a3b8";
          const evidenceLabel = `${t.correct}/${t.total} correct`;
          const latestBadge = t.latest_score
            ? `<div style="font-size:11.5px;color:var(--text-muted);">Latest score: <strong>${esc(t.latest_score)}</strong> (${t.latest_accuracy_pct ?? pct}%)</div>`
            : "";
          return `
            <tr class="history-topic-row">
              <td>
                <strong>${esc(t.topic)}</strong>
                <div style="font-size:11.5px;color:var(--text-muted);">${esc(t.file || grp.document || "notes")} · p.${t.page || 1}</div>
              </td>
              <td>
                <div><strong>${esc(evidenceLabel)}</strong></div>
                <div style="font-size:11.5px;color:var(--text-muted);">${t.attempt_count || 1} quiz attempt(s)</div>
                ${latestBadge}
              </td>
              <td style="min-width:170px;">
                <div style="display:flex;justify-content:space-between;font-size:12px;">
                  <span>${pct}%</span>
                  <span style="color:var(--text-muted);">${t.mastery_score !== null && t.mastery_score !== undefined ? `Mastery ${t.mastery_score}%` : ""}</span>
                </div>
                <div class="progress-track" style="height:6px;margin:4px 0;"><div class="progress-fill" style="width:${pct}%;background:${barColor};"></div></div>
                <div style="font-size:11px;color:var(--text-muted);">${esc(t.evidence_note || "")}</div>
              </td>
              <td>${_formatTrendLabel(t.trend, t.trend_delta)}</td>
              <td>${statusBadgeHtml(mStatus)}</td>
              <td>
                <button class="btn btn-sm ${mStatus === "Needs Revision" ? "btn-primary" : ""}" onclick="openGapAction('${esc(rec.type)}', '${esc(t.topic)}', '${esc(rec.document || t.file || grp.document || "")}', '${esc(grp.subject_id || t.subject_id || "")}')">${esc(rec.label || "Review")}</button>
                <div style="font-size:11px;color:var(--text-muted);margin-top:3px;max-width:190px;">${esc(rec.reason || "")}</div>
              </td>
            </tr>`;
        })
        .join("");

    const historyGroups = Array.isArray(p.history_groups)
      ? p.history_groups.filter((grp) => Array.isArray(grp.topics) && grp.topics.length > 0)
      : [];

    const groupedHistoryHtml = historyGroups.length
      ? historyGroups
          .map(
            (grp) => `
          <div class="gap-group-card">
            <div class="gap-group-header">
              <div>
                <div style="font-weight:700;font-size:14.5px;color:var(--text-primary);">${esc(grp.subject_name || subjLabel)} · ${esc(grp.document || "Notes")}</div>
                <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">
                  ${grp.total_topics} attempted topic(s) · ${grp.questions_attempted || 0} question(s) answered (${grp.questions_correct || 0} correct)
                </div>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
                <span class="badge badge-strong" style="font-size:11px;">Strong: ${grp.strong_count || 0}</span>
                <span class="badge badge-improving" style="font-size:11px;">Improving: ${grp.improving_count || 0}</span>
                <span class="badge badge-weak" style="font-size:11px;">Needs Revision: ${grp.needs_revision_count || 0}</span>
                <span class="badge badge-neutral" style="font-size:11px;">Insufficient Evidence: ${grp.insufficient_evidence_count || 0}</span>
              </div>
            </div>
            <div class="table-scroll-wrap">
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Topic &amp; Page</th>
                    <th>History &amp; Latest</th>
                    <th>Progress &amp; Score</th>
                    <th>Trend</th>
                    <th>Mastery Status</th>
                    <th>Next Action</th>
                  </tr>
                </thead>
                <tbody>
                  ${renderHistoryGroupRows(grp.topics || [], grp)}
                </tbody>
              </table>
            </div>
          </div>`
          )
          .join("")
      : `<div id="topic-history-empty-state" class="empty-state">No learning history yet. Complete your first quiz to see your topic-wise performance here.</div>`;

    box.innerHTML = `
      ${noEvidenceNotice}
      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <div>
            <h2 class="card-title">Overall Learning Progress: ${p.has_sufficient_data ? `${overallPct}% Mastered (${strongList.length}/${totalTopics} Strong)` : "Not Assessed Yet"}</h2>
            <div style="font-size:12px;color:var(--text-muted);margin-top:2px;">
              Rule: ${esc(rules.formula || "40% Overall + 40% Recent + 20% Consistency")} · Requires ≥${rules.min_questions_for_evidence ?? 3} questions to diagnose, ≥${rules.min_questions_for_strong ?? 5} questions across ≥${rules.min_attempts_for_strong ?? 2} attempts for Strong mastery.
            </div>
          </div>
          <span class="badge badge-info">${gap.questions_attempted ?? 0} Question(s) Attempted</span>
        </div>

        <div class="stack-sm">
          <div style="display:flex;justify-content:space-between;font-size:12.5px;">
            <span><strong>Verified Mastery Progress</strong> (${strongList.length} of ${totalTopics} active topics Strong)</span>
            <span>${overallPct}%</span>
          </div>
          <div class="progress-track"><div class="progress-fill" style="width:${overallPct}%"></div></div>
          <div style="display:flex;justify-content:space-between;font-size:12.5px;">
            <span><strong>Assessed Coverage</strong> (${totalTopics - notAssessedList.length} of ${totalTopics} active topics have quiz history)</span>
            <span>${assessedPct}% · Overall Accuracy: ${p.has_sufficient_data && gap.overall_accuracy_pct !== null ? `${gap.overall_accuracy_pct}% (${gap.questions_correct}/${gap.questions_attempted})` : "No history"}</span>
          </div>
          <div class="progress-track"><div class="progress-fill" style="width:${assessedPct}%;opacity:0.7;"></div></div>
        </div>

        <div class="gap-summary-grid">
          ${renderSummaryCard({
            label: "Strong (Mastered)",
            count: strongList.length,
            meaning: expl.strong || `>= ${rules.min_questions_for_strong ?? 5} Qs across >= ${rules.min_attempts_for_strong ?? 2} attempts and >= 80% score.`,
            list: strongList,
            emptyText: "None confirmed yet",
            badgeClass: "badge-strong",
          })}
          ${renderSummaryCard({
            label: "Improving",
            count: improvingList.length,
            meaning: expl.improving || "Attempted with sufficient evidence and moderate or rising scores.",
            list: improvingList,
            emptyText: "None right now",
            badgeClass: "badge-improving",
          })}
          ${renderSummaryCard({
            label: "Needs Revision",
            count: needsRevList.length,
            meaning: expl.needs_revision || "Accuracy or recent trend below target; prioritize review.",
            list: needsRevList,
            emptyText: "No weak topics",
            badgeClass: "badge-weak",
          })}
          ${renderSummaryCard({
            label: "Insufficient Evidence",
            count: insuffList.length,
            meaning: expl.insufficient_evidence || `Attempted in quizzes, but needs >= ${rules.min_questions_for_strong ?? 5} Qs & >= ${rules.min_attempts_for_strong ?? 2} attempts to confirm mastery.`,
            list: insuffList,
            emptyText: "None waiting on more attempts",
            badgeClass: "badge-neutral",
          })}
          ${renderSummaryCard({
            label: "Not Assessed",
            count: notAssessedList.length,
            meaning: expl.not_assessed || "Active topics in this scope with 0 quiz attempts so far.",
            list: notAssessedList,
            emptyText: "All topics have quiz attempts",
            isUnassessed: true,
          })}
        </div>
      </div>

      <div id="topic-history-card" class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <h2 class="card-title">Topic-Wise Performance by Subject &amp; Document</h2>
          <span style="font-size:12px;color:var(--text-muted);">Recorded quiz history strictly grouped by student, subject &amp; source document (${historyGroups.length} group${historyGroups.length === 1 ? "" : "s"})</span>
        </div>
        <div id="topic-history-groups-stage" class="stack-md">
          ${groupedHistoryHtml}
        </div>
      </div>
    `;
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

/* --------------------------------------------------------------------------
   9. SYLLABUS-TO-READINESS ENGINE
   -------------------------------------------------------------------------- */

async function handleUploadSyllabus() {
  const fileInp = document.getElementById("syl-file-input");
  const pasteVal = document.getElementById("syl-paste-input").value.trim();
  const btn = document.getElementById("syl-upload-btn");

  btn.disabled = true;
  btn.textContent = "Extracting...";
  try {
    if (fileInp.files && fileInp.files.length) {
      const fd = new FormData();
      fd.append("subject", state.currentSubjectId);
      fd.append("file", fileInp.files[0]);
      await SynapseAPI.uploadSyllabus(fd);
      fileInp.value = "";
    } else if (pasteVal) {
      await SynapseAPI.uploadSyllabus({ subject: state.currentSubjectId, syllabus_text: pasteVal });
      document.getElementById("syl-paste-input").value = "";
    } else {
      showToast("Choose a syllabus PDF/TXT or paste syllabus text.");
      return;
    }
    showToast("Syllabus extracted and mapped to uploaded notes.");
    await populateTopicSuggestions();
    await loadSyllabusScreen();
  } catch (err) {
    showToast(err.message || "Syllabus extraction failed");
  } finally {
    btn.disabled = false;
    btn.textContent = "Extract Syllabus Structure";
  }
}

async function handleMapNotesToSyllabus() {
  try {
    const res = await SynapseAPI.mapNotesToSyllabus(state.currentSubjectId);
    showToast(`Mapped notes to ${res.mapping.mapped_topics}/${res.mapping.total_topics} syllabus topics.`);
    await loadSyllabusScreen();
  } catch (err) {
    showToast(err.message || "Mapping failed");
  }
}

async function loadSyllabusScreen() {
  const box = document.getElementById("syllabus-container");
  box.innerHTML = `<div class="card"><div class="skeleton" style="width:60%;"></div></div>`;
  try {
    const syl = await SynapseAPI.getSyllabus(state.currentSubjectId);
    state.syllabusData = syl;

    if (syl.has_official_syllabus && syl.modules.length) {
      const covBar = `
        <div class="alert alert-info">
          <div>
            <strong>Official Syllabus Loaded:</strong> ${syl.topics_total} topics across ${syl.modules.length} module(s) ·
            <strong>${syl.topics_with_notes}</strong> with notes · <strong>${syl.topics_missing_notes}</strong> missing supporting notes.
            <div style="font-size:12px;margin-top:2px;">Note: Uploading notes never marks a topic Strong — only quiz performance does.</div>
          </div>
        </div>
      `;

      const modsHtml = syl.modules
        .map(
          (m) => `
        <details class="card" open>
          <summary style="cursor:pointer;font-weight:700;font-size:15px;display:flex;justify-content:space-between;align-items:center;">
            <span>Module ${esc(m.module_number)}: ${esc(m.title)} (${m.topics.length} topics)</span>
          </summary>
          <div style="margin-top:10px;display:flex;justify-content:flex-end;">
            <button class="btn btn-sm" onclick="openSylTopicModal('', '${esc(m.id)}', '', '')">+ Add Topic</button>
          </div>
          <div class="stack-sm" style="margin-top:10px;">
            ${m.topics
              .map(
                (t) => `
              <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;padding:10px 12px;border:1px solid var(--border);border-radius:8px;">
                <div style="flex:1;min-width:220px;">
                  <strong>${esc(t.title)}</strong>
                  ${t.subtopics && t.subtopics.length ? `<div style="font-size:12px;color:var(--text-secondary);margin-top:2px;">Subtopics: ${esc(t.subtopics.join(", "))}</div>` : ""}
                  <div style="font-size:11.5px;color:var(--text-muted);margin-top:4px;">
                    ${t.has_notes ? `Mapped notes (${t.mapped_chunks_count} chunk match): ${(t.mapped_sources || []).map((s) => `${esc(s.file)} p.${s.page}`).join(", ")}` : "No supporting notes mapped yet — upload lecture notes for this module."}
                  </div>
                </div>
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
                  <span class="badge ${t.has_notes ? "badge-info" : "badge-weak"}">${t.has_notes ? "Has Notes" : "Missing Notes"}</span>
                  ${statusBadgeHtml(t.status || "Not assessed")}
                  <button class="btn btn-sm" onclick="openSylTopicModal('${esc(t.id)}', '${esc(m.id)}', '${esc(t.title)}', '${esc((t.subtopics || []).join(", "))}')">Edit</button>
                  <button class="btn btn-sm btn-danger" onclick="handleDeleteSylTopic('${esc(t.id)}')">Del</button>
                  <button class="btn btn-sm" onclick="openTopicInTutor('${esc(t.title)}')">Tutor</button>
                  <button class="btn btn-sm btn-secondary" onclick="launchTopicQuiz('${esc(t.title)}')">Quiz</button>
                </div>
              </div>`
              )
              .join("")}
          </div>
        </details>`
        )
        .join("");

      box.innerHTML = covBar + modsHtml;
      return;
    }

    // Fallback to extracted note headings if no official syllabus uploaded yet
    const res = await SynapseAPI.getSubjectOutline(state.currentSubjectId);
    const items = res.outline || [];
    const unrelWarn =
      res.has_unreliable_pages && res.unreliable_pages && res.unreliable_pages.length
        ? `<div class="alert alert-warning"><strong>Low-Confidence OCR Warning:</strong> ${res.unreliable_pages.length} page(s) (${res.unreliable_pages.slice(0, 6).map((u) => `${esc(u.file)} p.${u.page}`).join(", ")}) could not be extracted reliably and were excluded from topic extraction.</div>`
        : "";
    if (!items.length) {
      box.innerHTML = unrelWarn + `<div class="empty-state"><h3>${res.has_unreliable_pages ? "No reliable headings extracted" : "No syllabus uploaded yet"}</h3><div>${res.has_unreliable_pages ? "Upload clearer digital notes or paste your official syllabus above." : "Upload your official syllabus PDF/TXT or paste topics above to begin mapping notes and readiness."}</div></div>`;
      return;
    }
    const byFile = {};
    items.forEach((it) => {
      const f = it.file || "notes";
      if (!byFile[f]) byFile[f] = [];
      byFile[f].push(it);
    });
    box.innerHTML = unrelWarn + `<div class="alert alert-warning">Showing auto-extracted headings from uploaded notes. Upload your official university syllabus above for full Module → Topic mapping.</div>` + Object.entries(byFile)
      .map(
        ([fname, topics]) => `
      <details class="card" open>
        <summary style="cursor:pointer;font-weight:700;font-size:15px;">${esc(fname)} (${topics.length} headings)</summary>
        <div class="stack-sm" style="margin-top:12px;">
          ${topics
            .map(
              (t) => `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;padding:10px 12px;border:1px solid var(--border);border-radius:8px;">
              <div>
                <strong>${esc(t.title || t.topic)}</strong>
                ${t.certainty === "uncertain" ? `<span class="badge badge-warning" style="margin-left:6px;">Uncertain</span>` : `<span class="badge badge-info" style="margin-left:6px;">Confirmed</span>`}
                <div style="font-size:12px;color:var(--text-muted);">Page ${t.page || 1}${t.accuracy_pct !== null && t.accuracy_pct !== undefined ? ` · Accuracy ${t.accuracy_pct}%` : ""}</div>
              </div>
              <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
                ${statusBadgeHtml(t.status || "Not assessed")}
                <button class="btn btn-sm" onclick="openTopicInTutor('${esc(t.title || t.topic)}')">Ask Tutor</button>
                <button class="btn btn-sm btn-secondary" onclick="launchTopicQuiz('${esc(t.title || t.topic)}')">Generate Quiz</button>
              </div>
            </div>`
            )
            .join("")}
        </div>
      </details>`
      )
      .join("");
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

function openSylTopicModal(topicId, moduleId, title, subsCsv) {
  document.getElementById("syl-modal-title").textContent = topicId ? "Edit Syllabus Topic" : "Add Syllabus Topic";
  document.getElementById("syl-modal-topic-id").value = topicId;
  document.getElementById("syl-modal-module-id").value = moduleId;
  document.getElementById("syl-modal-title-input").value = title;
  document.getElementById("syl-modal-subs-input").value = subsCsv;
  document.getElementById("syl-topic-modal").classList.add("open");
}

function closeSylTopicModal() {
  document.getElementById("syl-topic-modal").classList.remove("open");
}

async function saveSylTopicModal() {
  const tid = document.getElementById("syl-modal-topic-id").value;
  const mid = document.getElementById("syl-modal-module-id").value;
  const title = document.getElementById("syl-modal-title-input").value.trim();
  const subtopics = document.getElementById("syl-modal-subs-input").value.split(",").map((s) => s.trim()).filter(Boolean);
  if (!title) {
    showToast("Topic title is required.");
    return;
  }
  try {
    if (tid) {
      await SynapseAPI.updateSyllabusTopic(tid, { subject: state.currentSubjectId, title, subtopics });
      showToast("Topic updated.");
    } else {
      await SynapseAPI.addSyllabusTopic({ subject: state.currentSubjectId, module_id: mid, title, subtopics });
      showToast("Topic added.");
    }
    closeSylTopicModal();
    await loadSyllabusScreen();
  } catch (err) {
    showToast(err.message || "Could not save topic");
  }
}

async function handleDeleteSylTopic(topicId) {
  if (!confirm("Remove this topic from the syllabus?")) return;
  try {
    await SynapseAPI.deleteSyllabusTopic(topicId, state.currentSubjectId);
    showToast("Topic removed.");
    await loadSyllabusScreen();
  } catch (err) {
    showToast(err.message || "Delete failed");
  }
}

/* --------------------------------------------------------------------------
   10. PREVIOUS QUESTION PAPER INTELLIGENCE
   -------------------------------------------------------------------------- */

async function handleUploadPaper() {
  const inp = document.getElementById("paper-file-input");
  const year = document.getElementById("paper-year-input").value.trim();
  const session = document.getElementById("paper-session-input").value.trim();
  const btn = document.getElementById("paper-upload-btn");
  if (!inp.files || !inp.files.length) {
    showToast("Select a question paper PDF or TXT first.");
    return;
  }
  const fd = new FormData();
  fd.append("subject", state.currentSubjectId);
  fd.append("exam_year", year);
  fd.append("session_label", session);
  fd.append("file", inp.files[0]);

  btn.disabled = true;
  btn.textContent = "Extracting...";
  try {
    const res = await SynapseAPI.uploadPaper(fd);
    inp.value = "";
    showToast(`Extracted ${res.paper.questions_count} questions (${res.manual_review_count} flagged for review).`);
    await loadPapersScreen();
  } catch (err) {
    showToast(err.message || "Paper upload failed");
  } finally {
    btn.disabled = false;
    btn.textContent = "Upload & Extract Questions";
  }
}

async function loadPapersScreen() {
  const box = document.getElementById("papers-intel-container");
  box.innerHTML = `<div class="card"><div class="skeleton" style="width:65%;"></div></div>`;
  try {
    const intel = await SynapseAPI.getPapers(state.currentSubjectId);
    state.papersData = intel;

    if (!intel.papers.length) {
      box.innerHTML = `<div class="empty-state"><h3>No previous question papers uploaded</h3><div>Upload past university question papers above to extract questions, track verified topic frequencies, and identify unpractised topics.</div></div>`;
      return;
    }

    const papersHtml = `
      <div class="card stack-sm">
        <h2 class="card-title">Uploaded Papers (${intel.papers.length})</h2>
        <div class="table-scroll-wrap"><table class="data-table">
          <thead><tr><th>Paper</th><th>Year / Session</th><th>Pages</th><th>Extracted Qs</th><th></th></tr></thead>
          <tbody>
            ${intel.papers
              .map(
                (p) => `
              <tr>
                <td><strong>${esc(p.filename)}</strong></td>
                <td>${esc(p.exam_year || "N/A")} ${esc(p.session_label || "")}</td>
                <td>${p.pages_total}</td>
                <td>${p.questions_count}</td>
                <td><button class="btn btn-sm btn-danger" onclick="handleDeletePaper('${esc(p.id)}')">Delete</button></td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table></div>
      </div>
    `;

    const freqHtml = `
      <div class="card stack-sm">
        <h2 class="card-title">Topic Appearance Frequency (From Uploaded Papers)</h2>
        ${
          intel.topic_frequencies.length
            ? `<div class="table-scroll-wrap"><table class="data-table">
                <thead><tr><th>Topic</th><th>Appearances</th><th>Supporting Years &amp; Papers</th><th>Practised?</th><th>Action</th></tr></thead>
                <tbody>
                  ${intel.topic_frequencies
                    .map(
                      (f) => `
                    <tr>
                      <td><strong>${esc(f.topic)}</strong><div style="font-size:11.5px;color:var(--text-muted);">${esc(f.module_name || "")}</div></td>
                      <td><strong>${f.question_count}</strong> across ${f.paper_count} paper(s)</td>
                      <td style="font-size:12px;">${esc((f.years || []).join(", ") || "Year N/A")} · ${esc((f.papers || []).join(", "))}</td>
                      <td>${f.practised ? `<span class="badge badge-strong">✓ Practised</span>` : `<span class="badge badge-weak">! Unpractised</span>`}</td>
                      <td><button class="btn btn-sm btn-secondary" onclick="handlePaperPractice('${esc(f.topic)}')">AI Practice Qs</button></td>
                    </tr>`
                    )
                    .join("")}
                </tbody>
              </table></div>`
            : `<div class="empty-state" style="padding:18px;">No categorized topics yet — review extracted questions below.</div>`
        }
      </div>
    `;

    const questionsHtml = `
      <div class="card stack-sm">
        <div class="card-header" style="margin-bottom:0;">
          <h2 class="card-title">Extracted Questions (${intel.questions.length} · ${intel.manual_review_count} needing review)</h2>
          <span class="badge badge-neutral">Source: Uploaded Papers</span>
        </div>
        <div class="stack-sm">
          ${intel.questions
            .map(
              (q) => `
            <div style="padding:10px 12px;border:1px solid var(--border);border-radius:8px;" class="stack-sm">
              <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <strong>${esc(q.question_text)}</strong>
                <span class="badge ${q.needs_manual_review ? "badge-weak" : "badge-info"}">${q.needs_manual_review ? "Needs Manual Review" : esc(q.topic_label)}</span>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px;color:var(--text-muted);">
                <span>Paper: <strong>${esc(q.paper_filename)}</strong> (${esc(q.exam_year || "Year N/A")}) · Page ${q.page_number}${q.marks ? ` · ${esc(q.marks)}` : ""} · Confidence ${Math.round((q.confidence || 0) * 100)}%</span>
                <div style="display:flex;gap:6px;align-items:center;">
                  <input id="pq-topic-${esc(q.id)}" class="input" style="width:170px;padding:4px 8px;font-size:12px;" list="outline-topic-suggestions" placeholder="Assign topic..." value="${q.needs_manual_review ? "" : esc(q.topic_label)}" />
                  <button class="btn btn-sm" onclick="handleAssignPaperTopic('${esc(q.id)}')">Save Topic</button>
                </div>
              </div>
            </div>`
            )
            .join("")}
        </div>
      </div>
    `;

    box.innerHTML = papersHtml + freqHtml + questionsHtml;
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

async function handleAssignPaperTopic(qId) {
  const val = document.getElementById(`pq-topic-${qId}`).value.trim();
  if (!val) {
    showToast("Enter a topic name first.");
    return;
  }
  try {
    await SynapseAPI.updatePaperQuestion(qId, { subject: state.currentSubjectId, topic_label: val });
    showToast("Question categorized.");
    await loadPapersScreen();
  } catch (err) {
    showToast(err.message || "Update failed");
  }
}

async function handleDeletePaper(paperId) {
  if (!confirm("Delete this question paper and its extracted questions?")) return;
  try {
    await SynapseAPI.deletePaper(paperId, state.currentSubjectId);
    showToast("Paper deleted.");
    await loadPapersScreen();
  } catch (err) {
    showToast(err.message || "Delete failed");
  }
}

async function handlePaperPractice(topic) {
  navigateTo("quiz");
  const stage = document.getElementById("quiz-stage");
  stage.innerHTML = `<div class="card"><div class="skeleton" style="width:65%;"></div></div>`;
  try {
    const res = await SynapseAPI.generatePaperPractice({ subject: state.currentSubjectId, topic, difficulty: "medium" });
    if (!res.quiz || !res.quiz.length) {
      stage.innerHTML = `<div class="alert alert-warning">${esc(res.message || "Topic not covered in uploaded notes yet.")}</div>`;
      return;
    }
    state.activeQuiz = res;
    openLoadedQuiz();
    showToast("AI-generated practice quiz grounded in your notes.");
  } catch (err) {
    stage.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  }
}

/* --------------------------------------------------------------------------
   11. EXAM ANSWER EVALUATOR
   -------------------------------------------------------------------------- */

async function loadEvaluatorScreen() {
  const histBox = document.getElementById("eval-history-container");
  try {
    const res = await SynapseAPI.getEvaluationHistory(state.currentSubjectId);
    const items = res.evaluations || [];
    histBox.innerHTML = items.length
      ? `<div class="card stack-sm">
          <h3 class="card-title">Recent Evaluations</h3>
          ${items
            .slice(0, 4)
            .map(
              (ev) => `
            <div style="padding:8px 10px;border:1px solid var(--border);border-radius:8px;font-size:12.5px;">
              <strong>${esc(ev.question_text.slice(0, 80))}</strong>
              <div style="color:var(--text-muted);">Indicative Score: ${ev.indicative_score}/${ev.max_score} · ${esc((ev.created_at || "").slice(0, 10))}</div>
            </div>`
            )
            .join("")}
        </div>`
      : "";
  } catch (_) {}
}

async function handleEvaluateAnswer() {
  const questionText = document.getElementById("eval-question-input").value.trim();
  const topicLabel = document.getElementById("eval-topic-input").value.trim();
  const maxMarks = Number(document.getElementById("eval-max-marks").value || 10);
  const studentAnswer = document.getElementById("eval-answer-input").value.trim();
  const referenceAnswer = document.getElementById("eval-ref-input").value.trim();
  const rubric = {
    conceptual_correctness: Number(document.getElementById("rubric-concept").value || 30),
    important_points: Number(document.getElementById("rubric-points").value || 25),
    explanation_quality: Number(document.getElementById("rubric-quality").value || 20),
    structure_presentation: Number(document.getElementById("rubric-structure").value || 15),
    missing_concepts: Number(document.getElementById("rubric-missing").value || 10),
  };

  if (!questionText || !studentAnswer) {
    showToast("Enter both the question and your written answer.");
    return;
  }

  const btn = document.getElementById("eval-submit-btn");
  const out = document.getElementById("eval-result-container");
  btn.disabled = true;
  btn.textContent = "Evaluating...";
  out.innerHTML = `<div class="card"><div class="skeleton" style="width:70%;"></div></div>`;

  try {
    const res = await SynapseAPI.evaluateAnswer({
      subject: state.currentSubjectId,
      question_text: questionText,
      student_answer: studentAnswer,
      reference_answer: referenceAnswer,
      topic_label: topicLabel,
      max_score: maxMarks,
      rubric,
    });

    const listHtml = (arr) =>
      arr && arr.length ? `<ul style="margin:4px 0;padding-left:18px;font-size:13px;">${arr.map((x) => `<li>${formatInlineMd(esc(x))}</li>`).join("")}</ul>` : `<div style="font-size:12.5px;color:var(--text-muted);">None noted.</div>`;

    out.innerHTML = `
      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <div>
            <h2 class="card-title">Indicative Score: ${res.indicative_score} / ${res.max_score}</h2>
            <div style="font-size:12px;color:var(--text-muted);">${esc(res.disclaimer)}</div>
          </div>
          <span class="badge badge-info">Rubric Checked</span>
        </div>
        <div><strong>Strengths</strong>${listHtml(res.strengths)}</div>
        <div><strong>Missing Points</strong>${listHtml(res.missing_points)}</div>
        <div><strong>Incorrect Statements</strong>${listHtml(res.incorrect_statements)}</div>
        <div><strong>Suggested Improvements</strong>${listHtml(res.suggested_improvements)}</div>
        ${res.sources && res.sources.length ? `<div style="font-size:12px;color:var(--text-muted);">Grounded in: ${res.sources.map((s) => `${esc(s.file)} p.${s.page}`).join(", ")}</div>` : ""}
      </div>
    `;
    await loadEvaluatorScreen();
  } catch (err) {
    out.innerHTML = `<div class="alert alert-danger">${esc(err.message)}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Evaluate Answer";
  }
}

function launchTopicQuiz(topic) {
  navigateTo("quiz");
  document.getElementById("quiz-topic-input").value = topic;
  handleStartTopicQuiz();
}

/* --------------------------------------------------------------------------
   12. PERSONAL LEARNING PROFILE
   -------------------------------------------------------------------------- */

function setProfileDirty(dirty) {
  state.profileDirty = Boolean(dirty);
}

function updateProfileBadges() {
  const pill = document.getElementById("topbar-profile-pill");
  const tutorHint = document.getElementById("tutor-profile-hint");
  const prof = state.profileData;
  if (state.profileExists && prof) {
    const edu = prof.education_level || "Profile";
    const compactEdu = edu === "Competitive Exam Preparation" ? "Comp. Exam" : edu;
    const shortLabel = `${edu} · ${prof.preferred_explanation_style || "Detailed"}`;
    if (pill) {
      pill.textContent = compactEdu;
      pill.title = `Learning Profile (${shortLabel}) — Click to view or edit`;
    }
    if (tutorHint) {
      tutorHint.textContent = `Profile: ${prof.preferred_explanation_style || "Detailed"}`;
      tutorHint.className = "badge badge-info";
      tutorHint.title = `Tailored to saved profile (${shortLabel}). Explicit prompt instructions always override.`;
    }
  } else {
    if (pill) {
      pill.textContent = "Learning Profile";
      pill.title = "Set up your Personal Learning Profile";
    }
    if (tutorHint) {
      tutorHint.textContent = "Profile: Set up";
      tutorHint.className = "badge badge-neutral";
      tutorHint.title = "Personalize your AI Tutor preferences";
    }
  }
}

async function refreshProfile() {
  try {
    const res = await SynapseAPI.getProfile();
    state.profileExists = Boolean(res.exists);
    state.profileData = res.profile || null;
    state.profileStudentId = res.student_id || "local-student";
    updateProfileBadges();
    return res;
  } catch (_) {
    return null;
  }
}

function addExamDateRow(label = "", dateVal = "", markDirty = true) {
  const listEl = document.getElementById("profile-exam-dates-list");
  if (!listEl) return;
  const row = document.createElement("div");
  row.className = "exam-date-row";
  row.innerHTML = `
    <input class="input profile-exam-label" type="text" maxlength="80" placeholder="Exam / Paper name (optional)" value="${esc(label)}" style="flex:1;min-width:160px;" />
    <input class="input profile-exam-date" type="date" value="${esc(dateVal)}" style="max-width:170px;" />
    <button class="btn btn-sm" type="button" aria-label="Remove exam date" onclick="removeExamDateRow(this)">✕</button>
  `;
  listEl.appendChild(row);
  if (markDirty) setProfileDirty(true);
}

function removeExamDateRow(btn) {
  const row = btn.closest(".exam-date-row");
  if (row) {
    row.remove();
    setProfileDirty(true);
  }
}

function collectExamDateRows() {
  const listEl = document.getElementById("profile-exam-dates-list");
  if (!listEl) return [];
  const rows = Array.from(listEl.querySelectorAll(".exam-date-row"));
  const out = [];
  for (const r of rows) {
    const lbl = (r.querySelector(".profile-exam-label")?.value || "").trim();
    const d = (r.querySelector(".profile-exam-date")?.value || "").trim();
    if (!lbl && !d) continue;
    out.push({ label: lbl || "Exam", date: d });
  }
  return out;
}

function renderProfileSubjectSuggestions() {
  const box = document.getElementById("profile-subject-suggestions");
  if (!box) return;
  const subs = (state.subjects || []).map((s) => s.name).filter(Boolean);
  if (!subs.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = subs
    .slice(0, 8)
    .map((name) => `<button class="chip" type="button" onclick="toggleProfileSubjectChip('${esc(name).replace(/'/g, "\\'")}')">+ ${esc(name)}</button>`)
    .join("");
}

function toggleProfileSubjectChip(name) {
  const input = document.getElementById("profile-subjects-interest");
  if (!input) return;
  const parts = input.value
    .split(/[,;\n]+/)
    .map((p) => p.trim())
    .filter(Boolean);
  const existsIdx = parts.findIndex((p) => p.toLowerCase() === name.toLowerCase());
  if (existsIdx >= 0) {
    parts.splice(existsIdx, 1);
  } else {
    parts.push(name);
  }
  input.value = parts.join(", ");
  setProfileDirty(true);
}

function renderProfileSummary() {
  const summaryBox = document.getElementById("profile-summary-card");
  const statusBadge = document.getElementById("profile-status-badge");
  const studentBadge = document.getElementById("profile-student-badge");
  const updatedLabel = document.getElementById("profile-updated-label");
  if (studentBadge) studentBadge.textContent = state.profileStudentId || "local-student";

  const prof = state.profileData;
  if (!state.profileExists || !prof) {
    if (statusBadge) {
      statusBadge.textContent = "Not set up yet";
      statusBadge.className = "badge badge-neutral";
    }
    if (updatedLabel) updatedLabel.textContent = "";
    if (summaryBox) {
      summaryBox.innerHTML = `
        <div class="empty-state" style="padding: 20px;">
          <h3>No learning profile saved yet</h3>
          <div>Fill in your education level and preferred explanation style on the left to personalize your AI Tutor.</div>
        </div>
      `;
    }
    return;
  }

  if (statusBadge) {
    statusBadge.textContent = "Saved";
    statusBadge.className = "badge badge-success";
  }
  if (updatedLabel && prof.updated_at) {
    try {
      updatedLabel.textContent = `Last saved: ${new Date(prof.updated_at).toLocaleString()}`;
    } catch (_) {
      updatedLabel.textContent = `Last saved: ${prof.updated_at}`;
    }
  }

  // Only show optional details when supplied, keeping required core values clear
  const rows = [
    `<div class="profile-summary-row"><span class="profile-summary-label">Education Level</span><span class="profile-summary-val"><strong>${esc(prof.education_level || "Other")}</strong></span></div>`,
    `<div class="profile-summary-row"><span class="profile-summary-label">Preferred Style</span><span class="profile-summary-val"><span class="badge badge-info">${esc(prof.preferred_explanation_style || "Detailed")}</span></span></div>`,
  ];

  if (prof.course_or_class && String(prof.course_or_class).trim()) {
    rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Course / Class</span><span class="profile-summary-val">${esc(prof.course_or_class)}</span></div>`);
  }
  if (Array.isArray(prof.subjects_of_interest) && prof.subjects_of_interest.length) {
    const chips = prof.subjects_of_interest.map((s) => `<span class="badge badge-neutral">${esc(s)}</span>`).join(" ");
    rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Subjects of Interest</span><span class="profile-summary-val" style="display:flex;gap:4px;flex-wrap:wrap;justify-content:flex-end;">${chips}</span></div>`);
  }
  if (prof.learning_goal && String(prof.learning_goal).trim()) {
    rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Learning Goal</span><span class="profile-summary-val">${esc(prof.learning_goal)}</span></div>`);
  }
  if (Array.isArray(prof.upcoming_exam_dates) && prof.upcoming_exam_dates.length) {
    const exStr = prof.upcoming_exam_dates.map((e) => `${esc(e.label)} (${esc(e.date)})`).join(", ");
    rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Upcoming Exam Dates</span><span class="profile-summary-val">${exStr}</span></div>`);
  }
  if (prof.daily_study_hours != null) {
    rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Daily Study Time</span><span class="profile-summary-val">${esc(prof.daily_study_hours)} hrs/day</span></div>`);
  }
  const tzDisplay = (prof.timezone && String(prof.timezone).trim()) ? prof.timezone : "UTC (Default)";
  rows.push(`<div class="profile-summary-row"><span class="profile-summary-label">Study Timezone</span><span class="profile-summary-val">${esc(tzDisplay)}</span></div>`);

  if (summaryBox) {
    summaryBox.innerHTML = `<div class="profile-summary-list">${rows.join("")}</div>`;
  }
}

function _ensureTimezoneOption(tzEl, tzVal) {
  if (!tzEl || !tzVal) return;
  const exists = Array.from(tzEl.options).some((o) => o.value === tzVal);
  if (!exists) {
    const opt = document.createElement("option");
    opt.value = tzVal;
    opt.textContent = tzVal;
    tzEl.appendChild(opt);
  }
}

function detectBrowserTimezoneForProfile() {
  try {
    const detected = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const tzEl = document.getElementById("profile-timezone");
    if (!detected || !tzEl) {
      showToast("Could not detect browser timezone; keeping default.", "info");
      return;
    }
    _ensureTimezoneOption(tzEl, detected);
    tzEl.value = detected;
    setProfileDirty(true);
    showToast(`Selected browser timezone: ${detected}. Click Save to apply.`, "info");
  } catch {
    showToast("Browser timezone detection unavailable.", "info");
  }
}

function populateProfileForm(prof, exists) {
  const errBanner = document.getElementById("profile-error-banner");
  if (errBanner) {
    errBanner.hidden = true;
    errBanner.textContent = "";
  }
  const eduEl = document.getElementById("profile-education-level");
  const courseEl = document.getElementById("profile-course-class");
  const subsEl = document.getElementById("profile-subjects-interest");
  const goalEl = document.getElementById("profile-learning-goal");
  const styleEl = document.getElementById("profile-explanation-style");
  const hrsEl = document.getElementById("profile-daily-hours");
  const tzEl = document.getElementById("profile-timezone");
  const examsBox = document.getElementById("profile-exam-dates-list");
  const saveBtn = document.getElementById("profile-save-btn");

  const p = prof || {};
  if (eduEl) eduEl.value = exists ? (p.education_level || "") : "";
  if (courseEl) courseEl.value = p.course_or_class || "";
  if (subsEl) subsEl.value = Array.isArray(p.subjects_of_interest) ? p.subjects_of_interest.join(", ") : "";
  if (goalEl) goalEl.value = p.learning_goal || "";
  if (styleEl) styleEl.value = p.preferred_explanation_style || "Detailed";
  if (hrsEl) hrsEl.value = p.daily_study_hours != null ? String(p.daily_study_hours) : "";
  if (tzEl) {
    const tzVal = String(p.timezone || "").trim();
    if (tzVal) _ensureTimezoneOption(tzEl, tzVal);
    tzEl.value = tzVal;
  }
  if (saveBtn) saveBtn.textContent = exists ? "Update Learning Profile" : "Save Learning Profile";

  if (examsBox) {
    examsBox.innerHTML = "";
    const list = Array.isArray(p.upcoming_exam_dates) ? p.upcoming_exam_dates : [];
    for (const item of list) {
      addExamDateRow(item.label || "Exam", item.date || "", false);
    }
  }
  renderProfileSubjectSuggestions();
  renderProfileSummary();
  setProfileDirty(false);
}

async function loadProfileScreen() {
  const res = await refreshProfile();
  if (res && res.profile) {
    populateProfileForm(res.profile, Boolean(res.exists));
  } else {
    populateProfileForm(state.profileData, state.profileExists);
  }
}

async function handleSaveProfile() {
  const errBanner = document.getElementById("profile-error-banner");
  const saveBtn = document.getElementById("profile-save-btn");
  if (errBanner) {
    errBanner.hidden = true;
    errBanner.textContent = "";
  }

  const education_level = (document.getElementById("profile-education-level")?.value || "").trim();
  const course_or_class = (document.getElementById("profile-course-class")?.value || "").trim();
  const subjects_of_interest = (document.getElementById("profile-subjects-interest")?.value || "")
    .split(/[,;\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const learning_goal = (document.getElementById("profile-learning-goal")?.value || "").trim();
  const preferred_explanation_style = (document.getElementById("profile-explanation-style")?.value || "Detailed").trim();
  const upcoming_exam_dates = collectExamDateRows();
  const rawHours = (document.getElementById("profile-daily-hours")?.value || "").trim();
  const daily_study_hours = rawHours === "" ? null : Number(rawHours);
  const timezone = (document.getElementById("profile-timezone")?.value || "").trim();

  if (!education_level) {
    if (errBanner) {
      errBanner.textContent = "Please select your Education Level before saving.";
      errBanner.hidden = false;
    }
    return;
  }

  for (const ex of upcoming_exam_dates) {
    if (!ex.date) {
      if (errBanner) {
        errBanner.textContent = "Please pick a date for each exam entry or remove blank exam rows.";
        errBanner.hidden = false;
      }
      return;
    }
  }

  if (saveBtn) {
    saveBtn.disabled = true;
    saveBtn.textContent = "Saving...";
  }
  try {
    const payload = {
      education_level,
      course_or_class,
      subjects_of_interest,
      learning_goal,
      upcoming_exam_dates,
      preferred_explanation_style,
      daily_study_hours,
      timezone,
    };
    const res = state.profileExists
      ? await SynapseAPI.updateProfile(payload)
      : await SynapseAPI.saveProfile(payload);
    state.profileExists = true;
    state.profileData = res.profile;
    state.profileStudentId = res.student_id || state.profileStudentId;
    populateProfileForm(state.profileData, true);
    updateProfileBadges();
    refreshStreakSummary();
    showToast(
      res.plan_adaptation_recommended
        ? "Profile updated! Open Study Planner to adapt your future schedule."
        : (res.created ? "Learning profile saved!" : "Learning profile updated!")
    );
  } catch (err) {
    if (errBanner) {
      errBanner.textContent = err.message || "Could not save learning profile.";
      errBanner.hidden = false;
    }
    if (saveBtn) {
      saveBtn.textContent = state.profileExists ? "Update Learning Profile" : "Save Learning Profile";
    }
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

/* --------------------------------------------------------------------------
   Boot + PWA Service Worker Registration
   -------------------------------------------------------------------------- */

document.addEventListener("DOMContentLoaded", async () => {
  applyTheme(localStorage.getItem("synapse_theme") || "light");
  initUploadDropzone();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker
      .register("/sw.js", { updateViaCache: "none" })
      .then((reg) => reg.update().catch(() => {}))
      .catch(() => {});
  }

  document.getElementById("subject-selector").addEventListener("change", (e) => {
    onSubjectChanged(e.target.value);
  });

  document.getElementById("global-topic-search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const q = e.target.value.trim();
      if (q) openTopicInTutor(q);
    }
  });

  const profileForm = document.getElementById("learning-profile-form");
  if (profileForm) {
    profileForm.addEventListener("input", () => setProfileDirty(true));
    profileForm.addEventListener("change", () => setProfileDirty(true));
  }

  SynapseAPI.setAuthHandler(() => {
    SynapseAPI.setCsrfToken("");
    state.authUser = null;
    resetClientUserState();
    renderAuthUiState();
    openAuthGate("Session expired or sign-in required. Please sign in to continue.");
  });

  await initializeAuthenticatedWorkspace();
});

function resetClientUserState() {
  clearInterval(state.quizTimerInterval);
  if (state.pomodoroTickTimer) {
    clearTimeout(state.pomodoroTickTimer);
    clearInterval(state.pomodoroTickTimer);
    state.pomodoroTickTimer = null;
  }
  state.subjects = [];
  state.currentSubjectId = "";
  state.tutorMessages = [];
  state.tutorConversations = [];
  state.tutorLoadedSubject = null;
  state.tutorDocument = "";
  state.tutorFiles = [];
  state.draftPlan = null;
  state.activePlan = null;
  state.plannerDocument = "";
  state.plannerFiles = [];
  state.activeQuiz = null;
  state.quizSubjectId = "";
  state.quizDocument = "";
  state.quizFiles = [];
  state.quizSelectedAnswers = {};
  state.lastQuizAttemptResult = null;
  state.flashcardsData = { cards: [], total: 0, due_count: 0, mastered_count: 0, decks: [], active_deck: null };
  state.fcSubjectId = "";
  state.fcDocument = "";
  state.fcDeckId = "";
  state.fcFiles = [];
  state.fcRequestSeq = (state.fcRequestSeq || 0) + 1;
  state.fcSkipSavedRestore = false;
  window._tutorGeneratedQuizzes = {};
  window._tutorGeneratedFlashcardTargets = {};
  state.analyticsSubjectId = "";
  state.analyticsDocument = null;
  state.analyticsFiles = [];
  state.progressData = null;
  state.syllabusData = null;
  state.papersData = null;
  state.profileData = null;
  state.profileExists = false;
  state.pomodoroState = null;
  state.streakData = null;
  state.weeklyReportData = null;
  state.memoryGame = null;
  state.memoryGameOpen = false;
  state.pendingFiles = [];
  localStorage.removeItem("synapse_subject_id");
  localStorage.removeItem("synapse_fc_selection");
  _showFlashcardsError("");
  const fcTopicInp = document.getElementById("fc-topic-input");
  if (fcTopicInp) fcTopicInp.value = "";
  const fcDeckBar = document.getElementById("fc-saved-decks-bar");
  if (fcDeckBar) fcDeckBar.hidden = true;
  const fcStage = document.getElementById("fc-deck-stage");
  if (fcStage) fcStage.innerHTML = "";
  const tMsgs = document.getElementById("tutor-messages");
  if (tMsgs) tMsgs.innerHTML = "";
  const gQuiz = document.getElementById("quiz-stage");
  if (gQuiz) gQuiz.innerHTML = "";
  const gAnal = document.getElementById("analytics-container");
  if (gAnal) gAnal.innerHTML = "";
  const gHist = document.getElementById("topic-history-groups-stage");
  if (gHist) gHist.innerHTML = "";
  const upFb = document.getElementById("upload-feedback");
  if (upFb) upFb.innerHTML = "";
  const upBox = document.getElementById("upload-progress-box");
  if (upBox) upBox.hidden = true;
  const selFiles = document.getElementById("selected-files-list");
  if (selFiles) selFiles.innerHTML = "";
  const fileInp = document.getElementById("file-input");
  if (fileInp) fileInp.value = "";
  const planDraft = document.getElementById("plan-draft-container");
  if (planDraft) {
    planDraft.innerHTML = "";
    planDraft.hidden = true;
  }
  const planActive = document.getElementById("plan-active-container");
  if (planActive) planActive.innerHTML = "";
  const planHist = document.getElementById("plan-history-container");
  if (planHist) planHist.innerHTML = "";
  ["auth-login-identifier", "auth-login-password", "auth-reg-name", "auth-reg-email", "auth-reg-username", "auth-reg-password"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.value = "";
  });
  ["subject-selector", "analytics-subject-select", "analytics-document-select", "tutor-conversation-select", "tutor-document-select", "quiz-document-select", "fc-document-select", "fc-deck-select", "plan-document-select"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = "";
  });
  const bcSub = document.getElementById("breadcrumb-subject");
  if (bcSub) bcSub.textContent = "Workspace";
  const pill = document.getElementById("topbar-chunks-pill");
  if (pill) {
    pill.textContent = "0 chunks";
    pill.className = "badge badge-neutral";
  }
  const scopeSum = document.getElementById("analytics-scope-summary");
  if (scopeSum) scopeSum.textContent = "";
  const dueB = document.getElementById("nav-due-badge");
  if (dueB) dueB.hidden = true;
}

function renderAuthUiState() {
  const logoutTop = document.getElementById("topbar-logout-btn");
  const badge = document.getElementById("settings-auth-badge");
  const info = document.getElementById("settings-account-info");
  const pwForm = document.getElementById("settings-change-pw-form");

  if (state.authUser) {
    if (logoutTop) logoutTop.hidden = false;
    if (badge) {
      badge.textContent = "Signed In";
      badge.className = "badge badge-strong";
    }
    if (info) {
      const ident = state.authUser.email || state.authUser.username || state.authUser.id;
      info.innerHTML = `Signed in as <strong>${esc(state.authUser.name)}</strong> (<span class="mono">${esc(ident)}</span>). All study data is protected by server-side session &amp; CSRF authentication.`;
    }
    if (pwForm) pwForm.hidden = false;
  } else if (state.allowDevBypass) {
    if (logoutTop) logoutTop.hidden = true;
    if (badge) {
      badge.textContent = "Local Dev Mode";
      badge.className = "badge badge-neutral";
    }
    if (info) {
      info.innerHTML = `Running in local development mode as <span class="mono">${esc(state.profileStudentId || "local-student")}</span>.`;
    }
    if (pwForm) pwForm.hidden = true;
  } else {
    if (logoutTop) logoutTop.hidden = true;
    if (badge) {
      badge.textContent = "Not Signed In";
      badge.className = "badge badge-neutral";
    }
    if (info) info.textContent = "Sign in or create an account to protect and isolate your study workspace.";
    if (pwForm) pwForm.hidden = true;
  }
}

function switchAuthTab(tab) {
  const isReg = tab === "register";
  const loginBtn = document.getElementById("auth-tab-login");
  const regBtn = document.getElementById("auth-tab-register");
  const loginForm = document.getElementById("auth-login-form");
  const regForm = document.getElementById("auth-register-form");
  const errBox = document.getElementById("auth-error-banner");
  if (loginBtn) loginBtn.classList.toggle("active", !isReg);
  if (regBtn) regBtn.classList.toggle("active", isReg);
  if (loginForm) loginForm.hidden = isReg;
  if (regForm) regForm.hidden = !isReg;
  if (errBox) {
    errBox.hidden = true;
    errBox.textContent = "";
  }
}

function openAuthGate(errorMsg = "") {
  document.body.classList.add("auth-locked");
  const modal = document.getElementById("auth-gate-modal");
  const errBox = document.getElementById("auth-error-banner");
  if (!modal) return;
  modal.hidden = false;
  if (errBox) {
    if (errorMsg) {
      errBox.textContent = errorMsg;
      errBox.hidden = false;
    } else {
      errBox.hidden = true;
      errBox.textContent = "";
    }
  }
}

function closeAuthGate() {
  document.body.classList.remove("auth-locked");
  const modal = document.getElementById("auth-gate-modal");
  if (modal) modal.hidden = true;
}

async function _loadPostAuthWorkspace() {
  closeAuthGate();
  renderAuthUiState();
  await Promise.all([refreshSubjects(), refreshProfile(), initPomodoroSync()]);
  await populateTopicSuggestions();
  navigateTo("dashboard");
}

async function initializeAuthenticatedWorkspace() {
  try {
    const me = await SynapseAPI.getAuthMe();
    state.authRequired = Boolean(me.auth_required);
    state.allowDevBypass = Boolean(me.allow_dev_bypass);
    SynapseAPI.setCsrfToken(me.csrf_token || "");
    if (me.authenticated && me.student) {
      state.authUser = me.student;
      state.profileStudentId = me.student.id;
      await _loadPostAuthWorkspace();
      return;
    }
    state.authUser = null;
    if (!me.auth_required && me.allow_dev_bypass) {
      state.profileStudentId = (me.student && me.student.id) || "local-student";
      await _loadPostAuthWorkspace();
      return;
    }
    renderAuthUiState();
    openAuthGate("");
  } catch (err) {
    renderAuthUiState();
    openAuthGate(err.message || "Could not verify session. Please sign in.");
  }
}

async function handleAuthLogin() {
  const errBox = document.getElementById("auth-error-banner");
  const btn = document.getElementById("auth-login-submit");
  const identifier = (document.getElementById("auth-login-identifier")?.value || "").trim();
  const password = document.getElementById("auth-login-password")?.value || "";
  if (errBox) errBox.hidden = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Signing in...";
  }
  try {
    const res = await SynapseAPI.login({ identifier, password });
    SynapseAPI.setCsrfToken(res.csrf_token || "");
    state.authUser = res.student;
    state.profileStudentId = res.student.id;
    resetClientUserState();
    if (document.getElementById("auth-login-password")) document.getElementById("auth-login-password").value = "";
    await _loadPostAuthWorkspace();
    showToast(`Welcome back, ${res.student.name}!`);
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message || "Sign in failed.";
      errBox.hidden = false;
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Sign In";
    }
  }
}

async function handleAuthRegister() {
  const errBox = document.getElementById("auth-error-banner");
  const btn = document.getElementById("auth-register-submit");
  const name = (document.getElementById("auth-reg-name")?.value || "").trim();
  const email = (document.getElementById("auth-reg-email")?.value || "").trim();
  const username = (document.getElementById("auth-reg-username")?.value || "").trim();
  const password = document.getElementById("auth-reg-password")?.value || "";
  if (errBox) errBox.hidden = true;
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Creating account...";
  }
  try {
    const res = await SynapseAPI.register({ name, email, username, password });
    SynapseAPI.setCsrfToken(res.csrf_token || "");
    state.authUser = res.student;
    state.profileStudentId = res.student.id;
    resetClientUserState();
    if (document.getElementById("auth-reg-password")) document.getElementById("auth-reg-password").value = "";
    await _loadPostAuthWorkspace();
    showToast(`Account created! Welcome, ${res.student.name}.`);
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message || "Registration failed.";
      errBox.hidden = false;
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Create Account";
    }
  }
}

async function handleAuthLogout() {
  try {
    await SynapseAPI.logout();
  } catch (_) {}
  SynapseAPI.setCsrfToken("");
  state.authUser = null;
  resetClientUserState();
  renderAuthUiState();
  openAuthGate("");
  showToast("Signed out.");
}

async function handleChangePassword() {
  const cur = document.getElementById("settings-cur-password")?.value || "";
  const nw = document.getElementById("settings-new-password")?.value || "";
  const fb = document.getElementById("settings-pw-feedback");
  if (fb) fb.hidden = true;
  try {
    await SynapseAPI.changePassword({ current_password: cur, new_password: nw });
    if (document.getElementById("settings-cur-password")) document.getElementById("settings-cur-password").value = "";
    if (document.getElementById("settings-new-password")) document.getElementById("settings-new-password").value = "";
    if (fb) {
      fb.textContent = "Password updated and other active sessions signed out.";
      fb.style.color = "var(--success, #16a34a)";
      fb.hidden = false;
    }
    showToast("Password updated.");
  } catch (err) {
    if (fb) {
      fb.textContent = err.message || "Could not update password.";
      fb.style.color = "var(--danger, #dc2626)";
      fb.hidden = false;
    }
  }
}

/* --------------------------------------------------------------------------
   Phase 6A: Pomodoro Focus Timer Controller (Timestamp-Synced)
   -------------------------------------------------------------------------- */

const POMODORO_BASE_DOC_TITLE = "SYNAPSE AI — Personal Exam-Preparation Intelligence";
let _pomodoroSyncListenersBound = false;

function _pomodoroCacheKey() {
  return "synapse_pomodoro_v1_" + (state.profileStudentId || "local-student");
}

function _formatMmSs(totalSeconds) {
  const sec = Math.max(0, Math.floor(Number(totalSeconds) || 0));
  const mm = Math.floor(sec / 60);
  const ss = sec % 60;
  return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
}

function _modeLabel(mode) {
  if (mode === "short_break") return "Short Break";
  if (mode === "long_break") return "Long Break";
  return "Focus";
}

function _getPomodoroPrefs() {
  return (
    (state.pomodoroState && state.pomodoroState.preferences) || {
      focus_minutes: 25,
      short_break_minutes: 5,
      long_break_minutes: 15,
    }
  );
}

function _getPomodoroDurationSecondsForMode(mode) {
  const prefs = _getPomodoroPrefs();
  if (mode === "short_break") return (Number(prefs.short_break_minutes) || 5) * 60;
  if (mode === "long_break") return (Number(prefs.long_break_minutes) || 15) * 60;
  return (Number(prefs.focus_minutes) || 25) * 60;
}

function _getPomodoroLiveRemainingSec(sess) {
  if (!sess) return _getPomodoroDurationSecondsForMode(state.pomodoroSelectedMode || "focus");
  const planned = Math.max(1, Number(sess.planned_duration_seconds) || 1500);
  if (sess.status === "paused") {
    return Math.max(0, Math.min(planned, Number(sess.remaining_seconds) || 0));
  }
  if (sess.status === "running" && sess.expected_end_timestamp) {
    const endMs = Date.parse(sess.expected_end_timestamp);
    if (!Number.isNaN(endMs)) {
      const serverNowApprox = Date.now() + (state.pomodoroClockOffsetMs || 0);
      const diffSec = (endMs - serverNowApprox) / 1000;
      return diffSec > 0 ? Math.max(0, Math.min(planned, Math.ceil(diffSec))) : 0;
    }
  }
  return Math.max(0, Number(sess.remaining_seconds) || 0);
}

function _savePomodoroLocalMirror(pState) {
  try {
    localStorage.setItem(
      _pomodoroCacheKey(),
      JSON.stringify({
        active_session: (pState && pState.active_session) || null,
        selected_mode: state.pomodoroSelectedMode,
        updated_at_ms: Date.now(),
      })
    );
  } catch {
    // Ignore storage quota issues safely
  }
}

function _applyPomodoroStatePayload(pState) {
  if (!pState) return;
  state.pomodoroState = pState;
  if (pState.server_now) {
    const srvMs = Date.parse(pState.server_now);
    if (!Number.isNaN(srvMs)) {
      state.pomodoroClockOffsetMs = srvMs - Date.now();
    }
  }
  if (pState.active_session) {
    state.pomodoroSelectedMode = pState.active_session.session_type || "focus";
    state.pomodoroLastCompletedSession = null;
  } else if (
    !state.pomodoroLastCompletedSession &&
    pState.cycle &&
    pState.cycle.next_suggested_mode &&
    !["focus", "short_break", "long_break"].includes(state.pomodoroSelectedMode)
  ) {
    state.pomodoroSelectedMode = pState.cycle.next_suggested_mode;
  }
  _savePomodoroLocalMirror(pState);
}

function _playPomodoroGentleChime() {
  if (!state.pomodoroChimeEnabled) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(523.25, ctx.currentTime);
    osc.frequency.setValueAtTime(659.25, ctx.currentTime + 0.16);
    gain.gain.setValueAtTime(0.06, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.48);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.5);
  } catch {
    // Web Audio not permitted or unavailable
  }
}

function _stopPomodoroTickLoop() {
  if (state.pomodoroTickTimer) {
    clearInterval(state.pomodoroTickTimer);
    state.pomodoroTickTimer = null;
  }
}

function _ensurePomodoroTickLoop() {
  _stopPomodoroTickLoop();
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active || active.status !== "running") return;
  state.pomodoroTickTimer = setInterval(() => {
    _onPomodoroTick();
  }, 250);
}

function _onPomodoroTick() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active || active.status !== "running") {
    _stopPomodoroTickLoop();
    _updatePomodoroNavBadge();
    return;
  }
  const rem = _getPomodoroLiveRemainingSec(active);
  _renderPomodoroCountdownOnly(active, rem);
  _updatePomodoroNavBadge();
  if (rem <= 0) {
    completePomodoroSessionIfDue(active);
  }
}

function _updatePomodoroNavBadge() {
  const badge = document.getElementById("nav-timer-badge");
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (active && (active.status === "running" || active.status === "paused")) {
    const rem = _getPomodoroLiveRemainingSec(active);
    const label = _formatMmSs(rem);
    if (badge) {
      badge.textContent = label;
      badge.hidden = false;
    }
    document.title = active.status === "running" ? `[${label}] SYNAPSE AI` : `[Paused ${label}] SYNAPSE AI`;
  } else {
    if (badge) {
      badge.textContent = "";
      badge.hidden = true;
    }
    document.title = POMODORO_BASE_DOC_TITLE;
  }
}

async function initPomodoroSync() {
  if (!_pomodoroSyncListenersBound) {
    _pomodoroSyncListenersBound = true;
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        const active = state.pomodoroState && state.pomodoroState.active_session;
        if (active && active.status === "running") {
          _onPomodoroTick();
        }
        syncPomodoroState();
      }
    });
    window.addEventListener("focus", () => {
      const active = state.pomodoroState && state.pomodoroState.active_session;
      if (active && active.status === "running") {
        _onPomodoroTick();
      }
    });
  }
  await syncPomodoroState();
}

async function syncPomodoroState() {
  try {
    const pState = await SynapseAPI.getPomodoroState();
    _applyPomodoroStatePayload(pState);
    const active = pState.active_session;
    if (active && active.status === "running" && _getPomodoroLiveRemainingSec(active) <= 0) {
      await completePomodoroSessionIfDue(active);
      return;
    }
    _ensurePomodoroTickLoop();
    _updatePomodoroNavBadge();
    if (state.currentScreen === "pomodoro") {
      renderPomodoroScreen();
    }
  } catch {
    // Non-fatal background sync error
  }
}

async function loadPomodoroScreen() {
  await Promise.all([syncPomodoroState(), _populatePomodoroTaskDropdown()]);
  renderPomodoroScreen();
}

function _cleanPomodoroTopicTitle(rawTitle) {
  let t = String(rawTitle || "").replace(/\s+/g, " ").trim();
  if (!t) return "";
  const mUnit = t.match(/^(?:module|unit|chapter|part)\s*[-–:#]?\s*(?:[0-9]+|[IVXLC]+)\s*[-–:.)]\s*(.+)$/i);
  if (mUnit && mUnit[1] && mUnit[1].trim().length >= 3) {
    t = mUnit[1].trim();
  }
  for (let i = 0; i < 2; i++) {
    const mNum = t.match(/^(?:\d{1,2}(?:\.\d{1,2}){0,2}|[ivx]{1,4})[.)]\s+(.+)$/i);
    if (!mNum || !mNum[1]) break;
    const cand = mNum[1].trim();
    if (cand.length >= 3) t = cand;
    else break;
  }
  return t;
}

function _formatPomodoroTaskDisplayLabel(taskObj) {
  if (!taskObj) return "";
  const cleanTopic = _cleanPomodoroTopicTitle(taskObj.topic || "Study Task") || "Study Task";
  const subPart = taskObj.subject_name ? `${taskObj.subject_name} — ` : "";
  return `${subPart}${cleanTopic}`;
}

async function _populatePomodoroTaskDropdown() {
  const select = document.getElementById("pomo-task-select");
  if (!select) return;
  let tasks = [];
  if (state.activePlan && Array.isArray(state.activePlan.tasks)) {
    tasks = tasks.concat(state.activePlan.tasks);
  }
  try {
    const subPlan = await SynapseAPI.getActivePlan(state.currentSubjectId || "");
    const fetchedTasks =
      subPlan && subPlan.plan && Array.isArray(subPlan.plan.tasks)
        ? subPlan.plan.tasks
        : subPlan && Array.isArray(subPlan.tasks)
          ? subPlan.tasks
          : [];
    if (fetchedTasks.length) {
      const seenIds = new Set(tasks.map((t) => Number(t.id)));
      for (const t of fetchedTasks) {
        if (!seenIds.has(Number(t.id))) tasks.push(t);
      }
    }
  } catch {
    // No active plan for subject is fine
  }

  const active = state.pomodoroState && state.pomodoroState.active_session;
  const activeTaskId = active && active.linked_task_id ? String(active.linked_task_id) : "";
  const chosenId = activeTaskId || String(state.pomodoroSelectedTaskId || "");

  const incomplete = tasks.filter((t) => t.status !== "completed" || String(t.id) === chosenId);
  const options = [`<option value="">No linked task (general focus)</option>`];
  const added = new Set();
  for (const t of incomplete) {
    const idStr = String(t.id);
    if (added.has(idStr)) continue;
    added.add(idStr);
    const baseLabel = _formatPomodoroTaskDisplayLabel(t);
    const schedDate = t.scheduled_date || t.planned_date || "";
    const actLbl = typeof _activityLabel === "function" && t.activity_type ? _activityLabel(t.activity_type) : "";
    const metaParts = [actLbl, schedDate].filter(Boolean);
    const statusTag =
      t.status === "completed" ? " [Done]" : metaParts.length ? ` (${metaParts.join(" · ")})` : "";
    if (idStr === chosenId && !active) {
      state.pomodoroSelectedTaskLabel = baseLabel;
    }
    options.push(`<option value="${esc(idStr)}">${esc(baseLabel + statusTag)}</option>`);
  }
  if (chosenId && !added.has(chosenId)) {
    const fallbackLbl =
      (active && active.linked_task_label) || state.pomodoroSelectedTaskLabel || `Task #${chosenId}`;
    options.push(`<option value="${esc(chosenId)}">${esc(fallbackLbl)}</option>`);
  }
  select.innerHTML = options.join("");
  select.value = chosenId;
  select.disabled = Boolean(active);
}

function onPomodoroTaskSelectChange(val) {
  state.pomodoroSelectedTaskId = String(val || "");
  const sel = document.getElementById("pomo-task-select");
  if (sel && sel.selectedIndex >= 0 && val) {
    const opt = sel.options[sel.selectedIndex];
    const txt = opt ? opt.textContent : "";
    state.pomodoroSelectedTaskLabel = txt.replace(/\s+\([^)]+\)$/, "").replace(/\s+\[Done\]$/, "");
  } else {
    state.pomodoroSelectedTaskLabel = "";
  }
  if (state.currentScreen === "pomodoro") renderPomodoroScreen();
}

function selectPomodoroMode(mode) {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (active) {
    showToast("Reset or finish the active session before switching modes.", "info");
    return;
  }
  state.pomodoroSelectedMode = ["focus", "short_break", "long_break"].includes(mode) ? mode : "focus";
  state.pomodoroLastCompletedSession = null;
  renderPomodoroScreen();
}

function _renderPomodoroCountdownOnly(active, remSec) {
  const clockEl = document.getElementById("pomo-countdown");
  if (clockEl) clockEl.textContent = _formatMmSs(remSec);
  const subEl = document.getElementById("pomo-clock-sub");
  if (subEl && active && active.status === "running") {
    const endMs = Date.parse(active.expected_end_timestamp || "");
    const endsAtStr = Number.isNaN(endMs)
      ? ""
      : `Ends at ${new Date(endMs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
    subEl.textContent = `${_modeLabel(active.session_type)} in progress${endsAtStr ? " · " + endsAtStr : ""}`;
  }
}

function renderPomodoroScreen() {
  const pState = state.pomodoroState || {
    preferences: _getPomodoroPrefs(),
    active_session: null,
    cycle: { completed_in_cycle: 0, target_cycle: 4, offer_long_break: false, next_suggested_mode: "focus" },
    history: [],
    summary: { completed_focus_count: 0, total_focus_seconds: 0 },
  };
  const active = pState.active_session || null;
  const prefs = pState.preferences || _getPomodoroPrefs();
  const cycle = pState.cycle || { completed_in_cycle: 0, target_cycle: 4, offer_long_break: false };
  const mode = active ? active.session_type : state.pomodoroSelectedMode || "focus";
  const remSec = active ? _getPomodoroLiveRemainingSec(active) : _getPomodoroDurationSecondsForMode(mode);

  // Mode tabs
  ["focus", "short_break", "long_break"].forEach((m) => {
    const btn = document.getElementById(`pomo-mode-${m}`);
    if (!btn) return;
    btn.classList.toggle("active", mode === m);
    btn.disabled = Boolean(active);
  });

  // Status badge & cycle indicator
  const statusEl = document.getElementById("pomo-status-pill");
  if (statusEl) {
    if (!active) {
      statusEl.className = "badge badge-neutral";
      statusEl.textContent = "Idle";
    } else if (active.status === "paused") {
      statusEl.className = "badge badge-warning";
      statusEl.textContent = "Paused";
    } else if (active.session_type === "focus") {
      statusEl.className = "badge badge-info";
      statusEl.textContent = "Focusing";
    } else {
      statusEl.className = "badge badge-success";
      statusEl.textContent = "On Break";
    }
  }

  const doneCycle = Math.min(4, Math.max(0, Number(cycle.completed_in_cycle) || 0));
  const cycleLbl = document.getElementById("pomo-cycle-label");
  if (cycleLbl) cycleLbl.textContent = `Cycle: ${doneCycle} of ${cycle.target_cycle || 4}`;
  const dotsEl = document.getElementById("pomo-cycle-dots");
  if (dotsEl) {
    dotsEl.innerHTML = [0, 1, 2, 3]
      .map((i) => `<span class="pomo-cycle-dot ${i < doneCycle ? "done" : ""}"></span>`)
      .join("");
  }

  // Countdown + subtitle
  const clockEl = document.getElementById("pomo-countdown");
  if (clockEl) clockEl.textContent = _formatMmSs(remSec);
  const subEl = document.getElementById("pomo-clock-sub");
  if (subEl) {
    if (!active) {
      const mins = Math.round(_getPomodoroDurationSecondsForMode(mode) / 60);
      subEl.textContent = `Ready for a ${mins}-minute ${_modeLabel(mode).toLowerCase()} session`;
    } else if (active.status === "paused") {
      subEl.textContent = `${_modeLabel(active.session_type)} paused · ${_formatMmSs(remSec)} remaining`;
    } else {
      _renderPomodoroCountdownOnly(active, remSec);
    }
  }

  // Linked task badge
  const taskPill = document.getElementById("pomo-active-task-pill");
  const taskLabel = (active && active.linked_task_label) || (!active && state.pomodoroSelectedTaskLabel) || "";
  if (taskPill) {
    if (taskLabel) {
      taskPill.textContent = `Linked task: ${taskLabel}`;
      taskPill.hidden = false;
    } else {
      taskPill.textContent = "";
      taskPill.hidden = true;
    }
  }

  // Controls visibility
  const startBtn = document.getElementById("pomo-start-btn");
  const pauseBtn = document.getElementById("pomo-pause-btn");
  const resumeBtn = document.getElementById("pomo-resume-btn");
  const resetBtn = document.getElementById("pomo-reset-btn");
  const skipBtn = document.getElementById("pomo-skip-btn");
  if (startBtn) {
    startBtn.hidden = Boolean(active);
    startBtn.textContent = `▶ Start ${_modeLabel(mode)}`;
  }
  if (pauseBtn) pauseBtn.hidden = !(active && active.status === "running");
  if (resumeBtn) resumeBtn.hidden = !(active && active.status === "paused");
  if (resetBtn) resetBtn.hidden = !active;
  if (skipBtn) skipBtn.hidden = !(active && active.session_type !== "focus");

  // Completion banner (never auto-starts a break!)
  const banner = document.getElementById("pomo-completion-banner");
  const cTitle = document.getElementById("pomo-completion-title");
  const cText = document.getElementById("pomo-completion-text");
  const cActions = document.getElementById("pomo-completion-actions");
  const justDone = !active ? state.pomodoroLastCompletedSession : null;
  if (banner && cTitle && cText && cActions) {
    if (!justDone) {
      banner.hidden = true;
    } else {
      banner.hidden = false;
      if (justDone.session_type === "focus") {
        cTitle.textContent = "Focus session completed and logged.";
        const recMins = Math.round((Number(justDone.planned_duration_seconds) || 0) / 60);
        if (cycle.offer_long_break) {
          cText.textContent = `4 focus sessions completed (${recMins} min logged). Ready for a ${prefs.long_break_minutes}-minute long break?`;
          cActions.innerHTML = `
            <button class="btn btn-sm btn-primary" type="button" onclick="startPomodoroSessionUI('long_break')">Start Long Break (${prefs.long_break_minutes}m)</button>
            <button class="btn btn-sm" type="button" onclick="startPomodoroSessionUI('short_break')">Short Break (${prefs.short_break_minutes}m)</button>
            <button class="btn btn-sm" type="button" onclick="dismissPomodoroCompletionBanner()">Skip Break</button>
          `;
        } else {
          cText.textContent = `${recMins}-minute focus timer logged.${justDone.linked_task_label ? " Reminder: mark your linked planner task Done manually when finished." : ""} Would you like a short break?`;
          cActions.innerHTML = `
            <button class="btn btn-sm btn-primary" type="button" onclick="startPomodoroSessionUI('short_break')">Start Short Break (${prefs.short_break_minutes}m)</button>
            <button class="btn btn-sm" type="button" onclick="startPomodoroSessionUI('focus')">Start Next Focus (${prefs.focus_minutes}m)</button>
            <button class="btn btn-sm" type="button" onclick="dismissPomodoroCompletionBanner()">Dismiss</button>
          `;
        }
      } else {
        cTitle.textContent = `${_modeLabel(justDone.session_type)} finished!`;
        cText.textContent = state.memoryGameClosedOnBreakEnd
          ? "Break ended — Memory Match has closed cleanly. Ready when you are to begin your next focus session."
          : "Ready when you are to begin your next focus session.";
        cActions.innerHTML = `
          <button class="btn btn-sm btn-primary" type="button" onclick="startPomodoroSessionUI('focus')">Start Focus (${prefs.focus_minutes}m)</button>
          <button class="btn btn-sm" type="button" onclick="dismissPomodoroCompletionBanner()">Dismiss</button>
        `;
      }
    }
  }

  // Phase 6C: Break-Only Memory Match section
  _renderBreakMemoryGameSection(active, remSec);

  // Settings inputs
  const fIn = document.getElementById("pomo-pref-focus");
  const sIn = document.getElementById("pomo-pref-short");
  const lIn = document.getElementById("pomo-pref-long");
  const chimeEl = document.getElementById("pomo-chime-toggle");
  if (fIn && document.activeElement !== fIn) fIn.value = String(prefs.focus_minutes || 25);
  if (sIn && document.activeElement !== sIn) sIn.value = String(prefs.short_break_minutes || 5);
  if (lIn && document.activeElement !== lIn) lIn.value = String(prefs.long_break_minutes || 15);
  if (chimeEl) chimeEl.checked = Boolean(state.pomodoroChimeEnabled);

  // Task selector lock during active session
  const taskSel = document.getElementById("pomo-task-select");
  if (taskSel) {
    taskSel.disabled = Boolean(active);
    if (active && active.linked_task_id) {
      taskSel.value = String(active.linked_task_id);
    }
  }

  // Stats & completed focus history
  const summary = pState.summary || { completed_focus_count: 0, total_focus_seconds: 0 };
  const countEl = document.getElementById("pomo-stat-count");
  const minsEl = document.getElementById("pomo-stat-minutes");
  if (countEl) countEl.textContent = String(summary.completed_focus_count || 0);
  if (minsEl) {
    const totalMin = Math.round((Number(summary.total_focus_seconds) || 0) / 60);
    minsEl.textContent = `${totalMin} min`;
  }

  const history = Array.isArray(pState.history) ? pState.history : [];
  const clearBtn = document.getElementById("pomo-clear-history-btn");
  if (clearBtn) clearBtn.hidden = history.length === 0;

  const listEl = document.getElementById("pomo-history-list");
  if (listEl) {
    if (!history.length) {
      listEl.innerHTML = `<div class="empty-state">No completed focus sessions yet. Start a timer to record your first session.</div>`;
    } else {
      listEl.innerHTML = history
        .map((h) => {
          const mins = Math.max(1, Math.round((Number(h.planned_duration_seconds) || 1500) / 60));
          const whenStr = h.completion_timestamp
            ? new Date(h.completion_timestamp).toLocaleString([], {
                month: "short",
                day: "numeric",
                hour: "2-digit",
                minute: "2-digit",
              })
            : "";
          const taskInfo = h.linked_task_label ? esc(h.linked_task_label) : "General focus session";
          return `
            <div class="pomo-history-item">
              <div>
                <div class="pomo-history-title">${mins} min Focus · ${taskInfo}</div>
                <div class="pomo-history-sub">${esc(whenStr)}</div>
              </div>
              <div style="display:flex;align-items:center;gap:6px;flex-shrink:0;">
                <span class="badge badge-success">Completed</span>
                <button class="btn btn-sm" type="button" title="Delete session" onclick="confirmDeletePomodoroSession('${esc(h.id)}')">🗑</button>
              </div>
            </div>
          `;
        })
        .join("");
    }
  }
}

function dismissPomodoroCompletionBanner() {
  state.pomodoroLastCompletedSession = null;
  renderPomodoroScreen();
}

function onPomodoroChimeToggle(enabled) {
  state.pomodoroChimeEnabled = Boolean(enabled);
  localStorage.setItem("synapse_pomo_chime", state.pomodoroChimeEnabled ? "true" : "false");
}

async function startPomodoroSessionUI(explicitMode = null) {
  const mode = explicitMode || state.pomodoroSelectedMode || "focus";
  state.pomodoroSelectedMode = mode;
  state.pomodoroLastCompletedSession = null;
  _closeMemoryMatchCleanly(false);
  state.memoryGameDismissedSessionId = "";
  const payload = { session_type: mode };
  if (mode === "focus" && state.pomodoroSelectedTaskId) {
    payload.linked_task_id = Number(state.pomodoroSelectedTaskId);
  }
  try {
    const res = await SynapseAPI.startPomodoro(payload);
    _applyPomodoroStatePayload(res.state);
    _ensurePomodoroTickLoop();
    _updatePomodoroNavBadge();
    renderPomodoroScreen();
    showToast(`${_modeLabel(mode)} timer started.`, "success");
  } catch (err) {
    showToast(err.message || "Could not start timer.", "error");
    await syncPomodoroState();
  }
}

async function pausePomodoroSessionUI() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active) return;
  try {
    const res = await SynapseAPI.pausePomodoro({ session_id: active.id });
    _clearMemoryMatchTimers();
    _applyPomodoroStatePayload(res.state);
    _stopPomodoroTickLoop();
    _updatePomodoroNavBadge();
    renderPomodoroScreen();
  } catch (err) {
    showToast(err.message || "Could not pause timer.", "error");
    await syncPomodoroState();
  }
}

async function resumePomodoroSessionUI() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active) return;
  try {
    const res = await SynapseAPI.resumePomodoro({ session_id: active.id });
    _applyPomodoroStatePayload(res.state);
    _ensurePomodoroTickLoop();
    _updatePomodoroNavBadge();
    renderPomodoroScreen();
  } catch (err) {
    showToast(err.message || "Could not resume timer.", "error");
    await syncPomodoroState();
  }
}

async function resetPomodoroSessionUI() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active) return;
  try {
    const res = await SynapseAPI.resetPomodoro({ session_id: active.id });
    _closeMemoryMatchCleanly(false);
    _applyPomodoroStatePayload(res.state);
    state.pomodoroLastCompletedSession = null;
    _stopPomodoroTickLoop();
    _updatePomodoroNavBadge();
    renderPomodoroScreen();
    showToast("Timer reset. Partial time was not counted as completed.", "info");
  } catch (err) {
    showToast(err.message || "Could not reset timer.", "error");
    await syncPomodoroState();
  }
}

async function skipPomodoroSessionUI() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active) return;
  try {
    const res = await SynapseAPI.skipPomodoro({ session_id: active.id });
    _closeMemoryMatchCleanly(false);
    _applyPomodoroStatePayload(res.state);
    state.pomodoroSelectedMode = "focus";
    state.pomodoroLastCompletedSession = null;
    _stopPomodoroTickLoop();
    _updatePomodoroNavBadge();
    renderPomodoroScreen();
    showToast("Break skipped.", "info");
  } catch (err) {
    showToast(err.message || "Could not skip session.", "error");
    await syncPomodoroState();
  }
}

async function completePomodoroSessionIfDue(sess) {
  if (!sess || sess.status !== "running" || state.pomodoroCompletingId === sess.id) return;
  state.pomodoroCompletingId = sess.id;
  _stopPomodoroTickLoop();
  const wasGameOpen = Boolean(state.memoryGameOpen);
  try {
    const res = await SynapseAPI.completePomodoro({ session_id: sess.id });
    _closeMemoryMatchCleanly(wasGameOpen && sess.session_type !== "focus");
    if (res && res.state) _applyPomodoroStatePayload(res.state);
    if (res && res.streak) {
      state.streakData = res.streak;
      renderStreakCard(res.streak);
    } else {
      refreshStreakSummary();
    }
    if (res && res.session) {
      state.pomodoroLastCompletedSession = res.session;
      const cycle = (res.state && res.state.cycle) || {};
      state.pomodoroSelectedMode =
        res.session.session_type === "focus"
          ? cycle.next_suggested_mode || "short_break"
          : "focus";
      _playPomodoroGentleChime();
      showToast(
        res.session.session_type === "focus"
          ? "Focus session completed and logged!"
          : `${_modeLabel(res.session.session_type)} finished!`,
        "success"
      );
    }
  } catch (err) {
    // If server says not yet elapsed due to clock skew, resume ticking cleanly
    if (err && /remaining/i.test(err.message || "")) {
      await syncPomodoroState();
      return;
    }
  } finally {
    state.pomodoroCompletingId = "";
    _updatePomodoroNavBadge();
    if (state.currentScreen === "pomodoro") renderPomodoroScreen();
  }
}

async function savePomodoroPreferencesUI() {
  const focusMin = parseInt(document.getElementById("pomo-pref-focus")?.value || "25", 10);
  const shortMin = parseInt(document.getElementById("pomo-pref-short")?.value || "5", 10);
  const longMin = parseInt(document.getElementById("pomo-pref-long")?.value || "15", 10);
  try {
    const res = await SynapseAPI.savePomodoroPreferences({
      focus_minutes: focusMin,
      short_break_minutes: shortMin,
      long_break_minutes: longMin,
    });
    if (res && res.state) _applyPomodoroStatePayload(res.state);
    renderPomodoroScreen();
    showToast("Timer duration settings saved.", "success");
  } catch (err) {
    showToast(err.message || "Invalid timer duration values.", "error");
  }
}

async function startFocusForPlannerTask(taskId) {
  const p = state.activePlan;
  const t = p && Array.isArray(p.tasks) ? p.tasks.find((x) => Number(x.id) === Number(taskId)) : null;
  if (t) {
    state.pomodoroSelectedTaskId = String(t.id);
    state.pomodoroSelectedTaskLabel = _formatPomodoroTaskDisplayLabel(t);
  } else {
    state.pomodoroSelectedTaskId = String(taskId || "");
  }
  const active = state.pomodoroState && state.pomodoroState.active_session;
  if (!active) {
    state.pomodoroSelectedMode = "focus";
    state.pomodoroLastCompletedSession = null;
  }
  navigateTo("pomodoro");
}

function confirmClearPomodoroHistory() {
  openConfirmModal({
    title: "Clear Focus Timer History",
    bodyHtml: `
      <p>This will permanently delete your completed, skipped, and cancelled Pomodoro timer history.</p>
      <p class="field-hint">Your Study Planner tasks, quiz attempts, mastery progress, and any currently running timer will NOT be affected.</p>
    `,
    confirmLabel: "Clear Timer History",
    onConfirm: async () => {
      const res = await SynapseAPI.clearPomodoroHistory({ confirm: true });
      if (res && res.state) _applyPomodoroStatePayload(res.state);
      if (res && res.streak) {
        state.streakData = res.streak;
        renderStreakCard(res.streak);
      } else {
        refreshStreakSummary();
      }
      renderPomodoroScreen();
      showToast("Focus timer history cleared.", "success");
    },
  });
}

function confirmDeletePomodoroSession(sessionId) {
  openConfirmModal({
    title: "Delete Focus Session?",
    bodyHtml: `
      <p>This will permanently delete this focus session from your timer history and recalculate your Daily Study Streak.</p>
      <p class="field-hint">Your Study Planner tasks and quiz attempts will NOT be modified.</p>
    `,
    confirmLabel: "Delete Session",
    onConfirm: async () => {
      const res = await SynapseAPI.deletePomodoroSession(sessionId);
      if (res && res.state) _applyPomodoroStatePayload(res.state);
      if (res && res.streak) {
        state.streakData = res.streak;
        renderStreakCard(res.streak);
      } else {
        refreshStreakSummary();
      }
      renderPomodoroScreen();
      showToast("Focus session deleted and streak recalculated.", "success");
    },
  });
}

/* --------------------------------------------------------------------------
   Phase 6B: Daily Study Streaks & Weekly Calendar Renderer
   -------------------------------------------------------------------------- */

function _formatStreakDays(n) {
  const num = Math.max(0, Number(n) || 0);
  return `${num} ${num === 1 ? "day" : "days"}`;
}

async function refreshStreakSummary() {
  try {
    const data = await SynapseAPI.getStreaks();
    if (data) {
      state.streakData = data;
      renderStreakCard(data);
    }
    return data;
  } catch {
    return null;
  }
}

function renderStreakCard(data) {
  const d = data || state.streakData;
  if (!d) return;

  const curEl = document.getElementById("dash-streak-current");
  const longEl = document.getElementById("dash-streak-longest");
  const daysEl = document.getElementById("dash-streak-active-days");
  const badgeEl = document.getElementById("dash-streak-today-badge");
  const tzEl = document.getElementById("dash-streak-tz-label");
  const msgEl = document.getElementById("dash-streak-msg");
  const calEl = document.getElementById("dash-streak-calendar");

  if (curEl) curEl.textContent = _formatStreakDays(d.current_streak);
  if (longEl) longEl.textContent = _formatStreakDays(d.longest_streak);
  if (daysEl) daysEl.textContent = _formatStreakDays(d.total_active_days);

  if (badgeEl) {
    if (d.studied_today) {
      badgeEl.className = "badge badge-success";
      badgeEl.textContent = "Studied today";
    } else {
      badgeEl.className = "badge badge-neutral";
      badgeEl.textContent = "Not yet studied";
    }
  }

  if (tzEl) {
    const tzText = d.timezone || "UTC";
    tzEl.textContent =
      d.timezone_source === "default_utc" ? `Timezone: ${tzText} (default)` : `Timezone: ${tzText}`;
  }

  if (msgEl) {
    msgEl.textContent =
      d.status_message || "Complete a focus session or quiz to keep your streak going.";
  }

  if (calEl) {
    const days = Array.isArray(d.weekly_calendar) ? d.weekly_calendar : [];
    calEl.innerHTML = days
      .map((day) => {
        const cls = ["streak-day-cell", day.active ? "active" : "", day.is_today ? "today" : ""]
          .filter(Boolean)
          .join(" ");
        const parts = [];
        if (day.focus_count) parts.push(`${day.focus_count} focus`);
        if (day.quiz_count) parts.push(`${day.quiz_count} quiz`);
        const detail = parts.length ? parts.join(", ") : "No qualifying activity";
        const tip = `${day.date}${day.is_today ? " (Today)" : ""}: ${detail}`;
        return `
          <div class="${cls}" title="${esc(tip)}" aria-label="${esc(tip)}" data-date="${esc(day.date)}">
            <span class="streak-day-wk">${esc(day.weekday)}</span>
            <span class="streak-day-num">${esc(day.day_num)}</span>
            <span class="streak-day-dot" aria-hidden="true"></span>
          </div>
        `;
      })
      .join("");
  }
  if (state.currentScreen === "analytics" && state.analyticsViewTab === "report" && !state._wrSyncing) {
    state._wrSyncing = true;
    loadWeeklyReportScreen({ refresh: true }).finally(() => {
      state._wrSyncing = false;
    });
  }
}

/* --------------------------------------------------------------------------
   Phase 6C: Break-Only Memory Match Controller
   -------------------------------------------------------------------------- */

function _clearMemoryMatchTimers() {
  if (state.memoryGameMismatchTimer) {
    clearTimeout(state.memoryGameMismatchTimer);
    state.memoryGameMismatchTimer = null;
  }
  if (state.memoryGame && window.SynapseMemoryGame) {
    window.SynapseMemoryGame.resolveMismatch(state.memoryGame);
  }
}

function _closeMemoryMatchCleanly(closedByBreakEnd = false) {
  _clearMemoryMatchTimers();
  state.memoryGame = null;
  state.memoryGameOpen = false;
  state.memoryGameClosedOnBreakEnd = Boolean(closedByBreakEnd);
}

function _getCurrentBreakEligibility() {
  const active = (state.pomodoroState && state.pomodoroState.active_session) || null;
  const remSec = active ? _getPomodoroLiveRemainingSec(active) : 0;
  const gate = window.SynapseMemoryGame
    ? window.SynapseMemoryGame.isBreakGameAllowed(active, remSec)
    : { allowed: false, reason: "missing" };
  return { active, remSec, gate };
}

function setMemoryMatchDifficulty(diffKey) {
  if (!window.SynapseMemoryGame) return;
  state.memoryGameDiff = window.SynapseMemoryGame.normalizeDifficulty(diffKey);
  renderPomodoroScreen();
}

function openMemoryMatchGameUI() {
  const { active, gate } = _getCurrentBreakEligibility();
  if (!gate.allowed || !window.SynapseMemoryGame) {
    showToast("Memory Match is only available while an active break timer is running.", "info");
    renderPomodoroScreen();
    return;
  }
  _clearMemoryMatchTimers();
  state.memoryGameClosedOnBreakEnd = false;
  state.memoryGameDismissedSessionId = "";
  if (!state.memoryGame || state.memoryGame.sessionId !== active.id) {
    state.memoryGame = window.SynapseMemoryGame.createGame(state.memoryGameDiff || "easy", {
      sessionId: active.id,
    });
  }
  state.memoryGameOpen = true;
  renderPomodoroScreen();
}

function restartMemoryMatchUI() {
  const { active, gate } = _getCurrentBreakEligibility();
  if (!gate.allowed || !window.SynapseMemoryGame) {
    _closeMemoryMatchCleanly(false);
    renderPomodoroScreen();
    return;
  }
  _clearMemoryMatchTimers();
  state.memoryGame = window.SynapseMemoryGame.createGame(state.memoryGameDiff || "easy", {
    sessionId: active.id,
  });
  state.memoryGameOpen = true;
  renderPomodoroScreen();
}

function exitMemoryMatchUI() {
  _clearMemoryMatchTimers();
  state.memoryGameOpen = false;
  state.memoryGame = null;
  renderPomodoroScreen();
}

function dismissMemoryMatchOfferUI() {
  const active = state.pomodoroState && state.pomodoroState.active_session;
  state.memoryGameDismissedSessionId = active ? String(active.id || "") : "";
  state.memoryGameOpen = false;
  state.memoryGame = null;
  renderPomodoroScreen();
}

function reopenMemoryMatchOfferUI() {
  state.memoryGameDismissedSessionId = "";
  renderPomodoroScreen();
}

function onMemoryMatchCardClick(cardIndex) {
  const { active, gate } = _getCurrentBreakEligibility();
  if (!gate.allowed || !state.memoryGame || !state.memoryGameOpen || state.memoryGame.sessionId !== active.id) {
    _closeMemoryMatchCleanly(gate.reason === "expired");
    renderPomodoroScreen();
    return;
  }
  const res = window.SynapseMemoryGame.flipCard(state.memoryGame, cardIndex);
  if (!res.changed) return;

  _renderBreakMemoryGameGridOnly();
  if (res.outcome === "mismatch") {
    if (state.memoryGameMismatchTimer) clearTimeout(state.memoryGameMismatchTimer);
    state.memoryGameMismatchTimer = setTimeout(() => {
      state.memoryGameMismatchTimer = null;
      if (state.memoryGame && window.SynapseMemoryGame) {
        window.SynapseMemoryGame.resolveMismatch(state.memoryGame);
        _renderBreakMemoryGameGridOnly();
      }
    }, 750);
  }
}

function _renderBreakMemoryGameGridOnly() {
  const game = state.memoryGame;
  const gridEl = document.getElementById("pomo-memory-grid");
  const pairsEl = document.getElementById("pomo-memory-pairs");
  const movesEl = document.getElementById("pomo-memory-moves");
  const diffEl = document.getElementById("pomo-memory-diff-badge");
  const doneEl = document.getElementById("pomo-memory-complete-banner");
  const doneText = document.getElementById("pomo-memory-complete-text");
  if (!game || !gridEl) return;

  if (diffEl) diffEl.textContent = game.difficultyLabel;
  if (pairsEl) pairsEl.textContent = `Pairs: ${game.matchedPairs} / ${game.totalPairs}`;
  if (movesEl) movesEl.textContent = `Moves: ${game.moves}`;

  if (doneEl && doneText) {
    if (game.completed) {
      doneEl.hidden = false;
      doneText.textContent = `All ${game.totalPairs} pairs matched in ${game.moves} moves (${game.elapsedSeconds}s)!`;
    } else {
      doneEl.hidden = true;
    }
  }

  gridEl.innerHTML = game.cards
    .map((c) => {
      const shown = Boolean(c.flipped || c.matched);
      const cls = c.matched
        ? "pomo-memory-card is-matched"
        : c.flipped
          ? "pomo-memory-card is-revealed"
          : "pomo-memory-card is-hidden";
      const aria = c.matched
        ? `Card ${c.index + 1}: ${c.label}, matched`
        : c.flipped
          ? `Card ${c.index + 1}: ${c.label}, revealed`
          : `Hidden card ${c.index + 1}`;
      const disabledAttr = shown || game.isLocked || game.completed ? "disabled" : "";
      const body = shown
        ? `<span aria-hidden="true">${esc(c.symbol)}</span>${c.matched ? `<span class="pomo-memory-check" aria-hidden="true">✓</span>` : ""}`
        : `<span aria-hidden="true">?</span>`;
      return `<button type="button" class="${cls}" data-card-index="${c.index}" aria-label="${esc(aria)}" ${disabledAttr} onclick="onMemoryMatchCardClick(${c.index})">${body}</button>`;
    })
    .join("");
}

function _renderBreakMemoryGameSection(active, remSec) {
  const cardEl = document.getElementById("pomo-break-game-card");
  if (!cardEl || !window.SynapseMemoryGame) return;

  const isBreakSession = Boolean(
    active && (active.session_type === "short_break" || active.session_type === "long_break")
  );
  if (!isBreakSession) {
    if (state.memoryGameOpen || state.memoryGame) {
      _closeMemoryMatchCleanly(false);
    }
    cardEl.hidden = true;
    return;
  }

  // If the stored session changed or mismatch session mismatch occurred, discard stale game
  if (state.memoryGame && state.memoryGame.sessionId !== active.id) {
    _closeMemoryMatchCleanly(false);
  }

  const gate = window.SynapseMemoryGame.isBreakGameAllowed(active, remSec);
  const offerView = document.getElementById("pomo-break-offer-view");
  const restView = document.getElementById("pomo-break-rest-view");
  const pausedView = document.getElementById("pomo-break-paused-note");
  const stageView = document.getElementById("pomo-memory-stage");

  cardEl.hidden = false;
  if (!gate.allowed) {
    if (offerView) offerView.hidden = true;
    if (restView) restView.hidden = true;
    if (stageView) stageView.hidden = true;
    if (pausedView) {
      pausedView.hidden = false;
      pausedView.textContent =
        gate.reason === "paused"
          ? "Break timer is paused — Memory Match is unavailable until you resume your break above."
          : "Break timer has ended — Memory Match is unavailable.";
    }
    return;
  }

  if (pausedView) pausedView.hidden = true;

  // Update difficulty buttons
  ["easy", "medium", "hard"].forEach((dk) => {
    const btn = document.getElementById(`pomo-diff-${dk}`);
    if (btn) btn.classList.toggle("active", (state.memoryGameDiff || "easy") === dk);
  });

  if (state.memoryGameOpen && state.memoryGame && state.memoryGame.sessionId === active.id) {
    if (offerView) offerView.hidden = true;
    if (restView) restView.hidden = true;
    if (stageView) stageView.hidden = false;
    _renderBreakMemoryGameGridOnly();
  } else if (state.memoryGameDismissedSessionId === String(active.id)) {
    if (offerView) offerView.hidden = true;
    if (restView) restView.hidden = false;
    if (stageView) stageView.hidden = true;
  } else {
    if (offerView) offerView.hidden = false;
    if (restView) restView.hidden = true;
    if (stageView) stageView.hidden = true;
  }
}

/* --------------------------------------------------------------------------
   Phase 7: Weekly Learning Report & Progress Insights Controller
   -------------------------------------------------------------------------- */

function _syncAnalyticsViewTabsUI() {
  const tabMastery = document.getElementById("analytics-tab-mastery");
  const tabReport = document.getElementById("analytics-tab-report");
  const viewMastery = document.getElementById("analytics-mastery-view");
  const viewReport = document.getElementById("analytics-report-view");
  const isRep = state.analyticsViewTab === "report";
  if (tabMastery) {
    tabMastery.classList.toggle("active", !isRep);
    tabMastery.setAttribute("aria-selected", isRep ? "false" : "true");
  }
  if (tabReport) {
    tabReport.classList.toggle("active", isRep);
    tabReport.setAttribute("aria-selected", isRep ? "true" : "false");
  }
  if (viewMastery) viewMastery.hidden = isRep;
  if (viewReport) viewReport.hidden = !isRep;
}

function openWeeklyReportFromDashboard() {
  state.analyticsViewTab = "report";
  state.analyticsSubjectId = "__all__";
  navigateTo("analytics");
}

async function setAnalyticsViewTab(tab) {
  state.analyticsViewTab = tab === "report" ? "report" : "mastery";
  _syncAnalyticsViewTabsUI();
  await loadAnalyticsScreen();
}

async function refreshActiveAnalyticsView() {
  if (state.analyticsViewTab === "report") {
    await loadWeeklyReportScreen({ refresh: true });
  } else {
    await loadAnalyticsScreen();
  }
}

async function navigateWeeklyReportWeek(weekStart) {
  state.weeklyReportWeekStart = weekStart ? String(weekStart) : "";
  await loadWeeklyReportScreen();
}

function launchWeeklyRecommendation(idx) {
  const recs = (state.weeklyReportData && state.weeklyReportData.recommendations) || [];
  const rec = recs[idx];
  if (!rec) return;
  if (rec.target_screen === "tutor" && rec.topic) {
    openGapAction("tutor", rec.topic, rec.document || "", rec.subject_id || "");
  } else if (rec.target_screen === "quiz" && rec.topic) {
    openGapAction("quiz", rec.topic, rec.document || "", rec.subject_id || "");
  } else if (rec.target_screen === "planner") {
    if (rec.subject_id && rec.subject_id !== state.currentSubjectId) {
      state.currentSubjectId = rec.subject_id;
    }
    navigateTo("planner");
  } else if (rec.target_screen === "pomodoro") {
    navigateTo("pomodoro");
  }
}

async function loadWeeklyReportScreen(opts = {}) {
  const stage = document.getElementById("weekly-report-stage");
  if (!stage) return;
  _syncAnalyticsViewTabsUI();
  stage.innerHTML = `<div class="card"><div class="skeleton" style="width:65%;"></div></div>`;

  const subScope = state.analyticsSubjectId || "__all__";
  const docScope = subScope === "__all__" ? "" : state.analyticsDocument || "";
  try {
    const report = await SynapseAPI.getWeeklyReport(
      subScope,
      docScope,
      state.weeklyReportWeekStart || "",
      { refresh: Boolean(opts.refresh) }
    );
    state.weeklyReportData = report;
    renderWeeklyReport(report);
  } catch (err) {
    stage.innerHTML = `<div class="alert alert-danger">${esc(err.message || "Could not load Weekly Learning Report.")}</div>`;
  }
}

function renderWeeklyReport(r) {
  const stage = document.getElementById("weekly-report-stage");
  if (!stage || !r) return;

  const wk = r.week || {};
  const st = r.study_time || {};
  const qz = r.quiz_performance || {};
  const qzComp = qz.previous_week_comparison || {};
  const ms = r.topic_mastery || {};
  const msCounts = ms.counts || {};
  const pl = r.study_planner || {};
  const co = r.consistency || {};
  const ai = r.ai_summary || {};
  const recs = Array.isArray(r.recommendations) ? r.recommendations : [];

  const qMin = Number(st.qualifying_focus_minutes || 0);
  const totMin = Number(st.total_recorded_focus_minutes || 0);
  const qSess = Number(st.qualifying_sessions_count || 0);
  const focusSub =
    qSess > 0
      ? `${qSess} qualifying (≥20m) · Avg ${st.average_focus_minutes || 0}m · Total recorded: ${totMin}m`
      : totMin > 0
        ? `0 qualifying (≥20m) · ${totMin}m short (<20m) recorded`
        : "No completed focus sessions recorded this week";

  const qzDone = Number(qz.quizzes_completed || 0);
  const qzAns = Number(qz.questions_answered || 0);
  const qzAcc = qz.accuracy_pct;
  const quizVal = qzDone > 0 && qzAcc !== null && qzAcc !== undefined ? `${qzAcc}%` : "Not enough data";
  const quizSub =
    qzDone > 0
      ? `${qzDone} quiz(zes) · ${qz.correct_answers || 0}/${qzAns} correct`
      : "No submitted quizzes with answers in this week";

  const consVal = `${co.consistency_pct || 0}%`;
  const consSub = `${co.weekly_active_days || 0}/${co.elapsed_days || 7} elapsed day(s) · Streak: ${_formatStreakDays(co.current_streak || 0)}`;

  const planVal = pl.completion_pct !== null && pl.completion_pct !== undefined ? `${pl.completion_pct}%` : "No scheduled tasks";
  const planSub =
    pl.scheduled_count > 0
      ? `${pl.completed_count}/${pl.scheduled_count} completed · ${pl.pending_count || 0} pending · ${pl.skipped_count || 0} skipped`
      : "No Study Planner tasks originally scheduled for this week";

  // Accessible Daily Focus Time Bar Chart (starts strictly at 0)
  const dailyArr = Array.isArray(st.daily_breakdown) ? st.daily_breakdown : [];
  const maxDayMin = Math.max(25, ...dailyArr.map((d) => Number(d.total_recorded_minutes || 0)));
  const dailyBarsHtml = dailyArr
    .map((d) => {
      const m = Number(d.qualifying_minutes || 0);
      const totM = Number(d.total_recorded_minutes || 0);
      const pct = d.is_future ? 0 : Math.min(100, Math.round((totM / maxDayMin) * 100));
      const barStyle = `height:${totM > 0 ? Math.max(8, pct) : 0}%;${m === 0 && totM > 0 ? "opacity:0.55;" : ""}`;
      const label = d.is_future ? "Future" : `${totM}m`;
      const tip = `${d.date} (${d.weekday}): ${m}m qualifying focus, ${totM}m total recorded`;
      return `
        <div class="wr-bar-col ${d.is_future ? "is-future" : ""}" title="${esc(tip)}" aria-label="${esc(tip)}">
          <div class="wr-bar-val">${esc(label)}</div>
          <div class="wr-bar-track"><div class="wr-bar-fill" style="${barStyle}"></div></div>
          <div class="wr-bar-lbl">${esc(d.weekday)} ${esc(d.day_num)}</div>
        </div>
      `;
    })
    .join("");

  // Subject-wise quiz breakdown
  const subjRows = Array.isArray(qz.subject_breakdown) ? qz.subject_breakdown : [];
  const subjHtml = subjRows.length
    ? `<div class="stack-sm">${subjRows
        .map(
          (s) => `
          <div class="wr-table-row">
            <div>
              <strong>${esc(s.subject_name)}</strong>
              <div class="field-hint" style="margin:0;">${s.quizzes_completed} quiz(zes) · ${s.correct_answers}/${s.questions_answered} correct</div>
            </div>
            <span class="badge ${s.accuracy_pct >= 75 ? "badge-success" : s.accuracy_pct >= 50 ? "badge-info" : "badge-weak"}">${s.accuracy_pct !== null ? s.accuracy_pct + "%" : "N/A"}</span>
          </div>`
        )
        .join("")}</div>`
    : `<div class="empty-state" style="padding:14px;">Not enough data — submit a quiz in this week to see subject-wise accuracy.</div>`;

  // Topic Mastery distribution bars
  const totalT = Math.max(1, Number(msCounts.total || 0));
  const masteryBars = [
    { label: "Strong (Verified)", cnt: msCounts.strong || 0, color: "#16a34a" },
    { label: "Improving", cnt: msCounts.improving || 0, color: "#2563eb" },
    { label: "Needs Revision", cnt: msCounts.needs_revision || 0, color: "#dc2626" },
    { label: "Insufficient Evidence", cnt: msCounts.insufficient_evidence || 0, color: "#d97706" },
    { label: "Not Assessed", cnt: msCounts.not_assessed || 0, color: "#64748b" },
  ];
  const masteryDistHtml = msCounts.total
    ? `<div class="stack-sm">${masteryBars
        .map((m) => {
          const wPct = Math.round((m.cnt / totalT) * 100);
          return `
            <div>
              <div style="display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:3px;">
                <span>${esc(m.label)}</span>
                <strong>${m.cnt} (${wPct}%)</strong>
              </div>
              <div class="topic-bar-track"><div class="topic-bar-fill" style="width:${wPct}%;background:${m.color};"></div></div>
            </div>`;
        })
        .join("")}</div>`
    : `<div class="empty-state" style="padding:14px;">No active syllabus or document topics found for this selection.</div>`;

  const revList = Array.isArray(ms.needs_revision_topics) ? ms.needs_revision_topics : [];
  const revHtml = revList.length
    ? `<div class="stack-sm" style="margin-top:10px;">
        <div class="form-label" style="margin:0;">Topics Needing Targeted Revision</div>
        ${revList
          .slice(0, 5)
          .map(
            (t) => `<div class="wr-table-row">
              <div>
                <strong>${esc(t.topic)}</strong>
                <div class="field-hint" style="margin:0;">${esc(t.subject_name || "")}${t.file ? " · " + esc(t.file) : ""} — ${t.correct}/${t.total} correct (${t.accuracy_pct}%)</div>
              </div>
              <button class="btn btn-sm" type="button" onclick="openGapAction('tutor', '${esc(t.topic)}', '${esc(t.file || "")}', '${esc(t.subject_id || "")}')">Revise</button>
            </div>`
          )
          .join("")}
      </div>`
    : "";

  // Consistency calendar for selected week
  const calDays = Array.isArray(co.weekly_calendar) ? co.weekly_calendar : [];
  const calHtml = calDays
    .map((day) => {
      const cls = ["streak-day-cell", day.active ? "active" : "", day.is_today ? "today" : "", day.is_future ? "is-future" : ""]
        .filter(Boolean)
        .join(" ");
      const tip = day.is_future
        ? `${day.date} (Upcoming)`
        : `${day.date}: ${day.active ? `${day.focus_count} focus, ${day.quiz_count} quiz` : "No qualifying activity"}`;
      return `
        <div class="${cls}" title="${esc(tip)}" aria-label="${esc(tip)}">
          <span class="streak-day-wk">${esc(day.weekday)}</span>
          <span class="streak-day-num">${esc(day.day_num)}</span>
          <span class="streak-day-dot" aria-hidden="true"></span>
        </div>
      `;
    })
    .join("");

  const compText =
    qzComp.is_comparable && qzComp.accuracy_delta_pct !== null
      ? `Previous week (${qzComp.prev_date_range_label}): ${qzComp.prev_accuracy_pct}% -> Current: ${qz.accuracy_pct}% (${qzComp.accuracy_delta_pct >= 0 ? "+" : ""}${qzComp.accuracy_delta_pct} pts)`
      : qzComp.comparison_note || "Not enough comparable data from previous week.";

  const recsHtml = recs.length
    ? `<div class="stack-sm">${recs
        .map(
          (rec, i) => `
          <div class="wr-rec-item">
            <div style="flex:1;min-width:200px;">
              <strong style="font-size:13.5px;">${esc(rec.title)}</strong>
              <div class="field-hint" style="margin:2px 0 0;">${esc(rec.reason)}</div>
            </div>
            <button class="btn btn-sm btn-primary" type="button" onclick="launchWeeklyRecommendation(${i})">${esc(rec.action_label)}</button>
          </div>`
        )
        .join("")}</div>`
    : `<div class="empty-state" style="padding:14px;">Complete a quiz or study session to receive tailored next-week priorities.</div>`;

  const aiBadge = ai.ai_available
    ? `<span class="badge badge-info">AI Summary (Grounded in Metrics)</span>`
    : `<span class="badge badge-neutral">Factual Summary (Offline / Deterministic)</span>`;

  stage.innerHTML = `
    <div class="card wr-nav-bar">
      <div>
        <h2 class="card-title" style="margin:0;">My Weekly Learning Report</h2>
        <div class="field-hint" style="margin:3px 0 0;">
          <strong id="wr-date-range">${esc(wk.date_range_label || "")}</strong> ·
          Timezone: <span>${esc(wk.timezone || "UTC")}</span>
          ${wk.is_current_week ? `· <span class="badge badge-success">Current Week (${wk.elapsed_days}/7 days elapsed)</span>` : `· <span class="badge badge-neutral">Past Week</span>`}
        </div>
      </div>
      <div class="wr-nav-controls">
        <button id="wr-prev-week-btn" class="btn btn-sm" type="button" onclick="navigateWeeklyReportWeek('${esc(wk.prev_week_start || "")}')">← Previous Week</button>
        <button id="wr-curr-week-btn" class="btn btn-sm" type="button" ${wk.is_current_week ? "disabled" : ""} onclick="navigateWeeklyReportWeek('')">Current Week</button>
        <button id="wr-next-week-btn" class="btn btn-sm" type="button" ${wk.can_go_next ? "" : "disabled"} onclick="navigateWeeklyReportWeek('${esc(wk.next_week_start || "")}')">Next Week →</button>
      </div>
    </div>

    <div class="grid-4">
      <div class="stat-card">
        <div class="stat-label">Qualifying Focus Time</div>
        <div id="wr-kpi-focus" class="stat-value">${qMin} min</div>
        <div class="stat-sub">${esc(focusSub)}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Quiz Accuracy</div>
        <div id="wr-kpi-quiz" class="stat-value">${esc(quizVal)}</div>
        <div class="stat-sub">${esc(quizSub)}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Weekly Consistency</div>
        <div id="wr-kpi-consistency" class="stat-value">${esc(consVal)}</div>
        <div class="stat-sub">${esc(consSub)}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Study Plan Completion</div>
        <div id="wr-kpi-planner" class="stat-value">${esc(planVal)}</div>
        <div class="stat-sub">${esc(planSub)}</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <h3 class="card-title">Daily Focus Time (Mon – Sun)</h3>
          <span class="badge badge-neutral">${totMin}m total · ${qMin}m qualifying</span>
        </div>
        <div class="wr-barchart" role="img" aria-label="Daily focus time bar chart from Monday to Sunday">${dailyBarsHtml}</div>
        <div class="field-hint" style="margin:0;">${esc(st.honesty_note || "")}</div>
      </div>

      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <h3 class="card-title">Weekly Consistency &amp; Streaks</h3>
          <span class="badge badge-neutral">Longest: ${_formatStreakDays(co.longest_streak || 0)}</span>
        </div>
        <div class="streak-calendar-grid">${calHtml}</div>
        <div class="field-hint" style="margin:0;">${esc(pl.honesty_note || "")}</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <h3 class="card-title">Quiz Performance &amp; Comparison</h3>
        </div>
        <div class="field-hint" style="margin:0;">${esc(compText)}</div>
        ${subjHtml}
      </div>

      <div class="card stack-md">
        <div class="card-header" style="margin-bottom:0;">
          <h3 class="card-title">Topic Mastery Distribution (Phase 2)</h3>
        </div>
        ${masteryDistHtml}
        ${revHtml}
      </div>
    </div>

    <div class="card stack-md">
      <div class="card-header" style="margin-bottom:0;">
        <h3 class="card-title">Weekly Learning Summary</h3>
        ${aiBadge}
      </div>
      <div class="wr-insights-grid">
        <div class="wr-insight-box">
          <h3>Your Week at a Glance</h3>
          <p>${esc(ai.your_week_at_a_glance || "")}</p>
        </div>
        <div class="wr-insight-box">
          <h3>What Went Well</h3>
          <p>${esc(ai.what_went_well || "")}</p>
        </div>
        <div class="wr-insight-box">
          <h3>Needs Attention</h3>
          <p>${esc(ai.needs_attention || "")}</p>
        </div>
        <div class="wr-insight-box">
          <h3>Suggested Focus for Next Week</h3>
          <p>${esc(ai.suggested_focus_next_week || "")}</p>
        </div>
      </div>
    </div>

    <div class="card stack-md">
      <div class="card-header" style="margin-bottom:0;">
        <h3 class="card-title">Recommended Priorities for Next Week</h3>
        <span class="field-hint" style="margin:0;">Does not overwrite approved Study Planner schedules</span>
      </div>
      ${recsHtml}
    </div>
  `;
}
