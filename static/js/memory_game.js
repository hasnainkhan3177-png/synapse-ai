/**
 * SYNAPSE AI — Phase 6C Optional Break Mini-Game (Memory Match)
 * Pure in-memory recreational card-matching logic strictly gated behind an active Pomodoro break.
 * Never alters Pomodoro timers, study streaks, quiz history, topic mastery, or Study Planner tasks.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.SynapseMemoryGame = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const DIFFICULTIES = {
    easy: { key: "easy", label: "Easy", pairs: 4, totalCards: 8 },
    medium: { key: "medium", label: "Medium", pairs: 6, totalCards: 12 },
    hard: { key: "hard", label: "Hard", pairs: 8, totalCards: 16 },
  };

  const CARD_SYMBOLS = [
    { symbol: "📘", label: "Book" },
    { symbol: "⚗️", label: "Lab Flask" },
    { symbol: "🧠", label: "Brain" },
    { symbol: "🔭", label: "Telescope" },
    { symbol: "📐", label: "Triangle Ruler" },
    { symbol: "🌍", label: "Globe" },
    { symbol: "🎯", label: "Target" },
    { symbol: "🌿", label: "Leaf" },
  ];

  function normalizeDifficulty(raw) {
    const k = String(raw || "easy").trim().toLowerCase();
    return DIFFICULTIES[k] ? k : "easy";
  }

  function shuffleArray(items, rng) {
    const arr = items.slice();
    const rand = typeof rng === "function" ? rng : Math.random;
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  /**
   * Authoritative break-only gate driven strictly by existing Pomodoro session state.
   */
  function isBreakGameAllowed(activeSession, remainingSeconds) {
    if (!activeSession || typeof activeSession !== "object") {
      return { allowed: false, reason: "idle" };
    }
    const stype = String(activeSession.session_type || "").toLowerCase();
    if (stype !== "short_break" && stype !== "long_break") {
      return { allowed: false, reason: "not_break" };
    }
    const status = String(activeSession.status || "").toLowerCase();
    if (status === "paused") {
      return { allowed: false, reason: "paused" };
    }
    if (status !== "running") {
      return { allowed: false, reason: "inactive" };
    }
    if (remainingSeconds !== undefined && remainingSeconds !== null && Number(remainingSeconds) <= 0) {
      return { allowed: false, reason: "expired" };
    }
    return { allowed: true, reason: "active_break" };
  }

  function createGame(difficulty = "easy", opts = {}) {
    const diffKey = normalizeDifficulty(difficulty);
    const cfg = DIFFICULTIES[diffKey];
    const pool = CARD_SYMBOLS.slice(0, cfg.pairs);
    const paired = [];
    for (const item of pool) {
      paired.push({ symbol: item.symbol, label: item.label });
      paired.push({ symbol: item.symbol, label: item.label });
    }
    const ordered = opts.skipShuffle ? paired : shuffleArray(paired, opts.rng);
    const nowMs = Number.isFinite(Number(opts.nowMs)) ? Number(opts.nowMs) : Date.now();
    return {
      difficulty: diffKey,
      difficultyLabel: cfg.label,
      totalPairs: cfg.pairs,
      totalCards: cfg.totalCards,
      cards: ordered.map((item, idx) => ({
        index: idx,
        symbol: item.symbol,
        label: item.label,
        flipped: false,
        matched: false,
      })),
      flippedIndices: [],
      pendingMismatch: null,
      isLocked: false,
      moves: 0,
      matchedPairs: 0,
      completed: false,
      startedAtMs: nowMs,
      completedAtMs: null,
      elapsedSeconds: 0,
      sessionId: String(opts.sessionId || ""),
    };
  }

  function flipCard(game, cardIndex, nowMs) {
    if (!game || game.completed || game.isLocked) {
      return { changed: false, outcome: "locked" };
    }
    const idx = Number(cardIndex);
    if (!Number.isInteger(idx) || idx < 0 || idx >= game.cards.length) {
      return { changed: false, outcome: "invalid_index" };
    }
    const card = game.cards[idx];
    if (!card || card.flipped || card.matched) {
      return { changed: false, outcome: "already_revealed" };
    }
    if (game.flippedIndices.length >= 2) {
      return { changed: false, outcome: "turn_full" };
    }

    card.flipped = true;
    game.flippedIndices.push(idx);

    if (game.flippedIndices.length < 2) {
      return { changed: true, outcome: "awaiting_second" };
    }

    // Second card flipped: evaluate pair cleanly
    const [idxA, idxB] = game.flippedIndices;
    const cardA = game.cards[idxA];
    const cardB = game.cards[idxB];
    game.moves += 1;

    if (cardA && cardB && cardA.symbol === cardB.symbol) {
      cardA.matched = true;
      cardB.matched = true;
      game.flippedIndices = [];
      game.pendingMismatch = null;
      game.isLocked = false;
      game.matchedPairs += 1;
      if (game.matchedPairs >= game.totalPairs) {
        const endMs = Number.isFinite(Number(nowMs)) ? Number(nowMs) : Date.now();
        game.completed = true;
        game.completedAtMs = endMs;
        game.elapsedSeconds = Math.max(1, Math.round((endMs - game.startedAtMs) / 1000));
        return { changed: true, outcome: "completed" };
      }
      return { changed: true, outcome: "match" };
    }

    // Mismatch: lock input until delayed flip-back resolves cleanly
    game.isLocked = true;
    game.pendingMismatch = [idxA, idxB];
    return { changed: true, outcome: "mismatch", pair: [idxA, idxB] };
  }

  function resolveMismatch(game) {
    if (!game || !Array.isArray(game.pendingMismatch)) {
      if (game) game.isLocked = false;
      return false;
    }
    for (const idx of game.pendingMismatch) {
      const c = game.cards[idx];
      if (c && !c.matched) {
        c.flipped = false;
      }
    }
    game.flippedIndices = [];
    game.pendingMismatch = null;
    game.isLocked = false;
    return true;
  }

  return {
    DIFFICULTIES,
    CARD_SYMBOLS,
    normalizeDifficulty,
    isBreakGameAllowed,
    createGame,
    flipCard,
    resolveMismatch,
  };
});
