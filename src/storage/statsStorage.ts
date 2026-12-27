import type {
  AiEngineMode,
  AppSettings,
  Difficulty,
  DifficultyStats,
  MatchRecord,
  StoredStats,
} from '../engine/types';

const SETTINGS_KEY = 'pisti-ai:settings:v1';
const STATS_KEY = 'pisti-ai:stats:v1';

export const DEFAULT_SETTINGS: AppSettings = {
  difficulty: 'hard',
  aiEngine: 'tree-search',
  aggression: 50,
  targetScore: 101,
  jackPistiPoints: 20,
  tableTheme: 'emerald',
  cardBack: 'gold-lattice',
  gameSpeed: 'normal',
  soundEnabled: true,
};

function createEmptyDifficultyStats(): DifficultyStats {
  return {
    played: 0,
    wins: 0,
    losses: 0,
    draws: 0,
    highestScore: 0,
    totalPisti: 0,
    totalJackPisti: 0,
  };
}

export function createEmptyStats(): StoredStats {
  return {
    byDifficulty: {
      beginner: createEmptyDifficultyStats(),
      intermediate: createEmptyDifficultyStats(),
      hard: createEmptyDifficultyStats(),
      master: createEmptyDifficultyStats(),
    },
    history: [],
  };
}

export function clampAggression(value: unknown): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return DEFAULT_SETTINGS.aggression;
  return Math.max(0, Math.min(100, Math.round(num)));
}

export function sanitizeAiEngine(value: unknown): AiEngineMode {
  return value === 'dmc' ? 'dmc' : 'tree-search';
}

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
      aiEngine: sanitizeAiEngine(parsed.aiEngine),
      aggression: clampAggression(parsed.aggression ?? DEFAULT_SETTINGS.aggression),
    };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota errors
  }
}

export function loadStats(): StoredStats {
  try {
    const raw = localStorage.getItem(STATS_KEY);
    if (!raw) return createEmptyStats();
    const parsed = JSON.parse(raw) as Partial<StoredStats>;
    const empty = createEmptyStats();
    return {
      byDifficulty: {
        beginner: { ...empty.byDifficulty.beginner, ...parsed.byDifficulty?.beginner },
        intermediate: {
          ...empty.byDifficulty.intermediate,
          ...parsed.byDifficulty?.intermediate,
        },
        hard: { ...empty.byDifficulty.hard, ...parsed.byDifficulty?.hard },
        master: { ...empty.byDifficulty.master, ...parsed.byDifficulty?.master },
      },
      history: Array.isArray(parsed.history) ? parsed.history.slice(0, 25) : [],
    };
  } catch {
    return createEmptyStats();
  }
}

export function recordMatchResult(record: Omit<MatchRecord, 'id' | 'dateIso'>): StoredStats {
  const stats = loadStats();
  const diff: Difficulty = record.difficulty;
  const bucket = { ...stats.byDifficulty[diff] };

  bucket.played += 1;
  if (record.result === 'win') bucket.wins += 1;
  else if (record.result === 'loss') bucket.losses += 1;
  else bucket.draws += 1;

  if (record.humanScore > bucket.highestScore) {
    bucket.highestScore = record.humanScore;
  }
  bucket.totalPisti += record.humanPisti;
  bucket.totalJackPisti += record.humanJackPisti;

  const entry: MatchRecord = {
    ...record,
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    dateIso: new Date().toISOString(),
  };

  const next: StoredStats = {
    byDifficulty: {
      ...stats.byDifficulty,
      [diff]: bucket,
    },
    history: [entry, ...stats.history].slice(0, 25),
  };

  try {
    localStorage.setItem(STATS_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage errors
  }

  return next;
}

export function clearStats(): StoredStats {
  const empty = createEmptyStats();
  try {
    localStorage.setItem(STATS_KEY, JSON.stringify(empty));
  } catch {
    // Ignore
  }
  return empty;
}
