export type Suit = 'spades' | 'hearts' | 'diamonds' | 'clubs';

export type Rank =
  | 'A'
  | '2'
  | '3'
  | '4'
  | '5'
  | '6'
  | '7'
  | '8'
  | '9'
  | '10'
  | 'J'
  | 'Q'
  | 'K';

export interface Card {
  id: string;
  suit: Suit;
  rank: Rank;
}

export type GameMode = '1v1';
export type TargetScore = 0 | 51 | 101 | 151; // 0 = Tek El
export type JackPistiRule = 20 | 10 | 0; // 0 = Yok
export type Difficulty = 'beginner' | 'intermediate' | 'hard' | 'master';
export type AiEngineMode = 'tree-search' | 'dmc';
export type GameSpeed = 'slow' | 'normal' | 'fast';
export type TableTheme = 'emerald' | 'navy' | 'burgundy';
export type CardBackStyle = 'gold-lattice' | 'iznik-blue' | 'royal-damask';

export interface RuleConfig {
  mode: GameMode;
  targetScore: TargetScore;
  jackPistiPoints: JackPistiRule;
  allowInitialPilePisti: boolean;
}

export type PlayerId = string;

export interface PistiRecord {
  card: Card;
  isJackPisti: boolean;
}

export interface PlayerState {
  id: PlayerId;
  name: string;
  isAI: boolean;
  teamId: number;
  hand: Card[];
  captured: Card[];
  normalPistiCount: number;
  jackPistiCount: number;
  pistiCards: PistiRecord[];
  totalScore: number;
}

export type CaptureType = 'none' | 'capture' | 'pisti' | 'jack-pisti';

export interface PlayedHistoryEntry {
  playerId: PlayerId;
  card: Card;
  captureType: CaptureType;
  dealNumber: number;
  turnNumber: number;
  /** Table context strictly visible to all players immediately BEFORE this card was played */
  topRankBefore?: Rank | null;
  pileSizeBefore?: number;
  visiblePilePointsBefore?: number;
}

export interface PlayerHandBreakdown {
  playerId: PlayerId;
  playerName: string;
  acesCount: number;
  acesPoints: number;
  jacksCount: number;
  jacksPoints: number;
  hasClub2: boolean;
  club2Points: number;
  hasDiamond10: boolean;
  diamond10Points: number;
  capturedCount: number;
  hasCardMajority: boolean;
  cardMajorityPoints: number;
  normalPistiCount: number;
  normalPistiPoints: number;
  jackPistiCount: number;
  jackPistiPoints: number;
  handTotal: number;
  cumulativeTotal: number;
}

export interface HandSummary {
  handNumber: number;
  breakdowns: PlayerHandBreakdown[];
  remainingTableCardsCount: number;
  remainingTableAwardedTo: PlayerId | null;
  matchFinished: boolean;
  winnerId: PlayerId | 'draw' | null;
}

export interface PlayerBehaviorStats {
  totalMoves: number;
  jackCaptures: number;
  earlyJackCaptures: number; // Non-pisti Jack capture on small pile (<=2 cards, <=1 visible pt)
  jackCapturePileSizeSum: number;
  jackCapturePilePtsSum: number;
  mediumPilePasses: number; // Passed on pile with >=4 cards or >=2 visible pts
  emptyTablePlays: number;
  emptyTablePointDrops: number; // Dropped A / ♣2 / ♦10 on empty table
  emptyTableJackDrops: number;
  emptyTableUnseenRankSum: number; // Sum of remaining publicly unseen copies of played rank (0..3)
  nonCapturePileDrops: number;
  pointDropsOnPile: number; // Dropped A / ♣2 / ♦10 onto non-empty pile without capturing
}

export interface OpponentProfileSummary {
  observedMoves: number;
  confidence: number; // 0..1 Empirical Bayes confidence
  jackEagerness: number; // -1 (Jack hoarder) .. +1 (Early Jack sweeper)
  riskAppetite: number; // -1 (Cautious) .. +1 (High risk)
  styleLabel: string;
  adaptationNote: string;
}

export interface GameState {
  config: RuleConfig;
  handNumber: number;
  dealNumber: number;
  players: PlayerState[];
  currentPlayerIndex: number;
  startingPlayerIndex: number;
  deck: Card[];
  tablePile: Card[];
  initialHiddenCount: number;
  initialHiddenCards: Card[];
  initialPileCaptured: boolean;
  initialPileCapturerId: PlayerId | null;
  lastCapturerId: PlayerId | null;
  playedHistory: PlayedHistoryEntry[];
  /** Strictly public per-player behavioral counters accumulated across hands of the match */
  behaviorStats?: Record<PlayerId, PlayerBehaviorStats>;
  turnNumber: number;
  phase: 'playing' | 'awaiting-deal' | 'hand-over' | 'match-over';
  lastHandSummary: HandSummary | null;
  winnerId: PlayerId | 'draw' | null;
}

export interface MoveResult {
  state: GameState;
  playerId: PlayerId;
  card: Card;
  captureType: CaptureType;
  capturedCards: Card[];
  pistiBonus: number;
  revealedInitialHiddenCards: Card[] | null;
  needsDeal: boolean;
  handFinished: boolean;
  matchFinished: boolean;
}

/* ---------- AI & Tree Search Types ---------- */

export interface RankProbabilityInfo {
  rank: Rank;
  totalInDeck: number;
  seenCount: number;
  unseenCount: number;
  inOwnHandCount: number;
  opponentHasProbability: number; // Probability opponent holds >= 1 of this rank
  bayesianWeight: number; // 0..1 relative likelihood in opponent's current hand (1 = uniform prior)
}

export interface BeliefSummary {
  unseenPoolSize: number;
  opponentHandSize: number;
  deckRemainingSize: number;
  unseenJacks: number;
  diamond10Status: 'seen' | 'in-hand' | 'unseen';
  club2Status: 'seen' | 'in-hand' | 'unseen';
  topCardMatchProbability: number;
  ranks: RankProbabilityInfo[];
  knowsInitialHidden: boolean;
  exactEndgame: boolean;
  bayesianActive: boolean;
  ruledOutRanks: Rank[];
}

export interface TreeNodeSnapshot {
  id: string;
  label: string;
  maskedLabel?: string;
  card?: Card;
  actor: 'ai' | 'opponent' | 'chance' | 'root';
  score: number;
  depth: number;
  captureType?: CaptureType;
  pruned?: boolean;
  isChosen?: boolean;
  note?: string;
  visits?: number;
  winRate?: number;
  children: TreeNodeSnapshot[];
}

export interface CandidateEvaluation {
  card: Card;
  maskedLabel: string;
  score: number;
  immediateDelta: number;
  captureType: CaptureType;
  pistiRisk: number; // 0..1 risk of leaving opponent a pişti
  reason: string;
  principalVariation: string[];
  isChosen: boolean;
  visits?: number;
  winRate?: number;
}

export interface AggressionTelemetry {
  base: number; // Configured 0..100 slider value
  scorePressureBoost: number; // Dynamic boost added when AI is trailing in score
  effective: number; // Clamped 0..100 actually used in search
  scoreDeficit: number; // Points AI is behind (0 when tied or leading)
}

export interface MatchEquityTelemetry {
  winProbability: number; // 0..1 estimated AI match win probability after chosen move
  currentWinProbability: number; // 0..1 estimated baseline win probability before move
  mode: 'single-hand' | 'match';
}

export interface SearchTrace {
  forPlayerId: PlayerId;
  difficulty: Difficulty;
  engineMode?: AiEngineMode;
  aggression: AggressionTelemetry;
  matchEquity: MatchEquityTelemetry;
  opponentProfile?: OpponentProfileSummary;
  mlpActive?: boolean;
  algorithmName: string;
  depth: number;
  nodesEvaluated: number;
  determinizations: number;
  durationMs: number;
  exactEndgame: boolean;
  chosenCard: Card;
  candidates: CandidateEvaluation[];
  tree: TreeNodeSnapshot;
  belief: BeliefSummary;
  turnNumber: number;
  dealNumber: number;
}

/* ---------- Settings & Stats Types ---------- */

export interface AppSettings {
  difficulty: Difficulty;
  aiEngine: AiEngineMode; // 'tree-search' (Expectiminimax/PIMC/SO-ISMCTS) | 'dmc' (Tree-free Q-net + Exact Endgame)
  aggression: number; // 0..100 (0 = Çok Pasif, 50 = Normal, 100 = Çok Agresif)
  targetScore: TargetScore;
  jackPistiPoints: JackPistiRule;
  tableTheme: TableTheme;
  cardBack: CardBackStyle;
  gameSpeed: GameSpeed;
  soundEnabled: boolean;
}

export interface DifficultyStats {
  played: number;
  wins: number;
  losses: number;
  draws: number;
  highestScore: number;
  totalPisti: number;
  totalJackPisti: number;
}

export interface MatchRecord {
  id: string;
  dateIso: string;
  difficulty: Difficulty;
  targetScore: TargetScore;
  humanScore: number;
  aiScore: number;
  humanPisti: number;
  humanJackPisti: number;
  result: 'win' | 'loss' | 'draw';
  handsPlayed: number;
}

export interface StoredStats {
  byDifficulty: Record<Difficulty, DifficultyStats>;
  history: MatchRecord[];
}
