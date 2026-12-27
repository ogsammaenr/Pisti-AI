import {
  createDeck,
  getCardPoints,
  getCardsPoints,
  isClub2,
  isDiamond10,
  shuffleDeck,
} from './deck';
import type {
  CaptureType,
  Card,
  GameState,
  HandSummary,
  MoveResult,
  PlayerBehaviorStats,
  PlayerHandBreakdown,
  PlayerId,
  PlayerState,
  RuleConfig,
} from './types';

export function createEmptyBehaviorStats(): PlayerBehaviorStats {
  return {
    totalMoves: 0,
    jackCaptures: 0,
    earlyJackCaptures: 0,
    jackCapturePileSizeSum: 0,
    jackCapturePilePtsSum: 0,
    mediumPilePasses: 0,
    emptyTablePlays: 0,
    emptyTablePointDrops: 0,
    emptyTableJackDrops: 0,
    emptyTableUnseenRankSum: 0,
    nonCapturePileDrops: 0,
    pointDropsOnPile: 0,
  };
}

export const DEFAULT_RULE_CONFIG: RuleConfig = {
  mode: '1v1',
  targetScore: 101,
  jackPistiPoints: 20,
  allowInitialPilePisti: false,
};

export interface CreateMatchOptions {
  config?: Partial<RuleConfig>;
  humanName?: string;
  aiName?: string;
  startingPlayerIndex?: number;
  rng?: () => number;
  customDeck?: Card[];
}

export function createNewMatch(options: CreateMatchOptions = {}): GameState {
  const config: RuleConfig = {
    ...DEFAULT_RULE_CONFIG,
    ...options.config,
  };

  const basePlayers: PlayerState[] = [
    {
      id: 'human',
      name: options.humanName ?? 'Sen',
      isAI: false,
      teamId: 0,
      hand: [],
      captured: [],
      normalPistiCount: 0,
      jackPistiCount: 0,
      pistiCards: [],
      totalScore: 0,
    },
    {
      id: 'ai',
      name: options.aiName ?? 'Yapay Zeka',
      isAI: true,
      teamId: 1,
      hand: [],
      captured: [],
      normalPistiCount: 0,
      jackPistiCount: 0,
      pistiCards: [],
      totalScore: 0,
    },
  ];

  const startingPlayerIndex = options.startingPlayerIndex ?? 0;

  return startNewHand({
    config,
    players: basePlayers,
    handNumber: 1,
    startingPlayerIndex,
    rng: options.rng,
    customDeck: options.customDeck,
  });
}

export interface StartNewHandOptions {
  config: RuleConfig;
  players: PlayerState[];
  handNumber: number;
  startingPlayerIndex: number;
  behaviorStats?: Record<PlayerId, PlayerBehaviorStats>;
  rng?: () => number;
  customDeck?: Card[];
}

export function startNewHand(options: StartNewHandOptions): GameState {
  const deck = options.customDeck ? [...options.customDeck] : shuffleDeck(createDeck(), options.rng);

  // Deal 4 cards to table: first 3 face-down (hidden), 4th face-up (top)
  const initialTable = deck.splice(0, 4);
  const initialHiddenCards = initialTable.slice(0, 3);

  const players: PlayerState[] = options.players.map((p) => ({
    ...p,
    hand: deck.splice(0, 4),
    captured: [],
    normalPistiCount: 0,
    jackPistiCount: 0,
    pistiCards: [],
  }));

  const normalizedStarter =
    ((options.startingPlayerIndex % players.length) + players.length) % players.length;

  const behaviorStats: Record<PlayerId, PlayerBehaviorStats> = {};
  for (const p of players) {
    behaviorStats[p.id] = options.behaviorStats?.[p.id]
      ? { ...options.behaviorStats[p.id] }
      : createEmptyBehaviorStats();
  }

  return {
    config: options.config,
    handNumber: options.handNumber,
    dealNumber: 1,
    players,
    currentPlayerIndex: normalizedStarter,
    startingPlayerIndex: normalizedStarter,
    deck,
    tablePile: initialTable,
    initialHiddenCount: 3,
    initialHiddenCards,
    initialPileCaptured: false,
    initialPileCapturerId: null,
    lastCapturerId: null,
    playedHistory: [],
    behaviorStats,
    turnNumber: 0,
    phase: 'playing',
    lastHandSummary: null,
    winnerId: null,
  };
}

export function startNextHandFromState(
  state: GameState,
  rng?: () => number,
  customDeck?: Card[],
): GameState {
  const nextStarter = (state.startingPlayerIndex + 1) % state.players.length;
  return startNewHand({
    config: state.config,
    players: state.players,
    handNumber: state.handNumber + 1,
    startingPlayerIndex: nextStarter,
    behaviorStats: state.behaviorStats,
    rng,
    customDeck,
  });
}

/**
 * Determine whether playing `card` on `tablePile` captures cards and whether it is a Pişti.
 */
export function evaluatePlayOnPile(
  card: Card,
  tablePile: readonly Card[],
  config: RuleConfig,
  isInitialUncapturedPile: boolean,
): { captureType: CaptureType; pistiBonus: number } {
  if (tablePile.length === 0) {
    return { captureType: 'none', pistiBonus: 0 };
  }

  const topCard = tablePile[tablePile.length - 1];
  const isRankMatch = card.rank === topCard.rank;
  const isJack = card.rank === 'J';

  if (!isRankMatch && !isJack) {
    return { captureType: 'none', pistiBonus: 0 };
  }

  // Single card on table -> Pişti eligibility
  const isSingleCard = tablePile.length === 1;
  const eligibleForPisti =
    isSingleCard || (isInitialUncapturedPile && config.allowInitialPilePisti);

  if (eligibleForPisti && isRankMatch) {
    if (card.rank === 'J' && topCard.rank === 'J') {
      if (config.jackPistiPoints > 0) {
        return { captureType: 'jack-pisti', pistiBonus: config.jackPistiPoints };
      }
      return { captureType: 'capture', pistiBonus: 0 };
    }
    return { captureType: 'pisti', pistiBonus: 10 };
  }

  // Jack on single non-Jack card is a regular capture, NOT a Pişti
  return { captureType: 'capture', pistiBonus: 0 };
}

export function dealNextRound(state: GameState): GameState {
  if (state.deck.length === 0) return state;

  const deck = [...state.deck];
  const players = state.players.map((p) => {
    const dealt = deck.splice(0, Math.min(4, deck.length));
    return {
      ...p,
      hand: [...p.hand, ...dealt],
    };
  });

  return {
    ...state,
    deck,
    players,
    dealNumber: state.dealNumber + 1,
    phase: 'playing',
  };
}

export function scoreCompletedHand(
  state: GameState,
  remainingTableCardsCount: number,
  remainingTableAwardedTo: PlayerId | null,
): { players: PlayerState[]; summary: HandSummary } {
  // Determine card majority (strictly highest captured count among all players; in 1v1 > 26)
  let maxCaptured = -1;
  let majorityWinnerId: PlayerId | null = null;
  let tieForMax = false;

  for (const p of state.players) {
    if (p.captured.length > maxCaptured) {
      maxCaptured = p.captured.length;
      majorityWinnerId = p.id;
      tieForMax = false;
    } else if (p.captured.length === maxCaptured) {
      tieForMax = true;
    }
  }
  if (tieForMax || maxCaptured <= 0) {
    majorityWinnerId = null;
  }

  const breakdowns: PlayerHandBreakdown[] = [];
  const updatedPlayers: PlayerState[] = state.players.map((p) => {
    let acesCount = 0;
    let jacksCount = 0;
    let hasClub2 = false;
    let hasDiamond10 = false;

    for (const c of p.captured) {
      if (c.rank === 'A') acesCount++;
      if (c.rank === 'J') jacksCount++;
      if (isClub2(c)) hasClub2 = true;
      if (isDiamond10(c)) hasDiamond10 = true;
    }

    const acesPoints = acesCount * 1;
    const jacksPoints = jacksCount * 1;
    const club2Points = hasClub2 ? 2 : 0;
    const diamond10Points = hasDiamond10 ? 3 : 0;
    const hasCardMajority = p.id === majorityWinnerId;
    const cardMajorityPoints = hasCardMajority ? 3 : 0;
    const normalPistiPoints = p.normalPistiCount * 10;
    const jackPistiPoints = p.jackPistiCount * state.config.jackPistiPoints;

    const handTotal =
      acesPoints +
      jacksPoints +
      club2Points +
      diamond10Points +
      cardMajorityPoints +
      normalPistiPoints +
      jackPistiPoints;

    const cumulativeTotal = p.totalScore + handTotal;

    breakdowns.push({
      playerId: p.id,
      playerName: p.name,
      acesCount,
      acesPoints,
      jacksCount,
      jacksPoints,
      hasClub2,
      club2Points,
      hasDiamond10,
      diamond10Points,
      capturedCount: p.captured.length,
      hasCardMajority,
      cardMajorityPoints,
      normalPistiCount: p.normalPistiCount,
      normalPistiPoints,
      jackPistiCount: p.jackPistiCount,
      jackPistiPoints,
      handTotal,
      cumulativeTotal,
    });

    return {
      ...p,
      totalScore: cumulativeTotal,
    };
  });

  // Check match end condition
  let matchFinished = false;
  let winnerId: PlayerId | 'draw' | null = null;

  if (state.config.targetScore === 0) {
    // Single hand mode
    matchFinished = true;
    const sorted = [...updatedPlayers].sort((a, b) => b.totalScore - a.totalScore);
    if (sorted.length >= 2 && sorted[0].totalScore === sorted[1].totalScore) {
      winnerId = 'draw';
    } else {
      winnerId = sorted[0].id;
    }
  } else {
    const target = state.config.targetScore;
    const reachedTarget = updatedPlayers.some((p) => p.totalScore >= target);
    if (reachedTarget) {
      const sorted = [...updatedPlayers].sort((a, b) => b.totalScore - a.totalScore);
      if (sorted.length >= 2 && sorted[0].totalScore === sorted[1].totalScore) {
        // Tie above target -> extra tiebreaker hand
        matchFinished = false;
        winnerId = null;
      } else {
        matchFinished = true;
        winnerId = sorted[0].id;
      }
    }
  }

  return {
    players: updatedPlayers,
    summary: {
      handNumber: state.handNumber,
      breakdowns,
      remainingTableCardsCount,
      remainingTableAwardedTo,
      matchFinished,
      winnerId,
    },
  };
}

export interface ApplyMoveOptions {
  autoDeal?: boolean;
}

export function applyMove(
  state: GameState,
  playerId: PlayerId,
  cardId: string,
  options: ApplyMoveOptions = { autoDeal: true },
): MoveResult {
  if (state.phase !== 'playing') {
    throw new Error(`Cannot play a move in phase "${state.phase}"`);
  }

  const currentPlayer = state.players[state.currentPlayerIndex];
  if (!currentPlayer || currentPlayer.id !== playerId) {
    throw new Error(
      `It is ${currentPlayer?.id ?? 'unknown'}'s turn, not ${playerId}'s turn`,
    );
  }

  const cardIndex = currentPlayer.hand.findIndex((c) => c.id === cardId);
  if (cardIndex === -1) {
    throw new Error(`Card ${cardId} not found in ${playerId}'s hand`);
  }

  const card = currentPlayer.hand[cardIndex];
  const nextHand = [
    ...currentPlayer.hand.slice(0, cardIndex),
    ...currentPlayer.hand.slice(cardIndex + 1),
  ];

  const isInitialUncaptured = !state.initialPileCaptured;
  const topRankBefore =
    state.tablePile.length > 0
      ? state.tablePile[state.tablePile.length - 1].rank
      : null;
  const pileSizeBefore = state.tablePile.length;
  // Strictly count only visible table cards so hidden initial 3 cards are never leaked into history
  const visibleTableSlice = isInitialUncaptured
    ? state.tablePile.slice(state.initialHiddenCount)
    : state.tablePile;
  const visiblePilePointsBefore = getCardsPoints(visibleTableSlice);

  const { captureType, pistiBonus } = evaluatePlayOnPile(
    card,
    state.tablePile,
    state.config,
    isInitialUncaptured,
  );

  let nextTablePile: Card[];
  let capturedCards: Card[] = [];
  let nextInitialHiddenCount = state.initialHiddenCount;
  let nextInitialPileCaptured = state.initialPileCaptured;
  let nextInitialPileCapturerId = state.initialPileCapturerId;
  let nextLastCapturerId = state.lastCapturerId;
  let revealedInitialHiddenCards: Card[] | null = null;

  if (captureType !== 'none') {
    capturedCards = [...state.tablePile, card];
    nextTablePile = [];
    nextLastCapturerId = playerId;

    if (!state.initialPileCaptured) {
      nextInitialPileCaptured = true;
      nextInitialHiddenCount = 0;
      nextInitialPileCapturerId = playerId;
      revealedInitialHiddenCards = [...state.initialHiddenCards];
    }
  } else {
    nextTablePile = [...state.tablePile, card];
  }

  const nextPlayers: PlayerState[] = state.players.map((p, idx) => {
    if (idx !== state.currentPlayerIndex) return p;
    return {
      ...p,
      hand: nextHand,
      captured: captureType !== 'none' ? [...p.captured, ...capturedCards] : p.captured,
      normalPistiCount:
        captureType === 'pisti' ? p.normalPistiCount + 1 : p.normalPistiCount,
      jackPistiCount:
        captureType === 'jack-pisti' ? p.jackPistiCount + 1 : p.jackPistiCount,
      pistiCards:
        captureType === 'pisti' || captureType === 'jack-pisti'
          ? [...p.pistiCards, { card, isJackPisti: captureType === 'jack-pisti' }]
          : p.pistiCards,
    };
  });

  const nextTurnNumber = state.turnNumber + 1;
  const nextHistory = [
    ...state.playedHistory,
    {
      playerId,
      card,
      captureType,
      dealNumber: state.dealNumber,
      turnNumber: nextTurnNumber,
      topRankBefore,
      pileSizeBefore,
      visiblePilePointsBefore,
    },
  ];

  // Update strictly public match-wide behavioral stats for Adaptive Opponent Profiling
  const prevBehavior = state.behaviorStats?.[playerId] ?? createEmptyBehaviorStats();
  const nextPlayerBehavior: PlayerBehaviorStats = {
    ...prevBehavior,
    totalMoves: prevBehavior.totalMoves + 1,
  };
  const cardPts = getCardPoints(card);

  const hadOtherCardChoice = currentPlayer.hand.length >= 2;

  if (pileSizeBefore === 0) {
    // Publicly observed empty-table play (only informative when player had >= 2 cards to choose from)
    if (hadOtherCardChoice) {
      nextPlayerBehavior.emptyTablePlays += 1;
      if (card.rank === 'J') {
        nextPlayerBehavior.emptyTableJackDrops += 1;
      } else if (cardPts > 0) {
        nextPlayerBehavior.emptyTablePointDrops += 1;
      }
      // Count how many other copies of `card.rank` were ALREADY publicly seen in playedHistory
      let publiclySeenSameRank = 0;
      for (const h of state.playedHistory) {
        if (h.card.rank === card.rank) publiclySeenSameRank++;
      }
      const publiclyUnseenCopies = Math.max(0, 3 - publiclySeenSameRank);
      nextPlayerBehavior.emptyTableUnseenRankSum += publiclyUnseenCopies;
    }
  } else if (captureType === 'capture' && card.rank === 'J' && topRankBefore !== 'J') {
    // Ignore forced last-card Jack plays (holding a Jack to the last card is actually Jack-hoarding!)
    if (hadOtherCardChoice) {
      nextPlayerBehavior.jackCaptures += 1;
      nextPlayerBehavior.jackCapturePileSizeSum += pileSizeBefore;
      nextPlayerBehavior.jackCapturePilePtsSum += visiblePilePointsBefore;
      if (pileSizeBefore <= 2 && visiblePilePointsBefore <= 1) {
        nextPlayerBehavior.earlyJackCaptures += 1;
      }
    } else {
      // Holding Jack all the way to the final card of the deal counts as cautious/hoarding signal
      nextPlayerBehavior.mediumPilePasses += 1;
    }
  } else if (captureType === 'none' && hadOtherCardChoice) {
    nextPlayerBehavior.nonCapturePileDrops += 1;
    if (cardPts > 0 && card.rank !== 'J') {
      nextPlayerBehavior.pointDropsOnPile += 1;
    }
    if (pileSizeBefore >= 4 || visiblePilePointsBefore >= 2) {
      nextPlayerBehavior.mediumPilePasses += 1;
    }
  }

  const nextBehaviorStats: Record<PlayerId, PlayerBehaviorStats> = {
    ...(state.behaviorStats ?? {}),
    [playerId]: nextPlayerBehavior,
  };

  const nextPlayerIndex = (state.currentPlayerIndex + 1) % nextPlayers.length;
  const allHandsEmpty = nextPlayers.every((p) => p.hand.length === 0);

  let nextState: GameState = {
    ...state,
    players: nextPlayers,
    currentPlayerIndex: nextPlayerIndex,
    tablePile: nextTablePile,
    initialHiddenCount: nextInitialHiddenCount,
    initialPileCaptured: nextInitialPileCaptured,
    initialPileCapturerId: nextInitialPileCapturerId,
    lastCapturerId: nextLastCapturerId,
    playedHistory: nextHistory,
    behaviorStats: nextBehaviorStats,
    turnNumber: nextTurnNumber,
  };

  let needsDeal = false;
  let handFinished = false;
  let matchFinished = false;

  if (allHandsEmpty) {
    if (nextState.deck.length > 0) {
      if (options.autoDeal !== false) {
        nextState = dealNextRound(nextState);
      } else {
        needsDeal = true;
        nextState = {
          ...nextState,
          phase: 'awaiting-deal',
        };
      }
    } else {
      // Hand is over! Award any remaining table cards to lastCapturerId
      handFinished = true;
      const remainingTableCardsCount = nextState.tablePile.length;
      const awardedTo = remainingTableCardsCount > 0 ? nextState.lastCapturerId : null;

      if (remainingTableCardsCount > 0 && awardedTo) {
        nextState = {
          ...nextState,
          players: nextState.players.map((p) =>
            p.id === awardedTo
              ? { ...p, captured: [...p.captured, ...nextState.tablePile] }
              : p,
          ),
          tablePile: [],
          initialHiddenCount: 0,
        };
      } else {
        nextState = {
          ...nextState,
          tablePile: [],
          initialHiddenCount: 0,
        };
      }

      const { players: scoredPlayers, summary } = scoreCompletedHand(
        nextState,
        remainingTableCardsCount,
        awardedTo,
      );

      matchFinished = summary.matchFinished;
      nextState = {
        ...nextState,
        players: scoredPlayers,
        phase: matchFinished ? 'match-over' : 'hand-over',
        lastHandSummary: summary,
        winnerId: summary.winnerId,
      };
    }
  }

  return {
    state: nextState,
    playerId,
    card,
    captureType,
    capturedCards,
    pistiBonus,
    revealedInitialHiddenCards,
    needsDeal,
    handFinished,
    matchFinished,
  };
}

export function getPlayerById(state: GameState, playerId: PlayerId): PlayerState {
  const found = state.players.find((p) => p.id === playerId);
  if (!found) {
    throw new Error(`Player ${playerId} not found`);
  }
  return found;
}

export function getOpponent(state: GameState, playerId: PlayerId): PlayerState {
  const found = state.players.find((p) => p.id !== playerId);
  if (!found) {
    throw new Error(`Opponent for ${playerId} not found`);
  }
  return found;
}
