import { formatCardShort, getCardPoints, getCardsPoints } from '../engine/deck';
import { evaluatePlayOnPile, getOpponent, getPlayerById } from '../engine/rules';
import type {
  AiEngineMode,
  CandidateEvaluation,
  CaptureType,
  Card,
  Difficulty,
  GameState,
  PlayerId,
  SearchTrace,
  TreeNodeSnapshot,
} from '../engine/types';
import {
  binomial,
  buildBeliefState,
  createPrng,
  probAtLeastOne,
  sampleOpponentHands,
  type BeliefState,
} from './belief';
import {
  applySimMove,
  buildAggressionProfile,
  computeEffectiveAggression,
  computeMatchWinProbability,
  computePistiRiskForPlay,
  DEFAULT_AGGRESSION_PROFILE,
  evaluateSimState,
  getAggressionLabel,
  type AggressionProfile,
  type BaseEvalWeights,
  type SimState,
} from './evaluator';
import { runDmcMoveSelection, type CompiledDmcModel } from './dmc';
import { runIsMctsSearch } from './ismcts';
import { DEFAULT_MLP_MODEL, type CompiledMlpModel } from './mlpValue';
import {
  applyOpponentCounterProfile,
  buildAdaptiveOpponentModel,
} from './opponentModel';

export interface SearchConfig {
  difficulty: Difficulty;
  engineMode?: AiEngineMode; // 'tree-search' (default) | 'dmc' (Tree-free Q-net + Exact Endgame)
  aggression?: number; // 0..100 (default 50 = Normal)
  enableScorePressure?: boolean; // default true
  useBayesianBelief?: boolean; // default true for hard & master
  useMatchEquity?: boolean; // default true for intermediate, hard & master
  useOpponentModel?: boolean; // default true for hard & master (adaptive live profiling)
  useMlpValue?: boolean; // default true for hard & master when trained MLP weights are active
  mlpModel?: CompiledMlpModel; // optional MLP model override for benchmarking/validation
  dmcModel?: CompiledDmcModel; // optional DMC Q-network override for benchmarking/validation
  useIsMcts?: boolean; // default true for master (outside exact endgame)
  ismctsIterations?: number; // default 1800 for master SO-ISMCTS
  pimcSamples?: number; // optional PIMC sample-count override for fast offline tuning
  baseWeights?: BaseEvalWeights; // optional weight override for CMA-ES tuning / benchmarking
  seed?: number;
}

interface InternalStats {
  nodesEvaluated: number;
  maxDepthReached: number;
}

/**
 * Create a sanitized table pile for the AI's simulation so it NEVER peeks at the 3 initial hidden cards
 * if it doesn't legally know them.
 */
function buildLegalTablePile(state: GameState, belief: BeliefState): Card[] {
  if (!state.initialPileCaptured && !belief.knowsInitialHidden) {
    // Replace the 3 unknown face-down cards with neutral 0-point placeholders so AI cannot cheat!
    const placeholders: Card[] = [
      { id: 'hidden-0', suit: 'clubs', rank: '3' },
      { id: 'hidden-1', suit: 'hearts', rank: '4' },
      { id: 'hidden-2', suit: 'spades', rank: '5' },
    ];
    return [...placeholders, ...state.tablePile.slice(state.initialHiddenCount)];
  }
  return [...state.tablePile];
}

function getKnownCapturedPoints(
  state: GameState,
  playerId: PlayerId,
  perspectiveId: PlayerId,
): number {
  const player = getPlayerById(state, playerId);
  const pistiPts =
    player.normalPistiCount * 10 +
    player.jackPistiCount * state.config.jackPistiPoints;

  if (playerId === perspectiveId) {
    return getCardsPoints(player.captured) + pistiPts;
  }

  // Opponent's captured points: exclude hidden initial 3 cards if perspective doesn't know them
  if (
    state.initialPileCaptured &&
    state.initialPileCapturerId === playerId &&
    perspectiveId !== playerId
  ) {
    const hiddenIds = new Set(state.initialHiddenCards.map((c) => c.id));
    let pts = 0;
    for (const c of player.captured) {
      if (!hiddenIds.has(c.id)) pts += getCardPoints(c);
    }
    return pts + 0.75 + pistiPts; // Expected value of 3 random cards (~0.75 pts)
  }

  return getCardsPoints(player.captured) + pistiPts;
}

function buildBaseSimState(
  state: GameState,
  perspectiveId: PlayerId,
  belief: BeliefState,
  oppHand: Card[],
  useBayesian: boolean,
  useMatchEquity: boolean,
  useMlpValue: boolean,
  mlpModel?: CompiledMlpModel,
): SimState {
  const self = getPlayerById(state, perspectiveId);
  const opp = getOpponent(state, perspectiveId);

  return {
    myHand: [...self.hand],
    oppHand: [...oppHand],
    pile: buildLegalTablePile(state, belief),
    pileIsInitial: !state.initialPileCaptured,
    myPoints: getKnownCapturedPoints(state, self.id, perspectiveId),
    oppPoints: getKnownCapturedPoints(state, opp.id, perspectiveId),
    myMatchBaseScore: self.totalScore,
    oppMatchBaseScore: opp.totalScore,
    myCapturedCount: self.captured.length,
    oppCapturedCount: opp.captured.length,
    lastCapturer:
      state.lastCapturerId === self.id
        ? 0
        : state.lastCapturerId === opp.id
          ? 1
          : -1,
    turn: 0,
    isFinalDeal: state.deck.length === 0,
    remainingDeckCards: state.deck.length,
    config: state.config,
    unseenByRank: { ...belief.unseenByRank },
    unseenPoolSize: belief.unseenPool.length,
    oppRankWeights: useBayesian && belief.bayesianActive ? belief.bayesianRankWeights : undefined,
    useMatchEquity,
    useMlpValue,
    mlpModel,
  };
}

/**
 * Move ordering heuristic for Alpha-Beta efficiency (captures & Piştis first).
 */
function orderMoveIndices(sim: SimState): number[] {
  const hand = sim.turn === 0 ? sim.myHand : sim.oppHand;
  const indices = hand.map((_, i) => i);
  if (sim.pile.length === 0) {
    // Non-Jacks first when table is empty (preserve Jacks)
    indices.sort((a, b) => {
      const ca = hand[a];
      const cb = hand[b];
      const sa = ca.rank === 'J' ? -10 : -getCardPoints(ca);
      const sb = cb.rank === 'J' ? -10 : -getCardPoints(cb);
      return sb - sa;
    });
    return indices;
  }

  const top = sim.pile[sim.pile.length - 1];
  indices.sort((a, b) => {
    const ca = hand[a];
    const cb = hand[b];
    const pa =
      ca.rank === top.rank ? 100 : ca.rank === 'J' ? 60 : -getCardPoints(ca);
    const pb =
      cb.rank === top.rank ? 100 : cb.rank === 'J' ? 60 : -getCardPoints(cb);
    return pb - pa;
  });
  return indices;
}

/**
 * Alpha-Beta Minimax on a determinized world (used by Hard & Master PIMC).
 */
function alphaBeta(
  sim: SimState,
  depth: number,
  maxDepth: number,
  alpha: number,
  beta: number,
  stats: InternalStats,
  useCardCounting: boolean,
  profile: AggressionProfile,
): { score: number; pv: Card[] } {
  stats.nodesEvaluated++;
  if (depth > stats.maxDepthReached) stats.maxDepthReached = depth;

  const handsEmpty = sim.myHand.length === 0 && sim.oppHand.length === 0;
  const currentHand = sim.turn === 0 ? sim.myHand : sim.oppHand;

  if (handsEmpty || currentHand.length === 0 || depth >= maxDepth) {
    return { score: evaluateSimState(sim, useCardCounting, profile), pv: [] };
  }

  const ordered = orderMoveIndices(sim);
  let bestPv: Card[] = [];

  if (sim.turn === 0) {
    let best = -Infinity;
    for (const idx of ordered) {
      const card = sim.myHand[idx];
      const { next } = applySimMove(sim, idx, false);
      const res = alphaBeta(
        next,
        depth + 1,
        maxDepth,
        alpha,
        beta,
        stats,
        useCardCounting,
        profile,
      );
      if (res.score > best) {
        best = res.score;
        bestPv = [card, ...res.pv];
      }
      if (best > alpha) alpha = best;
      if (beta <= alpha) break;
    }
    return { score: best, pv: bestPv };
  } else {
    let best = Infinity;
    for (const idx of ordered) {
      const card = sim.oppHand[idx];
      const { next } = applySimMove(sim, idx, true);
      const res = alphaBeta(
        next,
        depth + 1,
        maxDepth,
        alpha,
        beta,
        stats,
        useCardCounting,
        profile,
      );
      if (res.score < best) {
        best = res.score;
        bestPv = [card, ...res.pv];
      }
      if (best < beta) beta = best;
      if (beta <= alpha) break;
    }
    return { score: best, pv: bestPv };
  }
}

/**
 * Risk-aware Bayesian-weighted aggregation of determinized world scores for PIMC.
 * - Normal (pimcTailBlend = 0): exact Bayesian posterior expectation Σ w_i * s_i
 * - Aggressive (pimcTailBlend > 0): blends posterior mean with optimistic upper-tail (top 25% mass)
 * - Passive (pimcTailBlend < 0): blends posterior mean with defensive lower-tail CVaR (bottom 25% mass)
 */
function aggregatePimcWorldScores(
  worldScores: readonly number[],
  worldWeights: readonly number[],
  profile: AggressionProfile,
): number {
  if (worldScores.length === 0) return 0;
  let mean = 0;
  let weightSum = 0;
  for (let i = 0; i < worldScores.length; i++) {
    const w = worldWeights[i] ?? 1 / worldScores.length;
    mean += worldScores[i] * w;
    weightSum += w;
  }
  if (weightSum > 0) mean /= weightSum;

  const blend = profile.pimcTailBlend;
  if (worldScores.length <= 1 || Math.abs(blend) < 0.001) {
    return mean;
  }

  const pairs = worldScores
    .map((score, idx) => ({
      score,
      weight: weightSum > 0 ? (worldWeights[idx] ?? 0) / weightSum : 1 / worldScores.length,
    }))
    .sort((a, b) => a.score - b.score);

  const tailMassTarget = 0.25;

  if (blend > 0) {
    // Upper-tail weighted mean (top 25% probability mass)
    let remMass = tailMassTarget;
    let tailSum = 0;
    let usedMass = 0;
    for (let i = pairs.length - 1; i >= 0 && remMass > 1e-9; i--) {
      const take = Math.min(remMass, pairs[i].weight);
      tailSum += pairs[i].score * take;
      usedMass += take;
      remMass -= take;
    }
    const upperTail = usedMass > 0 ? tailSum / usedMass : mean;
    return mean * (1 - blend) + upperTail * blend;
  } else {
    // Lower-tail weighted mean (bottom 25% CVaR probability mass)
    let remMass = tailMassTarget;
    let tailSum = 0;
    let usedMass = 0;
    for (let i = 0; i < pairs.length && remMass > 1e-9; i++) {
      const take = Math.min(remMass, pairs[i].weight);
      tailSum += pairs[i].score * take;
      usedMass += take;
      remMass -= take;
    }
    const lowerTail = usedMass > 0 ? tailSum / usedMass : mean;
    const weight = -blend;
    return mean * (1 - weight) + lowerTail * weight;
  }
}

/**
 * Small root-level tactical style bias so aggression meaningfully guides close tempo
 * decisions (e.g., early Jack sweep vs hoarding Jack within a 4-card deal) without
 * overriding exact endgame wins or obvious Piştis.
 */
function computeRootStyleBias(
  card: Card,
  captureType: CaptureType,
  tablePile: readonly Card[],
  handSize: number,
  exactEndgame: boolean,
  profile: AggressionProfile,
): number {
  if (exactEndgame || Math.abs(profile.normalized) < 0.01) return 0;

  const a = profile.normalized;
  if (captureType === 'pisti' || captureType === 'jack-pisti') {
    return a > 0 ? a * 0.45 : 0;
  }

  if (captureType === 'capture') {
    if (card.rank === 'J' && handSize >= 2) {
      const pilePts = getCardsPoints(tablePile);
      // Small / low-point pile: aggressive sweeps early for tempo & card majority,
      // passive prefers holding Jack for a richer pile later in the deal.
      if (tablePile.length <= 3 && pilePts <= 1) {
        return a * 0.95;
      }
      return a * 0.35;
    }
    return a > 0 ? a * 0.25 : 0;
  }

  return 0;
}

/**
 * Expectiminimax (used by Beginner & Intermediate).
 * Explicitly models opponent turn as probabilistic Chance branches:
 * 1) Opponent matches top card (Pişti or capture)
 * 2) Opponent plays a Jack (capture)
 * 3) Opponent plays a non-matching card (drops to pile)
 */
function expectiminimax(
  sim: SimState,
  depth: number,
  maxDepth: number,
  stats: InternalStats,
  useCardCounting: boolean,
  buildTree: boolean,
  profile: AggressionProfile,
): { score: number; node?: TreeNodeSnapshot; pv: string[] } {
  stats.nodesEvaluated++;
  if (depth > stats.maxDepthReached) stats.maxDepthReached = depth;

  if (depth >= maxDepth || (sim.turn === 0 && sim.myHand.length === 0)) {
    const val = evaluateSimState(sim, useCardCounting, profile);
    return { score: val, pv: [] };
  }

  if (sim.turn === 0) {
    // Maximizing player node
    let bestScore = -Infinity;
    let bestPv: string[] = [];
    const children: TreeNodeSnapshot[] = [];

    for (let i = 0; i < sim.myHand.length; i++) {
      const card = sim.myHand[i];
      const { next, captureType } = applySimMove(sim, i, false);
      const res = expectiminimax(
        next,
        depth + 1,
        maxDepth,
        stats,
        useCardCounting,
        buildTree && depth < 2,
        profile,
      );
      if (res.score > bestScore) {
        bestScore = res.score;
        bestPv = [formatCardShort(card), ...res.pv];
      }
      if (buildTree) {
        children.push({
          id: `em-ai-${depth}-${card.id}`,
          label: formatCardShort(card),
          card,
          actor: 'ai',
          score: Number(res.score.toFixed(2)),
          depth: depth + 1,
          captureType,
          children: res.node?.children ?? [],
        });
      }
    }

    return {
      score: bestScore,
      pv: bestPv,
      node: buildTree
        ? {
            id: `em-root-${depth}`,
            label: 'Kök',
            actor: 'root',
            score: Number(bestScore.toFixed(2)),
            depth,
            children,
          }
        : undefined,
    };
  }

  // Opponent / Chance node (sim.turn === 1)
  if (sim.oppHand.length === 0) {
    // Opponent has no cards left in this deal -> evaluate directly
    const val = evaluateSimState(sim, useCardCounting, profile);
    return { score: val, pv: [] };
  }

  const oppDraws = sim.oppHand.length;
  const pool = Math.max(oppDraws, sim.unseenPoolSize);
  const children: TreeNodeSnapshot[] = [];

  if (sim.pile.length === 0) {
    // Table is empty -> opponent must drop a card (simulate typical neutral card drop)
    const neutralCard: Card = { id: 'opp-drop-7', suit: 'hearts', rank: '7' };
    const simCopy: SimState = {
      ...sim,
      oppHand: [neutralCard, ...sim.oppHand.slice(1)],
    };
    const { next } = applySimMove(simCopy, 0, false);
    const res = expectiminimax(
      next,
      depth + 1,
      maxDepth,
      stats,
      useCardCounting,
      false,
      profile,
    );
    if (buildTree) {
      children.push({
        id: `em-opp-drop-${depth}`,
        label: 'Boş masaya kart (%100)',
        actor: 'chance',
        score: Number(res.score.toFixed(2)),
        depth: depth + 1,
        note: 'Rakip boş masaya kart atar',
        children: [],
      });
    }
    return {
      score: res.score,
      pv: ['Rakip kart atar', ...res.pv],
      node: buildTree
        ? {
            id: `em-chance-${depth}`,
            label: 'Rakip Olasılıkları',
            actor: 'chance',
            score: Number(res.score.toFixed(2)),
            depth,
            children,
          }
        : undefined,
    };
  }

  const topCard = sim.pile[sim.pile.length - 1];
  const unseenMatches = useCardCounting ? sim.unseenByRank[topCard.rank] ?? 0 : 3;
  const unseenJacks = useCardCounting ? sim.unseenByRank['J'] ?? 0 : 4;

  const pMatch = probAtLeastOne(pool, unseenMatches, oppDraws);
  const pJackRaw = topCard.rank === 'J' ? 0 : probAtLeastOne(pool, unseenJacks, oppDraws);
  const pJack = (1 - pMatch) * pJackRaw;
  const pMiss = Math.max(0, 1 - pMatch - pJack);

  let expectedScore = 0;
  let primaryOppLabel = 'Pas / Normal Kart';
  let bestBranchWeight = -1;
  const branchScores: number[] = [];

  // Branch 1: Opponent matches topCard rank
  if (pMatch > 0.001) {
    const matchCard: Card = {
      id: `opp-match-${topCard.rank}`,
      suit: topCard.suit === 'spades' ? 'hearts' : 'spades',
      rank: topCard.rank,
    };
    const simMatch: SimState = {
      ...sim,
      oppHand: [matchCard, ...sim.oppHand.slice(1)],
    };
    const { next, captureType } = applySimMove(simMatch, 0, false);
    const res = expectiminimax(
      next,
      depth + 1,
      maxDepth,
      stats,
      useCardCounting,
      false,
      profile,
    );
    expectedScore += pMatch * res.score;
    branchScores.push(res.score);
    if (pMatch > bestBranchWeight) {
      bestBranchWeight = pMatch;
      primaryOppLabel =
        captureType === 'pisti'
          ? `Rakip Pişti (${Math.round(pMatch * 100)}%)`
          : captureType === 'jack-pisti'
            ? `Rakip Vale Pişti (${Math.round(pMatch * 100)}%)`
            : `Rakip Eşler (${Math.round(pMatch * 100)}%)`;
    }
    if (buildTree) {
      children.push({
        id: `em-opp-match-${depth}-${topCard.rank}`,
        label: `${topCard.rank} Eşleme (%${Math.round(pMatch * 100)})`,
        actor: 'opponent',
        score: Number(res.score.toFixed(2)),
        depth: depth + 1,
        captureType,
        note:
          captureType === 'pisti' || captureType === 'jack-pisti'
            ? 'Pişti riski!'
            : 'Yığını toplar',
        children: [],
      });
    }
  }

  // Branch 2: Opponent captures with Jack (when topCard is not Jack)
  if (pJack > 0.001) {
    const jackCard: Card = { id: 'opp-jack', suit: 'clubs', rank: 'J' };
    const simJack: SimState = {
      ...sim,
      oppHand: [jackCard, ...sim.oppHand.slice(1)],
    };
    const { next } = applySimMove(simJack, 0, false);
    const res = expectiminimax(
      next,
      depth + 1,
      maxDepth,
      stats,
      useCardCounting,
      false,
      profile,
    );
    expectedScore += pJack * res.score;
    branchScores.push(res.score);
    if (pJack > bestBranchWeight) {
      bestBranchWeight = pJack;
      primaryOppLabel = `Rakip Vale (${Math.round(pJack * 100)}%)`;
    }
    if (buildTree) {
      children.push({
        id: `em-opp-jack-${depth}`,
        label: `Vale ile Toplama (%${Math.round(pJack * 100)})`,
        actor: 'opponent',
        score: Number(res.score.toFixed(2)),
        depth: depth + 1,
        captureType: 'capture',
        note: 'Vale ile masayı alır',
        children: [],
      });
    }
  }

  // Branch 3: Opponent cannot capture -> drops non-matching card
  if (pMiss > 0.001) {
    const missRank = topCard.rank === '6' ? '8' : '6';
    const missCard: Card = { id: `opp-miss-${missRank}`, suit: 'hearts', rank: missRank };
    const simMiss: SimState = {
      ...sim,
      oppHand: [missCard, ...sim.oppHand.slice(1)],
    };
    const { next } = applySimMove(simMiss, 0, false);
    const res = expectiminimax(
      next,
      depth + 1,
      maxDepth,
      stats,
      useCardCounting,
      false,
      profile,
    );
    expectedScore += pMiss * res.score;
    branchScores.push(res.score);
    if (pMiss > bestBranchWeight) {
      bestBranchWeight = pMiss;
      primaryOppLabel = `Rakip Almaz (%${Math.round(pMiss * 100)})`;
    }
    if (buildTree) {
      children.push({
        id: `em-opp-miss-${depth}`,
        label: `Alamaz / Atar (%${Math.round(pMiss * 100)})`,
        actor: 'opponent',
        score: Number(res.score.toFixed(2)),
        depth: depth + 1,
        captureType: 'none',
        note: 'Yığın masada kalır',
        children: [],
      });
    }
  }

  // Apply risk attitude shift across chance outcomes
  let finalScore = expectedScore;
  if (branchScores.length > 1 && Math.abs(profile.expectimaxRiskShift) > 0.001) {
    const shift = profile.expectimaxRiskShift;
    if (shift > 0) {
      const bestOutcome = Math.max(...branchScores);
      finalScore = expectedScore + shift * (bestOutcome - expectedScore);
    } else {
      const worstOutcome = Math.min(...branchScores);
      finalScore = expectedScore - -shift * (expectedScore - worstOutcome);
    }
  }

  return {
    score: finalScore,
    pv: [primaryOppLabel],
    node: buildTree
      ? {
          id: `em-chance-${depth}`,
          label: 'Olası Yanıtlar',
          actor: 'chance',
          score: Number(finalScore.toFixed(2)),
          depth,
          children,
        }
      : undefined,
  };
}

function describeCandidateReason(
  card: Card,
  captureType: CaptureType,
  pistiRisk: number,
  tablePile: readonly Card[],
  belief: BeliefState,
): string {
  if (captureType === 'jack-pisti') return 'Vale Pişti fırsatı (+20 puan)!';
  if (captureType === 'pisti') return 'Tek karta Pişti (+10 puan)!';
  if (captureType === 'capture') {
    const pts = getCardsPoints(tablePile) + getCardPoints(card);
    if (card.rank === 'J') {
      return pts >= 3
        ? `Vale ile yüksek puanlı yığını toplar (+${pts} puan).`
        : `Vale ile ${tablePile.length + 1} kart toplar.`;
    }
    return pts >= 2
      ? `Eşleşerek +${pts} puan ve ${tablePile.length + 1} kart alır.`
      : `Eşleşerek ${tablePile.length + 1} kart toplar.`;
  }

  if (tablePile.length === 0) {
    const unseen = belief.unseenByRank[card.rank] ?? 0;
    if (unseen === 0) {
      return `Güvenli hamle: dışarıda başka ${card.rank} kalmadı (%0 pişti riski).`;
    }
    if (card.rank === 'J') {
      return 'Boş masaya Vale atmak yüksek risklidir.';
    }
    if (belief.bayesianActive && (belief.bayesianRankWeights[card.rank] ?? 1) <= 0.25) {
      return `Bayesian çıkarım: rakibin elinde ${card.rank} olma olasılığı çok düşük (risk %${Math.round(pistiRisk * 100)}).`;
    }
    return `Boş masaya bırakır (pişti riski %${Math.round(pistiRisk * 100)}).`;
  }

  const pts = getCardPoints(card);
  if (pts > 0) {
    return `Puanlı kartı (+${pts}) masaya bırakır.`;
  }
  return 'Düşük değerli kartı güvenle elden çıkarır.';
}

export function searchBestMove(
  state: GameState,
  perspectivePlayerId: PlayerId,
  config: SearchConfig,
): SearchTrace {
  const startTime = performance.now();
  const { difficulty } = config;
  const self = getPlayerById(state, perspectivePlayerId);
  const opponent = getOpponent(state, perspectivePlayerId);

  if (self.hand.length === 0) {
    throw new Error(`No legal moves for ${perspectivePlayerId}`);
  }

  const trackingMode =
    difficulty === 'beginner'
      ? 'none'
      : difficulty === 'intermediate'
        ? 'basic'
        : 'full';

  const useBayesian =
    config.useBayesianBelief ?? (difficulty === 'hard' || difficulty === 'master');
  const useMatchEquity = config.useMatchEquity ?? difficulty !== 'beginner';
  const useOpponentModel =
    config.useOpponentModel ?? (difficulty === 'hard' || difficulty === 'master');
  const activeMlpModel = config.mlpModel ?? DEFAULT_MLP_MODEL;
  const useMlpValue =
    (config.useMlpValue ?? (difficulty === 'hard' || difficulty === 'master')) &&
    activeMlpModel.blendWeight > 0;

  const opponentModel = buildAdaptiveOpponentModel(state, opponent.id, useOpponentModel);
  const belief = buildBeliefState(
    state,
    perspectivePlayerId,
    trackingMode,
    opponentModel.active
      ? {
          jackExponent: opponentModel.bayesianJackExponent,
          softFloor: opponentModel.bayesianSoftFloor,
        }
      : undefined,
  );
  const stats: InternalStats = { nodesEvaluated: 0, maxDepthReached: 0 };

  // Compute effective aggression including dynamic score pressure when trailing
  const myKnownHandPoints = getKnownCapturedPoints(state, self.id, perspectivePlayerId);
  const oppKnownHandPoints = getKnownCapturedPoints(state, opponent.id, perspectivePlayerId);
  const aggressionTelemetry = computeEffectiveAggression({
    baseAggression: config.aggression ?? 50,
    myTotalScore: self.totalScore,
    oppTotalScore: opponent.totalScore,
    myKnownHandPoints,
    oppKnownHandPoints,
    targetScore: state.config.targetScore,
    enableScorePressure: config.enableScorePressure ?? true,
  });
  const baseProfile: AggressionProfile =
    aggressionTelemetry.effective === 50 && !config.baseWeights
      ? DEFAULT_AGGRESSION_PROFILE
      : buildAggressionProfile(aggressionTelemetry.effective, config.baseWeights);
  const profile: AggressionProfile = applyOpponentCounterProfile(
    baseProfile,
    opponentModel,
  );

  const currentWinProbability = computeMatchWinProbability({
    myScore: self.totalScore + myKnownHandPoints,
    oppScore: opponent.totalScore + oppKnownHandPoints,
    targetScore: state.config.targetScore,
    remainingDeckCards: state.deck.length,
    remainingHandPlays: self.hand.length + opponent.hand.length,
    isExactHandEnd: false,
  });

  const seed =
    config.seed ??
    state.handNumber * 1009 +
      state.dealNumber * 131 +
      state.turnNumber * 37 +
      self.hand.length * 7;

  // Prepare candidate evaluations
  const scoresByCard = new Map<string, number>();
  const pvsByCard = new Map<string, string[]>();
  const visitsByCard = new Map<string, number>();
  const winRateByCard = new Map<string, number>();
  const treeChildren: TreeNodeSnapshot[] = [];

  let algorithmName = '';
  let determinizations = 1;
  let exactEndgame = false;

  const engineMode: AiEngineMode = config.engineMode ?? 'tree-search';
  const isMaster = difficulty === 'master';
  const isHard = difficulty === 'hard';
  const exactEndgameComboLimit = isMaster ? 48 : isHard ? 16 : 0;
  const canExactEndgame =
    exactEndgameComboLimit > 0 &&
    state.deck.length === 0 &&
    (opponent.hand.length === 0 ||
      belief.unseenPool.length <= opponent.hand.length ||
      binomial(belief.unseenPool.length, opponent.hand.length) <= exactEndgameComboLimit);

  const runDmcEngine = engineMode === 'dmc' && !canExactEndgame;
  const runMasterIsMcts =
    engineMode === 'tree-search' &&
    isMaster &&
    !canExactEndgame &&
    (config.useIsMcts ?? true);

  let directWinProb: number | null = null;

  if (runDmcEngine) {
    // Tree-search-free DouZero-style DMC Q(s, a) Network (+ Exact Endgame on Deal 6!)
    const dmcRes = runDmcMoveSelection({
      state,
      perspectiveId: perspectivePlayerId,
      difficulty,
      belief,
      profile,
      opponentModel,
      myKnownHandPts: myKnownHandPoints,
      oppKnownHandPts: oppKnownHandPoints,
      currentWinProb: currentWinProbability,
      useBayesian,
      useMatchEquity,
      dmcModel: config.dmcModel,
      seed,
    });

    algorithmName =
      difficulty === 'beginner'
        ? 'DMC Q(s, a) Sinir Ağı (Acemi)'
        : useBayesian
          ? 'DMC Q(s, a) Sinir Ağı (Ağaçsız) + Match Equity'
          : 'DMC Q(s, a) Sinir Ağı + Match Equity';
    determinizations = 1;
    stats.nodesEvaluated = self.hand.length;
    stats.maxDepthReached = 1;
    directWinProb = dmcRes.bestWinRate;

    for (const card of self.hand) {
      const info = dmcRes.candidates.get(card.id);
      const sc = info?.score ?? 0;
      const wr = info?.winRate ?? currentWinProbability;
      const qPts = info?.qPoints ?? 0;
      const capType = info?.captureType ?? 'none';

      scoresByCard.set(card.id, sc);
      pvsByCard.set(card.id, info?.pv ?? [formatCardShort(card)]);
      winRateByCard.set(card.id, wr);

      treeChildren.push({
        id: `root-cand-${card.id}`,
        label: formatCardShort(card),
        card,
        actor: 'ai',
        score: Number(sc.toFixed(2)),
        depth: 1,
        captureType: capType,
        winRate: Number(wr.toFixed(3)),
        children: [
          {
            id: `dmc-q-${card.id}`,
            label: `Q(s,a) ${qPts >= 0 ? '+' : ''}${qPts.toFixed(2)}`,
            actor: 'chance',
            score: Number(sc.toFixed(2)),
            depth: 2,
            captureType: capType,
            winRate: Number(wr.toFixed(3)),
            note: `Doğrudan sinir ağı tahmini · Kazanma %${Math.round(wr * 100)}`,
            children: [],
          },
        ],
      });
    }
  } else if (difficulty === 'beginner' || difficulty === 'intermediate') {
    const isBeginner = difficulty === 'beginner';
    const maxDepth = isBeginner ? 2 : 4;
    const useCounting = !isBeginner;
    algorithmName = isBeginner
      ? 'Sığ Expectiminimax (Hafızasız)'
      : useMatchEquity
        ? 'Expectiminimax + Match Equity'
        : 'Expectiminimax + Temel Kart Takibi';

    // Placeholder opponent hand of correct size for Expectiminimax
    const dummyOppHand = belief.unseenPool.slice(0, opponent.hand.length);
    const baseSim = buildBaseSimState(
      state,
      perspectivePlayerId,
      belief,
      dummyOppHand,
      useBayesian,
      useMatchEquity,
      useMlpValue,
      activeMlpModel,
    );
    const rng = createPrng(seed + 17);

    for (let i = 0; i < self.hand.length; i++) {
      const card = self.hand[i];
      const { next, captureType } = applySimMove(baseSim, i, false);
      const res = expectiminimax(next, 1, maxDepth, stats, useCounting, true, profile);

      // Beginner has mild stochastic error on non-Pişti moves so it feels natural & beatable
      let finalScore =
        res.score +
        computeRootStyleBias(
          card,
          captureType,
          state.tablePile,
          self.hand.length,
          false,
          profile,
        );
      if (isBeginner && captureType !== 'pisti' && captureType !== 'jack-pisti') {
        finalScore += (rng() - 0.5) * 3.4;
      }

      scoresByCard.set(card.id, finalScore);
      pvsByCard.set(card.id, [formatCardShort(card), ...res.pv]);

      treeChildren.push({
        id: `root-cand-${card.id}`,
        label: formatCardShort(card),
        card,
        actor: 'ai',
        score: Number(finalScore.toFixed(2)),
        depth: 1,
        captureType,
        children: res.node?.children ?? [],
      });
    }
  } else if (runMasterIsMcts) {
    // Master: Value-Guided Bayesian Single-Observer IS-MCTS + Match Equity!
    const requestedIterations = config.ismctsIterations ?? 1800;
    const mctsRes = runIsMctsSearch({
      state,
      perspectiveId: perspectivePlayerId,
      belief,
      profile,
      opponentModel,
      iterations: requestedIterations,
      useBayesian,
      useMatchEquity,
      useMlpValue,
      mlpModel: activeMlpModel,
      seed,
    });

    algorithmName = useBayesian
      ? 'Bayesian SO-ISMCTS (Değer Rehberli) + Match Equity'
      : 'SO-ISMCTS (Değer Rehberli) + Match Equity';
    determinizations = mctsRes.iterations;
    stats.nodesEvaluated = mctsRes.nodesCreated;
    stats.maxDepthReached = mctsRes.maxDepthReached;
    directWinProb = mctsRes.bestWinRate;

    for (const card of self.hand) {
      const info = mctsRes.candidates.get(card.id);
      const sc = info?.score ?? 0;
      const visits = info?.visits ?? 0;
      const wr = info?.winRate ?? 0.5;
      const capType = info?.captureType ?? 'none';

      scoresByCard.set(card.id, sc);
      pvsByCard.set(card.id, info?.pv ?? [formatCardShort(card)]);
      visitsByCard.set(card.id, visits);
      winRateByCard.set(card.id, wr);

      treeChildren.push({
        id: `root-cand-${card.id}`,
        label: formatCardShort(card),
        card,
        actor: 'ai',
        score: Number(sc.toFixed(2)),
        depth: 1,
        captureType: capType,
        visits,
        winRate: Number(wr.toFixed(3)),
        children: info?.childBranches ?? [],
      });
    }
  } else {
    // Hard & Master Exact Endgame: Bayesian PIMC + Alpha-Beta Minimax + Match Equity
    const requestedSamples = config.pimcSamples ?? (isMaster ? 48 : 16);
    const maxDepth = isMaster ? 8 : 6;

    const {
      hands: sampledOppHands,
      weights: sampledOppWeights,
      isExactEnumeration,
    } = sampleOpponentHands(
      belief.unseenPool,
      opponent.hand.length,
      requestedSamples,
      seed,
      useBayesian && belief.bayesianActive ? belief.bayesianRankWeights : undefined,
    );

    determinizations = sampledOppHands.length;
    exactEndgame = state.deck.length === 0 && isExactEnumeration;

    algorithmName = exactEndgame
      ? engineMode === 'dmc'
        ? 'DMC → Kesin Son El Minimax Çözücü (Exact)'
        : 'Kesin Son El Minimax Çözücü (Exact)'
      : isMaster
        ? useBayesian
          ? 'Bayesian PIMC (48) + Match Equity'
          : 'Yüksek Örneklemeli PIMC + Alpha-Beta'
        : useBayesian
          ? 'Bayesian PIMC (16) + Match Equity'
          : 'PIMC + Alpha-Beta Minimax';

    // Accumulate scores across determinizations for every legal root move
    const worldScoresByCard: number[][] = self.hand.map(() => []);
    const worstReplyByCard: Array<{ score: number; pv: Card[] }> = self.hand.map(() => ({
      score: Infinity,
      pv: [],
    }));
    const bestReplyByCard: Array<{ score: number; pv: Card[] }> = self.hand.map(() => ({
      score: -Infinity,
      pv: [],
    }));
    // Representative opponent reply aggregation for the tree visualization
    const replyBuckets: Array<
      Map<
        string,
        {
          label: string;
          count: number;
          weightSum: number;
          weightedScoreSum: number;
          captureType: CaptureType;
        }
      >
    > = self.hand.map(() => new Map());

    for (let w = 0; w < sampledOppHands.length; w++) {
      const oppHand = sampledOppHands[w];
      const worldWeight = sampledOppWeights[w] ?? 1 / Math.max(1, sampledOppHands.length);
      const baseSim = buildBaseSimState(
        state,
        perspectivePlayerId,
        belief,
        oppHand,
        useBayesian,
        useMatchEquity,
        useMlpValue,
        activeMlpModel,
      );

      for (let i = 0; i < self.hand.length; i++) {
        const { next } = applySimMove(baseSim, i, false);
        const res = alphaBeta(
          next,
          1,
          maxDepth,
          -Infinity,
          Infinity,
          stats,
          true,
          profile,
        );
        worldScoresByCard[i].push(res.score);

        if (res.score < worstReplyByCard[i].score) {
          worstReplyByCard[i] = { score: res.score, pv: res.pv };
        }
        if (res.score > bestReplyByCard[i].score) {
          bestReplyByCard[i] = { score: res.score, pv: res.pv };
        }

        // Group opponent's best response in this world into clean semantic branches for the tree diagram
        const oppFirstCard = res.pv[0];
        if (oppFirstCard) {
          const oppEval = evaluatePlayOnPile(
            oppFirstCard,
            next.pile,
            state.config,
            next.pileIsInitial,
          );
          const bucketKey =
            oppEval.captureType === 'jack-pisti'
              ? 'jack-pisti'
              : oppEval.captureType === 'pisti'
                ? 'pisti'
                : oppEval.captureType === 'capture'
                  ? oppFirstCard.rank === 'J'
                    ? 'jack-capture'
                    : 'match-capture'
                  : 'drop';
          const bucketLabel =
            bucketKey === 'jack-pisti'
              ? 'Vale Pişti Yanıtı'
              : bucketKey === 'pisti'
                ? `Pişti Yanıtı (${oppFirstCard.rank})`
                : bucketKey === 'jack-capture'
                  ? 'Vale ile Toplama'
                  : bucketKey === 'match-capture'
                    ? `${oppFirstCard.rank} ile Toplama`
                    : 'Rakip Kart Atar';

          const existing = replyBuckets[i].get(bucketKey);
          if (existing) {
            existing.count++;
            existing.weightSum += worldWeight;
            existing.weightedScoreSum += res.score * worldWeight;
          } else {
            replyBuckets[i].set(bucketKey, {
              label: bucketLabel,
              count: 1,
              weightSum: worldWeight,
              weightedScoreSum: res.score * worldWeight,
              captureType: oppEval.captureType,
            });
          }
        }
      }
    }

    for (let i = 0; i < self.hand.length; i++) {
      const card = self.hand[i];
      const { captureType } = evaluatePlayOnPile(
        card,
        state.tablePile,
        state.config,
        !state.initialPileCaptured,
      );
      const aggregatedScore =
        aggregatePimcWorldScores(worldScoresByCard[i], sampledOppWeights, profile) +
        computeRootStyleBias(
          card,
          captureType,
          state.tablePile,
          self.hand.length,
          exactEndgame,
          profile,
        );
      scoresByCard.set(card.id, aggregatedScore);

      const repPv =
        worstReplyByCard[i].pv.length > 0
          ? worstReplyByCard[i].pv
          : bestReplyByCard[i].pv;
      pvsByCard.set(card.id, [
        formatCardShort(card),
        ...repPv.slice(0, 4).map((c) => formatCardShort(c)),
      ]);

      // Build child branches from top 3 reply buckets sorted by posterior weight
      const branches = [...replyBuckets[i].entries()]
        .sort((a, b) => b[1].weightSum - a[1].weightSum)
        .slice(0, 3)
        .map(([key, bucket]) => {
          const pct = Math.round(bucket.weightSum * 100);
          const avgBranchScore =
            bucket.weightSum > 0 ? bucket.weightedScoreSum / bucket.weightSum : 0;
          return {
            id: `pimc-${card.id}-${key}`,
            label: `${bucket.label} (%${pct})`,
            actor: 'opponent' as const,
            score: Number(avgBranchScore.toFixed(2)),
            depth: 2,
            captureType: bucket.captureType,
            note: `${bucket.count}/${sampledOppHands.length} senaryoda optimal rakip yanıtı`,
            children: [],
          };
        });

      treeChildren.push({
        id: `root-cand-${card.id}`,
        label: formatCardShort(card),
        card,
        actor: 'ai',
        score: Number(aggregatedScore.toFixed(2)),
        depth: 1,
        captureType,
        children: branches,
      });
    }
  }

  // Pick best candidate (highest score)
  let bestCard = self.hand[0];
  let bestScore = -Infinity;

  for (const card of self.hand) {
    const sc = scoresByCard.get(card.id) ?? -Infinity;
    if (sc > bestScore) {
      bestScore = sc;
      bestCard = card;
    }
  }

  // Build sorted CandidateEvaluation list & mask unchosen cards cleanly for Fair Mode
  let maskedCounter = 2;
  const candidates: CandidateEvaluation[] = self.hand
    .map((card) => {
      const score = scoresByCard.get(card.id) ?? 0;
      const isChosen = card.id === bestCard.id;
      const { captureType, pistiBonus } = evaluatePlayOnPile(
        card,
        state.tablePile,
        state.config,
        !state.initialPileCaptured,
      );
      const immediateDelta =
        captureType !== 'none'
          ? getCardsPoints(state.tablePile) + getCardPoints(card) + pistiBonus
          : 0;
      const pistiRisk = computePistiRiskForPlay(
        card,
        state.tablePile,
        belief.unseenByRank,
        belief.unseenPool.length,
        opponent.hand.length,
        state.config.jackPistiPoints,
        useBayesian && belief.bayesianActive ? belief.bayesianRankWeights : undefined,
      );

      return {
        card,
        maskedLabel: isChosen ? formatCardShort(card) : '',
        score: Number(score.toFixed(2)),
        immediateDelta,
        captureType,
        pistiRisk,
        reason: describeCandidateReason(
          card,
          captureType,
          pistiRisk,
          state.tablePile,
          belief,
        ),
        principalVariation: pvsByCard.get(card.id) ?? [formatCardShort(card)],
        isChosen,
        visits: visitsByCard.get(card.id),
        winRate:
          winRateByCard.has(card.id)
            ? Number((winRateByCard.get(card.id) ?? 0.5).toFixed(3))
            : undefined,
      };
    })
    .sort((a, b) => b.score - a.score)
    .map((cand) => ({
      ...cand,
      maskedLabel: cand.isChosen
        ? `${formatCardShort(cand.card)} (Oynanan)`
        : `Aday #${maskedCounter++}`,
    }));

  // Annotate treeChildren with isChosen and maskedLabel matching candidates
  const candById = new Map(candidates.map((c) => [c.card.id, c]));
  const sortedTreeChildren = [...treeChildren]
    .map((node) => {
      const info = node.card ? candById.get(node.card.id) : undefined;
      return {
        ...node,
        isChosen: info?.isChosen ?? false,
        maskedLabel: info?.maskedLabel ?? node.label,
        note: info?.reason,
      };
    })
    .sort((a, b) => b.score - a.score);

  const rootTree: TreeNodeSnapshot = {
    id: `root-t${state.turnNumber}`,
    label: `El ${state.handNumber} · Tur ${state.turnNumber + 1}`,
    maskedLabel: `Kök Düğüm`,
    actor: 'root',
    score: Number(bestScore.toFixed(2)),
    depth: 0,
    note: `${algorithmName} (${determinizations} senaryo · ${getAggressionLabel(aggressionTelemetry.effective)} ${aggressionTelemetry.effective}/100)`,
    children: sortedTreeChildren,
  };

  const chosenCandidate = candidates.find((c) => c.isChosen) ?? candidates[0];
  const immediateGainBest = chosenCandidate?.immediateDelta ?? 0;
  let estimatedWinProbability: number;
  if (directWinProb !== null) {
    estimatedWinProbability = Math.max(0.01, Math.min(0.99, directWinProb));
  } else if (useMatchEquity) {
    // Invert `(eq - 0.5) * 64 + 0.35 * rawHandDiff` cleanly to recover Match Equity ∈ [0, 1]
    const expectedHandDiff = myKnownHandPoints - oppKnownHandPoints + immediateGainBest;
    const rawEq = 0.5 + (bestScore - 0.35 * expectedHandDiff) / 64;
    estimatedWinProbability = Math.max(0.01, Math.min(0.99, rawEq));
  } else {
    estimatedWinProbability = computeMatchWinProbability({
      myScore: self.totalScore + myKnownHandPoints + immediateGainBest,
      oppScore: opponent.totalScore + oppKnownHandPoints,
      targetScore: state.config.targetScore,
      remainingDeckCards: state.deck.length,
      remainingHandPlays: Math.max(0, self.hand.length - 1 + opponent.hand.length),
      isExactHandEnd: false,
    });
  }

  const durationMs = Math.max(0.1, Number((performance.now() - startTime).toFixed(1)));

  return {
    forPlayerId: perspectivePlayerId,
    difficulty,
    engineMode,
    aggression: aggressionTelemetry,
    matchEquity: {
      winProbability: Number(estimatedWinProbability.toFixed(3)),
      currentWinProbability: Number(currentWinProbability.toFixed(3)),
      mode: state.config.targetScore === 0 ? 'single-hand' : 'match',
    },
    opponentProfile: useOpponentModel ? opponentModel.summary : undefined,
    mlpActive: !runDmcEngine && useMlpValue,
    algorithmName,
    depth: stats.maxDepthReached,
    nodesEvaluated: stats.nodesEvaluated,
    determinizations,
    durationMs,
    exactEndgame,
    chosenCard: bestCard,
    candidates,
    tree: rootTree,
    belief: belief.summary,
    turnNumber: state.turnNumber,
    dealNumber: state.dealNumber,
  };
}

/**
 * Compute an optimal move hint for the human player using the Master-level engine
 * strictly from the human player's legal belief state!
 */
export function computePlayerHint(state: GameState, playerId: PlayerId = 'human'): SearchTrace {
  return searchBestMove(state, playerId, {
    difficulty: 'master',
    aggression: 50,
    enableScorePressure: false,
  });
}
