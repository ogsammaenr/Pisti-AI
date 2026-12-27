/**
 * DouZero-style Deep Monte-Carlo (DMC) Action-Value Network Q(s, a) for Pişti
 *
 * Completely tree-search-free inference: evaluates each legal card c ∈ hand via a
 * single forward pass of a 40 -> 64 -> 32 -> 1 tanh Q-network (~0.06 ms total for
 * all 4 cards!) predicting expected remaining hand point differential from taking
 * action `c`, then converts through Match Equity + Aggression / Dynamic Score Pressure.
 *
 * Paired in `search.ts` with our Exact Endgame Minimax Solver on Deal 6!
 */

import { formatCardShort, getCardPoints, getCardsPoints } from '../engine/deck';
import { evaluatePlayOnPile, getOpponent, getPlayerById } from '../engine/rules';
import type {
  CaptureType,
  Card,
  Difficulty,
  GameState,
  PlayerId,
  Rank,
} from '../engine/types';
import {
  createPrng,
  probAtLeastOne,
  probAtLeastOneWeighted,
  type BeliefState,
} from './belief';
import {
  computeMatchWinProbability,
  computePistiRiskForPlay,
  type AggressionProfile,
} from './evaluator';
import { TRAINED_DMC_WEIGHTS, type DmcWeightsData } from './dmcWeightsData';
import type { AdaptiveOpponentModel } from './opponentModel';

export const DMC_IN_DIM = 40;
export const DMC_H1_DIM = 64;
export const DMC_H2_DIM = 32;

const scratchIn = new Float32Array(DMC_IN_DIM);

export interface CompiledDmcModel {
  inDim: number;
  h1Dim: number;
  h2Dim: number;
  h3Dim: number;
  activation: 'tanh' | 'silu';
  outputMode: 'tanh' | 'linear';
  maxQ: number;
  trainedHands: number;
  trainedTransitions: number;
  validationRmse: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  w3: Float32Array;
  b3: Float32Array;
  wOut: Float32Array;
  bOut: number;
  scratchH1: Float32Array;
  scratchH2: Float32Array;
  scratchH3: Float32Array;
}

export function compileDmcModel(data: DmcWeightsData): CompiledDmcModel {
  const inDim = data.inDim;
  const h1Dim = data.h1Dim;
  const h2Dim = data.h2Dim;
  const h3Dim = data.h3Dim && data.h3Dim > 0 ? data.h3Dim : 0;
  const activation: 'tanh' | 'silu' = data.activation === 'silu' ? 'silu' : 'tanh';
  const outputMode: 'tanh' | 'linear' = data.outputMode === 'linear' ? 'linear' : 'tanh';

  if (h3Dim > 0) {
    if (!Array.isArray(data.b3) || !Array.isArray(data.w4) || typeof data.b4 !== 'number') {
      throw new Error('Invalid 3-hidden-layer DMC weights: expected array b3, array w4, and numeric b4.');
    }
    return {
      inDim,
      h1Dim,
      h2Dim,
      h3Dim,
      activation,
      outputMode,
      maxQ: data.maxQ,
      trainedHands: data.trainedHands,
      trainedTransitions: data.trainedTransitions,
      validationRmse: data.validationRmse,
      w1: new Float32Array(data.w1),
      b1: new Float32Array(data.b1),
      w2: new Float32Array(data.w2),
      b2: new Float32Array(data.b2),
      w3: new Float32Array(data.w3),
      b3: new Float32Array(data.b3),
      wOut: new Float32Array(data.w4),
      bOut: data.b4,
      scratchH1: new Float32Array(h1Dim),
      scratchH2: new Float32Array(h2Dim),
      scratchH3: new Float32Array(h3Dim),
    };
  }

  if (typeof data.b3 !== 'number') {
    throw new Error('Invalid 2-hidden-layer DMC weights: expected numeric b3.');
  }
  return {
    inDim,
    h1Dim,
    h2Dim,
    h3Dim: 0,
    activation,
    outputMode,
    maxQ: data.maxQ,
    trainedHands: data.trainedHands,
    trainedTransitions: data.trainedTransitions,
    validationRmse: data.validationRmse,
    w1: new Float32Array(data.w1),
    b1: new Float32Array(data.b1),
    w2: new Float32Array(data.w2),
    b2: new Float32Array(data.b2),
    w3: new Float32Array(0),
    b3: new Float32Array(0),
    wOut: new Float32Array(data.w3),
    bOut: data.b3,
    scratchH1: new Float32Array(h1Dim),
    scratchH2: new Float32Array(h2Dim),
    scratchH3: new Float32Array(0),
  };
}

export const DEFAULT_DMC_MODEL: CompiledDmcModel = compileDmcModel(TRAINED_DMC_WEIGHTS);

export interface DmcCandidateResult {
  card: Card;
  qPoints: number;
  score: number;
  winRate: number;
  captureType: CaptureType;
  pistiRisk: number;
  immediateDelta: number;
  pv: string[];
}

export interface DmcSearchResult {
  bestCard: Card;
  bestScore: number;
  bestWinRate: number;
  candidates: Map<string, DmcCandidateResult>;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Extract the exact 40-dimensional strictly legal state-action feature vector ψ(s, card).
 * Shared 1:1 with `scripts/train-dmc.ts` and `native-trainer/pisti_dmc_train.cpp`.
 */
export function extractDmcActionFeatures(params: {
  state: GameState;
  perspectiveId: PlayerId;
  card: Card;
  belief: BeliefState;
  myKnownHandPts: number;
  oppKnownHandPts: number;
  currentWinProb: number;
  oppJackEagerness: number;
  useCounting: boolean;
  useBayesian: boolean;
  out?: Float32Array;
}): {
  features: Float32Array;
  captureType: CaptureType;
  immediateDelta: number;
  pistiRisk: number;
  postOppMatchProb: number;
  postOppJackProb: number;
} {
  const {
    state,
    perspectiveId,
    card,
    belief,
    myKnownHandPts,
    oppKnownHandPts,
    currentWinProb,
    oppJackEagerness,
    useCounting,
    useBayesian,
  } = params;
  const out = params.out ?? scratchIn;

  const self = getPlayerById(state, perspectiveId);
  const opponent = getOpponent(state, perspectiveId);
  const pileLen = state.tablePile.length;
  const pileIsInitial = !state.initialPileCaptured;

  // Strictly visible pile points (never peeks at initial 3 hidden cards if uncaptured!)
  const visibleSlice =
    pileIsInitial && !belief.knowsInitialHidden
      ? state.tablePile.slice(state.initialHiddenCount)
      : state.tablePile;
  const visiblePilePts =
    getCardsPoints(visibleSlice) +
    (pileIsInitial && !belief.knowsInitialHidden ? 0.75 : 0);

  const { captureType, pistiBonus } = evaluatePlayOnPile(
    card,
    state.tablePile,
    state.config,
    pileIsInitial,
  );
  const cardPts = getCardPoints(card);
  const isCapture = captureType !== 'none';
  const immediateDelta = isCapture ? visiblePilePts + cardPts + pistiBonus : 0;
  const immediateCards = isCapture ? pileLen + 1 : 0;

  // Post-play opponent probabilities (0 if we just captured and cleared the table!)
  const oppHandSize = opponent.hand.length;
  const effDraws = oppHandSize > 0 ? oppHandSize : 4;
  const useBayesNow = useCounting && useBayesian && belief.bayesianActive && oppHandSize > 0;

  let postOppMatchProb = 0;
  let postOppJackProb = 0;
  let pistiRisk = 0;

  if (!isCapture) {
    if (useCounting) {
      if (useBayesNow) {
        postOppMatchProb = probAtLeastOneWeighted(
          belief.unseenByRank,
          belief.bayesianRankWeights,
          card.rank,
          effDraws,
        );
        postOppJackProb = probAtLeastOneWeighted(
          belief.unseenByRank,
          belief.bayesianRankWeights,
          'J',
          effDraws,
        );
      } else {
        const pool = Math.max(effDraws, belief.unseenPool.length);
        postOppMatchProb = probAtLeastOne(pool, belief.unseenByRank[card.rank] ?? 0, effDraws);
        postOppJackProb = probAtLeastOne(pool, belief.unseenByRank['J'] ?? 0, effDraws);
      }
    } else {
      postOppMatchProb = Math.min(0.65, (3 / 44) * effDraws);
      postOppJackProb = Math.min(0.65, (4 / 44) * effDraws);
    }

    pistiRisk = computePistiRiskForPlay(
      card,
      state.tablePile,
      belief.unseenByRank,
      belief.unseenPool.length,
      oppHandSize,
      state.config.jackPistiPoints,
      useBayesNow ? belief.bayesianRankWeights : undefined,
    );
  }

  // Hand composition after playing `card`
  let totalJacks = 0;
  let sameRankInHand = 0;
  let remainingHasPair = 0;
  const remRankCounts: Partial<Record<Rank, number>> = {};

  for (const c of self.hand) {
    if (c.rank === 'J') totalJacks++;
    if (c.rank === card.rank) sameRankInHand++;
    if (c.id !== card.id && c.rank !== 'J') {
      const nextCnt = (remRankCounts[c.rank] ?? 0) + 1;
      remRankCounts[c.rank] = nextCnt;
      if (nextCnt >= 2) remainingHasPair = 1;
    }
  }
  const remJacks = totalJacks - (card.rank === 'J' ? 1 : 0);

  const unseen = belief.unseenByRank;
  const cardUnseen = useCounting ? (unseen[card.rank] ?? 0) : 2;
  const uJ = useCounting ? (unseen['J'] ?? 0) / 4 : 0.5;
  const uA = useCounting ? (unseen['A'] ?? 0) / 4 : 0.5;

  // Group A: Global Hand & Match Context (0..11)
  out[0] = clamp(state.deck.length / 40, 0, 1);
  out[1] = self.hand.length / 4;
  out[2] = oppHandSize / 4;
  out[3] = clamp((myKnownHandPts - oppKnownHandPts) / 25, -1, 1);
  out[4] = clamp((self.totalScore - opponent.totalScore) / 60, -1, 1);
  out[5] = clamp((self.captured.length - opponent.captured.length) / 26, -1, 1);
  out[6] = clamp((27 - self.captured.length) / 27, 0, 1);
  out[7] = clamp((27 - opponent.captured.length) / 27, 0, 1);
  out[8] = self.captured.length >= 27 ? 1 : 0;
  out[9] = opponent.captured.length >= 27 ? 1 : 0;
  out[10] =
    state.lastCapturerId === self.id
      ? 1
      : state.lastCapturerId === opponent.id
        ? -1
        : 0;
  out[11] = clamp(currentWinProb * 2 - 1, -1, 1);

  // Group B: Table & Belief Context (12..21)
  out[12] = pileLen === 0 ? 1 : 0;
  out[13] = pileLen === 1 ? 1 : 0;
  out[14] = Math.min(1, pileLen / 10);
  out[15] = Math.min(1, visiblePilePts / 8);
  out[16] = pileIsInitial ? 1 : 0;
  out[17] = clamp(uJ, 0, 1);
  out[18] = clamp(uA, 0, 1);
  out[19] = useCounting && belief.summary.diamond10Status === 'unseen' ? 1 : 0;
  out[20] = useCounting && belief.summary.club2Status === 'unseen' ? 1 : 0;
  out[21] = clamp(oppJackEagerness, -1, 1);

  // Group C: Candidate Action Mechanics (22..39)
  out[22] = captureType === 'pisti' ? 1 : 0;
  out[23] = captureType === 'jack-pisti' ? 1 : 0;
  out[24] = captureType === 'capture' && card.rank !== 'J' ? 1 : 0;
  out[25] = captureType === 'capture' && card.rank === 'J' ? 1 : 0;
  out[26] = !isCapture && pileLen === 0 ? 1 : 0;
  out[27] = !isCapture && pileLen > 0 ? 1 : 0;
  out[28] = Math.min(1, immediateDelta / 15);
  out[29] = Math.min(1, immediateCards / 10);
  out[30] = card.rank === 'J' ? 1 : 0;
  out[31] = cardPts / 3;
  out[32] = clamp(cardUnseen / 3, 0, 1);
  out[33] = useCounting && cardUnseen === 0 ? 1 : 0;
  out[34] = clamp(pistiRisk, 0, 1);
  out[35] = clamp(postOppMatchProb, 0, 1);
  out[36] = clamp(postOppJackProb, 0, 1);
  out[37] = Math.min(1, remJacks / 2);
  out[38] = remainingHasPair;
  out[39] = sameRankInHand >= 2 && card.rank !== 'J' ? 1 : 0;

  return {
    features: out,
    captureType,
    immediateDelta,
    pistiRisk,
    postOppMatchProb,
    postOppJackProb,
  };
}

function activateHidden(x: number, mode: 'tanh' | 'silu'): number {
  if (mode === 'silu') {
    if (x >= 0) {
      return x / (1 + Math.exp(-x));
    }
    const ex = Math.exp(x);
    return (x * ex) / (1 + ex);
  }
  return Math.tanh(x);
}

/**
 * Pure zero-allocation forward pass supporting both legacy 2-hidden-layer tanh
 * (40 -> 64 -> 32 -> 1) and high-capacity 3-hidden-layer SiLU/linear models
 * (e.g. 40 -> 256 -> 128 -> 64 -> 1).
 * Returns predicted expected remaining hand point differential from playing action `a`.
 */
export function forwardDmcQ(
  features: Float32Array,
  model: CompiledDmcModel = DEFAULT_DMC_MODEL,
): number {
  const {
    inDim,
    h1Dim,
    h2Dim,
    h3Dim,
    activation,
    outputMode,
    maxQ,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
    wOut,
    bOut,
    scratchH1,
    scratchH2,
    scratchH3,
  } = model;

  for (let i = 0; i < h1Dim; i++) {
    const off = i * inDim;
    let sum = b1[i];
    for (let j = 0; j < inDim; j++) {
      sum += w1[off + j] * features[j];
    }
    scratchH1[i] = activateHidden(sum, activation);
  }

  for (let i = 0; i < h2Dim; i++) {
    const off = i * h1Dim;
    let sum = b2[i];
    for (let j = 0; j < h1Dim; j++) {
      sum += w2[off + j] * scratchH1[j];
    }
    scratchH2[i] = activateHidden(sum, activation);
  }

  let z = bOut;
  if (h3Dim > 0) {
    for (let i = 0; i < h3Dim; i++) {
      const off = i * h2Dim;
      let sum = b3[i];
      for (let j = 0; j < h2Dim; j++) {
        sum += w3[off + j] * scratchH2[j];
      }
      scratchH3[i] = activateHidden(sum, activation);
    }
    for (let i = 0; i < h3Dim; i++) {
      z += wOut[i] * scratchH3[i];
    }
  } else {
    for (let i = 0; i < h2Dim; i++) {
      z += wOut[i] * scratchH2[i];
    }
  }

  if (outputMode === 'linear') {
    return clamp(z, -maxQ, maxQ);
  }
  return maxQ * Math.tanh(z);
}

/**
 * Tree-search-free DMC action selection over all legal cards in `self.hand`.
 */
export function runDmcMoveSelection(params: {
  state: GameState;
  perspectiveId: PlayerId;
  difficulty: Difficulty;
  belief: BeliefState;
  profile: AggressionProfile;
  opponentModel: AdaptiveOpponentModel;
  myKnownHandPts: number;
  oppKnownHandPts: number;
  currentWinProb: number;
  useBayesian: boolean;
  useMatchEquity: boolean;
  dmcModel?: CompiledDmcModel;
  seed: number;
}): DmcSearchResult {
  const {
    state,
    perspectiveId,
    difficulty,
    belief,
    profile,
    opponentModel,
    myKnownHandPts,
    oppKnownHandPts,
    currentWinProb,
    useBayesian,
    useMatchEquity,
    dmcModel = DEFAULT_DMC_MODEL,
    seed,
  } = params;

  const self = getPlayerById(state, perspectiveId);
  const opponent = getOpponent(state, perspectiveId);
  const useCounting = difficulty !== 'beginner';
  const isBeginner = difficulty === 'beginner';
  const rng = createPrng(seed + 73);
  const a = profile.normalized; // -1 (Çok Pasif) .. 0 (Normal) .. +1 (Çok Agresif)

  const candidates = new Map<string, DmcCandidateResult>();
  let bestCard = self.hand[0];
  let bestScore = -Infinity;
  let bestWinRate = currentWinProb;

  const baseHandDiff = myKnownHandPts - oppKnownHandPts;

  for (const card of self.hand) {
    const {
      features,
      captureType,
      immediateDelta,
      pistiRisk,
      postOppMatchProb,
    } = extractDmcActionFeatures({
      state,
      perspectiveId,
      card,
      belief,
      myKnownHandPts,
      oppKnownHandPts,
      currentWinProb,
      oppJackEagerness: opponentModel.active ? opponentModel.summary.jackEagerness : 0,
      useCounting,
      useBayesian,
      out: scratchIn,
    });

    // Pure Q(s, a) neural prediction (expected remaining hand point swing after playing `card`)
    const qRemSwing = forwardDmcQ(features, dmcModel);

    // Aggression & Dynamic Score Pressure tactical modulation around balanced Q(s, a)
    let styleDelta = 0;
    if (Math.abs(a) >= 0.01) {
      if (captureType === 'pisti' || captureType === 'jack-pisti') {
        styleDelta += a > 0 ? a * 0.6 : 0;
      } else if (captureType === 'capture') {
        if (card.rank === 'J' && self.hand.length >= 2) {
          const pilePts = getCardsPoints(state.tablePile);
          styleDelta += state.tablePile.length <= 3 && pilePts <= 1 ? a * 1.45 : a * 0.55;
        } else if (a > 0) {
          styleDelta += a * 0.35;
        }
      } else if (state.tablePile.length === 0) {
        // Passive strongly penalizes empty-table Pişti risk; aggressive accepts calculated risk
        styleDelta += a * 2.1 * pistiRisk;
      } else if (a < 0) {
        // Passive dislikes feeding piles opponent can match
        styleDelta += a * 0.8 * postOppMatchProb;
      }
    }

    const projectedHandDiff = baseHandDiff + qRemSwing + styleDelta;
    const remHandPlays = Math.max(0, self.hand.length - 1 + opponent.hand.length);

    // Convert Q-prediction cleanly into Match Equity win probability
    const winRate = computeMatchWinProbability({
      myScore: self.totalScore + myKnownHandPts + 0.5 * (qRemSwing + styleDelta),
      oppScore: opponent.totalScore + oppKnownHandPts - 0.5 * (qRemSwing + styleDelta),
      targetScore: state.config.targetScore,
      remainingDeckCards: state.deck.length,
      remainingHandPlays: remHandPlays,
      isExactHandEnd: false,
    });

    let score = useMatchEquity
      ? (winRate - 0.5) * 64 + 0.35 * projectedHandDiff
      : projectedHandDiff;

    // Beginner retains mild stochastic temperature noise on non-Pişti moves
    if (isBeginner && captureType !== 'pisti' && captureType !== 'jack-pisti') {
      score += (rng() - 0.5) * 3.4;
    }

    candidates.set(card.id, {
      card,
      qPoints: Number(qRemSwing.toFixed(2)),
      score,
      winRate,
      captureType,
      pistiRisk,
      immediateDelta,
      pv: [formatCardShort(card), `Q=${qRemSwing >= 0 ? '+' : ''}${qRemSwing.toFixed(2)}`],
    });

    if (score > bestScore) {
      bestScore = score;
      bestCard = card;
      bestWinRate = winRate;
    }
  }

  return {
    bestCard,
    bestScore,
    bestWinRate,
    candidates,
  };
}
