import { getCardPoints, getCardsPoints } from '../engine/deck';
import { evaluatePlayOnPile } from '../engine/rules';
import type {
  AggressionTelemetry,
  CaptureType,
  Card,
  Rank,
  RuleConfig,
  TargetScore,
} from '../engine/types';
import { probAtLeastOne, probAtLeastOneWeighted } from './belief';
import {
  DEFAULT_MLP_MODEL,
  evaluateMlpResidual,
  type CompiledMlpModel,
} from './mlpValue';

/**
 * Fast, accurate standard normal CDF Φ(z) via Abramowitz & Stegun 7.1.26 (max error ~1.5e-7).
 */
export function normalCdf(z: number): number {
  if (!Number.isFinite(z)) return z > 0 ? 1 : 0;
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t);
  const erf = 1 - poly * Math.exp(-x * x);
  return 0.5 * (1 + sign * erf);
}

/**
 * Smooth, symmetric Match Equity model E(myScore, oppScore, targetScore) ∈ [0, 1]
 * calibrated to 1v1 Pişti per-hand scoring (~15.5 pts/hand avg, ~16.5 pts hand-diff SD).
 *
 * Captures:
 * - Exact threshold crossing at targetScore (locking in a match win vs continuing to next hand)
 * - Concave risk aversion when leading near targetScore (protect lead)
 * - Convex variance seeking when trailing near targetScore (hunt swings)
 * - Strict symmetry: E(a, b) + E(b, a) === 1.0
 */
export function computeMatchWinProbability(params: {
  myScore: number;
  oppScore: number;
  targetScore: TargetScore;
  remainingDeckCards: number;
  remainingHandPlays: number;
  isExactHandEnd: boolean;
}): number {
  const {
    myScore,
    oppScore,
    targetScore,
    remainingDeckCards,
    remainingHandPlays,
    isExactHandEnd,
  } = params;

  const HAND_AVG_PTS = 15.5;
  const HAND_DIFF_SD = 16.5;
  const lead = myScore - oppScore;

  if (isExactHandEnd) {
    if (targetScore === 0) {
      if (lead > 0) return 1;
      if (lead < 0) return 0;
      return 0.5;
    }

    if (myScore >= targetScore || oppScore >= targetScore) {
      if (lead > 0) return 1;
      if (lead < 0) return 0;
      return 0.5; // Tie above target -> tiebreaker hand
    }

    const dMe = targetScore - myScore;
    const dOpp = targetScore - oppScore;
    const minD = Math.min(dMe, dOpp);
    const futureHands = Math.max(0.65, minD / HAND_AVG_PTS + 0.35);
    const sigmaMatch = HAND_DIFF_SD * Math.sqrt(futureHands);
    return normalCdf(lead / sigmaMatch);
  }

  const remFrac = Math.max(
    0.02,
    Math.min(1, (remainingDeckCards + remainingHandPlays) / 48),
  );
  const sigmaInHand = Math.max(1.8, HAND_DIFF_SD * Math.sqrt(remFrac));

  if (targetScore === 0) {
    return normalCdf(lead / sigmaInHand);
  }

  // Project end-of-hand scores symmetrically for remaining undealt/unplayed cards
  const expectedRemEach = remFrac * 14.5;
  const projMyEnd = myScore + expectedRemEach;
  const projOppEnd = oppScore + expectedRemEach;
  const distToFinishThisHand = Math.min(
    targetScore - projMyEnd,
    targetScore - projOppEnd,
  );

  // Probability that at least one player reaches targetScore by the end of THIS hand
  const pFinishThisHand = normalCdf(
    -distToFinishThisHand / Math.max(2.2, sigmaInHand * 0.7),
  );

  const eqIfFinish = normalCdf(lead / sigmaInHand);

  const extraHands = Math.max(
    0.65,
    Math.max(0, distToFinishThisHand) / HAND_AVG_PTS + 0.35,
  );
  const sigmaContinue = Math.sqrt(
    sigmaInHand * sigmaInHand + extraHands * HAND_DIFF_SD * HAND_DIFF_SD,
  );
  const eqIfContinue = normalCdf(lead / sigmaContinue);

  return pFinishThisHand * eqIfFinish + (1 - pFinishThisHand) * eqIfContinue;
}

export interface BaseEvalWeights {
  jackHoldBonus: number;
  oppJackPenalty: number;
  oppPistiPenalty: number;
  ownPistiOpportunity: number;
  oppSingleTakePenalty: number;
  oppMultiTakePenalty: number;
  ownMultiTakeBonus: number;
  cardCountStep: number;
  pileCardBonus: number;
  lastCapturerBonus: number;
  deadCardBonus: number;
}

export const DEFAULT_BASE_EVAL_WEIGHTS: BaseEvalWeights = {
  jackHoldBonus: 3.1268,
  oppJackPenalty: 2.703,
  oppPistiPenalty: 0.5074,
  ownPistiOpportunity: 0.2452,
  oppSingleTakePenalty: 0.4407,
  oppMultiTakePenalty: 1.129,
  ownMultiTakeBonus: 0.3769,
  cardCountStep: 0.168,
  pileCardBonus: 0.3331,
  lastCapturerBonus: 0.292,
  deadCardBonus: 0.3144,
};

export interface AggressionProfile {
  effectiveAggression: number; // 0..100
  normalized: number; // -1 (0: Çok Pasif) .. 0 (50: Normal) .. +1 (100: Çok Agresif)
  jackHoldBonus: number;
  oppJackPenalty: number;
  oppPistiPenalty: number;
  ownPistiOpportunity: number;
  oppSingleTakePenalty: number;
  oppMultiTakePenalty: number;
  ownMultiTakeBonus: number;
  cardCountStep: number;
  cardMajorityCap: number;
  pileCardBonus: number;
  lastCapturerBonus: number;
  deadCardBonus: number;
  pairTrapBonus: number;
  pointCardHoldBonus: number;
  pimcTailBlend: number; // -0.34..+0.34 (negative = CVaR lower-tail, positive = upper-tail)
  expectimaxRiskShift: number; // -0.24..+0.24
}

export function getAggressionLabel(value: number): string {
  const v = Math.max(0, Math.min(100, Math.round(value)));
  if (v <= 15) return 'Çok Pasif';
  if (v <= 38) return 'Pasif';
  if (v <= 61) return 'Normal';
  if (v <= 84) return 'Agresif';
  return 'Çok Agresif';
}

/**
 * Compute effective AI aggression (0..100) by combining the user's base setting
 * with dynamic score pressure whenever the AI is trailing in match + known hand points.
 */
export function computeEffectiveAggression(params: {
  baseAggression: number;
  myTotalScore: number;
  oppTotalScore: number;
  myKnownHandPoints: number;
  oppKnownHandPoints: number;
  targetScore: TargetScore;
  enableScorePressure?: boolean;
}): AggressionTelemetry {
  const base = Math.max(0, Math.min(100, Math.round(params.baseAggression)));
  const myProjected = params.myTotalScore + params.myKnownHandPoints;
  const oppProjected = params.oppTotalScore + params.oppKnownHandPoints;
  const rawDeficit = Math.max(0, oppProjected - myProjected);
  const scoreDeficit = Number(rawDeficit.toFixed(1));

  if (params.enableScorePressure === false || rawDeficit <= 0) {
    return {
      base,
      scorePressureBoost: 0,
      effective: base,
      scoreDeficit,
    };
  }

  let rawBoost: number;
  if (params.targetScore === 0) {
    // Single-hand match: trailing by 10-20 points is already urgent
    rawBoost = rawDeficit * 1.5;
  } else {
    // Multi-hand match: scale smoothly with deficit and amplify if opponent nears target score
    const oppDistanceToTarget = Math.max(0, params.targetScore - oppProjected);
    const urgencyMultiplier =
      oppDistanceToTarget <= 30
        ? 1 + ((30 - oppDistanceToTarget) / 30) * 0.45
        : 1;
    rawBoost = rawDeficit * 0.85 * urgencyMultiplier;
  }

  // Cap dynamic score-pressure boost at +35 points and clamp total to 100
  const scorePressureBoost = Math.min(35, Math.round(rawBoost));
  const effective = Math.max(0, Math.min(100, base + scorePressureBoost));

  return {
    base,
    scorePressureBoost: Math.max(0, effective - base),
    effective,
    scoreDeficit,
  };
}

/**
 * Derive continuous heuristic & risk weights from effective aggression (0..100)
 * around a configurable `base` weight vector (used by CMA-ES self-play tuning).
 */
export function buildAggressionProfile(
  effectiveAggression = 50,
  base: BaseEvalWeights = DEFAULT_BASE_EVAL_WEIGHTS,
): AggressionProfile {
  const clamped = Math.max(0, Math.min(100, effectiveAggression));
  const a = (clamped - 50) / 50; // -1..+1

  const jackDelta = Math.min(1.1, base.jackHoldBonus * 0.76);
  const oppPistiDelta = Math.min(0.44, base.oppPistiPenalty * 0.48);
  const deadDelta = Math.min(0.22, base.deadCardBonus * 0.63);

  return {
    effectiveAggression: clamped,
    normalized: a,
    jackHoldBonus: Math.max(0.1, base.jackHoldBonus - a * jackDelta),
    oppJackPenalty: Math.max(0.1, base.oppJackPenalty),
    oppPistiPenalty: Math.max(0.2, base.oppPistiPenalty - a * oppPistiDelta),
    ownPistiOpportunity: Math.max(
      0.15,
      base.ownPistiOpportunity + (a >= 0 ? a * 0.42 : a * Math.min(0.2, base.ownPistiOpportunity * 0.4)),
    ),
    oppSingleTakePenalty: Math.max(0.15, base.oppSingleTakePenalty - a * 0.15),
    oppMultiTakePenalty: Math.max(0.15, base.oppMultiTakePenalty - a * 0.14),
    ownMultiTakeBonus: Math.max(0.1, base.ownMultiTakeBonus + a * 0.22),
    cardCountStep: Math.max(
      0.04,
      base.cardCountStep + (a >= 0 ? a * 0.1 : a * Math.min(0.06, base.cardCountStep * 0.45)),
    ),
    cardMajorityCap: 2.6 + a * 0.55,
    pileCardBonus: Math.max(0.04, base.pileCardBonus + a * 0.09),
    lastCapturerBonus: Math.max(
      0.03,
      base.lastCapturerBonus + (a >= 0 ? a * 0.5 : a * Math.min(0.1, base.lastCapturerBonus * 0.65)),
    ),
    deadCardBonus: Math.max(0.05, base.deadCardBonus - a * deadDelta),
    pairTrapBonus: a > 0 ? a * 0.45 : 0,
    pointCardHoldBonus: a > 0 ? a * 0.32 : 0,
    pimcTailBlend: a * 0.34,
    expectimaxRiskShift: a * 0.24,
  };
}

export const DEFAULT_AGGRESSION_PROFILE = buildAggressionProfile(50);

export interface SimState {
  myHand: Card[];
  oppHand: Card[];
  pile: Card[];
  pileIsInitial: boolean;
  myPoints: number;
  oppPoints: number;
  myMatchBaseScore: number;
  oppMatchBaseScore: number;
  myCapturedCount: number;
  oppCapturedCount: number;
  lastCapturer: 0 | 1 | -1; // 0 = maximizing (AI/perspective), 1 = opponent
  turn: 0 | 1;
  isFinalDeal: boolean;
  remainingDeckCards: number;
  config: RuleConfig;
  unseenByRank: Record<Rank, number>;
  unseenPoolSize: number;
  oppRankWeights?: Record<Rank, number>;
  useMatchEquity?: boolean;
  useMlpValue?: boolean;
  mlpModel?: CompiledMlpModel;
}

export interface SimMoveOutcome {
  next: SimState;
  captureType: CaptureType;
  immediatePointGain: number;
}

export function applySimMove(
  sim: SimState,
  cardIndex: number,
  decrementUnseenOnOppPlay = false,
): SimMoveOutcome {
  const actor = sim.turn;
  const hand = actor === 0 ? sim.myHand : sim.oppHand;
  const card = hand[cardIndex];
  const nextHand = [...hand.slice(0, cardIndex), ...hand.slice(cardIndex + 1)];

  const { captureType, pistiBonus } = evaluatePlayOnPile(
    card,
    sim.pile,
    sim.config,
    sim.pileIsInitial,
  );

  let nextPile: Card[];
  let nextPileIsInitial = sim.pileIsInitial;
  let myPoints = sim.myPoints;
  let oppPoints = sim.oppPoints;
  let myCapturedCount = sim.myCapturedCount;
  let oppCapturedCount = sim.oppCapturedCount;
  let lastCapturer = sim.lastCapturer;
  let immediatePointGain = 0;

  if (captureType !== 'none') {
    const gainedCardsCount = sim.pile.length + 1;
    // Note: for unknown initial hidden 3 cards, their exact points aren't known unless player knows them;
    // in SimState, pile contains actual known cards or placeholder hidden value (~0.75 pts avg for 3 hidden cards).
    const cardPoints = getCardsPoints(sim.pile) + getCardPoints(card);
    immediatePointGain = cardPoints + pistiBonus;

    if (actor === 0) {
      myPoints += immediatePointGain;
      myCapturedCount += gainedCardsCount;
    } else {
      oppPoints += immediatePointGain;
      oppCapturedCount += gainedCardsCount;
    }
    nextPile = [];
    nextPileIsInitial = false;
    lastCapturer = actor;
  } else {
    nextPile = [...sim.pile, card];
  }

  let unseenByRank = sim.unseenByRank;
  let unseenPoolSize = sim.unseenPoolSize;
  if (decrementUnseenOnOppPlay && actor === 1 && unseenByRank[card.rank] > 0) {
    unseenByRank = { ...sim.unseenByRank, [card.rank]: sim.unseenByRank[card.rank] - 1 };
    unseenPoolSize = Math.max(0, unseenPoolSize - 1);
  }

  const next: SimState = {
    myHand: actor === 0 ? nextHand : sim.myHand,
    oppHand: actor === 1 ? nextHand : sim.oppHand,
    pile: nextPile,
    pileIsInitial: nextPileIsInitial,
    myPoints,
    oppPoints,
    myMatchBaseScore: sim.myMatchBaseScore,
    oppMatchBaseScore: sim.oppMatchBaseScore,
    myCapturedCount,
    oppCapturedCount,
    lastCapturer,
    turn: actor === 0 ? 1 : 0,
    isFinalDeal: sim.isFinalDeal,
    remainingDeckCards: sim.remainingDeckCards,
    config: sim.config,
    unseenByRank,
    unseenPoolSize,
    oppRankWeights: sim.oppRankWeights,
    useMatchEquity: sim.useMatchEquity,
    useMlpValue: sim.useMlpValue,
    mlpModel: sim.mlpModel,
  };

  return { next, captureType, immediatePointGain };
}

/**
 * Evaluate a terminal or non-terminal simulation state from player 0's (maximizer) perspective.
 * Combines card-counting / Bayesian hand probabilities with Match Equity win-probability utility.
 */
export function evaluateSimState(
  sim: SimState,
  useCardCounting: boolean,
  profile: AggressionProfile = DEFAULT_AGGRESSION_PROFILE,
): number {
  const handsEmpty = sim.myHand.length === 0 && sim.oppHand.length === 0;
  const applyEquity = sim.useMatchEquity !== false;

  // Exact terminal evaluation at end of final deal
  if (handsEmpty && sim.isFinalDeal) {
    let myPts = sim.myPoints;
    let oppPts = sim.oppPoints;
    let myCnt = sim.myCapturedCount;
    let oppCnt = sim.oppCapturedCount;

    if (sim.pile.length > 0 && sim.lastCapturer !== -1) {
      const remPts = getCardsPoints(sim.pile);
      if (sim.lastCapturer === 0) {
        myPts += remPts;
        myCnt += sim.pile.length;
      } else {
        oppPts += remPts;
        oppCnt += sim.pile.length;
      }
    }

    // Exact 27+ card majority bonus (+3)
    if (myCnt > oppCnt) myPts += 3;
    else if (oppCnt > myCnt) oppPts += 3;

    const rawPointDiff = myPts - oppPts;
    if (!applyEquity) return rawPointDiff;

    const eq = computeMatchWinProbability({
      myScore: sim.myMatchBaseScore + myPts,
      oppScore: sim.oppMatchBaseScore + oppPts,
      targetScore: sim.config.targetScore,
      remainingDeckCards: 0,
      remainingHandPlays: 0,
      isExactHandEnd: true,
    });
    return (eq - 0.5) * 64 + 0.35 * rawPointDiff;
  }

  // Score differential so far
  const basePointDiff = sim.myPoints - sim.oppPoints;
  let score = basePointDiff;

  // Card majority progress valuation (3 points at stake for >26 cards)
  if (sim.myCapturedCount >= 27) {
    score += 3.0;
  } else if (sim.oppCapturedCount >= 27) {
    score -= 3.0;
  } else {
    const countDiff = sim.myCapturedCount - sim.oppCapturedCount;
    score += Math.max(
      -profile.cardMajorityCap,
      Math.min(profile.cardMajorityCap, countDiff * profile.cardCountStep),
    );
  }

  // Table state valuation (critical for Pişti risk & pile capture value)
  let tableMatchProb = 0;
  let tableJackProb = 0;

  if (sim.pile.length > 0) {
    const topCard = sim.pile[sim.pile.length - 1];
    const pilePoints = getCardsPoints(sim.pile) + (sim.pileIsInitial ? 0.75 : 0);
    const pileCardBonus = sim.pile.length * profile.pileCardBonus;

    const nextIsOpp = sim.turn === 1;
    const nextHandSize = nextIsOpp ? sim.oppHand.length : sim.myHand.length;
    const effectiveDraws = nextHandSize > 0 ? nextHandSize : 4; // Next deal will have 4 cards!

    let matchProb: number;
    let jackProb: number;

    if (useCardCounting) {
      // Use Bayesian weights ONLY for the opponent's CURRENT deal hand (nextHandSize > 0).
      // For a fresh next deal (nextHandSize === 0), cards come uniformly from the remaining deck.
      if (nextIsOpp && nextHandSize > 0 && sim.oppRankWeights) {
        matchProb = probAtLeastOneWeighted(
          sim.unseenByRank,
          sim.oppRankWeights,
          topCard.rank,
          effectiveDraws,
        );
        jackProb = probAtLeastOneWeighted(
          sim.unseenByRank,
          sim.oppRankWeights,
          'J',
          effectiveDraws,
        );
      } else {
        const unseenMatches = sim.unseenByRank[topCard.rank] ?? 0;
        const unseenJacks = sim.unseenByRank['J'] ?? 0;
        const pool = Math.max(effectiveDraws, sim.unseenPoolSize);
        matchProb = probAtLeastOne(pool, unseenMatches, effectiveDraws);
        jackProb = probAtLeastOne(pool, unseenJacks, effectiveDraws);
      }
    } else {
      // Uniform naive estimate (no card counting)
      matchProb = Math.min(0.65, (3 / 44) * effectiveDraws);
      jackProb = Math.min(0.65, (4 / 44) * effectiveDraws);
    }

    tableMatchProb = matchProb;
    tableJackProb = jackProb;

    if (sim.pile.length === 1) {
      // Single card on table -> Pişti exposure!
      const pistiVal =
        topCard.rank === 'J' ? sim.config.jackPistiPoints : 10;
      const expectedPisti = matchProb * pistiVal;
      const expectedPileTake = Math.min(1, matchProb + jackProb) * (pilePoints + 0.36);

      if (nextIsOpp) {
        score -=
          expectedPisti * profile.oppPistiPenalty +
          expectedPileTake * profile.oppSingleTakePenalty;
      } else {
        // Next turn is ours (e.g. end of deal where we start next deal)
        score +=
          expectedPisti * profile.ownPistiOpportunity +
          expectedPileTake * profile.ownMultiTakeBonus;
      }
    } else {
      // Multi-card pile on table -> risk/opportunity of capturing accumulated points
      const takeProb = Math.min(1, matchProb + jackProb * 0.85);
      const pileValue = pilePoints + pileCardBonus;
      if (nextIsOpp) {
        score -= takeProb * pileValue * profile.oppMultiTakePenalty;
      } else {
        score += takeProb * pileValue * profile.ownMultiTakeBonus;
      }
    }
  }

  // Hand quality bonus for remaining cards (if depth-limited before deal end)
  let rankCounts: Partial<Record<Rank, number>> | null = null;
  if (profile.pairTrapBonus > 0 && sim.myHand.length >= 2) {
    rankCounts = {};
    for (const c of sim.myHand) {
      if (c.rank !== 'J') {
        rankCounts[c.rank] = (rankCounts[c.rank] ?? 0) + 1;
      }
    }
  }

  for (const c of sim.myHand) {
    if (c.rank === 'J') {
      score += profile.jackHoldBonus;
    } else {
      if (useCardCounting && (sim.unseenByRank[c.rank] ?? 0) === 0) {
        // Safe "dead" card in hand that can never be pişti'd!
        score += profile.deadCardBonus;
      }
      if (profile.pointCardHoldBonus > 0) {
        const pts = getCardPoints(c);
        if (pts > 0) {
          score += pts * profile.pointCardHoldBonus;
        }
      }
    }
  }

  if (rankCounts) {
    for (const count of Object.values(rankCounts)) {
      if (count && count >= 2) {
        score += profile.pairTrapBonus;
      }
    }
  }

  for (const c of sim.oppHand) {
    if (c.rank === 'J') score -= profile.oppJackPenalty;
  }

  // Last capturer advantage (more aggressively contested at high aggression)
  if (sim.lastCapturer === 0) score += profile.lastCapturerBonus;
  else if (sim.lastCapturer === 1) score -= profile.lastCapturerBonus;

  // Nonlinear Tiny Residual MLP Value Correction (24 -> 32 -> 16 -> 1)
  if (sim.useMlpValue !== false && useCardCounting) {
    const model = sim.mlpModel ?? DEFAULT_MLP_MODEL;
    if (model.blendWeight > 0) {
      score += evaluateMlpResidual(sim, useCardCounting, tableMatchProb, tableJackProb, model);
    }
  }

  if (!applyEquity) return score;

  const extraHeuristic = score - basePointDiff;
  const eq = computeMatchWinProbability({
    myScore: sim.myMatchBaseScore + sim.myPoints + 0.5 * extraHeuristic,
    oppScore: sim.oppMatchBaseScore + sim.oppPoints - 0.5 * extraHeuristic,
    targetScore: sim.config.targetScore,
    remainingDeckCards: sim.remainingDeckCards,
    remainingHandPlays: sim.myHand.length + sim.oppHand.length,
    isExactHandEnd: false,
  });

  return (eq - 0.5) * 64 + 0.35 * score;
}

/**
 * Compute explicit Pişti risk (0..1) if player plays `card` onto `pile`.
 * Incorporates Bayesian opponent hand weights when opponent still has cards in the current deal.
 */
export function computePistiRiskForPlay(
  card: Card,
  pile: readonly Card[],
  unseenByRank: Record<Rank, number>,
  unseenPoolSize: number,
  opponentNextHandSize: number,
  jackPistiPoints: number,
  oppRankWeights?: Record<Rank, number>,
): number {
  // Pişti risk occurs ONLY when playing a card onto an EMPTY table (leaving 1 card on table)
  if (pile.length !== 0) return 0;
  if (card.rank === 'J' && jackPistiPoints === 0) return 0;

  if (opponentNextHandSize > 0 && oppRankWeights) {
    return probAtLeastOneWeighted(
      unseenByRank,
      oppRankWeights,
      card.rank,
      opponentNextHandSize,
    );
  }

  const draws = opponentNextHandSize > 0 ? opponentNextHandSize : 4;
  const unseenMatches = unseenByRank[card.rank] ?? 0;
  return probAtLeastOne(Math.max(draws, unseenPoolSize), unseenMatches, draws);
}
