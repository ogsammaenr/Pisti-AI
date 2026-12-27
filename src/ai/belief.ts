import { createDeck, isClub2, isDiamond10, RANKS } from '../engine/deck';
import { getOpponent, getPlayerById } from '../engine/rules';
import type {
  BeliefSummary,
  Card,
  GameState,
  PlayerId,
  Rank,
  RankProbabilityInfo,
} from '../engine/types';

export interface BeliefState {
  perspectivePlayerId: PlayerId;
  ownHand: Card[];
  seenCardIds: Set<string>;
  unseenPool: Card[];
  opponentHandSize: number;
  deckRemainingSize: number;
  unseenByRank: Record<Rank, number>;
  seenByRank: Record<Rank, number>;
  inOwnHandByRank: Record<Rank, number>;
  bayesianRankWeights: Record<Rank, number>;
  bayesianActive: boolean;
  knowsInitialHidden: boolean;
  exactEndgame: boolean;
  summary: BeliefSummary;
}

/**
 * Hypergeometric probability of drawing at least 1 target card when drawing `draws` cards
 * without replacement from a pool of `poolSize` containing `targets` target cards.
 */
export function probAtLeastOne(poolSize: number, targets: number, draws: number): number {
  if (targets <= 0 || draws <= 0 || poolSize <= 0) return 0;
  if (draws >= poolSize) return 1;
  if (targets > poolSize - draws) return 1;

  let probZero = 1;
  for (let i = 0; i < draws; i++) {
    probZero *= (poolSize - targets - i) / (poolSize - i);
  }
  return Math.max(0, Math.min(1, 1 - probZero));
}

/**
 * Compute the k-th elementary symmetric polynomial e_k(w_1, ..., w_n):
 * the sum of products of weights over all size-k subsets.
 * Because hand sizes in Pişti satisfy k <= 4, this runs in O(n * k) (~160 flops) and is exact.
 */
function elementarySymmetricPoly(weights: readonly number[], k: number): number {
  if (k === 0) return 1;
  if (k < 0 || k > weights.length) return 0;
  const dp = new Array<number>(k + 1).fill(0);
  dp[0] = 1;
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i];
    const limit = Math.min(i + 1, k);
    for (let j = limit; j >= 1; j--) {
      dp[j] += dp[j - 1] * w;
    }
  }
  return dp[k];
}

/**
 * Exact Bayesian posterior probability that an opponent holding `draws` cards from the unseen pool
 * holds at least 1 card of `targetRank`, under the product-likelihood model P(H) ∝ Π_{c ∈ H} w(c.rank).
 */
export function probAtLeastOneWeighted(
  unseenByRank: Record<Rank, number>,
  rankWeights: Record<Rank, number>,
  targetRank: Rank,
  draws: number,
): number {
  const targetCount = unseenByRank[targetRank] ?? 0;
  if (targetCount <= 0 || draws <= 0) return 0;

  let totalCards = 0;
  for (const r of RANKS) {
    totalCards += unseenByRank[r] ?? 0;
  }
  if (totalCards <= 0) return 0;
  if (draws >= totalCards) return 1;
  if (targetCount > totalCards - draws) return 1;

  // Fast path if all unseen rank weights are uniform (1.0)
  let isUniform = true;
  for (const r of RANKS) {
    if ((unseenByRank[r] ?? 0) > 0 && Math.abs((rankWeights[r] ?? 1) - 1) > 1e-6) {
      isUniform = false;
      break;
    }
  }
  if (isUniform) {
    return probAtLeastOne(totalCards, targetCount, draws);
  }

  const allWeights: number[] = [];
  const withoutTargetWeights: number[] = [];
  for (const r of RANKS) {
    const cnt = unseenByRank[r] ?? 0;
    const w = rankWeights[r] ?? 1;
    for (let i = 0; i < cnt; i++) {
      allWeights.push(w);
      if (r !== targetRank) {
        withoutTargetWeights.push(w);
      }
    }
  }

  const totalZ = elementarySymmetricPoly(allWeights, draws);
  if (totalZ <= 0) {
    return probAtLeastOne(totalCards, targetCount, draws);
  }
  const withoutZ = elementarySymmetricPoly(withoutTargetWeights, draws);
  return Math.max(0, Math.min(1, 1 - withoutZ / totalZ));
}

export interface BayesianCalibration {
  jackExponent?: number; // >1 tightens Jack-pass evidence (early-Jack opp), <1 softens (Jack-hoarder opp)
  softFloor?: number; // minimum likelihood floor (0.015..0.045)
}

/**
 * Infer soft Bayesian likelihood multipliers (0.015..1.0) for each rank being present
 * in the opponent's CURRENT deal hand based strictly on publicly observed opponent moves
 * during the current 4-card deal, optionally calibrated to the opponent's adaptive profile.
 */
export function computeBayesianOpponentRankWeights(
  state: GameState,
  opponentId: PlayerId,
  enabled: boolean,
  calibration?: BayesianCalibration,
): Record<Rank, number> {
  const weights = {} as Record<Rank, number>;
  for (const r of RANKS) {
    weights[r] = 1.0;
  }
  if (!enabled) return weights;

  const jackExp = calibration?.jackExponent ?? 1.0;
  const softFloor = calibration?.softFloor ?? 0.015;
  const scaleJackMult = (baseMult: number) =>
    Math.abs(jackExp - 1.0) < 0.01 ? baseMult : Math.pow(baseMult, jackExp);

  for (const entry of state.playedHistory) {
    // Only moves made in the CURRENT deal reflect cards still in the opponent's current hand
    if (entry.dealNumber !== state.dealNumber || entry.playerId !== opponentId) {
      continue;
    }
    const topRank = entry.topRankBefore;
    const pileSize = entry.pileSizeBefore;
    if (!topRank || !pileSize || pileSize <= 0) {
      continue;
    }
    const visPts = entry.visiblePilePointsBefore ?? 0;

    if (entry.captureType === 'none') {
      if (pileSize === 1) {
        // Opponent passed on a single-card Pişti opportunity
        if (topRank === 'J') {
          weights['J'] *= state.config.jackPistiPoints > 0 ? 0.02 : 0.12;
        } else {
          weights[topRank] *= 0.03;
          // Evidence against Jack on a single non-Jack card scales with visible point value
          if (visPts >= 3) weights['J'] *= scaleJackMult(0.18);
          else if (visPts >= 2) weights['J'] *= scaleJackMult(0.28);
          else if (visPts >= 1) weights['J'] *= scaleJackMult(0.65);
          else weights['J'] *= scaleJackMult(0.88);
        }
      } else {
        // Opponent passed on a multi-card pile capture
        weights[topRank] *= pileSize >= 4 || visPts >= 2 ? 0.04 : 0.09;
        if (topRank !== 'J') {
          if (visPts >= 3 || pileSize >= 6) weights['J'] *= scaleJackMult(0.1);
          else if (visPts >= 2 || pileSize >= 4) weights['J'] *= scaleJackMult(0.22);
          else if (visPts >= 1 || pileSize >= 3) weights['J'] *= scaleJackMult(0.48);
          else weights['J'] *= scaleJackMult(0.82);
        }
      }
    } else if (
      entry.captureType === 'capture' &&
      entry.card.rank === 'J' &&
      topRank !== 'J'
    ) {
      // Opponent spent a Jack instead of matching `topRank` -> very unlikely to hold `topRank`
      weights[topRank] *= 0.08;
    }
  }

  // Soft floor prevents zero-probability degeneracy if opponent makes an unorthodox bluff/misplay
  for (const r of RANKS) {
    weights[r] = Math.max(softFloor, Math.min(1.0, weights[r]));
  }
  return weights;
}

export function buildBeliefState(
  state: GameState,
  perspectivePlayerId: PlayerId,
  trackingMode: 'none' | 'basic' | 'full' = 'full',
  bayesianCalibration?: BayesianCalibration,
): BeliefState {
  const self = getPlayerById(state, perspectivePlayerId);
  const opponent = getOpponent(state, perspectivePlayerId);
  const allCards = createDeck();

  const seenCardIds = new Set<string>();

  // 1. Always know own current hand
  for (const c of self.hand) {
    seenCardIds.add(c.id);
  }

  // 2. Always know the visible cards currently on table
  if (!state.initialPileCaptured) {
    // First 3 cards are face-down; 4th onward are face-up
    for (let i = state.initialHiddenCount; i < state.tablePile.length; i++) {
      seenCardIds.add(state.tablePile[i].id);
    }
  } else {
    for (const c of state.tablePile) {
      seenCardIds.add(c.id);
    }
  }

  // 3. History tracking depends on difficulty trackingMode
  if (trackingMode === 'full') {
    for (const entry of state.playedHistory) {
      seenCardIds.add(entry.card.id);
    }
    // Initial 3 face-down cards are known ONLY if this player captured the initial pile
    if (state.initialPileCaptured && state.initialPileCapturerId === perspectivePlayerId) {
      for (const c of state.initialHiddenCards) {
        seenCardIds.add(c.id);
      }
    }
    // Also know the initial face-up 4th card even after it was captured
    // (Wait: if initialPileCaptured is true, all cards captured during the first capture
    // include the 4th card that was face-up on the table at the start of the hand!)
    // Since we can find the initial 4th card from either player's captured pile if we know it was visible,
    // let's make sure we track it cleanly: every player saw the initial face-up card!
    // In `GameState`, initialHiddenCards are indices 0..2; the 4th initial table card is whichever card
    // was captured in the first capture that isn't in initialHiddenCards and isn't the capturing played card.
    if (state.initialPileCaptured && state.initialPileCapturerId) {
      const firstCapturer = getPlayerById(state, state.initialPileCapturerId);
      const hiddenIds = new Set(state.initialHiddenCards.map((c) => c.id));
      // The first 4 cards of firstCapturer.captured are the initial 4 table cards (indices 0..3)
      // because the initial pile was captured first! Index 3 was the face-up card everyone saw.
      if (firstCapturer.captured.length >= 4) {
        const initialFaceUp = firstCapturer.captured[3];
        if (initialFaceUp && !hiddenIds.has(initialFaceUp.id)) {
          seenCardIds.add(initialFaceUp.id);
        }
      }
    }
  } else if (trackingMode === 'basic') {
    // Intermediate AI remembers high-value cards (J, A, ♦10, ♣2) and the last 4 played cards
    const recentStart = Math.max(0, state.playedHistory.length - 4);
    for (let i = 0; i < state.playedHistory.length; i++) {
      const c = state.playedHistory[i].card;
      if (
        i >= recentStart ||
        c.rank === 'J' ||
        c.rank === 'A' ||
        isDiamond10(c) ||
        isClub2(c)
      ) {
        seenCardIds.add(c.id);
      }
    }
  }
  // trackingMode === 'none': Beginner only sees own hand and current visible table cards!

  const unseenPool = allCards.filter((c) => !seenCardIds.has(c.id));

  const unseenByRank = {} as Record<Rank, number>;
  const seenByRank = {} as Record<Rank, number>;
  const inOwnHandByRank = {} as Record<Rank, number>;

  for (const r of RANKS) {
    unseenByRank[r] = 0;
    seenByRank[r] = 0;
    inOwnHandByRank[r] = 0;
  }

  for (const c of allCards) {
    if (seenCardIds.has(c.id)) {
      seenByRank[c.rank]++;
    } else {
      unseenByRank[c.rank]++;
    }
  }
  for (const c of self.hand) {
    inOwnHandByRank[c.rank]++;
  }

  const opponentHandSize = opponent.hand.length;
  const deckRemainingSize = state.deck.length;
  const knowsInitialHidden =
    state.initialPileCaptured && state.initialPileCapturerId === perspectivePlayerId;
  const exactEndgame =
    trackingMode === 'full' &&
    deckRemainingSize === 0 &&
    unseenPool.length <= opponentHandSize + 3;

  const ownHandIds = new Set(self.hand.map((c) => c.id));
  const diamond10Id = 'diamonds-10';
  const club2Id = 'clubs-2';

  const diamond10Status: BeliefSummary['diamond10Status'] = ownHandIds.has(diamond10Id)
    ? 'in-hand'
    : seenCardIds.has(diamond10Id)
      ? 'seen'
      : 'unseen';

  const club2Status: BeliefSummary['club2Status'] = ownHandIds.has(club2Id)
    ? 'in-hand'
    : seenCardIds.has(club2Id)
      ? 'seen'
      : 'unseen';

  const bayesianEnabled = trackingMode === 'full';
  const bayesianRankWeights = computeBayesianOpponentRankWeights(
    state,
    opponent.id,
    bayesianEnabled,
    bayesianCalibration,
  );
  const canDeduceHandSubset =
    bayesianEnabled &&
    opponentHandSize > 0 &&
    unseenPool.length > opponentHandSize;
  const bayesianActive =
    canDeduceHandSubset &&
    RANKS.some((r) => unseenByRank[r] > 0 && bayesianRankWeights[r] < 0.95);
  const ruledOutRanks: Rank[] = canDeduceHandSubset
    ? RANKS.filter((r) => unseenByRank[r] > 0 && bayesianRankWeights[r] <= 0.25)
    : [];

  const ranks: RankProbabilityInfo[] = RANKS.map((rank) => ({
    rank,
    totalInDeck: 4,
    seenCount: seenByRank[rank],
    unseenCount: unseenByRank[rank],
    inOwnHandCount: inOwnHandByRank[rank],
    opponentHasProbability: bayesianActive
      ? probAtLeastOneWeighted(
          unseenByRank,
          bayesianRankWeights,
          rank,
          opponentHandSize,
        )
      : probAtLeastOne(unseenPool.length, unseenByRank[rank], opponentHandSize),
    bayesianWeight: Number(bayesianRankWeights[rank].toFixed(3)),
  }));

  const topCard =
    state.tablePile.length > 0 ? state.tablePile[state.tablePile.length - 1] : null;
  const topCardMatchProbability = topCard
    ? bayesianActive
      ? probAtLeastOneWeighted(
          unseenByRank,
          bayesianRankWeights,
          topCard.rank,
          opponentHandSize,
        )
      : probAtLeastOne(
          unseenPool.length,
          unseenByRank[topCard.rank],
          opponentHandSize,
        )
    : 0;

  return {
    perspectivePlayerId,
    ownHand: [...self.hand],
    seenCardIds,
    unseenPool,
    opponentHandSize,
    deckRemainingSize,
    unseenByRank,
    seenByRank,
    inOwnHandByRank,
    bayesianRankWeights,
    bayesianActive,
    knowsInitialHidden,
    exactEndgame,
    summary: {
      unseenPoolSize: unseenPool.length,
      opponentHandSize,
      deckRemainingSize,
      unseenJacks: unseenByRank['J'],
      diamond10Status,
      club2Status,
      topCardMatchProbability,
      ranks,
      knowsInitialHidden,
      exactEndgame,
      bayesianActive,
      ruledOutRanks,
    },
  };
}

/**
 * Binomial coefficient C(n, k)
 */
export function binomial(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  if (k === 0 || k === n) return 1;
  const m = Math.min(k, n - k);
  let res = 1;
  for (let i = 1; i <= m; i++) {
    res = (res * (n - m + i)) / i;
  }
  return Math.round(res);
}

/**
 * Enumerate all k-combinations of `cards` (used for exact endgame when C(n, k) is small).
 */
export function enumerateCombinations(cards: readonly Card[], k: number): Card[][] {
  const results: Card[][] = [];
  if (k === 0) return [[]];
  if (k > cards.length) return [];

  const current: Card[] = [];
  function backtrack(start: number) {
    if (current.length === k) {
      results.push([...current]);
      return;
    }
    const remainingNeeded = k - current.length;
    for (let i = start; i <= cards.length - remainingNeeded; i++) {
      current.push(cards[i]);
      backtrack(i + 1);
      current.pop();
    }
  }
  backtrack(0);
  return results;
}

/**
 * Deterministic fast PRNG (Mulberry32) so PIMC sampling is reproducible and fast.
 */
export function createPrng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Sample `count` opponent hands of size `handSize` from `unseenPool`, optionally weighted
 * by exact Bayesian posterior P(H) ∝ Π_{c ∈ H} rankWeights[c.rank].
 *
 * - When `C(unseenPool.length, handSize) <= maxSamples`, enumerates ALL exact worlds and
 *   returns their exact normalized posterior probabilities in `weights`.
 * - Otherwise, draws `maxSamples` exact posterior samples without replacement using
 *   suffix elementary-symmetric-polynomial conditional sampling, with uniform Monte Carlo weights.
 */
export function sampleOpponentHands(
  unseenPool: readonly Card[],
  handSize: number,
  maxSamples: number,
  seed: number,
  rankWeights?: Record<Rank, number>,
): { hands: Card[][]; weights: number[]; isExactEnumeration: boolean } {
  if (handSize === 0) {
    return { hands: [[]], weights: [1], isExactEnumeration: true };
  }
  if (unseenPool.length <= handSize) {
    return { hands: [[...unseenPool]], weights: [1], isExactEnumeration: true };
  }

  const cardWeights = unseenPool.map((c) => rankWeights?.[c.rank] ?? 1.0);
  const hasNonUniformWeights =
    rankWeights != null && cardWeights.some((w) => Math.abs(w - 1.0) > 1e-6);

  const totalCombos = binomial(unseenPool.length, handSize);
  if (totalCombos <= maxSamples) {
    const hands = enumerateCombinations(unseenPool, handSize);
    if (!hasNonUniformWeights) {
      const uniformW = 1 / Math.max(1, hands.length);
      return {
        hands,
        weights: new Array<number>(hands.length).fill(uniformW),
        isExactEnumeration: true,
      };
    }

    const rawWeights = hands.map((hand) => {
      let prod = 1;
      for (const c of hand) {
        prod *= rankWeights[c.rank] ?? 1.0;
      }
      return prod;
    });
    const sumW = rawWeights.reduce((acc, v) => acc + v, 0);
    const weights =
      sumW > 0
        ? rawWeights.map((w) => w / sumW)
        : new Array<number>(hands.length).fill(1 / Math.max(1, hands.length));
    return {
      hands,
      weights,
      isExactEnumeration: true,
    };
  }

  const rng = createPrng(seed);
  const hands: Card[][] = [];

  if (!hasNonUniformWeights) {
    const pool = [...unseenPool];
    for (let s = 0; s < maxSamples; s++) {
      // Partial Fisher-Yates for first `handSize` elements
      for (let i = 0; i < handSize; i++) {
        const j = i + Math.floor(rng() * (pool.length - i));
        const tmp = pool[i];
        pool[i] = pool[j];
        pool[j] = tmp;
      }
      hands.push(pool.slice(0, handSize));
    }
    const uniformW = 1 / maxSamples;
    return {
      hands,
      weights: new Array<number>(maxSamples).fill(uniformW),
      isExactEnumeration: false,
    };
  }

  // Exact conditional subset sampling via suffix elementary symmetric polynomials S[i][r]
  // S[i][r] = sum of products of size r drawn from cardWeights[i..N-1]
  const n = unseenPool.length;
  const suffix: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(handSize + 1).fill(0),
  );
  suffix[n][0] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suffix[i][0] = 1;
    const w = cardWeights[i];
    const maxR = Math.min(handSize, n - i);
    for (let r = 1; r <= maxR; r++) {
      suffix[i][r] = suffix[i + 1][r] + w * suffix[i + 1][r - 1];
    }
  }

  for (let s = 0; s < maxSamples; s++) {
    const picked: Card[] = [];
    let rem = handSize;
    for (let i = 0; i < n && rem > 0; i++) {
      const denom = suffix[i][rem];
      const probPick =
        denom > 0 ? (cardWeights[i] * suffix[i + 1][rem - 1]) / denom : rem / (n - i);
      if (rng() < probPick) {
        picked.push(unseenPool[i]);
        rem--;
      }
    }
    // Safety guard if floating-point rounding left a slot unfilled
    for (let i = n - 1; rem > 0 && i >= 0; i--) {
      if (!picked.includes(unseenPool[i])) {
        picked.push(unseenPool[i]);
        rem--;
      }
    }
    hands.push(picked);
  }

  const uniformW = 1 / maxSamples;
  return {
    hands,
    weights: new Array<number>(maxSamples).fill(uniformW),
    isExactEnumeration: false,
  };
}
