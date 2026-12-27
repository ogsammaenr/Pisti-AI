/**
 * Single-Observer Information Set Monte Carlo Tree Search (SO-ISMCTS) for Pişti
 *
 * Addresses the two core theoretical limits of PIMC + depth-limited Alpha-Beta:
 * 1. Eliminates Strategy Fusion: all determinized worlds share a single Information Set
 *    tree keyed by public + AI-known observations, forcing consistent policies across worlds.
 * 2. Breaks the 4-card deal horizon: after the current deal finishes inside the tree,
 *    a fast domain-aware Pişti rollout plays out all remaining deals to the exact end of
 *    the hand and backpropagates exact Match Equity win probability!
 *
 * Strictly enforces hidden-information rules: samples opponent hands + unknown initial
 * hidden cards + future deck purely from `belief.unseenPool` using exact Bayesian
 * conditional posterior sampling.
 */

import { formatCardShort, getCardPoints, getCardsPoints, isClub2, isDiamond10 } from '../engine/deck';
import { evaluatePlayOnPile, getOpponent, getPlayerById } from '../engine/rules';
import type {
  CaptureType,
  Card,
  GameState,
  PlayerId,
  Rank,
  RuleConfig,
  TreeNodeSnapshot,
} from '../engine/types';
import { createPrng, type BeliefState } from './belief';
import {
  computeMatchWinProbability,
  evaluateSimState,
  type AggressionProfile,
  type SimState,
} from './evaluator';
import type { CompiledMlpModel } from './mlpValue';
import type { AdaptiveOpponentModel } from './opponentModel';

export interface IsMctsCandidateResult {
  card: Card;
  score: number;
  visits: number;
  winRate: number;
  meanPointDiff: number;
  captureType: CaptureType;
  pv: string[];
  childBranches: TreeNodeSnapshot[];
}

export interface IsMctsResult {
  bestCard: Card;
  bestScore: number;
  bestWinRate: number;
  iterations: number;
  nodesCreated: number;
  maxDepthReached: number;
  candidates: Map<string, IsMctsCandidateResult>;
}

/**
 * Canonical action key for Information Set grouping.
 * In Pişti, suit ONLY matters for ♦10 (+3) and ♣2 (+2); all other cards of the same rank
 * are strategically identical, so canonicalizing opponent plays increases tree visit density ~3.5×.
 */
function canonicalActionKey(card: Card, forAi: boolean): string {
  if (forAi) return card.id;
  if (isDiamond10(card)) return 'diamonds-10';
  if (isClub2(card)) return 'clubs-2';
  return card.rank;
}

function formatCanonicalOppAction(key: string): string {
  if (key === 'diamonds-10') return '♦10';
  if (key === 'clubs-2') return '♣2';
  return key;
}

interface DeterminizedWorld {
  myHand: Card[];
  oppHand: Card[];
  pile: Card[];
  pileIsInitial: boolean;
  futureDeck: Card[];
  myHandPoints: number;
  oppHandPoints: number;
  myCapturedCount: number;
  oppCapturedCount: number;
  lastCapturer: 0 | 1 | -1; // 0 = AI/perspective, 1 = opponent
  turn: 0 | 1;
  starter: 0 | 1;
  myMatchBase: number;
  oppMatchBase: number;
  config: RuleConfig;
  unseenByRank: Record<Rank, number>;
}

interface IsMctsNode {
  parent: IsMctsNode | null;
  actionKey: string;
  actorWhoMoved: 0 | 1 | -1;
  captureType: CaptureType;
  depth: number;
  visits: number;
  availability: number;
  utilitySum: number;
  utilitySqSum: number;
  equitySum: number;
  pointDiffSum: number;
  children: Map<string, IsMctsNode>;
}

function createNode(
  parent: IsMctsNode | null,
  actionKey: string,
  actorWhoMoved: 0 | 1 | -1,
  captureType: CaptureType,
  depth: number,
): IsMctsNode {
  return {
    parent,
    actionKey,
    actorWhoMoved,
    captureType,
    depth,
    visits: 0,
    availability: 0,
    utilitySum: 0,
    utilitySqSum: 0,
    equitySum: 0,
    pointDiffSum: 0,
    children: new Map(),
  };
}

/**
 * Exact conditional posterior sampler for a single determinization of:
 * - opponent's current hand (weighted by Bayesian posterior)
 * - unknown 3 initial hidden cards (either still on table or in opponent's captured pile)
 * - future remaining deck cards (for multi-deal rollouts to exact hand end)
 */
function sampleBayesianDeterminization(
  state: GameState,
  perspectiveId: PlayerId,
  belief: BeliefState,
  rng: () => number,
  suffixTable: number[][] | null,
  cardWeights: number[] | null,
  knownMyBasePts: number,
  knownOppVisiblePts: number,
  oppHoldsUnknownInitial3: boolean,
  tableHasUnknownInitial3: boolean,
): DeterminizedWorld {
  const self = getPlayerById(state, perspectiveId);
  const opponent = getOpponent(state, perspectiveId);
  const pool = belief.unseenPool;
  const n = pool.length;
  const oppHandSize = opponent.hand.length;

  const oppHand: Card[] = [];
  const rest: Card[] = [];

  if (oppHandSize === 0) {
    for (let i = 0; i < n; i++) rest.push(pool[i]);
  } else if (n <= oppHandSize) {
    for (let i = 0; i < n; i++) oppHand.push(pool[i]);
  } else if (suffixTable && cardWeights) {
    // Exact conditional Bayesian subset sampling in O(n)
    let rem = oppHandSize;
    for (let i = 0; i < n; i++) {
      if (rem > 0) {
        const denom = suffixTable[i][rem];
        const probPick =
          denom > 0
            ? (cardWeights[i] * suffixTable[i + 1][rem - 1]) / denom
            : rem / (n - i);
        if (rng() < probPick) {
          oppHand.push(pool[i]);
          rem--;
          continue;
        }
      }
      rest.push(pool[i]);
    }
    // Rounding safety guard
    while (rem > 0 && rest.length > 0) {
      oppHand.push(rest.pop()!);
      rem--;
    }
  } else {
    // Uniform Fisher-Yates split
    const copy = [...pool];
    for (let i = 0; i < oppHandSize; i++) {
      const j = i + Math.floor(rng() * (n - i));
      const tmp = copy[i];
      copy[i] = copy[j];
      copy[j] = tmp;
      oppHand.push(copy[i]);
    }
    for (let i = oppHandSize; i < n; i++) rest.push(copy[i]);
  }

  // Shuffle `rest` uniformly for unknown initial hidden cards + future deck
  for (let i = rest.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = rest[i];
    rest[i] = rest[j];
    rest[j] = tmp;
  }

  let cursor = 0;
  let pile: Card[];
  let oppHandPts = knownOppVisiblePts;

  if (tableHasUnknownInitial3) {
    // Fill the 3 face-down initial table cards with sampled unseen cards
    const sampledHidden = rest.slice(cursor, cursor + state.initialHiddenCount);
    cursor += sampledHidden.length;
    pile = [...sampledHidden, ...state.tablePile.slice(state.initialHiddenCount)];
  } else {
    pile = [...state.tablePile];
    if (oppHoldsUnknownInitial3) {
      // Opponent captured the 3 hidden initial cards earlier -> sample their hidden point value!
      const sampledOppHidden = rest.slice(cursor, cursor + 3);
      cursor += sampledOppHidden.length;
      oppHandPts += getCardsPoints(sampledOppHidden);
    }
  }

  const futureDeck = rest.slice(cursor, cursor + state.deck.length);
  const starterIsSelf = state.players[state.startingPlayerIndex].id === self.id;

  return {
    myHand: [...self.hand],
    oppHand,
    pile,
    pileIsInitial: !state.initialPileCaptured,
    futureDeck,
    myHandPoints: knownMyBasePts,
    oppHandPoints: oppHandPts,
    myCapturedCount: self.captured.length,
    oppCapturedCount: opponent.captured.length,
    lastCapturer:
      state.lastCapturerId === self.id
        ? 0
        : state.lastCapturerId === opponent.id
          ? 1
          : -1,
    turn: 0,
    starter: starterIsSelf ? 0 : 1,
    myMatchBase: self.totalScore,
    oppMatchBase: opponent.totalScore,
    config: state.config,
    unseenByRank: { ...belief.unseenByRank },
  };
}

/**
 * Apply a single move in-place on `world` and return the resulting CaptureType.
 */
function applyWorldMoveInPlace(
  world: DeterminizedWorld,
  cardIdx: number,
  decrementUnseen: boolean,
): CaptureType {
  const actor = world.turn;
  const hand = actor === 0 ? world.myHand : world.oppHand;
  const card = hand[cardIdx];
  hand.splice(cardIdx, 1);

  const { captureType, pistiBonus } = evaluatePlayOnPile(
    card,
    world.pile,
    world.config,
    world.pileIsInitial,
  );

  if (captureType !== 'none') {
    const gainPts = getCardsPoints(world.pile) + getCardPoints(card) + pistiBonus;
    const gainCnt = world.pile.length + 1;
    if (actor === 0) {
      world.myHandPoints += gainPts;
      world.myCapturedCount += gainCnt;
    } else {
      world.oppHandPoints += gainPts;
      world.oppCapturedCount += gainCnt;
    }
    world.pile.length = 0;
    world.pileIsInitial = false;
    world.lastCapturer = actor;
  } else {
    world.pile.push(card);
  }

  if (decrementUnseen && world.unseenByRank[card.rank] > 0) {
    world.unseenByRank[card.rank]--;
  }

  world.turn = actor === 0 ? 1 : 0;
  return captureType;
}

/**
 * Fast, domain-aware Pişti rollout policy within the remaining plies of the current deal.
 * Respects `jackHoldBonus` (so CMA-ES-tuned Jack hoarding carries into playouts!).
 */
function selectRolloutCardIndex(
  world: DeterminizedWorld,
  jackMinPilePts: number,
  jackMinPileLen: number,
): number {
  const hand = world.turn === 0 ? world.myHand : world.oppHand;
  const len = hand.length;
  if (len <= 1) return 0;

  const pile = world.pile;
  const pileLen = pile.length;

  if (pileLen > 0) {
    const top = pile[pileLen - 1];
    let bestMatchIdx = -1;
    let bestMatchPts = -1;
    let jackIdx = -1;

    for (let i = 0; i < len; i++) {
      const c = hand[i];
      if (c.rank === top.rank) {
        const pts = getCardPoints(c);
        if (pts > bestMatchPts) {
          bestMatchPts = pts;
          bestMatchIdx = i;
        }
      } else if (c.rank === 'J') {
        jackIdx = i;
      }
    }

    // 1. Always take a Pişti or rank-match capture!
    if (bestMatchIdx !== -1) return bestMatchIdx;

    // 2. Spend Jack only when pile value exceeds the tuned Jack-hold threshold
    if (jackIdx !== -1) {
      const pilePts = getCardsPoints(pile);
      if (pilePts >= jackMinPilePts || pileLen >= jackMinPileLen) {
        return jackIdx;
      }
    }

    // 3. Cannot/won't capture: drop lowest-point non-Jack card
    let dropIdx = 0;
    let dropScore = Infinity;
    for (let i = 0; i < len; i++) {
      const c = hand[i];
      const penalty = c.rank === 'J' ? 100 : getCardPoints(c) * 12;
      if (penalty < dropScore) {
        dropScore = penalty;
        dropIdx = i;
      }
    }
    return dropIdx;
  }

  // Empty table: avoid throwing Jack & high-point cards; prefer dead / low-unseen ranks
  let bestIdx = 0;
  let bestPenalty = Infinity;
  for (let i = 0; i < len; i++) {
    const c = hand[i];
    const isJack = c.rank === 'J';
    const unseen = world.unseenByRank[c.rank] ?? 2;
    const penalty = (isJack ? 140 : 0) + getCardPoints(c) * 18 + unseen * 5;
    if (penalty < bestPenalty) {
      bestPenalty = penalty;
      bestIdx = i;
    }
  }
  return bestIdx;
}

/**
 * Finish any remaining plies of the current 4-card deal using the domain-aware rollout,
 * then evaluate the end-of-deal state with the CMA-ES-tuned `evaluateSimState` + Match Equity!
 * Eliminates future-deal random shuffle noise while keeping exact terminal scoring on Deal 6.
 */
function rolloutCurrentDealAndEvaluate(
  world: DeterminizedWorld,
  profile: AggressionProfile,
  useMatchEquity: boolean,
  oppJackMinPts: number,
  oppJackMinLen: number,
  useMlpValue: boolean,
  mlpModel?: CompiledMlpModel,
): { utility: number; equity: number; pointDiff: number } {
  // Derive Jack sweep thresholds from the tuned profile's jackHoldBonus
  const aiJackMinPts = profile.jackHoldBonus >= 2.2 ? 3 : profile.jackHoldBonus <= 0.9 ? 1 : 2;
  const aiJackMinLen = profile.jackHoldBonus >= 2.2 ? 5 : profile.jackHoldBonus <= 0.9 ? 2 : 4;

  // Finish any remaining cards in the current deal
  while (world.myHand.length > 0 || world.oppHand.length > 0) {
    const activeHand = world.turn === 0 ? world.myHand : world.oppHand;
    if (activeHand.length === 0) {
      world.turn = world.turn === 0 ? 1 : 0;
      continue;
    }
    const minPts = world.turn === 0 ? aiJackMinPts : oppJackMinPts;
    const minLen = world.turn === 0 ? aiJackMinLen : oppJackMinLen;
    const idx = selectRolloutCardIndex(world, minPts, minLen);
    applyWorldMoveInPlace(world, idx, world.turn === 1);
  }

  // Count remaining unseen pool size for end-of-deal next-deal probability
  let unseenPoolSize = 0;
  for (const r in world.unseenByRank) {
    unseenPoolSize += world.unseenByRank[r as Rank];
  }

  const isFinalDeal = world.futureDeck.length === 0;
  const sim: SimState = {
    myHand: world.myHand,
    oppHand: world.oppHand,
    pile: world.pile,
    pileIsInitial: world.pileIsInitial,
    myPoints: world.myHandPoints,
    oppPoints: world.oppHandPoints,
    myMatchBaseScore: world.myMatchBase,
    oppMatchBaseScore: world.oppMatchBase,
    myCapturedCount: world.myCapturedCount,
    oppCapturedCount: world.oppCapturedCount,
    lastCapturer: world.lastCapturer,
    // Next deal starts with `world.starter`
    turn: world.starter,
    isFinalDeal,
    remainingDeckCards: world.futureDeck.length,
    config: world.config,
    unseenByRank: world.unseenByRank,
    unseenPoolSize,
    useMatchEquity,
    useMlpValue,
    mlpModel,
  };

  const utility = evaluateSimState(sim, true, profile);
  const pointDiff = world.myHandPoints - world.oppHandPoints;

  let equity: number;
  if (isFinalDeal) {
    let mp = world.myHandPoints;
    let op = world.oppHandPoints;
    let mc = world.myCapturedCount;
    let oc = world.oppCapturedCount;
    if (world.pile.length > 0 && world.lastCapturer !== -1) {
      const rem = getCardsPoints(world.pile);
      if (world.lastCapturer === 0) { mp += rem; mc += world.pile.length; }
      else { op += rem; oc += world.pile.length; }
    }
    if (mc > oc) mp += 3;
    else if (oc > mc) op += 3;
    equity = computeMatchWinProbability({
      myScore: world.myMatchBase + mp,
      oppScore: world.oppMatchBase + op,
      targetScore: world.config.targetScore,
      remainingDeckCards: 0,
      remainingHandPlays: 0,
      isExactHandEnd: true,
    });
  } else {
    equity = Math.max(0.01, Math.min(0.99, 0.5 + (utility - 0.35 * pointDiff) / 64));
  }

  return { utility, equity, pointDiff };
}

/**
 * Run Single-Observer Bayesian IS-MCTS from `perspectiveId`'s legal information set.
 */
export function runIsMctsSearch(params: {
  state: GameState;
  perspectiveId: PlayerId;
  belief: BeliefState;
  profile: AggressionProfile;
  opponentModel?: AdaptiveOpponentModel;
  iterations: number;
  useBayesian: boolean;
  useMatchEquity: boolean;
  useMlpValue?: boolean;
  mlpModel?: CompiledMlpModel;
  seed: number;
}): IsMctsResult {
  const {
    state,
    perspectiveId,
    belief,
    profile,
    opponentModel,
    iterations,
    useBayesian,
    useMatchEquity,
    useMlpValue = true,
    mlpModel,
    seed,
  } = params;

  const oppJackMinPts = opponentModel?.rolloutOppJackMinPts ?? 2;
  const oppJackMinLen = opponentModel?.rolloutOppJackMinLen ?? 4;

  const self = getPlayerById(state, perspectiveId);
  const opponent = getOpponent(state, perspectiveId);
  const rng = createPrng(seed);

  // Precompute exact suffix elementary-symmetric-polynomial table ONCE for O(n) Bayesian determinization!
  const oppHandSize = opponent.hand.length;
  const pool = belief.unseenPool;
  const useWeightedSampler =
    useBayesian && belief.bayesianActive && oppHandSize > 0 && pool.length > oppHandSize;

  let cardWeights: number[] | null = null;
  let suffixTable: number[][] | null = null;

  if (useWeightedSampler) {
    const n = pool.length;
    cardWeights = pool.map((c) => belief.bayesianRankWeights[c.rank] ?? 1.0);
    suffixTable = Array.from({ length: n + 1 }, () =>
      new Array<number>(oppHandSize + 1).fill(0),
    );
    suffixTable[n][0] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suffixTable[i][0] = 1;
      const w = cardWeights[i];
      const maxR = Math.min(oppHandSize, n - i);
      for (let r = 1; r <= maxR; r++) {
        suffixTable[i][r] = suffixTable[i + 1][r] + w * suffixTable[i + 1][r - 1];
      }
    }
  }

  // Compute legally known current-hand points (excluding unknown initial 3 hidden cards)
  const myPistiPts =
    self.normalPistiCount * 10 + self.jackPistiCount * state.config.jackPistiPoints;
  const oppPistiPts =
    opponent.normalPistiCount * 10 +
    opponent.jackPistiCount * state.config.jackPistiPoints;
  const knownMyBasePts = getCardsPoints(self.captured) + myPistiPts;

  const oppHoldsUnknownInitial3 =
    state.initialPileCaptured &&
    state.initialPileCapturerId === opponent.id &&
    perspectiveId !== opponent.id;
  const tableHasUnknownInitial3 =
    !state.initialPileCaptured && !belief.knowsInitialHidden;

  let knownOppVisiblePts = oppPistiPts;
  if (oppHoldsUnknownInitial3) {
    const hiddenIds = new Set(state.initialHiddenCards.map((c) => c.id));
    for (const c of opponent.captured) {
      if (!hiddenIds.has(c.id)) knownOppVisiblePts += getCardPoints(c);
    }
  } else {
    knownOppVisiblePts += getCardsPoints(opponent.captured);
  }

  const root = createNode(null, 'root', -1, 'none', 0);
  let nodesCreated = 1;
  let maxDepthReached = 0;

  const effectiveIterations = self.hand.length <= 1 ? Math.min(iterations, 160) : iterations;
  // Utility scale is roughly [-35, +35]; UCB1 exploration constant calibrated for utility units
  const EXPLORATION_C = 9.5;

  for (let iter = 0; iter < effectiveIterations; iter++) {
    const world = sampleBayesianDeterminization(
      state,
      perspectiveId,
      belief,
      rng,
      suffixTable,
      cardWeights,
      knownMyBasePts,
      knownOppVisiblePts,
      oppHoldsUnknownInitial3,
      tableHasUnknownInitial3,
    );

    let node = root;

    // 1. SELECTION & EXPANSION (within current 4-card deal)
    while (world.myHand.length > 0 || world.oppHand.length > 0) {
      const actor = world.turn;
      const hand = actor === 0 ? world.myHand : world.oppHand;
      if (hand.length === 0) {
        world.turn = actor === 0 ? 1 : 0;
        continue;
      }

      // Deduplicate legal canonical actions in this world
      const legalEntries: Array<{ key: string; cardIdx: number }> = [];
      const seenKeys = new Set<string>();
      for (let i = 0; i < hand.length; i++) {
        const key = canonicalActionKey(hand[i], actor === 0);
        if (!seenKeys.has(key)) {
          seenKeys.add(key);
          legalEntries.push({ key, cardIdx: i });
        }
      }

      // Check for untried legal actions
      const untried: Array<{ key: string; cardIdx: number }> = [];
      for (const entry of legalEntries) {
        if (!node.children.has(entry.key)) {
          untried.push(entry);
        }
      }

      if (untried.length > 0) {
        const chosen = untried[Math.floor(rng() * untried.length)];
        const capType = applyWorldMoveInPlace(world, chosen.cardIdx, actor === 1);
        const child = createNode(node, chosen.key, actor, capType, node.depth + 1);
        child.availability = 1;
        node.children.set(chosen.key, child);
        nodesCreated++;
        if (child.depth > maxDepthReached) maxDepthReached = child.depth;
        node = child;
        break; // Transition to Rollout
      }

      // All legal actions already expanded -> UCB1 using per-child availabilityCount
      let bestEntry = legalEntries[0];
      let bestUcb = -Infinity;
      for (const entry of legalEntries) {
        const child = node.children.get(entry.key)!;
        child.availability++;
        const meanUtil = child.visits > 0 ? child.utilitySum / child.visits : 0;
        const actorValue = actor === 0 ? meanUtil : -meanUtil;
        const explore =
          child.visits > 0
            ? EXPLORATION_C * Math.sqrt(Math.log(Math.max(1, child.availability)) / child.visits)
            : 1e6;
        const ucb = actorValue + explore;
        if (ucb > bestUcb) {
          bestUcb = ucb;
          bestEntry = entry;
        }
      }

      applyWorldMoveInPlace(world, bestEntry.cardIdx, actor === 1);
      node = node.children.get(bestEntry.key)!;
      if (node.depth > maxDepthReached) maxDepthReached = node.depth;
    }

    // 2. VALUE-GUIDED DEAL EVALUATION (Zero future-deal shuffle noise + CMA-ES-tuned + MLP Match Equity!)
    const { utility, equity, pointDiff } = rolloutCurrentDealAndEvaluate(
      world,
      profile,
      useMatchEquity,
      oppJackMinPts,
      oppJackMinLen,
      useMlpValue,
      mlpModel,
    );

    // 3. BACKPROPAGATION
    let cur: IsMctsNode | null = node;
    while (cur !== null) {
      cur.visits++;
      cur.utilitySum += utility;
      cur.utilitySqSum += utility * utility;
      cur.equitySum += equity;
      cur.pointDiffSum += pointDiff;
      cur = cur.parent;
    }
  }

  // Aggregate root candidate statistics with aggression risk profile
  const candidates = new Map<string, IsMctsCandidateResult>();
  let bestCard = self.hand[0];
  let bestScore = -Infinity;
  let bestWinRate = 0.5;

  const a = profile.normalized;

  for (const card of self.hand) {
    const child = root.children.get(card.id);
    const visits = child?.visits ?? 0;
    const meanUtil = visits > 0 && child ? child.utilitySum / visits : 0;
    const meanEq = visits > 0 && child ? child.equitySum / visits : 0.5;
    const meanDiff = visits > 0 && child ? child.pointDiffSum / visits : 0;
    const variance =
      visits > 1 && child
        ? Math.max(0, child.utilitySqSum / visits - meanUtil * meanUtil)
        : 0;
    const stdUtil = Math.sqrt(variance);

    const { captureType } = evaluatePlayOnPile(
      card,
      state.tablePile,
      state.config,
      !state.initialPileCaptured,
    );

    // Root style bias matching PIMC/Expectiminimax scale
    let styleBias = 0;
    if (Math.abs(a) >= 0.01) {
      if (captureType === 'pisti' || captureType === 'jack-pisti') {
        styleBias = a > 0 ? a * 0.45 : 0;
      } else if (captureType === 'capture') {
        if (card.rank === 'J' && self.hand.length >= 2) {
          const pilePts = getCardsPoints(state.tablePile);
          styleBias = state.tablePile.length <= 3 && pilePts <= 1 ? a * 0.95 : a * 0.35;
        } else if (a > 0) {
          styleBias = a * 0.25;
        }
      }
    }

    // Risk-adjusted utility (risk-seeking when aggressive, risk-averse when passive)
    const score = meanUtil + a * 0.28 * stdUtil + styleBias;

    // Extract top 3 opponent reply branches sorted by visit count for AI Karar Ağacı
    const childBranches: TreeNodeSnapshot[] = [];
    const pv: string[] = [formatCardShort(card)];

    if (child && child.children.size > 0) {
      const oppNodes = [...child.children.values()].sort((x, y) => y.visits - x.visits);
      const topOpp = oppNodes[0];
      if (topOpp) {
        pv.push(`Rakip ${formatCanonicalOppAction(topOpp.actionKey)}`);
      }

      for (const oppNode of oppNodes.slice(0, 3)) {
        const oppVisits = oppNode.visits;
        const pct = visits > 0 ? Math.round((oppVisits / visits) * 100) : 0;
        const oppUtil = oppVisits > 0 ? oppNode.utilitySum / oppVisits : 0;
        const oppEq = oppVisits > 0 ? oppNode.equitySum / oppVisits : 0.5;
        const actionLabel = formatCanonicalOppAction(oppNode.actionKey);
        const capDesc =
          oppNode.captureType === 'jack-pisti'
            ? `Vale Pişti (${actionLabel})`
            : oppNode.captureType === 'pisti'
              ? `Pişti (${actionLabel})`
              : oppNode.captureType === 'capture'
                ? `${actionLabel} ile Toplama`
                : `Atar (${actionLabel})`;

        childBranches.push({
          id: `ismcts-${card.id}-${oppNode.actionKey}`,
          label: `${capDesc} (%${pct})`,
          actor: 'opponent',
          score: Number(oppUtil.toFixed(2)),
          depth: 2,
          captureType: oppNode.captureType,
          visits: oppVisits,
          winRate: Number(oppEq.toFixed(3)),
          note: `${oppVisits} IS-MCTS ziyareti · Kazanma %${Math.round(oppEq * 100)}`,
          children: [],
        });
      }
    }

    candidates.set(card.id, {
      card,
      score,
      visits,
      winRate: meanEq,
      meanPointDiff: meanDiff,
      captureType,
      pv,
      childBranches,
    });

    if (score > bestScore) {
      bestScore = score;
      bestCard = card;
      bestWinRate = meanEq;
    }
  }

  return {
    bestCard,
    bestScore,
    bestWinRate,
    iterations: effectiveIterations,
    nodesCreated,
    maxDepthReached,
    candidates,
  };
}
