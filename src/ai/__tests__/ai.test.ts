import { describe, expect, it } from 'vitest';
import {
  buildBeliefState,
  computeBayesianOpponentRankWeights,
  probAtLeastOne,
  probAtLeastOneWeighted,
  sampleOpponentHands,
} from '../belief';
import {
  buildAggressionProfile,
  computeEffectiveAggression,
  computeMatchWinProbability,
} from '../evaluator';
import {
  applyOpponentCounterProfile,
  buildAdaptiveOpponentModel,
} from '../opponentModel';
import {
  DEFAULT_DMC_MODEL,
  DMC_IN_DIM,
  extractDmcActionFeatures,
  forwardDmcQ,
} from '../dmc';
import {
  DEFAULT_MLP_MODEL,
  extractMlpFeatures,
  forwardMlp,
  MLP_IN_DIM,
} from '../mlpValue';
import { computePlayerHint, searchBestMove } from '../search';
import { createCard, createDeck } from '../../engine/deck';
import {
  applyMove,
  createEmptyBehaviorStats,
  createNewMatch,
  startNextHandFromState,
} from '../../engine/rules';
import type { Card, Difficulty, GameState } from '../../engine/types';

describe('Pişti Hybrid Tree-Search AI', () => {
  it('enforces strict information hiding (AI never sees initial 3 hidden cards if human captured them)', () => {
    const deck = createDeck();
    const t0 = createCard('diamonds', '10'); // hidden card #1
    const t1 = createCard('clubs', '2'); // hidden card #2
    const t2 = createCard('spades', 'A'); // hidden card #3
    const t3 = createCard('spades', '8'); // face-up card
    const h0 = createCard('hearts', '8'); // human captures initial pile
    const fixed = [t0, t1, t2, t3, h0];
    const rest = deck.filter((c) => !fixed.some((f) => f.id === c.id));
    const customDeck: Card[] = [...fixed, ...rest];

    let state = createNewMatch({ customDeck, startingPlayerIndex: 0 });
    state = applyMove(state, 'human', h0.id).state;

    // Human captured initial pile -> AI must NOT know t0, t1, t2!
    const aiBelief = buildBeliefState(state, 'ai', 'full');
    expect(aiBelief.knowsInitialHidden).toBe(false);
    expect(aiBelief.seenCardIds.has(t0.id)).toBe(false);
    expect(aiBelief.seenCardIds.has(t1.id)).toBe(false);
    expect(aiBelief.seenCardIds.has(t2.id)).toBe(false);

    // Human DOES know t0, t1, t2!
    const humanBelief = buildBeliefState(state, 'human', 'full');
    expect(humanBelief.knowsInitialHidden).toBe(true);
    expect(humanBelief.seenCardIds.has(t0.id)).toBe(true);
    expect(humanBelief.seenCardIds.has(t1.id)).toBe(true);
    expect(humanBelief.seenCardIds.has(t2.id)).toBe(true);
  });

  it('always takes an available Pişti across all 4 difficulty levels', () => {
    const state = createNewMatch({ startingPlayerIndex: 1 });
    // Force a single 9 on the table and give AI a 9 + 3 non-matching cards
    const forcedState: GameState = {
      ...state,
      initialPileCaptured: true,
      initialHiddenCount: 0,
      tablePile: [createCard('spades', '9')],
      players: [
        {
          ...state.players[0],
          hand: [
            createCard('clubs', '3'),
            createCard('diamonds', '4'),
            createCard('hearts', '5'),
            createCard('spades', '6'),
          ],
        },
        {
          ...state.players[1],
          hand: [
            createCard('hearts', '9'), // Pişti!
            createCard('clubs', 'K'),
            createCard('diamonds', '7'),
            createCard('spades', 'Q'),
          ],
        },
      ],
    };

    const difficulties: Difficulty[] = ['beginner', 'intermediate', 'hard', 'master'];
    for (const diff of difficulties) {
      const trace = searchBestMove(forcedState, 'ai', { difficulty: diff, seed: 42 });
      expect(trace.chosenCard.id).toBe('hearts-9');
      expect(trace.nodesEvaluated).toBeGreaterThan(0);
      expect(trace.tree.children.length).toBe(4);
    }
  });

  it('Master AI chooses a safe dead rank over a risky card on an empty table', () => {
    const base = createNewMatch({ startingPlayerIndex: 1 });
    // All 3 other 6s have already been played; all 3 other Kings are still unseen!
    const deadPlayed = [
      createCard('spades', '6'),
      createCard('hearts', '6'),
      createCard('diamonds', '6'),
    ];
    const aiHand = [
      createCard('clubs', '6'), // Safe! 0 unseen 6s left!
      createCard('clubs', 'K'), // Risky! 3 unseen Kings left!
      createCard('clubs', 'J'), // Never throw Jack on empty table!
    ];
    const forcedState: GameState = {
      ...base,
      initialPileCaptured: true,
      initialPileCapturerId: 'ai',
      initialHiddenCount: 0,
      initialHiddenCards: [],
      tablePile: [],
      playedHistory: deadPlayed.map((card, idx) => ({
        playerId: idx % 2 === 0 ? 'human' : 'ai',
        card,
        captureType: 'none',
        dealNumber: 1,
        turnNumber: idx + 1,
      })),
      players: [
        {
          ...base.players[0],
          hand: [
            createCard('spades', 'K'),
            createCard('hearts', '8'),
            createCard('diamonds', '4'),
          ],
        },
        {
          ...base.players[1],
          hand: aiHand,
        },
      ],
    };

    const trace = searchBestMove(forcedState, 'ai', { difficulty: 'master', seed: 123 });
    expect(trace.chosenCard.id).toBe('clubs-6');
  });

  it('triggers Exact Endgame Solver in Master mode on final deal', () => {
    const base = createNewMatch({ startingPlayerIndex: 1 });
    const allCards = createDeck();
    const aiHand = [createCard('hearts', 'A'), createCard('spades', '5')];
    const oppHand = [createCard('clubs', 'A'), createCard('diamonds', '7')];
    const tablePile = [createCard('clubs', '5')];
    const usedIds = new Set([...aiHand, ...oppHand, ...tablePile].map((c) => c.id));
    const played = allCards.filter((c) => !usedIds.has(c.id));

    const endgameState: GameState = {
      ...base,
      dealNumber: 6,
      deck: [],
      tablePile,
      initialPileCaptured: true,
      initialPileCapturerId: 'ai',
      initialHiddenCount: 0,
      initialHiddenCards: played.slice(0, 3),
      playedHistory: played.slice(3).map((card, i) => ({
        playerId: i % 2 === 0 ? 'human' : 'ai',
        card,
        captureType: 'none',
        dealNumber: 1,
        turnNumber: i + 1,
      })),
      players: [
        { ...base.players[0], hand: oppHand, captured: played.slice(0, 23) },
        { ...base.players[1], hand: aiHand, captured: played.slice(23) },
      ],
    };

    const trace = searchBestMove(endgameState, 'ai', { difficulty: 'master', seed: 7 });
    expect(trace.exactEndgame).toBe(true);
    expect(trace.determinizations).toBe(1);
    expect(trace.chosenCard.id).toBe('spades-5'); // Pişti!
  });

  it('runs a full simulated hand between two tree-search AIs cleanly and generates player hints', () => {
    let state = createNewMatch({ config: { targetScore: 0 } });
    const hint = computePlayerHint(state, 'human');
    expect(state.players[0].hand.some((c) => c.id === hint.chosenCard.id)).toBe(true);

    while (state.phase === 'playing') {
      const player = state.players[state.currentPlayerIndex];
      const diff: Difficulty = player.id === 'human' ? 'intermediate' : 'hard';
      const trace = searchBestMove(state, player.id, { difficulty: diff, seed: 99 });
      state = applyMove(state, player.id, trace.chosenCard.id).state;
    }

    expect(state.phase).toBe('match-over');
    expect(state.players[0].captured.length + state.players[1].captured.length).toBe(52);
  });

  it('computes dynamic score pressure only when trailing and clamps to 0..100', () => {
    // Tied -> no boost
    const tied = computeEffectiveAggression({
      baseAggression: 50,
      myTotalScore: 40,
      oppTotalScore: 40,
      myKnownHandPoints: 0,
      oppKnownHandPoints: 0,
      targetScore: 101,
    });
    expect(tied.scorePressureBoost).toBe(0);
    expect(tied.effective).toBe(50);

    // Leading -> no boost
    const leading = computeEffectiveAggression({
      baseAggression: 30,
      myTotalScore: 70,
      oppTotalScore: 40,
      myKnownHandPoints: 5,
      oppKnownHandPoints: 0,
      targetScore: 101,
    });
    expect(leading.scorePressureBoost).toBe(0);
    expect(leading.effective).toBe(30);

    // Trailing mid-match -> boosts aggression
    const trailing = computeEffectiveAggression({
      baseAggression: 50,
      myTotalScore: 30,
      oppTotalScore: 55,
      myKnownHandPoints: 0,
      oppKnownHandPoints: 0,
      targetScore: 101,
    });
    expect(trailing.scoreDeficit).toBe(25);
    expect(trailing.scorePressureBoost).toBeGreaterThan(15);
    expect(trailing.effective).toBeGreaterThan(65);

    // Trailing when opponent is near target score -> stronger urgency boost than mid-match for same deficit
    const urgent = computeEffectiveAggression({
      baseAggression: 50,
      myTotalScore: 65,
      oppTotalScore: 90,
      myKnownHandPoints: 0,
      oppKnownHandPoints: 0,
      targetScore: 101,
    });
    expect(urgent.scoreDeficit).toBe(25);
    expect(urgent.scorePressureBoost).toBeGreaterThan(trailing.scorePressureBoost);

    // High base + trailing clamps cleanly at 100
    const clamped = computeEffectiveAggression({
      baseAggression: 90,
      myTotalScore: 10,
      oppTotalScore: 70,
      myKnownHandPoints: 0,
      oppKnownHandPoints: 0,
      targetScore: 101,
    });
    expect(clamped.effective).toBe(100);
    expect(clamped.scorePressureBoost).toBe(10);
  });

  it('produces distinct passive vs aggressive Jack-sweep decisions and reports score-pressure telemetry', () => {
    const passiveProfile = buildAggressionProfile(0);
    const normalProfile = buildAggressionProfile(50);
    const aggressiveProfile = buildAggressionProfile(100);

    expect(passiveProfile.jackHoldBonus).toBeGreaterThan(normalProfile.jackHoldBonus);
    expect(normalProfile.jackHoldBonus).toBeGreaterThan(aggressiveProfile.jackHoldBonus);
    expect(passiveProfile.oppPistiPenalty).toBeGreaterThan(aggressiveProfile.oppPistiPenalty);
    expect(aggressiveProfile.pimcTailBlend).toBeGreaterThan(0);
    expect(passiveProfile.pimcTailBlend).toBeLessThan(0);

    // Small 2-card 0-point pile on table; AI has Jack + safe/non-matching cards.
    // Passive (0) holds Jack for a richer pile; Aggressive (100) sweeps immediately!
    const base = createNewMatch({ startingPlayerIndex: 1 });
    const tacticalState: GameState = {
      ...base,
      initialPileCaptured: true,
      initialHiddenCount: 0,
      initialHiddenCards: [],
      tablePile: [createCard('clubs', '4'), createCard('hearts', '7')],
      players: [
        {
          ...base.players[0],
          totalScore: 40,
          hand: [
            createCard('spades', '3'),
            createCard('diamonds', '8'),
            createCard('hearts', '9'),
            createCard('clubs', 'K'),
          ],
        },
        {
          ...base.players[1],
          totalScore: 40,
          hand: [
            createCard('spades', 'J'),
            createCard('diamonds', '5'),
            createCard('clubs', '6'),
            createCard('hearts', 'Q'),
          ],
        },
      ],
    };

    const passiveTrace = searchBestMove(tacticalState, 'ai', {
      difficulty: 'intermediate',
      aggression: 0,
      seed: 101,
    });
    const aggressiveTrace = searchBestMove(tacticalState, 'ai', {
      difficulty: 'intermediate',
      aggression: 100,
      seed: 101,
    });

    expect(passiveTrace.chosenCard.rank).not.toBe('J');
    expect(aggressiveTrace.chosenCard.rank).toBe('J');
    expect(passiveTrace.aggression.effective).toBe(0);
    expect(aggressiveTrace.aggression.effective).toBe(100);

    // Now test dynamic score pressure when AI is trailing 25-75 in Hard PIMC mode
    const trailingState: GameState = {
      ...tacticalState,
      players: [
        { ...tacticalState.players[0], totalScore: 75 },
        { ...tacticalState.players[1], totalScore: 25 },
      ],
    };
    const trailingTrace = searchBestMove(trailingState, 'ai', {
      difficulty: 'hard',
      aggression: 50,
      seed: 101,
    });
    expect(trailingTrace.aggression.base).toBe(50);
    expect(trailingTrace.aggression.scoreDeficit).toBe(50);
    expect(trailingTrace.aggression.scorePressureBoost).toBeGreaterThan(20);
    expect(trailingTrace.aggression.effective).toBeGreaterThan(70);
  });

  it('infers ruled-out opponent ranks via Bayesian belief and uses them in empty-table decisions', () => {
    const base = createNewMatch({ startingPlayerIndex: 1 });
    // Deal 2: AI played K♠ onto empty table, human passed by playing 4♣ (did NOT Pişti the K!),
    // then AI captured with 4♥ leaving an EMPTY table. Now AI holds K♦ (3 unseen Kings? Wait: 2 unseen Ks left!)
    // and Q♦ (2 unseen Qs left). Uniformly both have identical unseen counts,
    // but Bayesian inference knows human passed on a King Pişti this deal!
    const historyInDeal2 = [
      {
        playerId: 'ai',
        card: createCard('spades', 'K'),
        captureType: 'none' as const,
        dealNumber: 2,
        turnNumber: 9,
        topRankBefore: null,
        pileSizeBefore: 0,
        visiblePilePointsBefore: 0,
      },
      {
        playerId: 'human',
        card: createCard('clubs', '4'),
        captureType: 'none' as const,
        dealNumber: 2,
        turnNumber: 10,
        topRankBefore: 'K' as const,
        pileSizeBefore: 1,
        visiblePilePointsBefore: 0,
      },
      {
        playerId: 'ai',
        card: createCard('hearts', '4'),
        captureType: 'capture' as const,
        dealNumber: 2,
        turnNumber: 11,
        topRankBefore: '4' as const,
        pileSizeBefore: 2,
        visiblePilePointsBefore: 0,
      },
      // Also make 1 Queen seen earlier in Deal 1 so unseen(K) === unseen(Q) === 2!
      {
        playerId: 'human',
        card: createCard('spades', 'Q'),
        captureType: 'none' as const,
        dealNumber: 1,
        turnNumber: 1,
        topRankBefore: null,
        pileSizeBefore: 0,
        visiblePilePointsBefore: 0,
      },
    ];

    const state: GameState = {
      ...base,
      dealNumber: 2,
      initialPileCaptured: true,
      initialPileCapturerId: 'ai',
      initialHiddenCount: 0,
      initialHiddenCards: [],
      tablePile: [],
      playedHistory: historyInDeal2,
      players: [
        {
          ...base.players[0],
          hand: [
            createCard('clubs', 'Q'),
            createCard('hearts', '7'),
            createCard('diamonds', '9'),
          ],
        },
        {
          ...base.players[1],
          hand: [
            createCard('diamonds', 'K'), // Bayesian-safe! Human passed on K Pişti this deal
            createCard('diamonds', 'Q'), // Risky! Same unseen count (2), no Bayesian pass
          ],
        },
      ],
    };

    const belief = buildBeliefState(state, 'ai', 'full');
    expect(belief.bayesianActive).toBe(true);
    expect(belief.summary.ruledOutRanks).toContain('K');
    expect(belief.summary.ruledOutRanks).not.toContain('Q');

    const kingInfo = belief.summary.ranks.find((r) => r.rank === 'K')!;
    const queenInfo = belief.summary.ranks.find((r) => r.rank === 'Q')!;
    expect(kingInfo.unseenCount).toBe(queenInfo.unseenCount);
    expect(kingInfo.opponentHasProbability).toBeLessThan(0.03);
    expect(queenInfo.opponentHasProbability).toBeGreaterThan(0.1);

    // Weighted posterior probability equals uniform hypergeometric when weights are all 1.0
    const uniformWeights = Object.fromEntries(
      belief.summary.ranks.map((r) => [r.rank, 1.0]),
    ) as Record<Card['rank'], number>;
    expect(
      probAtLeastOneWeighted(belief.unseenByRank, uniformWeights, 'Q', 3),
    ).toBeCloseTo(
      probAtLeastOne(belief.unseenPool.length, belief.unseenByRank['Q'], 3),
      10,
    );

    // Exact Bayesian sampling should strongly avoid sampling Kings into opponent hand
    const sampled = sampleOpponentHands(
      belief.unseenPool,
      3,
      200,
      77,
      belief.bayesianRankWeights,
    );
    const handsWithKing = sampled.hands.filter((h) => h.some((c) => c.rank === 'K')).length;
    const handsWithQueen = sampled.hands.filter((h) => h.some((c) => c.rank === 'Q')).length;
    expect(handsWithKing).toBeLessThan(handsWithQueen);

    // Master AI uses Bayesian inference to safely play K♦ over Q♦ onto the empty table!
    const trace = searchBestMove(state, 'ai', { difficulty: 'master', seed: 77 });
    expect(trace.chosenCard.id).toBe('diamonds-K');
    expect(trace.belief.bayesianActive).toBe(true);
    expect(trace.belief.ruledOutRanks).toContain('K');
  });

  it('computes symmetric Match Equity with sharp target-crossing urgency', () => {
    // Strict symmetry E(a, b) + E(b, a) === 1
    const pairs: Array<[number, number, 0 | 51 | 101 | 151, number, boolean]> = [
      [40, 25, 101, 24, false],
      [96, 88, 101, 0, false],
      [98, 91, 101, 0, true],
      [12, 5, 0, 16, false],
    ];
    for (const [a, b, target, deckRem, exactEnd] of pairs) {
      const eAB = computeMatchWinProbability({
        myScore: a,
        oppScore: b,
        targetScore: target,
        remainingDeckCards: deckRem,
        remainingHandPlays: exactEnd ? 0 : 6,
        isExactHandEnd: exactEnd,
      });
      const eBA = computeMatchWinProbability({
        myScore: b,
        oppScore: a,
        targetScore: target,
        remainingDeckCards: deckRem,
        remainingHandPlays: exactEnd ? 0 : 6,
        isExactHandEnd: exactEnd,
      });
      expect(eAB + eBA).toBeCloseTo(1.0, 10);
    }

    // Exact target crossing at 101 jumps to 1.0 vs continuing below target
    const belowTarget = computeMatchWinProbability({
      myScore: 99,
      oppScore: 92,
      targetScore: 101,
      remainingDeckCards: 0,
      remainingHandPlays: 0,
      isExactHandEnd: true,
    });
    const crossedTarget = computeMatchWinProbability({
      myScore: 101,
      oppScore: 92,
      targetScore: 101,
      remainingDeckCards: 0,
      remainingHandPlays: 0,
      isExactHandEnd: true,
    });
    expect(belowTarget).toBeGreaterThan(0.6);
    expect(belowTarget).toBeLessThan(0.85);
    expect(crossedTarget).toBe(1.0);

    // SearchTrace exposes valid Match Equity probability
    const state = createNewMatch({ startingPlayerIndex: 1 });
    const trace = searchBestMove(state, 'ai', { difficulty: 'hard', seed: 12 });
    expect(trace.matchEquity.winProbability).toBeGreaterThan(0);
    expect(trace.matchEquity.winProbability).toBeLessThan(1);
    expect(trace.matchEquity.mode).toBe('match');
  });

  it('uses Bayesian SO-ISMCTS with full-hand rollouts in Master mode and reports visit telemetry', () => {
    const state = createNewMatch({ startingPlayerIndex: 1 });
    const trace = searchBestMove(state, 'ai', {
      difficulty: 'master',
      ismctsIterations: 400,
      seed: 2026,
    });

    expect(trace.algorithmName).toContain('ISMCTS');
    expect(trace.exactEndgame).toBe(false);
    expect(trace.determinizations).toBe(400);
    expect(trace.nodesEvaluated).toBeGreaterThan(10);

    const totalVisits = trace.candidates.reduce((sum, c) => sum + (c.visits ?? 0), 0);
    expect(totalVisits).toBe(400);

    for (const c of trace.candidates) {
      expect(typeof c.visits).toBe('number');
      expect((c.visits ?? 0)).toBeGreaterThan(0);
      expect(c.winRate).toBeGreaterThanOrEqual(0);
      expect(c.winRate).toBeLessThanOrEqual(1);
    }

    expect(trace.matchEquity.winProbability).toBeGreaterThan(0);
    expect(trace.matchEquity.winProbability).toBeLessThan(1);
  });

  it('adapts Bayesian calibration and counter-strategy to aggressive vs passive opponent profiles', () => {
    const base = createNewMatch({ startingPlayerIndex: 1 });

    // Early-Jack / High-Risk human opponent profile accumulated across hands
    const aggressiveOppState: GameState = {
      ...base,
      behaviorStats: {
        human: {
          ...createEmptyBehaviorStats(),
          totalMoves: 30,
          jackCaptures: 5,
          earlyJackCaptures: 4,
          jackCapturePileSizeSum: 9, // avg 1.8 cards!
          jackCapturePilePtsSum: 2,
          mediumPilePasses: 1,
          emptyTablePlays: 10,
          emptyTablePointDrops: 3,
          emptyTableJackDrops: 0,
          emptyTableUnseenRankSum: 26, // avg 2.6 unseen copies -> bold/casual
          nonCapturePileDrops: 12,
          pointDropsOnPile: 4,
        },
        ai: createEmptyBehaviorStats(),
      },
    };

    // Jack-Hoarding / Cautious human opponent profile
    const passiveOppState: GameState = {
      ...base,
      behaviorStats: {
        human: {
          ...createEmptyBehaviorStats(),
          totalMoves: 30,
          jackCaptures: 3,
          earlyJackCaptures: 0,
          jackCapturePileSizeSum: 18, // avg 6.0 cards!
          jackCapturePilePtsSum: 10,
          mediumPilePasses: 10,
          emptyTablePlays: 10,
          emptyTablePointDrops: 0,
          emptyTableJackDrops: 0,
          emptyTableUnseenRankSum: 7, // avg 0.7 unseen -> careful dead-rank hunter
          nonCapturePileDrops: 12,
          pointDropsOnPile: 0,
        },
        ai: createEmptyBehaviorStats(),
      },
    };

    const aggrModel = buildAdaptiveOpponentModel(aggressiveOppState, 'human', true);
    const passModel = buildAdaptiveOpponentModel(passiveOppState, 'human', true);

    expect(aggrModel.active).toBe(true);
    expect(passModel.active).toBe(true);
    expect(aggrModel.summary.jackEagerness).toBeGreaterThan(0.35);
    expect(aggrModel.summary.riskAppetite).toBeGreaterThan(0.25);
    expect(passModel.summary.jackEagerness).toBeLessThan(-0.35);
    expect(passModel.summary.riskAppetite).toBeLessThan(-0.25);

    // Bayesian calibration tightens Jack-pass evidence against early-Jack player, softens against hoarder
    expect(aggrModel.bayesianJackExponent).toBeGreaterThan(1.2);
    expect(passModel.bayesianJackExponent).toBeLessThan(0.8);
    expect(aggrModel.rolloutOppJackMinLen).toBeLessThan(passModel.rolloutOppJackMinLen);

    // Verify Bayesian weight difference on an identical 3-card pile pass
    const passTurnState: GameState = {
      ...base,
      dealNumber: 2,
      playedHistory: [
        {
          playerId: 'human',
          card: createCard('clubs', '4'),
          captureType: 'none',
          dealNumber: 2,
          turnNumber: 10,
          topRankBefore: '8',
          pileSizeBefore: 3,
          visiblePilePointsBefore: 1,
        },
      ],
    };
    const wAggr = computeBayesianOpponentRankWeights(passTurnState, 'human', true, {
      jackExponent: aggrModel.bayesianJackExponent,
      softFloor: aggrModel.bayesianSoftFloor,
    });
    const wPass = computeBayesianOpponentRankWeights(passTurnState, 'human', true, {
      jackExponent: passModel.bayesianJackExponent,
      softFloor: passModel.bayesianSoftFloor,
    });
    // Early-Jack player passing a 3-card pile makes Jack MUCH less likely than a Jack-hoarder passing it!
    expect(wAggr['J']).toBeLessThan(wPass['J']);

    // Verify strategic counter-profile adjusts Jack hold bonus & card majority pressure oppositely
    const neutral = buildAggressionProfile(50);
    const counterAggr = applyOpponentCounterProfile(neutral, aggrModel);
    const counterPass = applyOpponentCounterProfile(neutral, passModel);
    expect(counterAggr.jackHoldBonus).toBeGreaterThan(neutral.jackHoldBonus);
    expect(counterPass.jackHoldBonus).toBeLessThan(neutral.jackHoldBonus);
    expect(counterPass.cardCountStep).toBeGreaterThan(neutral.cardCountStep);

    // Verify behaviorStats persists across hands via startNextHandFromState
    const nextHand = startNextHandFromState(aggressiveOppState);
    expect(nextHand.behaviorStats?.human.totalMoves).toBe(30);

    // Verify SearchTrace exposes opponentProfile telemetry in Master mode
    const trace = searchBestMove(aggressiveOppState, 'ai', {
      difficulty: 'master',
      ismctsIterations: 200,
      seed: 19,
    });
    expect(trace.opponentProfile).toBeDefined();
    expect(trace.opponentProfile?.observedMoves).toBe(30);
    expect(trace.opponentProfile?.styleLabel).toContain('Vale');
  });

  it('extracts valid 24-dim normalized MLP features and computes bounded finite residuals', () => {
    const state = createNewMatch({ startingPlayerIndex: 1 });
    const belief = buildBeliefState(state, 'ai', 'full');
    const sim = {
      myHand: [...state.players[1].hand],
      oppHand: [...state.players[0].hand],
      pile: [...state.tablePile],
      pileIsInitial: true,
      myPoints: 0,
      oppPoints: 0,
      myMatchBaseScore: 0,
      oppMatchBaseScore: 0,
      myCapturedCount: 0,
      oppCapturedCount: 0,
      lastCapturer: -1 as const,
      turn: 0 as const,
      isFinalDeal: false,
      remainingDeckCards: state.deck.length,
      config: state.config,
      unseenByRank: belief.unseenByRank,
      unseenPoolSize: belief.unseenPool.length,
    };

    const feats = new Float32Array(MLP_IN_DIM);
    extractMlpFeatures(sim, true, 0.25, 0.3, feats);
    expect(feats.length).toBe(24);
    for (let i = 0; i < feats.length; i++) {
      expect(Number.isFinite(feats[i])).toBe(true);
      expect(feats[i]).toBeGreaterThanOrEqual(-1.001);
      expect(feats[i]).toBeLessThanOrEqual(1.001);
    }

    const residual = forwardMlp(feats, DEFAULT_MLP_MODEL);
    expect(Number.isFinite(residual)).toBe(true);
    expect(Math.abs(residual)).toBeLessThanOrEqual(DEFAULT_MLP_MODEL.maxResidual + 1e-5);
  });

  it('runs tree-search-free DMC Q(s,a) on normal deals and switches to Exact Endgame on final deal', () => {
    // 1. Normal deal -> pure tree-search-free DMC Q(s, a)
    const state = createNewMatch({ startingPlayerIndex: 1 });
    const dmcTrace = searchBestMove(state, 'ai', {
      difficulty: 'master',
      engineMode: 'dmc',
      seed: 42,
    });
    expect(dmcTrace.engineMode).toBe('dmc');
    expect(dmcTrace.algorithmName).toContain('DMC');
    expect(dmcTrace.exactEndgame).toBe(false);
    expect(dmcTrace.depth).toBe(1);
    expect(dmcTrace.nodesEvaluated).toBe(state.players[1].hand.length);
    expect(dmcTrace.matchEquity.winProbability).toBeGreaterThan(0);
    expect(dmcTrace.matchEquity.winProbability).toBeLessThan(1);

    // Feature vector & forward pass sanity check
    const belief = buildBeliefState(state, 'ai', 'full');
    const out = new Float32Array(DMC_IN_DIM);
    extractDmcActionFeatures({
      state,
      perspectiveId: 'ai',
      card: state.players[1].hand[0],
      belief,
      myKnownHandPts: 0,
      oppKnownHandPts: 0,
      currentWinProb: 0.5,
      oppJackEagerness: 0,
      useCounting: true,
      useBayesian: true,
      out,
    });
    expect(out.length).toBe(40);
    for (let i = 0; i < out.length; i++) {
      expect(Number.isFinite(out[i])).toBe(true);
      expect(out[i]).toBeGreaterThanOrEqual(-1.001);
      expect(out[i]).toBeLessThanOrEqual(1.001);
    }
    const q = forwardDmcQ(out, DEFAULT_DMC_MODEL);
    expect(Number.isFinite(q)).toBe(true);

    // 2. Available Pişti -> DMC always takes Pişti!
    const pistiState: GameState = {
      ...state,
      initialPileCaptured: true,
      initialHiddenCount: 0,
      tablePile: [createCard('spades', '9')],
      players: [
        state.players[0],
        {
          ...state.players[1],
          hand: [
            createCard('hearts', '9'), // Pişti!
            createCard('clubs', 'K'),
            createCard('diamonds', '7'),
            createCard('spades', 'Q'),
          ],
        },
      ],
    };
    const pistiTrace = searchBestMove(pistiState, 'ai', {
      difficulty: 'master',
      engineMode: 'dmc',
      seed: 42,
    });
    expect(pistiTrace.chosenCard.id).toBe('hearts-9');

    // 3. Final deal -> DMC seamlessly switches to Exact Endgame Minimax Solver!
    const allCards = createDeck();
    const aiHand = [createCard('hearts', 'A'), createCard('spades', '5')];
    const oppHand = [createCard('clubs', 'A'), createCard('diamonds', '7')];
    const tablePile = [createCard('clubs', '5')];
    const usedIds = new Set([...aiHand, ...oppHand, ...tablePile].map((c) => c.id));
    const played = allCards.filter((c) => !usedIds.has(c.id));
    const endgameState: GameState = {
      ...state,
      dealNumber: 6,
      deck: [],
      tablePile,
      initialPileCaptured: true,
      initialPileCapturerId: 'ai',
      initialHiddenCount: 0,
      initialHiddenCards: played.slice(0, 3),
      playedHistory: played.slice(3).map((card, i) => ({
        playerId: i % 2 === 0 ? 'human' : 'ai',
        card,
        captureType: 'none',
        dealNumber: 1,
        turnNumber: i + 1,
      })),
      players: [
        { ...state.players[0], hand: oppHand, captured: played.slice(0, 23) },
        { ...state.players[1], hand: aiHand, captured: played.slice(23) },
      ],
    };
    const endTrace = searchBestMove(endgameState, 'ai', {
      difficulty: 'master',
      engineMode: 'dmc',
      seed: 7,
    });
    expect(endTrace.engineMode).toBe('dmc');
    expect(endTrace.exactEndgame).toBe(true);
    expect(endTrace.algorithmName).toContain('DMC');
    expect(endTrace.chosenCard.id).toBe('spades-5');
  });

  it('supports v2 3-hidden-layer SiLU/linear DMC models (40 -> 256 -> 128 -> 64 -> 1)', async () => {
    const { compileDmcModel } = await import('../dmc');
    const v2Model = compileDmcModel({
      version: 2,
      inDim: 40,
      h1Dim: 256,
      h2Dim: 128,
      h3Dim: 64,
      activation: 'silu',
      outputMode: 'linear',
      maxQ: 28,
      trainedHands: 1200000,
      trainedTransitions: 43200000,
      validationRmse: 9.8,
      w1: new Array(40 * 256).fill(0.01),
      b1: new Array(256).fill(0),
      w2: new Array(256 * 128).fill(0.01),
      b2: new Array(128).fill(0),
      w3: new Array(128 * 64).fill(0.01),
      b3: new Array(64).fill(0),
      w4: new Array(64).fill(0.05),
      b4: 1.5,
    });
    const x = new Float32Array(DMC_IN_DIM).fill(0.25);
    const q = forwardDmcQ(x, v2Model);
    expect(Number.isFinite(q)).toBe(true);
    expect(q).toBeGreaterThan(1.5);
    expect(q).toBeLessThanOrEqual(28);
  });
});
