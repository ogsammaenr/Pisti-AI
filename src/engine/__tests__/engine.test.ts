import { describe, expect, it } from 'vitest';
import { createCard, createDeck, getCardsPoints } from '../deck';
import {
  applyMove,
  createNewMatch,
  dealNextRound,
  evaluatePlayOnPile,
  DEFAULT_RULE_CONFIG,
  startNextHandFromState,
} from '../rules';
import type { Card, GameState } from '../types';

describe('Pişti Game Engine', () => {
  it('creates a valid 52-card deck with total 13 card points', () => {
    const deck = createDeck();
    expect(deck).toHaveLength(52);
    const uniqueIds = new Set(deck.map((c) => c.id));
    expect(uniqueIds.size).toBe(52);
    // 4 Aces (4) + 4 Jacks (4) + ♣2 (2) + ♦10 (3) = 13
    expect(getCardsPoints(deck)).toBe(13);
  });

  it('deals initial 4 table cards (3 hidden + 1 face-up), 4 per player, 40 in deck', () => {
    const state = createNewMatch();
    expect(state.tablePile).toHaveLength(4);
    expect(state.initialHiddenCount).toBe(3);
    expect(state.initialHiddenCards).toHaveLength(3);
    expect(state.players[0].hand).toHaveLength(4);
    expect(state.players[1].hand).toHaveLength(4);
    expect(state.deck).toHaveLength(40);
  });

  it('does NOT count initial 4-card pile capture as Pişti and reveals hidden cards only on first capture', () => {
    // Craft a custom deck: first 4 table cards end with ♠7, human gets ♥7
    const deck = createDeck();
    const t0 = createCard('clubs', '3');
    const t1 = createCard('diamonds', '4');
    const t2 = createCard('hearts', '5');
    const t3 = createCard('spades', '7');
    const h0 = createCard('hearts', '7');
    const fixed = [t0, t1, t2, t3, h0];
    const rest = deck.filter((c) => !fixed.some((f) => f.id === c.id));
    const customDeck: Card[] = [...fixed, ...rest];

    const state = createNewMatch({ customDeck, startingPlayerIndex: 0 });
    const res = applyMove(state, 'human', h0.id);

    expect(res.captureType).toBe('capture');
    expect(res.pistiBonus).toBe(0);
    expect(res.capturedCards).toHaveLength(5);
    expect(res.revealedInitialHiddenCards).toHaveLength(3);
    expect(res.state.initialPileCaptured).toBe(true);
    expect(res.state.initialPileCapturerId).toBe('human');
    expect(res.state.tablePile).toHaveLength(0);
  });

  it('distinguishes Normal Pişti (10), Jack on non-Jack (0), and Jack Pişti (20 / 10 / 0)', () => {
    // Normal Pişti: single 9 on table + 9
    const normal = evaluatePlayOnPile(
      createCard('hearts', '9'),
      [createCard('spades', '9')],
      DEFAULT_RULE_CONFIG,
      false,
    );
    expect(normal).toEqual({ captureType: 'pisti', pistiBonus: 10 });

    // Jack on single non-Jack: regular capture, NOT Pişti
    const jackOnNonJack = evaluatePlayOnPile(
      createCard('clubs', 'J'),
      [createCard('spades', '9')],
      DEFAULT_RULE_CONFIG,
      false,
    );
    expect(jackOnNonJack).toEqual({ captureType: 'capture', pistiBonus: 0 });

    // Jack on single Jack with default 20 pts
    const jackPisti20 = evaluatePlayOnPile(
      createCard('clubs', 'J'),
      [createCard('hearts', 'J')],
      { ...DEFAULT_RULE_CONFIG, jackPistiPoints: 20 },
      false,
    );
    expect(jackPisti20).toEqual({ captureType: 'jack-pisti', pistiBonus: 20 });

    // Jack on single Jack with 10 pts rule
    const jackPisti10 = evaluatePlayOnPile(
      createCard('clubs', 'J'),
      [createCard('hearts', 'J')],
      { ...DEFAULT_RULE_CONFIG, jackPistiPoints: 10 },
      false,
    );
    expect(jackPisti10).toEqual({ captureType: 'jack-pisti', pistiBonus: 10 });

    // Jack on single Jack with 0 (Yok) rule
    const jackPistiOff = evaluatePlayOnPile(
      createCard('clubs', 'J'),
      [createCard('hearts', 'J')],
      { ...DEFAULT_RULE_CONFIG, jackPistiPoints: 0 },
      false,
    );
    expect(jackPistiOff).toEqual({ captureType: 'capture', pistiBonus: 0 });
  });

  it('plays a complete 52-card hand conserving all cards and awarding exact scoring', () => {
    let state: GameState = createNewMatch({ config: { targetScore: 101 } });
    let safety = 0;

    while (state.phase === 'playing' || state.phase === 'awaiting-deal') {
      if (state.phase === 'awaiting-deal') {
        state = dealNextRound(state);
        continue;
      }
      const player = state.players[state.currentPlayerIndex];
      const res = applyMove(state, player.id, player.hand[0].id, { autoDeal: false });
      state = res.state;
      safety++;
      expect(safety).toBeLessThan(60);
    }

    expect(state.phase === 'hand-over' || state.phase === 'match-over').toBe(true);
    expect(state.dealNumber).toBe(6);
    expect(state.deck).toHaveLength(0);
    expect(state.tablePile).toHaveLength(0);

    const totalCaptured = state.players[0].captured.length + state.players[1].captured.length;
    expect(totalCaptured).toBe(52);

    const summary = state.lastHandSummary!;
    expect(summary).not.toBeNull();

    // Non-pisti points must sum to 16 (unless 26-26 tie -> 13)
    const nonPistiSum = summary.breakdowns.reduce(
      (acc, b) =>
        acc +
        b.acesPoints +
        b.jacksPoints +
        b.club2Points +
        b.diamond10Points +
        b.cardMajorityPoints,
      0,
    );
    const isCardTie = state.players[0].captured.length === state.players[1].captured.length;
    expect(nonPistiSum).toBe(isCardTie ? 13 : 16);

    // Next hand alternates starting player and resets pistiCards
    const nextHand = startNextHandFromState(state);
    expect(nextHand.handNumber).toBe(2);
    expect(nextHand.startingPlayerIndex).toBe(1);
    expect(nextHand.players[0].pistiCards).toEqual([]);
    expect(nextHand.players[1].pistiCards).toEqual([]);
  });

  it('tracks open pistiCards on PlayerState for both Normal Pişti and Vale Pişti', () => {
    const base = createNewMatch({ startingPlayerIndex: 0 });
    const forced: GameState = {
      ...base,
      initialPileCaptured: true,
      initialHiddenCount: 0,
      tablePile: [createCard('spades', '8')],
      players: [
        {
          ...base.players[0],
          hand: [createCard('hearts', '8'), createCard('clubs', 'J')],
        },
        {
          ...base.players[1],
          hand: [createCard('diamonds', 'J'), createCard('spades', '3')],
        },
      ],
    };

    // Human plays ♥8 onto single ♠8 -> Normal Pişti
    const r1 = applyMove(forced, 'human', 'hearts-8');
    expect(r1.captureType).toBe('pisti');
    expect(r1.state.players[0].pistiCards).toEqual([
      { card: createCard('hearts', '8'), isJackPisti: false },
    ]);

    // AI plays ♦J onto empty table
    const r2 = applyMove(r1.state, 'ai', 'diamonds-J');
    expect(r2.captureType).toBe('none');

    // Human plays ♣J onto single ♦J -> Vale Pişti!
    const r3 = applyMove(r2.state, 'human', 'clubs-J');
    expect(r3.captureType).toBe('jack-pisti');
    expect(r3.state.players[0].pistiCards).toHaveLength(2);
    expect(r3.state.players[0].pistiCards[1]).toEqual({
      card: createCard('clubs', 'J'),
      isJackPisti: true,
    });
  });
});
