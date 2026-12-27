import type { Card, Rank, Suit } from './types';

export const SUITS: readonly Suit[] = ['spades', 'hearts', 'diamonds', 'clubs'] as const;

export const RANKS: readonly Rank[] = [
  'A',
  '2',
  '3',
  '4',
  '5',
  '6',
  '7',
  '8',
  '9',
  '10',
  'J',
  'Q',
  'K',
] as const;

export const SUIT_SYMBOLS: Record<Suit, string> = {
  spades: '♠',
  hearts: '♥',
  diamonds: '♦',
  clubs: '♣',
};

export const SUIT_NAMES_TR: Record<Suit, string> = {
  spades: 'Maça',
  hearts: 'Kupa',
  diamonds: 'Karo',
  clubs: 'Sinek',
};

export const RANK_NAMES_TR: Record<Rank, string> = {
  A: 'As',
  '2': '2',
  '3': '3',
  '4': '4',
  '5': '5',
  '6': '6',
  '7': '7',
  '8': '8',
  '9': '9',
  '10': '10',
  J: 'Vale',
  Q: 'Kız',
  K: 'Papaz',
};

export function isRedSuit(suit: Suit): boolean {
  return suit === 'hearts' || suit === 'diamonds';
}

export function createCard(suit: Suit, rank: Rank): Card {
  return {
    id: `${suit}-${rank}`,
    suit,
    rank,
  };
}

export function createDeck(): Card[] {
  const deck: Card[] = [];
  for (const suit of SUITS) {
    for (const rank of RANKS) {
      deck.push(createCard(suit, rank));
    }
  }
  return deck;
}

export function shuffleDeck(cards: readonly Card[], rng: () => number = Math.random): Card[] {
  const result = [...cards];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = result[i];
    result[i] = result[j];
    result[j] = tmp;
  }
  return result;
}

export function getCardPoints(card: Card): number {
  if (card.rank === 'A' || card.rank === 'J') return 1;
  if (card.suit === 'clubs' && card.rank === '2') return 2;
  if (card.suit === 'diamonds' && card.rank === '10') return 3;
  return 0;
}

export function getCardsPoints(cards: readonly Card[]): number {
  let total = 0;
  for (const c of cards) {
    total += getCardPoints(c);
  }
  return total;
}

export function formatCardShort(card: Card): string {
  return `${SUIT_SYMBOLS[card.suit]}${card.rank}`;
}

export function formatCardTurkish(card: Card): string {
  return `${SUIT_NAMES_TR[card.suit]} ${RANK_NAMES_TR[card.rank]}`;
}

export function isClub2(card: Card): boolean {
  return card.suit === 'clubs' && card.rank === '2';
}

export function isDiamond10(card: Card): boolean {
  return card.suit === 'diamonds' && card.rank === '10';
}
