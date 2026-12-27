import React from 'react';
import { isRedSuit, SUIT_SYMBOLS } from '../engine/deck';
import type { Card, CardBackStyle, Rank, Suit } from '../engine/types';

export interface PlayingCardProps {
  card?: Card;
  faceDown?: boolean;
  backStyle?: CardBackStyle;
  size?: 'xs' | 'sm' | 'md' | 'lg';
  interactive?: boolean;
  highlighted?: boolean;
  selected?: boolean;
  shortcutKey?: number;
  className?: string;
  style?: React.CSSProperties;
  draggable?: boolean;
  onClick?: () => void;
  onDragStart?: (e: React.DragEvent<HTMLDivElement>) => void;
  onDragEnd?: (e: React.DragEvent<HTMLDivElement>) => void;
}

const SIZE_CLASSES: Record<NonNullable<PlayingCardProps['size']>, string> = {
  xs: 'card-size-xs',
  sm: 'card-size-sm',
  md: 'card-size-md',
  lg: 'card-size-lg',
};

function SuitGlyph({
  suit,
  x,
  y,
  scale = 1,
  inverted = false,
  fill,
}: {
  suit: Suit;
  x: number;
  y: number;
  scale?: number;
  inverted?: boolean;
  fill: string;
}) {
  const transform = `translate(${x}, ${y}) scale(${scale}) ${inverted ? 'rotate(180)' : ''}`;

  switch (suit) {
    case 'spades':
      return (
        <path
          d="M 0 -11 C -5 -5 -10 -1 -10 3.5 C -10 7.2 -7 9.2 -4.2 9.2 C -2.2 9.2 -1 8.2 -0.4 7 C -0.8 9.4 -2 11.4 -4 12.6 L 4 12.6 C 2 11.4 0.8 9.4 0.4 7 C 1 8.2 2.2 9.2 4.2 9.2 C 7 9.2 10 7.2 10 3.5 C 10 -1 5 -5 0 -11 Z"
          fill={fill}
          transform={transform}
        />
      );
    case 'hearts':
      return (
        <path
          d="M 0 11.5 C -5 6.5 -10.5 1.8 -10.5 -3.6 C -10.5 -7.5 -7.5 -10.2 -4.2 -10.2 C -2 -10.2 -0.6 -9 0 -7.2 C 0.6 -9 2 -10.2 4.2 -10.2 C 7.5 -10.2 10.5 -7.5 10.5 -3.6 C 10.5 1.8 5 6.5 0 11.5 Z"
          fill={fill}
          transform={transform}
        />
      );
    case 'diamonds':
      return (
        <path
          d="M 0 -11.5 C 3 -6.5 6.5 -2.8 10 0 C 6.5 2.8 3 6.5 0 11.5 C -3 6.5 -6.5 2.8 -10 0 C -6.5 -2.8 -3 -6.5 0 -11.5 Z"
          fill={fill}
          transform={transform}
        />
      );
    case 'clubs':
      return (
        <g fill={fill} transform={transform}>
          <circle cx="0" cy="-5.2" r="4.6" />
          <circle cx="-5.1" cy="2.1" r="4.5" />
          <circle cx="5.1" cy="2.1" r="4.5" />
          <path d="M -1.5 2 L -4.2 12 L 4.2 12 L 1.5 2 Z" />
        </g>
      );
  }
}

/** Authentic symmetric pip coordinates on a 140x200 card canvas (spaced cleanly for jumbo corner indices) */
const PIP_LAYOUTS: Record<
  Exclude<Rank, 'A' | 'J' | 'Q' | 'K'>,
  Array<[number, number, boolean]>
> = {
  '2': [
    [70, 50, false],
    [70, 150, true],
  ],
  '3': [
    [70, 48, false],
    [70, 100, false],
    [70, 152, true],
  ],
  '4': [
    [52, 50, false],
    [88, 50, false],
    [52, 150, true],
    [88, 150, true],
  ],
  '5': [
    [52, 50, false],
    [88, 50, false],
    [70, 100, false],
    [52, 150, true],
    [88, 150, true],
  ],
  '6': [
    [52, 48, false],
    [88, 48, false],
    [52, 100, false],
    [88, 100, false],
    [52, 152, true],
    [88, 152, true],
  ],
  '7': [
    [52, 48, false],
    [88, 48, false],
    [70, 74, false],
    [52, 100, false],
    [88, 100, false],
    [52, 152, true],
    [88, 152, true],
  ],
  '8': [
    [52, 48, false],
    [88, 48, false],
    [70, 74, false],
    [52, 100, false],
    [88, 100, false],
    [70, 126, true],
    [52, 152, true],
    [88, 152, true],
  ],
  '9': [
    [52, 45, false],
    [88, 45, false],
    [52, 81, false],
    [88, 81, false],
    [70, 100, false],
    [52, 119, true],
    [88, 119, true],
    [52, 155, true],
    [88, 155, true],
  ],
  '10': [
    [52, 44, false],
    [88, 44, false],
    [70, 63, false],
    [52, 82, false],
    [88, 82, false],
    [52, 118, true],
    [88, 118, true],
    [70, 137, true],
    [52, 156, true],
    [88, 156, true],
  ],
};

function CourtArtwork({
  rank,
  suit,
  primaryColor,
}: {
  rank: 'J' | 'Q' | 'K';
  suit: Suit;
  primaryColor: string;
}) {
  const gold = '#c89b3c';
  const accent = isRedSuit(suit) ? '#1c2b4a' : '#8b1e24';
  const frameBg = isRedSuit(suit) ? '#fbf5ec' : '#f4f6f9';

  return (
    <g>
      {/* Ornate inner royal frame (sized cleanly inside jumbo corner indices) */}
      <rect
        x="36"
        y="30"
        width="68"
        height="140"
        rx="6"
        fill={frameBg}
        stroke={gold}
        strokeWidth="1.6"
      />
      <rect
        x="40"
        y="34"
        width="60"
        height="132"
        rx="4"
        fill="none"
        stroke={primaryColor}
        strokeWidth="0.7"
        strokeOpacity="0.35"
      />

      {/* Diagonal heraldic sash */}
      <path
        d="M 41 128 L 99 72"
        stroke={gold}
        strokeWidth="1.2"
        strokeOpacity="0.45"
        strokeDasharray="3 2"
      />
      <path
        d="M 41 72 L 99 128"
        stroke={gold}
        strokeWidth="1.2"
        strokeOpacity="0.45"
        strokeDasharray="3 2"
      />

      {/* Top & bottom heraldic crowns / emblems */}
      {rank === 'K' && (
        <g>
          {/* Classic royal King crown */}
          <path
            d="M 48 64 L 52 46 L 61 55 L 70 42 L 79 55 L 88 46 L 92 64 Z"
            fill={gold}
            stroke={accent}
            strokeWidth="1.1"
          />
          <rect x="48" y="64" width="44" height="5" rx="1.5" fill={accent} />
          <circle cx="70" cy="41" r="2.2" fill={primaryColor} />
          <circle cx="52" cy="45" r="1.8" fill={primaryColor} />
          <circle cx="88" cy="45" r="1.8" fill={primaryColor} />
          {/* Inverted lower crown */}
          <g transform="translate(140, 200) rotate(180)">
            <path
              d="M 48 64 L 52 46 L 61 55 L 70 42 L 79 55 L 88 46 L 92 64 Z"
              fill={gold}
              stroke={accent}
              strokeWidth="1.1"
            />
            <rect x="48" y="64" width="44" height="5" rx="1.5" fill={accent} />
          </g>
        </g>
      )}

      {rank === 'Q' && (
        <g>
          {/* Queen tiara + floral rosette */}
          <path
            d="M 50 64 Q 70 42 90 64 L 86 68 L 54 68 Z"
            fill={gold}
            stroke={primaryColor}
            strokeWidth="1"
          />
          <circle cx="70" cy="49" r="3" fill={primaryColor} />
          <circle cx="58" cy="56" r="2" fill={accent} />
          <circle cx="82" cy="56" r="2" fill={accent} />
          <g transform="translate(140, 200) rotate(180)">
            <path
              d="M 50 64 Q 70 42 90 64 L 86 68 L 54 68 Z"
              fill={gold}
              stroke={primaryColor}
              strokeWidth="1"
            />
            <circle cx="70" cy="49" r="3" fill={primaryColor} />
          </g>
        </g>
      )}

      {rank === 'J' && (
        <g>
          {/* Jack noble plume & shield crest */}
          <path
            d="M 54 64 L 58 49 L 70 54 L 82 49 L 86 64 Z"
            fill={accent}
            stroke={gold}
            strokeWidth="1.2"
          />
          <path d="M 70 42 L 75 51 L 70 55 L 65 51 Z" fill={gold} />
          <g transform="translate(140, 200) rotate(180)">
            <path
              d="M 54 64 L 58 49 L 70 54 L 82 49 L 86 64 Z"
              fill={accent}
              stroke={gold}
              strokeWidth="1.2"
            />
            <path d="M 70 42 L 75 51 L 70 55 L 65 51 Z" fill={gold} />
          </g>
        </g>
      )}

      {/* Center medallion with suit */}
      <circle
        cx="70"
        cy="100"
        r="24"
        fill="#fffdf7"
        stroke={gold}
        strokeWidth="1.8"
      />
      <circle
        cx="70"
        cy="100"
        r="20"
        fill="none"
        stroke={primaryColor}
        strokeWidth="0.8"
        strokeDasharray="2 2"
      />
      <SuitGlyph suit={suit} x={70} y={100} scale={1.32} fill={primaryColor} />
    </g>
  );
}

function CardBackSvg({ backStyle }: { backStyle: CardBackStyle }) {
  if (backStyle === 'iznik-blue') {
    return (
      <svg viewBox="0 0 140 200" className="playing-card-svg" aria-hidden="true">
        <defs>
          <pattern id="iznik-grid" width="16" height="16" patternUnits="userSpaceOnUse">
            <path
              d="M 8 0 L 16 8 L 8 16 L 0 8 Z"
              fill="none"
              stroke="#67d5e8"
              strokeWidth="0.7"
              strokeOpacity="0.45"
            />
            <circle cx="8" cy="8" r="2" fill="#e6c473" fillOpacity="0.55" />
          </pattern>
        </defs>
        <rect x="0" y="0" width="140" height="200" rx="11" fill="#f7f4ec" />
        <rect x="7" y="7" width="126" height="186" rx="7" fill="#102a4c" />
        <rect x="13" y="13" width="114" height="174" rx="5" fill="url(#iznik-grid)" stroke="#e6c473" strokeWidth="1.3" />
        <circle cx="70" cy="100" r="28" fill="#102a4c" stroke="#e6c473" strokeWidth="1.6" />
        <path
          d="M 70 78 L 76 94 L 92 100 L 76 106 L 70 122 L 64 106 L 48 100 L 64 94 Z"
          fill="#49c3d8"
          stroke="#e6c473"
          strokeWidth="1"
        />
        <circle cx="70" cy="100" r="6" fill="#e6c473" />
      </svg>
    );
  }

  if (backStyle === 'royal-damask') {
    return (
      <svg viewBox="0 0 140 200" className="playing-card-svg" aria-hidden="true">
        <defs>
          <pattern id="damask-grid" width="18" height="18" patternUnits="userSpaceOnUse">
            <circle cx="9" cy="9" r="6" fill="none" stroke="#e5b869" strokeWidth="0.6" strokeOpacity="0.4" />
            <path d="M 9 3 L 12 9 L 9 15 L 6 9 Z" fill="#e5b869" fillOpacity="0.22" />
          </pattern>
        </defs>
        <rect x="0" y="0" width="140" height="200" rx="11" fill="#f9f5ed" />
        <rect x="7" y="7" width="126" height="186" rx="7" fill="#5e1320" />
        <rect x="13" y="13" width="114" height="174" rx="5" fill="url(#damask-grid)" stroke="#e5b869" strokeWidth="1.3" />
        <rect x="44" y="72" width="52" height="56" rx="26" fill="#460c16" stroke="#e5b869" strokeWidth="1.5" />
        <text
          x="70"
          y="108"
          textAnchor="middle"
          fill="#f2d291"
          fontSize="24"
          fontFamily="Cinzel, Georgia, serif"
          fontWeight="700"
        >
          P
        </text>
      </svg>
    );
  }

  // Default: gold-lattice (Classic emerald & royal gold)
  return (
    <svg viewBox="0 0 140 200" className="playing-card-svg" aria-hidden="true">
      <defs>
        <pattern id="gold-lattice" width="14" height="14" patternUnits="userSpaceOnUse">
          <path
            d="M 0 7 L 7 0 L 14 7 L 7 14 Z"
            fill="none"
            stroke="#d8b263"
            strokeWidth="0.7"
            strokeOpacity="0.45"
          />
          <circle cx="7" cy="7" r="1.2" fill="#f2d68d" fillOpacity="0.6" />
        </pattern>
      </defs>
      <rect x="0" y="0" width="140" height="200" rx="11" fill="#faf6ec" />
      <rect x="7" y="7" width="126" height="186" rx="7" fill="#143a2e" />
      <rect
        x="13"
        y="13"
        width="114"
        height="174"
        rx="5"
        fill="url(#gold-lattice)"
        stroke="#d8b263"
        strokeWidth="1.4"
      />
      <rect
        x="18"
        y="18"
        width="104"
        height="164"
        rx="3"
        fill="none"
        stroke="#d8b263"
        strokeWidth="0.6"
        strokeOpacity="0.65"
      />
      <polygon
        points="70,66 96,100 70,134 44,100"
        fill="#0d2920"
        stroke="#e6c473"
        strokeWidth="1.5"
      />
      <polygon
        points="70,76 88,100 70,124 52,100"
        fill="none"
        stroke="#e6c473"
        strokeWidth="0.8"
      />
      <circle cx="70" cy="100" r="8" fill="#e6c473" />
      <circle cx="70" cy="100" r="3.5" fill="#143a2e" />
    </svg>
  );
}

export const PlayingCard: React.FC<PlayingCardProps> = React.memo(
  ({
    card,
    faceDown = false,
    backStyle = 'gold-lattice',
    size = 'md',
    interactive = false,
    highlighted = false,
    selected = false,
    shortcutKey,
    className = '',
    style,
    draggable = false,
    onClick,
    onDragStart,
    onDragEnd,
  }) => {
    const classes = [
      'playing-card',
      SIZE_CLASSES[size],
      interactive ? 'is-interactive' : '',
      highlighted ? 'is-highlighted' : '',
      selected ? 'is-selected' : '',
      className,
    ]
      .filter(Boolean)
      .join(' ');

    if (faceDown || !card) {
      return (
        <div className={classes} style={style} aria-label="Kapalı Kart">
          <CardBackSvg backStyle={backStyle} />
        </div>
      );
    }

    const red = isRedSuit(card.suit);
    const primaryColor = red ? '#be1e2d' : '#181c24';
    const isSpecial =
      (card.suit === 'diamonds' && card.rank === '10') ||
      (card.suit === 'clubs' && card.rank === '2');

    return (
      <div
        className={classes}
        style={style}
        role={interactive ? 'button' : undefined}
        tabIndex={interactive ? 0 : undefined}
        aria-label={`${SUIT_SYMBOLS[card.suit]}${card.rank}`}
        draggable={draggable}
        onClick={interactive ? onClick : undefined}
        onKeyDown={
          interactive && onClick
            ? (e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onClick();
                }
              }
            : undefined
        }
        onDragStart={onDragStart}
        onDragEnd={onDragEnd}
      >
        {shortcutKey !== undefined && (
          <span className="card-shortcut-badge" aria-hidden="true">
            {shortcutKey}
          </span>
        )}
        <svg viewBox="0 0 140 200" className="playing-card-svg" aria-hidden="true">
          <defs>
            <linearGradient id={`card-paper-${card.id}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#fffef9" />
              <stop offset="100%" stopColor="#f5efe2" />
            </linearGradient>
          </defs>

          {/* Card base */}
          <rect
            x="1"
            y="1"
            width="138"
            height="198"
            rx="10"
            fill={`url(#card-paper-${card.id})`}
            stroke={isSpecial ? '#d4a23b' : '#d8d0be'}
            strokeWidth={isSpecial ? '2' : '1.2'}
          />

          {/* Top-left jumbo index for crisp readability */}
          <text
            x="20"
            y="34"
            textAnchor="middle"
            fill={primaryColor}
            fontSize={card.rank === '10' ? '23' : '29'}
            fontWeight="800"
            fontFamily="Inter, system-ui, sans-serif"
            letterSpacing={card.rank === '10' ? '-1.5' : '0'}
          >
            {card.rank}
          </text>
          <SuitGlyph suit={card.suit} x={20} y={53} scale={0.82} fill={primaryColor} />

          {/* Bottom-right inverted jumbo index */}
          <g transform="translate(140, 200) rotate(180)">
            <text
              x="20"
              y="34"
              textAnchor="middle"
              fill={primaryColor}
              fontSize={card.rank === '10' ? '23' : '29'}
              fontWeight="800"
              fontFamily="Inter, system-ui, sans-serif"
              letterSpacing={card.rank === '10' ? '-1.5' : '0'}
            >
              {card.rank}
            </text>
            <SuitGlyph suit={card.suit} x={20} y={53} scale={0.82} fill={primaryColor} />
          </g>

          {/* Center artwork */}
          {card.rank === 'A' ? (
            <g>
              {card.suit === 'spades' && (
                <>
                  <circle
                    cx="70"
                    cy="100"
                    r="38"
                    fill="none"
                    stroke="#c89b3c"
                    strokeWidth="1.5"
                    strokeDasharray="3 2"
                  />
                  <circle
                    cx="70"
                    cy="100"
                    r="32"
                    fill="none"
                    stroke="#181c24"
                    strokeWidth="0.6"
                    strokeOpacity="0.25"
                  />
                </>
              )}
              <SuitGlyph suit={card.suit} x={70} y={100} scale={2.6} fill={primaryColor} />
            </g>
          ) : card.rank === 'J' || card.rank === 'Q' || card.rank === 'K' ? (
            <CourtArtwork rank={card.rank} suit={card.suit} primaryColor={primaryColor} />
          ) : (
            <g>
              {PIP_LAYOUTS[card.rank].map(([px, py, inv], idx) => (
                <SuitGlyph
                  key={idx}
                  suit={card.suit}
                  x={px}
                  y={py}
                  scale={card.rank === '10' || card.rank === '9' ? 0.9 : 1.04}
                  inverted={inv}
                  fill={primaryColor}
                />
              ))}
            </g>
          )}
        </svg>
      </div>
    );
  },
);

PlayingCard.displayName = 'PlayingCard';
