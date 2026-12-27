import React, { useState } from 'react';
import { Cpu, Sparkles, User, Layers } from 'lucide-react';
import { formatCardShort } from '../engine/deck';
import type {
  CaptureType,
  Card,
  CardBackStyle,
  Difficulty,
  GameState,
  PistiRecord,
  PlayerId,
  SearchTrace,
  TableTheme,
} from '../engine/types';
import { PlayingCard } from './PlayingCard';
import { DIFFICULTY_LABELS } from './HeaderBar';

export interface CelebrationBanner {
  id: number;
  type: 'pisti' | 'jack-pisti';
  byPlayer: PlayerId;
  points: number;
}

export interface PendingCaptureVisual {
  id: number;
  stage: 'landed' | 'sweeping';
  playerId: PlayerId;
  playedCard: Card;
  previousPile: Card[];
  captureType: CaptureType;
  capturedCount: number;
  pistiBonus: number;
}

export interface GameTableProps {
  state: GameState;
  difficulty: Difficulty;
  tableTheme: TableTheme;
  cardBack: CardBackStyle;
  canHumanPlay: boolean;
  aiThinking: boolean;
  openCardMode: boolean;
  hintTrace: SearchTrace | null;
  lastMoveInfo: {
    id: number;
    playerId: PlayerId;
    card: Card;
    captureType: CaptureType;
    capturedCount: number;
  } | null;
  celebration: CelebrationBanner | null;
  pendingCapture: PendingCaptureVisual | null;
  onPlayCard: (cardId: string) => void;
  onDismissHint: () => void;
}

/** Deterministic subtle rotation angle (-9..+9 deg) for natural table pile stacking */
function cardHashAngle(id: string): number {
  let h = 0;
  for (let i = 0; i < id.length; i++) {
    h = (h * 31 + id.charCodeAt(i)) | 0;
  }
  return ((Math.abs(h) % 19) - 9) * 0.9;
}

function cardHashOffset(id: string): { x: number; y: number } {
  let h = 17;
  for (let i = 0; i < id.length; i++) {
    h = (h * 37 + id.charCodeAt(i)) | 0;
  }
  return {
    x: ((Math.abs(h) % 11) - 5) * 1.4,
    y: ((Math.abs(h >> 4) % 9) - 4) * 1.2,
  };
}

const CapturedStackWithPistis: React.FC<{
  capturedCount: number;
  pistiCards: PistiRecord[];
  normalPistiCount: number;
  jackPistiCount: number;
  cardBack: CardBackStyle;
  label: string;
}> = ({
  capturedCount,
  pistiCards,
  normalPistiCount,
  jackPistiCount,
  cardBack,
  label,
}) => {
  return (
    <div className="captured-summary" title={label}>
      {/* Face-down captured deck stack + face-up open Pişti cards right beside/over it */}
      <div className="captured-visual-area">
        <div className="captured-mini-stack">
          {capturedCount > 0 ? (
            <>
              {capturedCount > 12 && (
                <div className="captured-stack-layer layer-back">
                  <PlayingCard faceDown backStyle={cardBack} size="xs" />
                </div>
              )}
              <div className="captured-stack-layer layer-front">
                <PlayingCard faceDown backStyle={cardBack} size="xs" />
              </div>
            </>
          ) : (
            <div className="captured-empty-slot" />
          )}
        </div>

        {/* Open face-up Pişti cards just like on a real Turkish Pişti table */}
        {pistiCards.length > 0 && (
          <div className="open-pisti-fan" aria-label="Açık Pişti Kartları">
            {pistiCards.map((rec, idx) => (
              <div
                key={`${rec.card.id}-${idx}`}
                className={`open-pisti-card-wrap ${
                  rec.isJackPisti ? 'is-jack-pisti-card' : 'is-normal-pisti-card'
                }`}
                style={{
                  zIndex: idx + 2,
                  transform: `rotate(${idx % 2 === 0 ? 11 : -7}deg)`,
                }}
                title={
                  rec.isJackPisti
                    ? `Vale Pişti: ${formatCardShort(rec.card)}`
                    : `Pişti: ${formatCardShort(rec.card)}`
                }
              >
                <PlayingCard card={rec.card} backStyle={cardBack} size="xs" />
                <span className="open-pisti-tag">
                  {rec.isJackPisti ? 'VP' : 'P'}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="captured-numbers">
        <span className="captured-count">
          <Layers size={12} /> {capturedCount} kart
        </span>
        <div className="pisti-pills">
          {normalPistiCount > 0 && (
            <span className="pisti-pill">Pişti ×{normalPistiCount}</span>
          )}
          {jackPistiCount > 0 && (
            <span className="pisti-pill is-jack">Vale Pişti ×{jackPistiCount}</span>
          )}
        </div>
      </div>
    </div>
  );
};

export const GameTable: React.FC<GameTableProps> = ({
  state,
  difficulty,
  tableTheme,
  cardBack,
  canHumanPlay,
  aiThinking,
  openCardMode,
  hintTrace,
  lastMoveInfo,
  celebration,
  pendingCapture,
  onPlayCard,
  onDismissHint,
}) => {
  const [draggingCardId, setDraggingCardId] = useState<string | null>(null);
  const [isDropActive, setIsDropActive] = useState(false);

  const human = state.players[0];
  const ai = state.players[1];
  const isHumanTurn =
    !pendingCapture && state.phase === 'playing' && state.currentPlayerIndex === 0;
  const isAiTurn =
    !pendingCapture && state.phase === 'playing' && state.currentPlayerIndex === 1;

  // Hide the played card from the throwing player's hand immediately while capture animation plays
  const displayedHumanHand =
    pendingCapture && pendingCapture.playerId === 'human'
      ? human.hand.filter((c) => c.id !== pendingCapture.playedCard.id)
      : human.hand;

  const displayedAiHand =
    pendingCapture && pendingCapture.playerId === 'ai'
      ? ai.hand.filter((c) => c.id !== pendingCapture.playedCard.id)
      : ai.hand;

  // During a capture hold/sweep, display previousPile + the newly landed capturing card on top!
  const effectivePile = pendingCapture
    ? [...pendingCapture.previousPile, pendingCapture.playedCard]
    : state.tablePile;

  const pileLen = effectivePile.length;
  const visiblePileStart = Math.max(0, pileLen - 7);
  const visiblePile = effectivePile.slice(visiblePileStart);

  const hintedCardId = hintTrace?.chosenCard.id ?? null;
  const hintedCandidate = hintTrace?.candidates.find((c) => c.isChosen) ?? null;

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    if (!canHumanPlay) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    if (!isDropActive) setIsDropActive(true);
  };

  const handleDragLeave = () => {
    setIsDropActive(false);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDropActive(false);
    if (!canHumanPlay) return;
    const cardId = e.dataTransfer.getData('text/plain') || draggingCardId;
    setDraggingCardId(null);
    if (cardId && human.hand.some((c) => c.id === cardId)) {
      onPlayCard(cardId);
    }
  };

  const pileSweepClass =
    pendingCapture?.stage === 'sweeping'
      ? pendingCapture.playerId === 'human'
        ? 'pile-stage-sweeping-human'
        : 'pile-stage-sweeping-ai'
      : '';

  return (
    <div className="table-outer-rail" data-theme={tableTheme}>
      <div className="table-felt">
        {/* Decorative subtle felt brass ring */}
        <div className="felt-ring" aria-hidden="true" />

        {/* ---------- TOP ZONE: AI OPPONENT ---------- */}
        <section className="seat-zone seat-ai" aria-label="Yapay Zeka Alanı">
          <div className="seat-meta">
            <div className={`avatar-badge ${isAiTurn ? 'is-turn' : ''}`}>
              <Cpu size={16} />
              <div className="avatar-info">
                <span className="avatar-name">
                  Yapay Zeka · {DIFFICULTY_LABELS[difficulty]}
                </span>
                <span className="avatar-status">
                  {aiThinking ? (
                    <span className="thinking-dots">Ağaç arıyor...</span>
                  ) : pendingCapture?.playerId === 'ai' ? (
                    <span className="capture-action-text">
                      {formatCardShort(pendingCapture.playedCard)} ile{' '}
                      {pendingCapture.capturedCount} kart alıyor...
                    </span>
                  ) : isAiTurn ? (
                    'Sıra AI’da'
                  ) : (
                    'Bekliyor'
                  )}
                </span>
              </div>
            </div>

            <CapturedStackWithPistis
              capturedCount={ai.captured.length}
              pistiCards={ai.pistiCards}
              normalPistiCount={ai.normalPistiCount}
              jackPistiCount={ai.jackPistiCount}
              cardBack={cardBack}
              label="AI'ın bu elde topladığı kartlar ve piştiler"
            />
          </div>

          <div className="hand-fan hand-ai">
            {displayedAiHand.map((card, idx) => {
              const mid = (displayedAiHand.length - 1) / 2;
              const offset = idx - mid;
              return (
                <div
                  key={card.id}
                  className="fan-card-slot"
                  style={{
                    transform: `rotate(${offset * -4.5}deg) translateY(${Math.abs(offset) * -3}px)`,
                  }}
                >
                  <PlayingCard
                    card={openCardMode ? card : undefined}
                    faceDown={!openCardMode}
                    backStyle={cardBack}
                    size="sm"
                  />
                </div>
              );
            })}
            {displayedAiHand.length === 0 && (
              <div className="empty-hand-placeholder">El boş</div>
            )}
          </div>
        </section>

        {/* ---------- CENTER ZONE: DECK + TABLE PILE + CALLOUTS ---------- */}
        <section className="center-arena" aria-label="Oyun Masası Ortası">
          {/* Deck pile */}
          <div className="deck-column">
            <div className="deck-stack-visual" aria-label={`Destede ${state.deck.length} kart`}>
              {state.deck.length > 0 ? (
                <>
                  {state.deck.length > 24 && (
                    <div className="deck-layer layer-3">
                      <PlayingCard faceDown backStyle={cardBack} size="sm" />
                    </div>
                  )}
                  {state.deck.length > 12 && (
                    <div className="deck-layer layer-2">
                      <PlayingCard faceDown backStyle={cardBack} size="sm" />
                    </div>
                  )}
                  <div className="deck-layer layer-1">
                    <PlayingCard faceDown backStyle={cardBack} size="sm" />
                  </div>
                </>
              ) : (
                <div className="deck-empty-outline">Son Dağıtım</div>
              )}
            </div>
            <span className="deck-count-badge">
              {state.deck.length > 0 ? `Deste: ${state.deck.length}` : 'Deste Bitti'}
            </span>
          </div>

          {/* Center Table Pile (Drop Target) */}
          <div
            className={`center-pile-zone ${isDropActive ? 'is-drop-active' : ''} ${
              draggingCardId ? 'is-drag-ready' : ''
            } ${pendingCapture?.stage === 'landed' ? 'is-capture-hold' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            aria-label="Masa Ortası"
          >
            <div className={`pile-cards-stage ${pileSweepClass}`}>
              {pileLen === 0 && (
                <div className="empty-pile-ring">
                  <span>{draggingCardId ? 'Buraya Bırak' : 'Masa Boş'}</span>
                </div>
              )}

              {visiblePile.map((card, localIdx) => {
                const realIdx = visiblePileStart + localIdx;
                const isHiddenInitial =
                  !state.initialPileCaptured && realIdx < state.initialHiddenCount;
                const isTop = realIdx === pileLen - 1;
                const isCapturingTopCard =
                  Boolean(pendingCapture) &&
                  isTop &&
                  card.id === pendingCapture?.playedCard.id;

                // Slightly offset the capturing top card so both the matched card beneath
                // AND the thrown capturing card on top are unmistakably visible!
                const angle = isCapturingTopCard
                  ? pendingCapture?.playerId === 'ai'
                    ? 8
                    : -7
                  : isHiddenInitial
                    ? (realIdx - 1) * 5
                    : cardHashAngle(card.id);

                const offset = isCapturingTopCard
                  ? { x: 18, y: pendingCapture?.playerId === 'ai' ? -10 : 10 }
                  : isHiddenInitial
                    ? { x: (realIdx - 1) * 5, y: (realIdx - 1) * 2 }
                    : cardHashOffset(card.id);

                const isJustPlayed =
                  isCapturingTopCard ||
                  (isTop && !pendingCapture && lastMoveInfo && lastMoveInfo.card.id === card.id);

                const throwerId = isCapturingTopCard
                  ? pendingCapture!.playerId
                  : lastMoveInfo?.playerId;

                const flyClass = isJustPlayed
                  ? throwerId === 'human'
                    ? 'anim-fly-from-human'
                    : 'anim-fly-from-ai'
                  : '';

                return (
                  <div
                    key={card.id}
                    className={`pile-card-item ${flyClass} ${
                      isCapturingTopCard ? 'is-capturing-card' : ''
                    }`}
                    style={{
                      zIndex: localIdx + 1,
                      transform: `translate(${offset.x}px, ${offset.y}px) rotate(${angle}deg)`,
                    }}
                  >
                    <PlayingCard
                      card={isHiddenInitial ? undefined : card}
                      faceDown={isHiddenInitial}
                      backStyle={cardBack}
                      size="md"
                    />
                  </div>
                );
              })}
            </div>

            <div
              className={`pile-status-pill ${
                pendingCapture ? 'is-capture-banner' : ''
              }`}
            >
              {pendingCapture
                ? `${pendingCapture.playerId === 'human' ? 'Sen' : 'AI'} ${formatCardShort(
                    pendingCapture.playedCard,
                  )} ile ${pendingCapture.capturedCount} kart topladı!`
                : pileLen === 0
                  ? 'Kart yok'
                  : !state.initialPileCaptured
                    ? `${pileLen} kart (${state.initialHiddenCount} kapalı + ${
                        pileLen - state.initialHiddenCount
                      } açık)`
                    : pileLen === 1
                      ? '1 kart (Pişti fırsatı!)'
                      : `${pileLen} kart yığılı`}
            </div>
          </div>

          {/* Right status / last move & hint banner */}
          <div className="center-info-column">
            {lastMoveInfo && (
              <div className="last-move-card" key={lastMoveInfo.id}>
                <span className="last-move-who">
                  {lastMoveInfo.playerId === 'human' ? 'Sen oynadın' : 'AI oynadı'}
                </span>
                <span className="last-move-detail">
                  <strong>{formatCardShort(lastMoveInfo.card)}</strong>
                  {lastMoveInfo.captureType === 'jack-pisti'
                    ? ' · VALE PİŞTİ!'
                    : lastMoveInfo.captureType === 'pisti'
                      ? ' · PİŞTİ!'
                      : lastMoveInfo.captureType === 'capture'
                        ? ` · ${lastMoveInfo.capturedCount} kart topladı`
                        : ' · Masaya attı'}
                </span>
              </div>
            )}

            {hintTrace && hintedCandidate && (
              <div className="hint-callout">
                <div className="hint-callout-header">
                  <Sparkles size={14} />
                  <span>İpucu: {formatCardShort(hintedCandidate.card)}</span>
                  <button
                    type="button"
                    className="hint-close"
                    onClick={onDismissHint}
                    aria-label="İpucunu kapat"
                  >
                    ×
                  </button>
                </div>
                <p className="hint-callout-reason">{hintedCandidate.reason}</p>
              </div>
            )}
          </div>

          {/* Pişti Celebration Burst */}
          {celebration && (
            <div
              key={celebration.id}
              className={`pisti-celebration ${
                celebration.type === 'jack-pisti' ? 'is-jack-pisti' : ''
              }`}
              role="status"
              aria-live="assertive"
            >
              <div className="celebration-title">
                {celebration.type === 'jack-pisti' ? 'VALE PİŞTİ!' : 'PİŞTİ!'}
              </div>
              <div className="celebration-sub">
                {celebration.byPlayer === 'human' ? 'Sen' : 'Yapay Zeka'} +{celebration.points}{' '}
                Puan
              </div>
            </div>
          )}
        </section>

        {/* ---------- BOTTOM ZONE: HUMAN PLAYER ---------- */}
        <section className="seat-zone seat-human" aria-label="Oyuncu Alanı">
          <div className="hand-fan hand-human">
            {displayedHumanHand.map((card, idx) => {
              const mid = (displayedHumanHand.length - 1) / 2;
              const offset = idx - mid;
              const isHinted = hintedCardId === card.id;
              return (
                <div
                  key={card.id}
                  className={`fan-card-slot is-human-slot ${
                    draggingCardId === card.id ? 'is-dragging' : ''
                  }`}
                  style={{
                    transform: `rotate(${offset * 4.5}deg) translateY(${Math.abs(offset) * 5}px)`,
                  }}
                >
                  <PlayingCard
                    card={card}
                    backStyle={cardBack}
                    size="lg"
                    interactive={canHumanPlay}
                    highlighted={isHinted}
                    shortcutKey={canHumanPlay ? idx + 1 : undefined}
                    draggable={canHumanPlay}
                    onClick={() => canHumanPlay && onPlayCard(card.id)}
                    onDragStart={(e) => {
                      if (!canHumanPlay) return;
                      setDraggingCardId(card.id);
                      e.dataTransfer.setData('text/plain', card.id);
                      e.dataTransfer.effectAllowed = 'move';
                    }}
                    onDragEnd={() => {
                      setDraggingCardId(null);
                      setIsDropActive(false);
                    }}
                  />
                </div>
              );
            })}
            {displayedHumanHand.length === 0 && (
              <div className="empty-hand-placeholder">
                {state.phase === 'awaiting-deal'
                  ? 'Yeni kartlar dağıtılıyor...'
                  : pendingCapture
                    ? 'Kartlar toplanıyor...'
                    : 'El bitti'}
              </div>
            )}
          </div>

          <div className="seat-meta seat-meta-human">
            <div className={`avatar-badge ${isHumanTurn ? 'is-turn' : ''}`}>
              <User size={16} />
              <div className="avatar-info">
                <span className="avatar-name">Sen</span>
                <span className="avatar-status">
                  {canHumanPlay
                    ? 'Sıra sende — tıkla, sürükle veya 1–4'
                    : pendingCapture?.playerId === 'human'
                      ? `${formatCardShort(pendingCapture.playedCard)} ile ${
                          pendingCapture.capturedCount
                        } kart topluyorsun...`
                      : state.phase === 'awaiting-deal'
                        ? 'Kartlar dağıtılıyor...'
                        : 'Rakip hamlesi bekleniyor'}
                </span>
              </div>
            </div>

            <CapturedStackWithPistis
              capturedCount={human.captured.length}
              pistiCards={human.pistiCards}
              normalPistiCount={human.normalPistiCount}
              jackPistiCount={human.jackPistiCount}
              cardBack={cardBack}
              label="Bu elde topladığın kartlar ve piştiler"
            />
          </div>
        </section>
      </div>
    </div>
  );
};
