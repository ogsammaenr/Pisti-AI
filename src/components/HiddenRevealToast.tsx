import React from 'react';
import { Eye, X } from 'lucide-react';
import { formatCardTurkish, getCardPoints } from '../engine/deck';
import type { Card, CardBackStyle } from '../engine/types';
import { PlayingCard } from './PlayingCard';

export interface HiddenRevealToastProps {
  cards: Card[];
  cardBack: CardBackStyle;
  onDismiss: () => void;
}

export const HiddenRevealToast: React.FC<HiddenRevealToastProps> = ({
  cards,
  cardBack,
  onDismiss,
}) => {
  const totalBonus = cards.reduce((sum, c) => sum + getCardPoints(c), 0);

  return (
    <div className="hidden-reveal-overlay" role="status" aria-live="polite">
      <div className="hidden-reveal-card">
        <div className="hidden-reveal-header">
          <div className="hidden-reveal-title">
            <Eye size={18} />
            <div>
              <strong>Alttaki 3 Kapalı Kart Açıldı</strong>
              <span>
                Yalnızca sen gördün (AI bunları bilmiyor)
                {totalBonus > 0 ? ` · Toplam +${totalBonus} kart puanı` : ''}
              </span>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn hidden-reveal-close"
            onClick={onDismiss}
            aria-label="Kapat"
          >
            <X size={16} />
          </button>
        </div>

        <div className="hidden-reveal-cards">
          {cards.map((c) => {
            const pts = getCardPoints(c);
            return (
              <div key={c.id} className="hidden-reveal-slot">
                <PlayingCard card={c} backStyle={cardBack} size="md" />
                <span className="hidden-reveal-caption">
                  {formatCardTurkish(c)}
                  {pts > 0 && <strong className="hidden-reveal-pts"> +{pts}p</strong>}
                </span>
              </div>
            );
          })}
        </div>

        <div className="hidden-reveal-footer">
          <button type="button" className="primary-btn compact-btn" onClick={onDismiss}>
            Tamam, Gördüm
          </button>
        </div>
      </div>
    </div>
  );
};
