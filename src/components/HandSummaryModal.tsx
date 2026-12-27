import React from 'react';
import { Award, ArrowRight, RotateCcw, Trophy } from 'lucide-react';
import type { HandSummary, TargetScore } from '../engine/types';

export interface HandSummaryModalProps {
  summary: HandSummary;
  targetScore: TargetScore;
  onNextHand: () => void;
  onNewMatch: () => void;
}

export const HandSummaryModal: React.FC<HandSummaryModalProps> = ({
  summary,
  targetScore,
  onNextHand,
  onNewMatch,
}) => {
  const human = summary.breakdowns[0];
  const ai = summary.breakdowns[1];

  const isWin = summary.matchFinished && summary.winnerId === 'human';
  const isDraw = summary.matchFinished && summary.winnerId === 'draw';

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="El Sonu Puan Tablosu">
      <div className="modal-card summary-modal">
        <div className="modal-header">
          <div className="modal-title-group">
            {summary.matchFinished ? (
              <Trophy size={22} className="gold-icon" />
            ) : (
              <Award size={22} className="gold-icon" />
            )}
            <div>
              <h2>
                {summary.matchFinished
                  ? isWin
                    ? 'Tebrikler, Maçı Kazandın!'
                    : isDraw
                      ? 'Maç Berabere Bitti'
                      : 'Maçı Yapay Zeka Kazandı'
                  : `El ${summary.handNumber} Tamamlandı`}
              </h2>
              <p className="modal-subtitle">
                {targetScore === 0
                  ? 'Tek El Modu Sonucu'
                  : `Hedef Skor: ${targetScore} puan`}
              </p>
            </div>
          </div>
        </div>

        {summary.remainingTableCardsCount > 0 && summary.remainingTableAwardedTo && (
          <div className="summary-note-banner">
            El sonunda masada kalan <strong>{summary.remainingTableCardsCount} kart</strong>{' '}
            son toplayan taraf olan{' '}
            <strong>
              {summary.remainingTableAwardedTo === 'human' ? 'Sen' : 'Yapay Zeka'}
            </strong>{' '}
            hanesine eklendi.
          </div>
        )}

        <div className="score-breakdown-table-wrap">
          <table className="score-breakdown-table">
            <thead>
              <tr>
                <th>Kalem</th>
                <th>Sen</th>
                <th>Yapay Zeka</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Aslar (A · 1p)</td>
                <td>
                  {human.acesPoints}{' '}
                  <span className="muted-detail">({human.acesCount})</span>
                </td>
                <td>
                  {ai.acesPoints} <span className="muted-detail">({ai.acesCount})</span>
                </td>
              </tr>
              <tr>
                <td>Valeler (J · 1p)</td>
                <td>
                  {human.jacksPoints}{' '}
                  <span className="muted-detail">({human.jacksCount})</span>
                </td>
                <td>
                  {ai.jacksPoints}{' '}
                  <span className="muted-detail">({ai.jacksCount})</span>
                </td>
              </tr>
              <tr>
                <td>Sinek 2 (♣2 · 2p)</td>
                <td>{human.hasClub2 ? '2 ✓' : '0'}</td>
                <td>{ai.hasClub2 ? '2 ✓' : '0'}</td>
              </tr>
              <tr>
                <td>Karo 10 (♦10 · 3p)</td>
                <td>{human.hasDiamond10 ? '3 ✓' : '0'}</td>
                <td>{ai.hasDiamond10 ? '3 ✓' : '0'}</td>
              </tr>
              <tr>
                <td>Kart Çoğunluğu (27+ · 3p)</td>
                <td>
                  {human.cardMajorityPoints}{' '}
                  <span className="muted-detail">({human.capturedCount} kart)</span>
                </td>
                <td>
                  {ai.cardMajorityPoints}{' '}
                  <span className="muted-detail">({ai.capturedCount} kart)</span>
                </td>
              </tr>
              <tr>
                <td>Pişti (10p)</td>
                <td>
                  {human.normalPistiPoints}{' '}
                  <span className="muted-detail">(×{human.normalPistiCount})</span>
                </td>
                <td>
                  {ai.normalPistiPoints}{' '}
                  <span className="muted-detail">(×{ai.normalPistiCount})</span>
                </td>
              </tr>
              <tr>
                <td>Vale Pişti</td>
                <td>
                  {human.jackPistiPoints}{' '}
                  <span className="muted-detail">(×{human.jackPistiCount})</span>
                </td>
                <td>
                  {ai.jackPistiPoints}{' '}
                  <span className="muted-detail">(×{ai.jackPistiCount})</span>
                </td>
              </tr>
              <tr className="row-hand-total">
                <td>Bu El Toplamı</td>
                <td>+{human.handTotal}</td>
                <td>+{ai.handTotal}</td>
              </tr>
              <tr className="row-cumulative-total">
                <td>Maç Toplamı</td>
                <td>{human.cumulativeTotal}</td>
                <td>{ai.cumulativeTotal}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="modal-footer">
          {summary.matchFinished ? (
            <button type="button" className="primary-btn" onClick={onNewMatch}>
              <RotateCcw size={16} />
              Yeni Maç Başlat
            </button>
          ) : (
            <button type="button" className="primary-btn" onClick={onNextHand}>
              Sonraki Ele Geç
              <ArrowRight size={16} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
