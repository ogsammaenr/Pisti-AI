import React from 'react';
import { Trash2, Trophy, X } from 'lucide-react';
import type { Difficulty, StoredStats } from '../engine/types';
import { DIFFICULTY_LABELS } from './HeaderBar';

export interface StatsModalProps {
  stats: StoredStats;
  onClearStats: () => void;
  onClose: () => void;
}

const ORDER: Difficulty[] = ['beginner', 'intermediate', 'hard', 'master'];

export const StatsModal: React.FC<StatsModalProps> = ({
  stats,
  onClearStats,
  onClose,
}) => {
  const totalPlayed = ORDER.reduce((a, d) => a + stats.byDifficulty[d].played, 0);
  const totalWins = ORDER.reduce((a, d) => a + stats.byDifficulty[d].wins, 0);
  const totalPisti = ORDER.reduce((a, d) => a + stats.byDifficulty[d].totalPisti, 0);
  const totalJackPisti = ORDER.reduce(
    (a, d) => a + stats.byDifficulty[d].totalJackPisti,
    0,
  );

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="İstatistikler">
      <div className="modal-card stats-modal">
        <div className="modal-header">
          <div className="modal-title-group">
            <Trophy size={20} className="gold-icon" />
            <div>
              <h2>İstatistikler & Maç Geçmişi</h2>
              <p className="modal-subtitle">
                Yerel tarayıcı kaydında tutulan kişisel performans özeti
              </p>
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Kapat">
            <X size={18} />
          </button>
        </div>

        <div className="stats-kpi-row">
          <div className="kpi-box">
            <span className="kpi-label">Toplam Maç</span>
            <strong className="kpi-val">{totalPlayed}</strong>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Galibiyet Oranı</span>
            <strong className="kpi-val">
              {totalPlayed > 0 ? `%${Math.round((totalWins / totalPlayed) * 100)}` : '—'}
            </strong>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Toplam Pişti</span>
            <strong className="kpi-val">{totalPisti}</strong>
          </div>
          <div className="kpi-box">
            <span className="kpi-label">Vale Pişti</span>
            <strong className="kpi-val">{totalJackPisti}</strong>
          </div>
        </div>

        <div className="stats-section">
          <h3>Zorluğa Göre Performans</h3>
          <table className="score-breakdown-table compact">
            <thead>
              <tr>
                <th>Zorluk</th>
                <th>Maç</th>
                <th>G / M / B</th>
                <th>Oran</th>
                <th>Rekor</th>
              </tr>
            </thead>
            <tbody>
              {ORDER.map((diff) => {
                const s = stats.byDifficulty[diff];
                const rate =
                  s.played > 0 ? `%${Math.round((s.wins / s.played) * 100)}` : '—';
                return (
                  <tr key={diff}>
                    <td>{DIFFICULTY_LABELS[diff]}</td>
                    <td>{s.played}</td>
                    <td>
                      {s.wins} / {s.losses} / {s.draws}
                    </td>
                    <td>{rate}</td>
                    <td>{s.highestScore || '—'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="stats-section">
          <h3>Son Maçlar</h3>
          {stats.history.length === 0 ? (
            <p className="empty-state-text">Henüz tamamlanmış bir maç bulunmuyor.</p>
          ) : (
            <div className="history-list">
              {stats.history.slice(0, 12).map((m) => (
                <div key={m.id} className={`history-row is-${m.result}`}>
                  <span className="history-badge">
                    {m.result === 'win'
                      ? 'Galibiyet'
                      : m.result === 'loss'
                        ? 'Mağlubiyet'
                        : 'Berabere'}
                  </span>
                  <span className="history-diff">{DIFFICULTY_LABELS[m.difficulty]}</span>
                  <span className="history-score">
                    Sen {m.humanScore} – {m.aiScore} AI
                  </span>
                  <span className="history-meta">
                    {m.handsPlayed} el · {m.humanPisti + m.humanJackPisti} pişti
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="modal-footer space-between">
          <button
            type="button"
            className="danger-ghost-btn"
            onClick={onClearStats}
            disabled={totalPlayed === 0}
          >
            <Trash2 size={14} />
            Verileri Sıfırla
          </button>
          <button type="button" className="primary-btn" onClick={onClose}>
            Kapat
          </button>
        </div>
      </div>
    </div>
  );
};
