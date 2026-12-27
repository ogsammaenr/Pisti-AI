import React, { useMemo, useState } from 'react';
import {
  Activity,
  Cpu,
  Eye,
  EyeOff,
  Flame,
  GitBranch,
  Layers,
  Shield,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  UserCheck,
  X,
} from 'lucide-react';
import { getAggressionLabel } from '../ai/evaluator';
import { formatCardShort } from '../engine/deck';
import type { SearchTrace, TreeNodeSnapshot } from '../engine/types';
import { DIFFICULTY_LABELS } from './HeaderBar';

export interface AiAnalysisPanelProps {
  isOpen: boolean;
  trace: SearchTrace | null;
  openCardMode: boolean;
  onToggleOpenCardMode: () => void;
  onClose: () => void;
}

function formatScore(val: number): string {
  return val > 0 ? `+${val.toFixed(2)}` : val.toFixed(2);
}

const DecisionTreeSvg: React.FC<{
  tree: TreeNodeSnapshot;
  openCardMode: boolean;
}> = ({ tree, openCardMode }) => {
  const candidates = tree.children;
  const chosenDefaultId =
    candidates.find((c) => c.isChosen)?.id ?? candidates[0]?.id ?? '';
  const [selectedCandId, setSelectedCandId] = useState<string>(chosenDefaultId);

  // Keep selected candidate in sync when trace updates
  const activeCand = useMemo(() => {
    return (
      candidates.find((c) => c.id === selectedCandId) ??
      candidates.find((c) => c.isChosen) ??
      candidates[0] ??
      null
    );
  }, [candidates, selectedCandId]);

  const width = 360;
  const height = 248;
  const rootX = width / 2;
  const rootY = 28;
  const lvl1Y = 108;
  const lvl2Y = 196;

  const candCount = Math.max(1, candidates.length);
  const candPositions = candidates.map((cand, idx) => {
    const pad = 42;
    const x =
      candCount === 1
        ? width / 2
        : pad + (idx / (candCount - 1)) * (width - pad * 2);
    return { cand, x, y: lvl1Y };
  });

  const activePos = candPositions.find((p) => p.cand.id === activeCand?.id) ?? candPositions[0];
  const oppChildren = activeCand?.children ?? [];
  const oppCount = Math.max(1, oppChildren.length);
  const oppPositions = oppChildren.map((child, idx) => {
    const pad = 54;
    const x =
      oppCount === 1
        ? width / 2
        : pad + (idx / (oppCount - 1)) * (width - pad * 2);
    return { child, x, y: lvl2Y };
  });

  return (
    <div className="tree-svg-container">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="decision-tree-svg"
        role="img"
        aria-label="Yapay Zeka Karar Ağacı"
      >
        {/* Root -> Level 1 edges */}
        {candPositions.map(({ cand, x, y }) => {
          const isSelected = cand.id === activeCand?.id;
          const isChosen = Boolean(cand.isChosen);
          const stroke = isChosen
            ? '#eab308'
            : isSelected
              ? '#60a5fa'
              : 'rgba(255,255,255,0.22)';
          return (
            <path
              key={`edge-r-${cand.id}`}
              d={`M ${rootX} ${rootY + 14} C ${rootX} ${(rootY + y) / 2}, ${x} ${
                (rootY + y) / 2
              }, ${x} ${y - 16}`}
              fill="none"
              stroke={stroke}
              strokeWidth={isChosen ? 2.6 : isSelected ? 2 : 1.3}
              strokeDasharray={isChosen || isSelected ? undefined : '3 3'}
            />
          );
        })}

        {/* Level 1 -> Level 2 edges (for active candidate) */}
        {activePos &&
          oppPositions.map(({ child, x, y }) => (
            <path
              key={`edge-o-${child.id}`}
              d={`M ${activePos.x} ${activePos.y + 16} C ${activePos.x} ${
                (activePos.y + y) / 2
              }, ${x} ${(activePos.y + y) / 2}, ${x} ${y - 16}`}
              fill="none"
              stroke={
                child.captureType === 'pisti' || child.captureType === 'jack-pisti'
                  ? '#f87171'
                  : 'rgba(148,163,184,0.45)'
              }
              strokeWidth="1.6"
            />
          ))}

        {/* Root Node */}
        <g transform={`translate(${rootX}, ${rootY})`}>
          <rect
            x="-58"
            y="-14"
            width="116"
            height="28"
            rx="14"
            fill="#172435"
            stroke="#e5b869"
            strokeWidth="1.5"
          />
          <text
            x="0"
            y="4"
            textAnchor="middle"
            fill="#f8fafc"
            fontSize="10.5"
            fontWeight="600"
          >
            {tree.label}
          </text>
        </g>

        {/* Level 1: Candidate Move Nodes */}
        {candPositions.map(({ cand, x, y }) => {
          const isSelected = cand.id === activeCand?.id;
          const isChosen = Boolean(cand.isChosen);
          const displayLabel =
            openCardMode || isChosen
              ? cand.label
              : cand.maskedLabel ?? cand.label;

          return (
            <g
              key={cand.id}
              transform={`translate(${x}, ${y})`}
              className="tree-node-clickable"
              onClick={() => setSelectedCandId(cand.id)}
            >
              <rect
                x="-36"
                y="-17"
                width="72"
                height="34"
                rx="8"
                fill={isChosen ? '#2e2510' : isSelected ? '#1a2d44' : '#111b27'}
                stroke={isChosen ? '#eab308' : isSelected ? '#60a5fa' : '#334155'}
                strokeWidth={isChosen || isSelected ? 1.8 : 1}
              />
              <text
                x="0"
                y="-2"
                textAnchor="middle"
                fill={isChosen ? '#fde047' : '#f1f5f9'}
                fontSize="10.5"
                fontWeight="700"
              >
                {displayLabel.replace(' (Oynanan)', '')}
              </text>
              <text
                x="0"
                y="11"
                textAnchor="middle"
                fill={cand.score >= 0 ? '#4ade80' : '#fca5a5'}
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {formatScore(cand.score)}
              </text>
            </g>
          );
        })}

        {/* Level 2: Opponent Response / Chance Nodes */}
        {oppPositions.map(({ child, x, y }) => {
          const shortLabel =
            child.label.length > 17 ? `${child.label.slice(0, 16)}…` : child.label;
          return (
            <g key={child.id} transform={`translate(${x}, ${y})`}>
              <rect
                x="-50"
                y="-17"
                width="100"
                height="34"
                rx="7"
                fill="#0f1722"
                stroke={
                  child.captureType === 'pisti' || child.captureType === 'jack-pisti'
                    ? '#ef4444'
                    : '#334155'
                }
                strokeWidth="1.1"
              />
              <text
                x="0"
                y="-2"
                textAnchor="middle"
                fill="#cbd5e1"
                fontSize="8.8"
                fontWeight="500"
              >
                {shortLabel}
              </text>
              <text
                x="0"
                y="11"
                textAnchor="middle"
                fill={child.score >= 0 ? '#86efac' : '#fca5a5'}
                fontSize="9.2"
                fontFamily="JetBrains Mono, monospace"
              >
                {formatScore(child.score)}
              </text>
            </g>
          );
        })}

        {oppPositions.length === 0 && activePos && (
          <text
            x={width / 2}
            y={lvl2Y}
            textAnchor="middle"
            fill="#64748b"
            fontSize="10"
          >
            Yaprak düğüm (dağıtım sonu değerlendirmesi)
          </text>
        )}
      </svg>

      {activeCand && (
        <div className="tree-inspector-box">
          <div className="tree-inspector-top">
            <span className="tree-inspector-label">
              İncelenen Dal:{' '}
              <strong>
                {openCardMode || activeCand.isChosen
                  ? activeCand.label
                  : activeCand.maskedLabel}
              </strong>
            </span>
            <span className="tree-inspector-score">
              Skor: {formatScore(activeCand.score)}
            </span>
          </div>
          {activeCand.note && (
            <p className="tree-inspector-note">
              {openCardMode || activeCand.isChosen
                ? activeCand.note
                : 'Gizli aday değerlendirmesi (detay için Eğitim Modunu açın).'}
            </p>
          )}
        </div>
      )}
    </div>
  );
};

export const AiAnalysisPanel: React.FC<AiAnalysisPanelProps> = ({
  isOpen,
  trace,
  openCardMode,
  onToggleOpenCardMode,
  onClose,
}) => {
  if (!isOpen) return null;

  const minScore = trace
    ? Math.min(...trace.candidates.map((c) => c.score), -1)
    : -1;
  const maxScore = trace
    ? Math.max(...trace.candidates.map((c) => c.score), 1)
    : 1;
  const span = Math.max(0.5, maxScore - minScore);

  return (
    <aside className="analysis-drawer" aria-label="Yapay Zeka Ağaç Araması Analiz Paneli">
      <div className="analysis-header">
        <div className="analysis-title-wrap">
          <GitBranch size={17} className="gold-icon" />
          <div>
            <h2>AI Karar Ağacı</h2>
            <span className="analysis-subtitle">
              {trace
                ? `${DIFFICULTY_LABELS[trace.difficulty]} · El Tur ${trace.turnNumber + 1}`
                : 'İlk AI hamlesi bekleniyor'}
            </span>
          </div>
        </div>
        <button type="button" className="icon-btn" onClick={onClose} aria-label="Paneli kapat">
          <X size={17} />
        </button>
      </div>

      {/* Fair Mode vs Open-Card Education Toggle */}
      <div className={`privacy-bar ${openCardMode ? 'is-open-mode' : ''}`}>
        <div className="privacy-info">
          {openCardMode ? <Eye size={15} /> : <EyeOff size={15} />}
          <div>
            <strong>{openCardMode ? 'Eğitim / Açık Kart Modu' : 'Adil Analiz Modu'}</strong>
            <span>
              {openCardMode
                ? 'AI eli ve tüm aday kartlar açık gösteriliyor'
                : 'Sadece oynanan kart açık; diğer adaylar maskeli'}
            </span>
          </div>
        </div>
        <button
          type="button"
          className={`toggle-pill ${openCardMode ? 'is-on' : ''}`}
          onClick={onToggleOpenCardMode}
          aria-pressed={openCardMode}
        >
          <span className="toggle-knob" />
        </button>
      </div>

      {!trace ? (
        <div className="analysis-empty">
          <Cpu size={34} />
          <p>
            Yapay zeka ilk hamlesini yaptığında arama ağacı, aday hamle skorları ve
            kart olasılık matrisi burada canlı olarak görünecek.
          </p>
        </div>
      ) : (
        <div className="analysis-scroll">
          {/* Algorithm & Search Metrics */}
          <div className="algo-banner">
            <span className="algo-name">{trace.algorithmName}</span>
            <span className="algo-badges">
              {trace.engineMode === 'dmc' && !trace.exactEndgame && (
                <span
                  className="dmc-badge"
                  title="Ağaçsız 40→64→32→1 Q(s, a) sinir ağı (DouZero tarzı)"
                >
                  DMC
                </span>
              )}
              {trace.mlpActive && (
                <span
                  className="mlp-badge"
                  title="24→32→16→1 artık sinir ağı değer fonksiyonu aktif"
                >
                  MLP
                </span>
              )}
              {trace.exactEndgame && (
                <span className="exact-badge">
                  <ShieldCheck size={12} /> Kesin Çözüm
                </span>
              )}
            </span>
          </div>

          <div
            className={`aggression-telemetry-bar ${
              trace.aggression.effective > 61
                ? 'is-aggressive'
                : trace.aggression.effective < 39
                  ? 'is-passive'
                  : 'is-normal'
            }`}
          >
            <div className="aggression-telemetry-main">
              {trace.aggression.effective > 61 ? (
                <Flame size={13} />
              ) : trace.aggression.effective < 39 ? (
                <Shield size={13} />
              ) : null}
              <span>
                Agresiflik:{' '}
                <strong>
                  {trace.aggression.effective}/100 ({getAggressionLabel(trace.aggression.effective)})
                </strong>
              </span>
            </div>
            {trace.aggression.scorePressureBoost > 0 ? (
              <span
                className="pressure-boost-badge"
                title={`Taban ${trace.aggression.base} + ${trace.aggression.scorePressureBoost} skor baskısı (${trace.aggression.scoreDeficit} puan geride)`}
              >
                +{trace.aggression.scorePressureBoost} baskı
              </span>
            ) : (
              <span className="pressure-base-note">Taban {trace.aggression.base}</span>
            )}
          </div>

          {/* Match Equity Bar */}
          {(() => {
            const winPct = Math.round(trace.matchEquity.winProbability * 100);
            const eqClass =
              winPct >= 56
                ? 'is-favorable'
                : winPct <= 44
                  ? 'is-unfavorable'
                  : 'is-even';
            return (
              <div className={`equity-telemetry-card ${eqClass}`}>
                <div className="equity-telemetry-top">
                  <span className="equity-label">
                    <TrendingUp size={13} />
                    {trace.matchEquity.mode === 'single-hand'
                      ? 'El Kazanma Olasılığı'
                      : 'Maç Kazanma Olasılığı (Match Equity)'}
                  </span>
                  <strong className="equity-pct">%{winPct}</strong>
                </div>
                <div className="equity-bar-track">
                  <div className="equity-bar-fill" style={{ width: `${winPct}%` }} />
                </div>
              </div>
            );
          })()}

          {/* Adaptive Opponent Profile Card */}
          {trace.opponentProfile && (() => {
            const op = trace.opponentProfile;
            const confPct = Math.round(op.confidence * 100);
            const jePct = Math.round(op.jackEagerness * 100);
            const raPct = Math.round(op.riskAppetite * 100);
            return (
              <div className="opponent-profile-card">
                <div className="opponent-profile-top">
                  <span className="opponent-profile-title">
                    <UserCheck size={13} />
                    <span>
                      Rakip Profili: <strong>{op.styleLabel}</strong>
                    </span>
                  </span>
                  <span className="opponent-conf-badge">
                    Güven %{confPct} · {op.observedMoves}h
                  </span>
                </div>
                {op.observedMoves > 0 && (
                  <div className="opponent-trait-row">
                    <span
                      className={`trait-chip ${
                        jePct >= 30 ? 'is-high' : jePct <= -30 ? 'is-low' : ''
                      }`}
                    >
                      Vale İştahı: {jePct > 0 ? `+${jePct}` : jePct}
                    </span>
                    <span
                      className={`trait-chip ${
                        raPct >= 30 ? 'is-high' : raPct <= -30 ? 'is-low' : ''
                      }`}
                    >
                      Risk: {raPct > 0 ? `+${raPct}` : raPct}
                    </span>
                  </div>
                )}
                <p className="opponent-adapt-note">{op.adaptationNote}</p>
              </div>
            );
          })()}

          <div className="metrics-grid">
            <div className="metric-card">
              <span className="metric-label">
                {trace.engineMode === 'dmc' && !trace.exactEndgame ? 'Ağaç' : 'Derinlik'}
              </span>
              <strong className="metric-value">
                {trace.engineMode === 'dmc' && !trace.exactEndgame
                  ? 'Yok'
                  : `d = ${trace.depth}`}
              </strong>
            </div>
            <div className="metric-card">
              <span className="metric-label">
                {trace.engineMode === 'dmc' && !trace.exactEndgame ? 'Aday Q' : 'Düğüm'}
              </span>
              <strong className="metric-value">
                {trace.nodesEvaluated.toLocaleString('tr-TR')}
              </strong>
            </div>
            <div className="metric-card">
              <span className="metric-label">
                {trace.engineMode === 'dmc' && !trace.exactEndgame
                  ? 'Parametre'
                  : trace.algorithmName.includes('ISMCTS')
                    ? 'İterasyon'
                    : 'Senaryo'}
              </span>
              <strong className="metric-value">
                {trace.engineMode === 'dmc' && !trace.exactEndgame
                  ? '4.7K'
                  : trace.determinizations.toLocaleString('tr-TR')}
              </strong>
            </div>
            <div className="metric-card">
              <span className="metric-label">Süre</span>
              <strong className="metric-value">{trace.durationMs} ms</strong>
            </div>
          </div>

          {/* Interactive SVG Decision Tree */}
          <div className="analysis-section">
            <div className="section-heading">
              <GitBranch size={14} />
              <span>Karar Ağacı (Düğüm seçerek incele)</span>
            </div>
            <DecisionTreeSvg tree={trace.tree} openCardMode={openCardMode} />
          </div>

          {/* Candidate Comparison Bars */}
          <div className="analysis-section">
            <div className="section-heading">
              <Activity size={14} />
              <span>Aday Hamle Değerlendirmesi</span>
            </div>
            <div className="candidate-list">
              {trace.candidates.map((cand) => {
                const pct = Math.max(
                  8,
                  Math.min(100, ((cand.score - minScore) / span) * 100),
                );
                const label =
                  openCardMode || cand.isChosen
                    ? `${formatCardShort(cand.card)}${cand.isChosen ? ' ★' : ''}`
                    : cand.maskedLabel;

                return (
                  <div
                    key={cand.card.id}
                    className={`candidate-row ${cand.isChosen ? 'is-chosen' : ''}`}
                  >
                    <div className="candidate-row-top">
                      <span className="candidate-name">{label}</span>
                      <span className="candidate-badges">
                        {typeof cand.visits === 'number' && cand.visits > 0 && (
                          <span
                            className="visit-tag"
                            title={
                              typeof cand.winRate === 'number'
                                ? `${cand.visits} IS-MCTS ziyareti · Kazanma %${Math.round(cand.winRate * 100)}`
                                : `${cand.visits} IS-MCTS ziyareti`
                            }
                          >
                            {cand.visits} ziy.
                            {typeof cand.winRate === 'number'
                              ? ` · %${Math.round(cand.winRate * 100)}`
                              : ''}
                          </span>
                        )}
                        {trace.engineMode === 'dmc' &&
                          !trace.exactEndgame &&
                          typeof cand.winRate === 'number' && (
                            <span
                              className="dmc-win-tag"
                              title={`DMC Q(s, a) tahmini kazanma olasılığı %${Math.round(cand.winRate * 100)}`}
                            >
                              %{Math.round(cand.winRate * 100)}
                            </span>
                          )}
                        {cand.pistiRisk > 0.01 && (
                          <span className="risk-tag">
                            Risk %{Math.round(cand.pistiRisk * 100)}
                          </span>
                        )}
                        <strong className="candidate-score">
                          {formatScore(cand.score)}
                        </strong>
                      </span>
                    </div>
                    <div className="candidate-bar-track">
                      <div
                        className="candidate-bar-fill"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <p className="candidate-reason">
                      {openCardMode || cand.isChosen
                        ? cand.reason
                        : 'Gizli aday — detaylar Eğitim / Açık Kart Modunda görünür.'}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Remaining Card Tracker & Probability Matrix */}
          <div className="analysis-section">
            <div className="section-heading">
              <Layers size={14} />
              <span>Kart Sayma & Olasılık Matrisi</span>
            </div>

            <div className="special-tracker-chips">
              <span className={`tracker-chip is-${trace.belief.diamond10Status}`}>
                ♦10:{' '}
                {trace.belief.diamond10Status === 'unseen'
                  ? 'Dışarıda'
                  : trace.belief.diamond10Status === 'in-hand'
                    ? openCardMode
                      ? 'AI Elinde'
                      : 'Takip'
                    : 'Görüldü'}
              </span>
              <span className={`tracker-chip is-${trace.belief.club2Status}`}>
                ♣2:{' '}
                {trace.belief.club2Status === 'unseen'
                  ? 'Dışarıda'
                  : trace.belief.club2Status === 'in-hand'
                    ? openCardMode
                      ? 'AI Elinde'
                      : 'Takip'
                    : 'Görüldü'}
              </span>
              <span className="tracker-chip">
                Kalan Vale: {trace.belief.unseenJacks}/4
              </span>
              <span className="tracker-chip">
                İlk 3 Kapalı: {trace.belief.knowsInitialHidden ? 'Biliniyor' : 'Gizli'}
              </span>
              {trace.belief.bayesianActive && (
                <span
                  className="tracker-chip is-bayesian"
                  title="Rakibin bu dağıtımda pas geçtiği kartlara göre Bayesian el olasılık güncellemesi aktif"
                >
                  <Sparkles size={11} />
                  {trace.belief.ruledOutRanks.length > 0
                    ? `Bayesian Düşük: ${trace.belief.ruledOutRanks.join(', ')}`
                    : 'Bayesian Çıkarım Aktif'}
                </span>
              )}
            </div>

            <div className="rank-matrix">
              {trace.belief.ranks.map((r) => {
                const probPct = Math.round(r.opponentHasProbability * 100);
                const isBayesianLow =
                  trace.belief.bayesianActive &&
                  r.unseenCount > 0 &&
                  r.bayesianWeight <= 0.25;
                const stateClass =
                  r.unseenCount === 0
                    ? 'is-dead'
                    : isBayesianLow
                      ? 'is-bayesian-low'
                      : probPct >= 35
                        ? 'is-hot'
                        : 'is-normal';

                return (
                  <div
                    key={r.rank}
                    className={`rank-cell ${stateClass}`}
                    title={
                      isBayesianLow
                        ? `${r.rank}: Dışarıda ${r.unseenCount} kart · Bayesian çıkarım ile rakip elinde olma olasılığı %${probPct} (pas geçti)`
                        : `${r.rank}: Dışarıda ${r.unseenCount} kart · Rakip elinde olma olasılığı %${probPct}`
                    }
                  >
                    <span className="rank-cell-name">{r.rank}</span>
                    <span className="rank-cell-rem">{r.unseenCount}</span>
                    <span className="rank-cell-prob">%{probPct}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </aside>
  );
};
