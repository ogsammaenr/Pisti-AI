import React from 'react';
import {
  BarChart3,
  Flame,
  GitBranch,
  Lightbulb,
  RotateCcw,
  Settings,
  Shield,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { getAggressionLabel } from '../ai/evaluator';
import type { AiEngineMode, Difficulty, GameState, TargetScore } from '../engine/types';

export const DIFFICULTY_LABELS: Record<Difficulty, string> = {
  beginner: 'Acemi',
  intermediate: 'Orta',
  hard: 'Zor',
  master: 'Usta',
};

export interface HeaderBarProps {
  state: GameState;
  difficulty: Difficulty;
  aiEngine: AiEngineMode;
  aggression: number;
  soundEnabled: boolean;
  analysisOpen: boolean;
  canHint: boolean;
  hintLoading: boolean;
  onToggleSound: () => void;
  onToggleAnalysis: () => void;
  onRequestHint: () => void;
  onOpenStats: () => void;
  onOpenSettings: () => void;
  onNewGame: () => void;
}

function formatTarget(target: TargetScore): string {
  return target === 0 ? 'Tek El' : `Hedef ${target}`;
}

export const HeaderBar: React.FC<HeaderBarProps> = ({
  state,
  difficulty,
  aiEngine,
  aggression,
  soundEnabled,
  analysisOpen,
  canHint,
  hintLoading,
  onToggleSound,
  onToggleAnalysis,
  onRequestHint,
  onOpenStats,
  onOpenSettings,
  onNewGame,
}) => {
  const human = state.players[0];
  const ai = state.players[1];

  return (
    <header className="header-bar">
      <div className="header-brand">
        <div className="brand-emblem" aria-hidden="true">
          ♠
        </div>
        <div className="brand-text">
          <h1 className="brand-title">PİŞTİ AI</h1>
          <span className="brand-subtitle">
            El {state.handNumber} · Dağıtım {state.dealNumber}/6 ·{' '}
            {formatTarget(state.config.targetScore)}
          </span>
        </div>
      </div>

      <div className="scoreboard-pill" aria-label="Maç Skoru">
        <div className="score-side is-human">
          <span className="score-label">Sen</span>
          <span className="score-value">{human.totalScore}</span>
        </div>
        <div className="score-divider">
          <button
            type="button"
            className="difficulty-chip"
            onClick={onOpenSettings}
            title={`Motor: ${aiEngine === 'dmc' ? 'DMC + Kesin Son El' : 'Ağaç Araması'} · Zorluk: ${DIFFICULTY_LABELS[difficulty]} · Agresiflik: ${aggression}/100 (${getAggressionLabel(aggression)})`}
          >
            <span>{DIFFICULTY_LABELS[difficulty]}</span>
            {aiEngine === 'dmc' && <span className="chip-dmc-tag">DMC</span>}
            {aggression !== 50 && (
              <span
                className={`chip-aggr-tag ${
                  aggression > 61
                    ? 'is-aggressive'
                    : aggression < 39
                      ? 'is-passive'
                      : ''
                }`}
              >
                {aggression > 61 ? (
                  <Flame size={10} />
                ) : aggression < 39 ? (
                  <Shield size={10} />
                ) : null}
                {aggression}
              </span>
            )}
          </button>
        </div>
        <div className="score-side is-ai">
          <span className="score-value">{ai.totalScore}</span>
          <span className="score-label">AI</span>
        </div>
      </div>

      <div className="header-actions">
        <button
          type="button"
          className={`action-btn is-hint ${hintLoading ? 'is-loading' : ''}`}
          disabled={!canHint || hintLoading}
          onClick={onRequestHint}
          title="Ağaç aramasıyla elin için en iyi hamle önerisi al"
        >
          <Lightbulb size={16} />
          <span className="action-label">İpucu</span>
        </button>

        <button
          type="button"
          className={`action-btn is-analysis ${analysisOpen ? 'is-active' : ''}`}
          onClick={onToggleAnalysis}
          title="AI Ağaç Araması ve Karar Analiz Panelini aç/kapat"
        >
          <GitBranch size={16} />
          <span className="action-label">AI Analiz</span>
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleSound}
          title={soundEnabled ? 'Sesi kapat' : 'Sesi aç'}
          aria-label={soundEnabled ? 'Sesi kapat' : 'Sesi aç'}
        >
          {soundEnabled ? <Volume2 size={17} /> : <VolumeX size={17} />}
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onOpenStats}
          title="İstatistikler ve maç geçmişi"
          aria-label="İstatistikler"
        >
          <BarChart3 size={17} />
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onOpenSettings}
          title="Ayarlar"
          aria-label="Ayarlar"
        >
          <Settings size={17} />
        </button>

        <button
          type="button"
          className="icon-btn"
          onClick={onNewGame}
          title="Yeni maç başlat"
          aria-label="Yeni maç"
        >
          <RotateCcw size={17} />
        </button>
      </div>
    </header>
  );
};
