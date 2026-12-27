import React from 'react';
import { Cpu, Flame, GitBranch, Shield, X, Check } from 'lucide-react';
import { getAggressionLabel } from '../ai/evaluator';
import type {
  AiEngineMode,
  AppSettings,
  CardBackStyle,
  Difficulty,
  GameSpeed,
  JackPistiRule,
  TableTheme,
  TargetScore,
} from '../engine/types';

export interface SettingsModalProps {
  settings: AppSettings;
  onChange: (next: AppSettings, restartRequired: boolean) => void;
  onClose: () => void;
}

const DIFFICULTIES: Array<{ id: Difficulty; title: string; desc: string }> = [
  {
    id: 'beginner',
    title: 'Acemi',
    desc: 'Sığ Expectiminimax (d=2), hafızasız, hafif hata payı',
  },
  {
    id: 'intermediate',
    title: 'Orta',
    desc: 'Expectiminimax (d=4), temel Vale & puanlı kart takibi',
  },
  {
    id: 'hard',
    title: 'Zor',
    desc: 'Bayesian el çıkarımı + 16 senaryolu PIMC & Match Equity',
  },
  {
    id: 'master',
    title: 'Usta',
    desc: 'Bayesian SO-ISMCTS (1.800 iterasyon, değer rehberli) + kesin son el çözücü',
  },
];

const AI_ENGINES: Array<{
  id: AiEngineMode;
  title: string;
  badge: string;
  desc: string;
}> = [
  {
    id: 'tree-search',
    title: 'Ağaç Araması',
    badge: 'SO-ISMCTS / PIMC',
    desc: 'Expectiminimax, Bayesian PIMC & Usta modunda 1.800 iterasyonlu SO-ISMCTS',
  },
  {
    id: 'dmc',
    title: 'DMC + Kesin Son El',
    badge: 'Ağaçsız Q-Ağı',
    desc: 'DouZero tarzı Q(s, a) sinir ağı (<0.1 ms, ağaçsız) + son dağıtımda kesin minimax',
  },
];

const TARGET_SCORES: Array<{ value: TargetScore; label: string }> = [
  { value: 0, label: 'Tek El' },
  { value: 51, label: '51 Puan' },
  { value: 101, label: '101 Puan' },
  { value: 151, label: '151 Puan' },
];

const JACK_PISTI_OPTIONS: Array<{ value: JackPistiRule; label: string }> = [
  { value: 20, label: '20 Puan (Klasik)' },
  { value: 10, label: '10 Puan' },
  { value: 0, label: 'Yok' },
];

const THEMES: Array<{ id: TableTheme; label: string; swatch: string }> = [
  { id: 'emerald', label: 'Zümrüt Çuha', swatch: '#14523b' },
  { id: 'navy', label: 'Gece Laciverti', swatch: '#132d54' },
  { id: 'burgundy', label: 'Kraliyet Bordo', swatch: '#5f1826' },
];

const CARD_BACKS: Array<{ id: CardBackStyle; label: string }> = [
  { id: 'gold-lattice', label: 'Altın Kafes' },
  { id: 'iznik-blue', label: 'İznik Çini' },
  { id: 'royal-damask', label: 'Bordo Damask' },
];

const SPEEDS: Array<{ id: GameSpeed; label: string }> = [
  { id: 'slow', label: 'Yavaş' },
  { id: 'normal', label: 'Normal' },
  { id: 'fast', label: 'Hızlı' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  settings,
  onChange,
  onClose,
}) => {
  const update = <K extends keyof AppSettings>(
    key: K,
    value: AppSettings[K],
    restartRequired = false,
  ) => {
    onChange({ ...settings, [key]: value }, restartRequired);
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Oyun Ayarları">
      <div className="modal-card settings-modal">
        <div className="modal-header">
          <div>
            <h2>Oyun & Masa Ayarları</h2>
            <p className="modal-subtitle">
              Görsel tercihler anında uygulanır; kural değişiklikleri yeni maçta geçerli olur.
            </p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Kapat">
            <X size={18} />
          </button>
        </div>

        <div className="settings-body">
          {/* AI Engine Mode Switcher (Tree Search vs DMC + Exact Endgame) */}
          <div className="settings-section">
            <h3>Yapay Zeka Motoru</h3>
            <div className="difficulty-grid">
              {AI_ENGINES.map((eng) => (
                <button
                  key={eng.id}
                  type="button"
                  className={`choice-card ${settings.aiEngine === eng.id ? 'is-selected' : ''}`}
                  onClick={() => update('aiEngine', eng.id, false)}
                >
                  <div className="choice-card-top">
                    <span className="choice-title engine-choice-title">
                      {eng.id === 'dmc' ? <Cpu size={13} /> : <GitBranch size={13} />}
                      {eng.title}
                    </span>
                    <span className="engine-choice-right">
                      <span className={`engine-mini-badge is-${eng.id}`}>{eng.badge}</span>
                      {settings.aiEngine === eng.id && <Check size={14} />}
                    </span>
                  </div>
                  <span className="choice-desc">{eng.desc}</span>
                </button>
              ))}
            </div>
          </div>

          {/* AI Difficulty */}
          <div className="settings-section">
            <h3>Yapay Zeka Zorluğu</h3>
            <div className="difficulty-grid">
              {DIFFICULTIES.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  className={`choice-card ${settings.difficulty === d.id ? 'is-selected' : ''}`}
                  onClick={() => update('difficulty', d.id, false)}
                >
                  <div className="choice-card-top">
                    <span className="choice-title">{d.title}</span>
                    {settings.difficulty === d.id && <Check size={14} />}
                  </div>
                  <span className="choice-desc">{d.desc}</span>
                </button>
              ))}
            </div>
          </div>

          {/* AI Aggression Slider (Independent from Difficulty) */}
          <div className="settings-section">
            <div className="aggression-header">
              <h3>Oyun Tarzı / Agresiflik</h3>
              <span
                className={`aggression-pill ${
                  settings.aggression > 61
                    ? 'is-aggressive'
                    : settings.aggression < 39
                      ? 'is-passive'
                      : 'is-normal'
                }`}
              >
                {settings.aggression > 61 ? (
                  <Flame size={12} />
                ) : settings.aggression < 39 ? (
                  <Shield size={12} />
                ) : null}
                <span>
                  {getAggressionLabel(settings.aggression)} · {settings.aggression}
                </span>
              </span>
            </div>

            <div className="aggression-slider-card">
              <input
                type="range"
                min={0}
                max={100}
                step={1}
                value={settings.aggression}
                onChange={(e) => update('aggression', Number(e.target.value), false)}
                className="aggression-range"
                aria-label="Yapay Zeka Agresiflik Seviyesi"
              />
              <div className="aggression-ticks">
                <button
                  type="button"
                  className={`aggression-tick-btn ${settings.aggression === 0 ? 'is-active' : ''}`}
                  onClick={() => update('aggression', 0, false)}
                >
                  0 · Çok Pasif
                </button>
                <button
                  type="button"
                  className={`aggression-tick-btn ${settings.aggression === 50 ? 'is-active' : ''}`}
                  onClick={() => update('aggression', 50, false)}
                >
                  50 · Normal
                </button>
                <button
                  type="button"
                  className={`aggression-tick-btn ${settings.aggression === 100 ? 'is-active' : ''}`}
                  onClick={() => update('aggression', 100, false)}
                >
                  100 · Çok Agresif
                </button>
              </div>
              <p className="aggression-hint">
                Vale süpürme iştahını, pişti risk toleransını ve kart çoğunluğu baskısını
                zorluktan bağımsız ayarlar. <strong>Dinamik skor baskısı:</strong> AI skor
                olarak gerideyken agresifliği otomatik artar (+35&apos;e kadar).
              </p>
            </div>
          </div>

          {/* Match Rules */}
          <div className="settings-row-2">
            <div className="settings-section">
              <h3>Hedef Skor</h3>
              <div className="segmented-group">
                {TARGET_SCORES.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`seg-btn ${settings.targetScore === opt.value ? 'is-selected' : ''}`}
                    onClick={() => update('targetScore', opt.value, true)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="settings-section">
              <h3>Vale Pişti Kuralı</h3>
              <div className="segmented-group">
                {JACK_PISTI_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`seg-btn ${
                      settings.jackPistiPoints === opt.value ? 'is-selected' : ''
                    }`}
                    onClick={() => update('jackPistiPoints', opt.value, true)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Visual Themes */}
          <div className="settings-row-2">
            <div className="settings-section">
              <h3>Masa Çuha Rengi</h3>
              <div className="theme-swatches">
                {THEMES.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    className={`swatch-btn ${settings.tableTheme === t.id ? 'is-selected' : ''}`}
                    onClick={() => update('tableTheme', t.id, false)}
                  >
                    <span className="swatch-dot" style={{ background: t.swatch }} />
                    <span>{t.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="settings-section">
              <h3>Kart Arkası Deseni</h3>
              <div className="segmented-group">
                {CARD_BACKS.map((cb) => (
                  <button
                    key={cb.id}
                    type="button"
                    className={`seg-btn ${settings.cardBack === cb.id ? 'is-selected' : ''}`}
                    onClick={() => update('cardBack', cb.id, false)}
                  >
                    {cb.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Game Speed */}
          <div className="settings-section">
            <h3>Oyun & AI Hamle Hızı</h3>
            <div className="segmented-group">
              {SPEEDS.map((sp) => (
                <button
                  key={sp.id}
                  type="button"
                  className={`seg-btn ${settings.gameSpeed === sp.id ? 'is-selected' : ''}`}
                  onClick={() => update('gameSpeed', sp.id, false)}
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="primary-btn" onClick={onClose}>
            Tamam
          </button>
        </div>
      </div>
    </div>
  );
};
