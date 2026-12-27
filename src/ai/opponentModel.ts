/**
 * Adaptive Opponent Modeling (Empirical Bayes Match-Wide Profiling)
 *
 * Strictly uses publicly observed opponent actions accumulated across hands
 * (`state.behaviorStats[opponentId]`) to infer:
 * 1. `jackEagerness` ∈ [-1, +1] — whether opponent spends Jacks early on small piles
 *    (+1) or hoards Jacks for huge piles (-1).
 * 2. `riskAppetite` ∈ [-1, +1] — whether opponent plays risky unseen cards / drops
 *    point cards on open piles (+1) or plays defensively / hunts dead ranks (-1).
 *
 * Uses Empirical Bayes shrinkage toward neutral priors so 1–2 anomalous moves never
 * cause erratic overreactions; confidence ramps smoothly over ~28 observed opponent moves.
 */

import type {
  GameState,
  OpponentProfileSummary,
  PlayerBehaviorStats,
  PlayerId,
} from '../engine/types';
import { createEmptyBehaviorStats } from '../engine/rules';
import type { AggressionProfile } from './evaluator';

export interface AdaptiveOpponentModel {
  active: boolean;
  summary: OpponentProfileSummary;
  /** Exponent applied to Bayesian Jack-pass multipliers (>1 tightens, <1 softens) */
  bayesianJackExponent: number;
  /** Soft likelihood floor (raised slightly against erratic/high-risk opponents) */
  bayesianSoftFloor: number;
  /** Adaptive opponent rollout thresholds inside SO-ISMCTS */
  rolloutOppJackMinPts: number;
  rolloutOppJackMinLen: number;
}

export const NEUTRAL_OPPONENT_MODEL: AdaptiveOpponentModel = {
  active: false,
  summary: {
    observedMoves: 0,
    confidence: 0,
    jackEagerness: 0,
    riskAppetite: 0,
    styleLabel: 'Gözlemleniyor...',
    adaptationNote: 'Yeterli hamle birikince karşı strateji devreye girer.',
  },
  bayesianJackExponent: 1.0,
  bayesianSoftFloor: 0.015,
  rolloutOppJackMinPts: 2,
  rolloutOppJackMinLen: 4,
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function buildAdaptiveOpponentModel(
  state: GameState,
  opponentId: PlayerId,
  enabled = true,
): AdaptiveOpponentModel {
  if (!enabled) return NEUTRAL_OPPONENT_MODEL;

  const stats: PlayerBehaviorStats =
    state.behaviorStats?.[opponentId] ?? createEmptyBehaviorStats();

  const observedMoves = stats.totalMoves;
  const confidence = clamp(observedMoves / 28, 0, 1);

  // 1. Jack Eagerness ∈ [-1, +1] (Empirical Bayes smoothed around neutral priors)
  // Prior: ~25% early Jack captures, average Jack capture pile size ~3.1 cards
  const smoothedEarlyRate = (stats.earlyJackCaptures + 0.75) / (stats.jackCaptures + 3.0);
  const smoothedAvgJackPile =
    (stats.jackCapturePileSizeSum + 3.1 * 2.5) / (stats.jackCaptures + 2.5);
  // Higher earlyJackRate & smaller avgJackPile => positive jackEagerness
  const rateSignal = (smoothedEarlyRate - 0.25) * 2.4;
  const pileSignal = (3.1 - smoothedAvgJackPile) * 0.42;
  // Many passes on medium/large piles relative to Jack captures indicates Jack hoarding
  const passRatio =
    (stats.mediumPilePasses + 2.0) / (stats.jackCaptures + stats.mediumPilePasses + 3.5);
  const passSignal = (0.58 - passRatio) * 1.1;

  const jackConf = clamp((stats.jackCaptures * 3.5 + stats.mediumPilePasses) / 14, 0, 1);
  const jackEagerness = clamp(
    (rateSignal * 0.5 + pileSignal * 0.3 + passSignal * 0.35) * Math.max(confidence * 0.5, jackConf),
    -1,
    1,
  );

  // 2. Risk Appetite ∈ [-1, +1]
  // Prior: average unseen copies on empty-table play ~1.85; point-card drop rate ~0.12
  const avgEmptyUnseen =
    (stats.emptyTableUnseenRankSum + 1.85 * 3.0) / (stats.emptyTablePlays + 3.0);
  const emptyUnseenSignal = (avgEmptyUnseen - 1.85) * 0.85;

  const emptyPointRate =
    (stats.emptyTablePointDrops + stats.emptyTableJackDrops * 2 + 0.45) /
    (stats.emptyTablePlays + 4.0);
  const emptyPointSignal = (emptyPointRate - 0.11) * 2.2;

  const pilePointRate = (stats.pointDropsOnPile + 0.72) / (stats.nonCapturePileDrops + 6.0);
  const pilePointSignal = (pilePointRate - 0.12) * 2.5;

  const riskConf = clamp(
    (stats.emptyTablePlays * 2.5 + stats.nonCapturePileDrops) / 16,
    0,
    1,
  );
  const riskAppetite = clamp(
    (emptyUnseenSignal * 0.5 + emptyPointSignal * 0.25 + pilePointSignal * 0.35) *
      Math.max(confidence * 0.45, riskConf),
    -1,
    1,
  );

  // Classify readable Turkish style label & active counter-strategy note
  let styleLabel = 'Dengeli';
  let adaptationNote = 'Dengeli rakip — standart Bayesian & Match Equity profili aktif.';

  if (confidence < 0.18) {
    styleLabel = 'Gözlemleniyor...';
    adaptationNote = `${observedMoves} hamle izlendi; profil netleşince adaptasyon güçlenir.`;
  } else if (jackEagerness >= 0.32 && riskAppetite >= 0.22) {
    styleLabel = 'Saldırgan / Erken Vale';
    adaptationNote =
      'Karşı strateji: Vale pası Bayesian sıkılaştırıldı, kendi Valeni geç yığın için koru.';
  } else if (jackEagerness >= 0.32) {
    styleLabel = 'Erken Vale Harcayan';
    adaptationNote =
      'Karşı strateji: Rakip erken Vale yakıyor — yığınları büyütmeden Vale üstünlüğü kur.';
  } else if (jackEagerness <= -0.32 && riskAppetite <= -0.2) {
    styleLabel = 'Temkinli / Vale Saklayan';
    adaptationNote =
      'Karşı strateji: Rakip büyük yığın bekliyor — orta yığınları erken süpürüp 27 kartı kilitle.';
  } else if (jackEagerness <= -0.32) {
    styleLabel = 'Vale Saklayan';
    adaptationNote =
      'Karşı strateji: Pas geçişte Vale olasılığı yumuşatıldı, orta yığınlarda tempo bas.';
  } else if (riskAppetite >= 0.32) {
    styleLabel = 'Yüksek Riskli';
    adaptationNote =
      'Karşı strateji: Rakibin boş masa ve puanlı kart risklerini Pişti & Vale ile cezalandır.';
  } else if (riskAppetite <= -0.32) {
    styleLabel = 'Savunmacı / Hesaplı';
    adaptationNote =
      'Karşı strateji: Güvenli oynayan rakibe karşı kart çoğunluğu ve son alan baskısı artırıldı.';
  }

  // Bayesian calibration parameters:
  // Early-Jack opponent passing a pile -> stronger evidence against Jack (exponent > 1)
  // Jack-hoarder passing a small/medium pile -> weaker evidence against Jack (exponent < 1)
  const bayesianJackExponent = clamp(1.0 + jackEagerness * 0.65, 0.55, 1.65);

  // Slightly higher soft floor against erratic/high-risk players so bluffs don't over-collapse belief
  const bayesianSoftFloor = clamp(0.015 + Math.max(0, riskAppetite) * 0.03, 0.015, 0.045);

  // Adaptive simulated opponent thresholds for SO-ISMCTS rollouts
  const rolloutOppJackMinPts = jackEagerness >= 0.3 ? 1 : jackEagerness <= -0.3 ? 3 : 2;
  const rolloutOppJackMinLen = jackEagerness >= 0.3 ? 2 : jackEagerness <= -0.3 ? 5 : 4;

  const active = confidence >= 0.14;

  return {
    active,
    summary: {
      observedMoves,
      confidence: Number(confidence.toFixed(2)),
      jackEagerness: Number(jackEagerness.toFixed(2)),
      riskAppetite: Number(riskAppetite.toFixed(2)),
      styleLabel,
      adaptationNote,
    },
    bayesianJackExponent,
    bayesianSoftFloor,
    rolloutOppJackMinPts,
    rolloutOppJackMinLen,
  };
}

/**
 * Apply gentle, bounded counter-strategy nudges on top of the active AggressionProfile.
 * Keeps CMA-ES-optimized weights intact while subtly adapting tempo & pile defense;
 * the primary adaptive gain comes from Bayesian likelihood calibration & MCTS opponent modeling.
 */
export function applyOpponentCounterProfile(
  profile: AggressionProfile,
  model: AdaptiveOpponentModel,
): AggressionProfile {
  if (!model.active) return profile;

  const je = model.summary.jackEagerness; // +1 = early Jack sweeper, -1 = Jack hoarder
  const ra = model.summary.riskAppetite; // +1 = risky/generous, -1 = cautious

  const jackHoldShift = je * 0.12;
  const oppMultiShift = je * 0.06;
  const cardStepShift = Math.max(0, -je) * 0.015 + Math.max(0, -ra) * 0.01;
  const lastCapShift = Math.max(0, -je) * 0.04 + Math.max(0, -ra) * 0.03;
  const ownPistiShift = Math.max(0, ra) * 0.07;
  const ownMultiShift = Math.max(0, ra) * 0.05;

  return {
    ...profile,
    jackHoldBonus: Math.max(0.1, profile.jackHoldBonus + jackHoldShift),
    oppMultiTakePenalty: Math.max(0.15, profile.oppMultiTakePenalty + oppMultiShift),
    cardCountStep: Math.max(0.04, profile.cardCountStep + cardStepShift),
    lastCapturerBonus: Math.max(0.03, profile.lastCapturerBonus + lastCapShift),
    ownPistiOpportunity: Math.max(0.15, profile.ownPistiOpportunity + ownPistiShift),
    ownMultiTakeBonus: Math.max(0.1, profile.ownMultiTakeBonus + ownMultiShift),
  };
}
