import fs from 'node:fs';
import path from 'node:path';
import { createDeck, getCardsPoints, shuffleDeck } from '../src/engine/deck';
import { applyMove, createNewMatch } from '../src/engine/rules';
import type { GameState, PlayerId } from '../src/engine/types';
import { buildBeliefState, createPrng, probAtLeastOne } from '../src/ai/belief';
import {
  DEFAULT_AGGRESSION_PROFILE,
  evaluateSimState,
  type SimState,
} from '../src/ai/evaluator';
import {
  extractMlpFeatures,
  MLP_H1_DIM,
  MLP_H2_DIM,
  MLP_IN_DIM,
} from '../src/ai/mlpValue';
import type { MlpWeightsData } from '../src/ai/mlpWeightsData';
import { searchBestMove } from '../src/ai/search';

interface Sample {
  x: Float32Array;
  y: number; // residual target = actualRemainingSwing - linearPredExtra
}

function parseNumArg(name: string, fallback: number): number {
  const prefix = `--${name}=`;
  const found = process.argv.find((a) => a.startsWith(prefix));
  if (!found) return fallback;
  const n = Number(found.slice(prefix.length));
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

function captureSnapshot(
  state: GameState,
  perspectiveId: PlayerId,
): { x: Float32Array; linearExtra: number; curDiff: number } {
  const belief = buildBeliefState(state, perspectiveId, 'full');
  const selfIdx = state.players[0].id === perspectiveId ? 0 : 1;
  const oppIdx = 1 - selfIdx;
  const self = state.players[selfIdx];
  const opp = state.players[oppIdx];

  const myPistiPts =
    self.normalPistiCount * 10 + self.jackPistiCount * state.config.jackPistiPoints;
  const oppPistiPts =
    opp.normalPistiCount * 10 + opp.jackPistiCount * state.config.jackPistiPoints;
  const myPts = getCardsPoints(self.captured) + myPistiPts;
  const oppPts = getCardsPoints(opp.captured) + oppPistiPts;

  const pile = state.initialPileCaptured
    ? state.tablePile
    : [
        { id: 'h0', suit: 'clubs' as const, rank: '3' as const },
        { id: 'h1', suit: 'hearts' as const, rank: '4' as const },
        { id: 'h2', suit: 'spades' as const, rank: '5' as const },
        ...state.tablePile.slice(state.initialHiddenCount),
      ];

  const turnIsSelf = state.players[state.currentPlayerIndex].id === perspectiveId;
  const sim: SimState = {
    myHand: [...self.hand],
    oppHand: belief.unseenPool.slice(0, opp.hand.length),
    pile,
    pileIsInitial: !state.initialPileCaptured,
    myPoints: myPts,
    oppPoints: oppPts,
    myMatchBaseScore: 0,
    oppMatchBaseScore: 0,
    myCapturedCount: self.captured.length,
    oppCapturedCount: opp.captured.length,
    lastCapturer:
      state.lastCapturerId === self.id
        ? 0
        : state.lastCapturerId === opp.id
          ? 1
          : -1,
    turn: turnIsSelf ? 0 : 1,
    isFinalDeal: state.deck.length === 0,
    remainingDeckCards: state.deck.length,
    config: state.config,
    unseenByRank: { ...belief.unseenByRank },
    unseenPoolSize: belief.unseenPool.length,
    useMatchEquity: false,
    useMlpValue: false,
  };

  // Compute table matchProb & jackProb identically to evaluateSimState
  let matchProb = 0;
  let jackProb = 0;
  if (sim.pile.length > 0) {
    const top = sim.pile[sim.pile.length - 1];
    const nextHandSize = sim.turn === 1 ? sim.oppHand.length : sim.myHand.length;
    const effDraws = nextHandSize > 0 ? nextHandSize : 4;
    const pool = Math.max(effDraws, sim.unseenPoolSize);
    matchProb = probAtLeastOne(pool, sim.unseenByRank[top.rank] ?? 0, effDraws);
    jackProb = probAtLeastOne(pool, sim.unseenByRank['J'] ?? 0, effDraws);
  }

  const linearScore = evaluateSimState(sim, true, DEFAULT_AGGRESSION_PROFILE);
  const curDiff = myPts - oppPts;
  const linearExtra = linearScore - curDiff;
  const x = new Float32Array(MLP_IN_DIM);
  extractMlpFeatures(sim, true, matchProb, jackProb, x);

  return { x, linearExtra, curDiff };
}

function generateSelfPlaySamples(numHands: number, seedBase: number): Sample[] {
  const samples: Sample[] = [];
  const t0 = performance.now();

  for (let h = 0; h < numHands; h++) {
    const seed = seedBase + h * 131;
    const deck = shuffleDeck(createDeck(), createPrng(seed));
    let state = createNewMatch({
      config: { targetScore: 0, jackPistiPoints: 20, allowInitialPilePisti: false },
      startingPlayerIndex: h % 2,
      customDeck: deck,
    });

    const pending: Array<{
      playerIdx: 0 | 1;
      x: Float32Array;
      linearExtra: number;
      curDiff: number;
    }> = [];

    let mv = 0;
    while (state.phase === 'playing') {
      // Sample mid-deal (ply 4) & start-of-deal (ply 0, after deal 1) snapshots
      if (state.turnNumber > 0 && state.turnNumber % 4 === 0 && state.deck.length > 0) {
        const s0 = captureSnapshot(state, 'human');
        const s1 = captureSnapshot(state, 'ai');
        pending.push({ playerIdx: 0, ...s0 });
        pending.push({ playerIdx: 1, ...s1 });
      }

      const actor = state.players[state.currentPlayerIndex];
      const trace = searchBestMove(state, actor.id, {
        difficulty: 'intermediate',
        aggression: 50,
        useMlpValue: false,
        useMatchEquity: false,
        seed: seed * 37 + mv++,
      });
      state = applyMove(state, actor.id, trace.chosenCard.id).state;
    }

    const finalDiffP0 = state.players[0].totalScore - state.players[1].totalScore;
    for (const snap of pending) {
      const finalMyDiff = snap.playerIdx === 0 ? finalDiffP0 : -finalDiffP0;
      const actualRemainingSwing = finalMyDiff - snap.curDiff;
      const residual = Math.max(-18, Math.min(18, actualRemainingSwing - snap.linearExtra));
      samples.push({ x: snap.x, y: residual });
    }

    if ((h + 1) % 500 === 0 || h + 1 === numHands) {
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      console.log(
        `  Veri üretimi: ${h + 1}/${numHands} el (${samples.length.toLocaleString('tr-TR')} pozisyon, ${sec}s)`,
      );
    }
  }
  return samples;
}

class MlpTrainer {
  public w1 = new Float64Array(MLP_H1_DIM * MLP_IN_DIM);
  public b1 = new Float64Array(MLP_H1_DIM);
  public w2 = new Float64Array(MLP_H2_DIM * MLP_H1_DIM);
  public b2 = new Float64Array(MLP_H2_DIM);
  public w3 = new Float64Array(MLP_H2_DIM);
  public b3 = 0;
  public readonly maxResidual = 6.0;

  // Adam moments
  private mw1 = new Float64Array(this.w1.length);
  private vw1 = new Float64Array(this.w1.length);
  private mb1 = new Float64Array(this.b1.length);
  private vb1 = new Float64Array(this.b1.length);
  private mw2 = new Float64Array(this.w2.length);
  private vw2 = new Float64Array(this.w2.length);
  private mb2 = new Float64Array(this.b2.length);
  private vb2 = new Float64Array(this.b2.length);
  private mw3 = new Float64Array(this.w3.length);
  private vw3 = new Float64Array(this.w3.length);
  private mb3 = 0;
  private vb3 = 0;
  private step = 0;

  constructor(seed: number) {
    const rng = createPrng(seed);
    const xavier1 = Math.sqrt(2 / (MLP_IN_DIM + MLP_H1_DIM));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * xavier1;
    const xavier2 = Math.sqrt(2 / (MLP_H1_DIM + MLP_H2_DIM));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * xavier2;
    // Small final layer init so residual starts near 0
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = (rng() * 2 - 1) * 0.05;
  }

  public predict(x: Float32Array): number {
    const h1 = new Float64Array(MLP_H1_DIM);
    for (let i = 0; i < MLP_H1_DIM; i++) {
      let s = this.b1[i];
      const off = i * MLP_IN_DIM;
      for (let j = 0; j < MLP_IN_DIM; j++) s += this.w1[off + j] * x[j];
      h1[i] = Math.tanh(s);
    }
    const h2 = new Float64Array(MLP_H2_DIM);
    for (let i = 0; i < MLP_H2_DIM; i++) {
      let s = this.b2[i];
      const off = i * MLP_H1_DIM;
      for (let j = 0; j < MLP_H1_DIM; j++) s += this.w2[off + j] * h1[j];
      h2[i] = Math.tanh(s);
    }
    let z = this.b3;
    for (let i = 0; i < MLP_H2_DIM; i++) z += this.w3[i] * h2[i];
    return this.maxResidual * Math.tanh(z);
  }

  public evaluateMse(data: Sample[]): { baselineMse: number; mlpMse: number } {
    let baseSum = 0;
    let mlpSum = 0;
    for (const s of data) {
      baseSum += s.y * s.y;
      const err = this.predict(s.x) - s.y;
      mlpSum += err * err;
    }
    return {
      baselineMse: baseSum / Math.max(1, data.length),
      mlpMse: mlpSum / Math.max(1, data.length),
    };
  }

  public trainBatch(batch: Sample[], lr: number, weightDecay: number): void {
    const gw1 = new Float64Array(this.w1.length);
    const gb1 = new Float64Array(this.b1.length);
    const gw2 = new Float64Array(this.w2.length);
    const gb2 = new Float64Array(this.b2.length);
    const gw3 = new Float64Array(this.w3.length);
    let gb3 = 0;

    const h1 = new Float64Array(MLP_H1_DIM);
    const h2 = new Float64Array(MLP_H2_DIM);
    const d2 = new Float64Array(MLP_H2_DIM);
    const d1 = new Float64Array(MLP_H1_DIM);
    const invB = 1 / batch.length;
    const HUBER_DELTA = 5.0;

    for (const sample of batch) {
      const x = sample.x;
      for (let i = 0; i < MLP_H1_DIM; i++) {
        let s = this.b1[i];
        const off = i * MLP_IN_DIM;
        for (let j = 0; j < MLP_IN_DIM; j++) s += this.w1[off + j] * x[j];
        h1[i] = Math.tanh(s);
      }
      for (let i = 0; i < MLP_H2_DIM; i++) {
        let s = this.b2[i];
        const off = i * MLP_H1_DIM;
        for (let j = 0; j < MLP_H1_DIM; j++) s += this.w2[off + j] * h1[j];
        h2[i] = Math.tanh(s);
      }
      let z = this.b3;
      for (let i = 0; i < MLP_H2_DIM; i++) z += this.w3[i] * h2[i];
      const thZ = Math.tanh(z);
      const pred = this.maxResidual * thZ;

      const diff = pred - sample.y;
      const dLoss_dPred =
        Math.abs(diff) <= HUBER_DELTA
          ? diff
          : HUBER_DELTA * (diff > 0 ? 1 : -1);
      const dZ = dLoss_dPred * this.maxResidual * (1 - thZ * thZ) * invB;

      gb3 += dZ;
      for (let i = 0; i < MLP_H2_DIM; i++) {
        gw3[i] += dZ * h2[i];
        d2[i] = dZ * this.w3[i] * (1 - h2[i] * h2[i]);
      }

      d1.fill(0);
      for (let i = 0; i < MLP_H2_DIM; i++) {
        gb2[i] += d2[i];
        const off = i * MLP_H1_DIM;
        for (let j = 0; j < MLP_H1_DIM; j++) {
          gw2[off + j] += d2[i] * h1[j];
          d1[j] += d2[i] * this.w2[off + j];
        }
      }

      for (let i = 0; i < MLP_H1_DIM; i++) {
        const g1 = d1[i] * (1 - h1[i] * h1[i]);
        gb1[i] += g1;
        const off = i * MLP_IN_DIM;
        for (let j = 0; j < MLP_IN_DIM; j++) {
          gw1[off + j] += g1 * x[j];
        }
      }
    }

    this.step++;
    const b1c = 1 - Math.pow(0.9, this.step);
    const b2c = 1 - Math.pow(0.999, this.step);

    const adamArr = (
      p: Float64Array,
      g: Float64Array,
      m: Float64Array,
      v: Float64Array,
      decay: number,
    ) => {
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] + decay * p[i];
        m[i] = 0.9 * m[i] + 0.1 * gi;
        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
        const mh = m[i] / b1c;
        const vh = v[i] / b2c;
        p[i] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
      }
    };

    adamArr(this.w1, gw1, this.mw1, this.vw1, weightDecay);
    adamArr(this.b1, gb1, this.mb1, this.vb1, 0);
    adamArr(this.w2, gw2, this.mw2, this.vw2, weightDecay);
    adamArr(this.b2, gb2, this.mb2, this.vb2, 0);
    adamArr(this.w3, gw3, this.mw3, this.vw3, weightDecay);

    this.mb3 = 0.9 * this.mb3 + 0.1 * gb3;
    this.vb3 = 0.999 * this.vb3 + 0.001 * gb3 * gb3;
    this.b3 -= (lr * (this.mb3 / b1c)) / (Math.sqrt(this.vb3 / b2c) + 1e-8);
  }

  public exportData(
    trainedHands: number,
    valMseRedPct: number,
    blendWeight: number,
  ): MlpWeightsData {
    const r4 = (arr: Float64Array) => Array.from(arr, (v) => Number(v.toFixed(5)));
    return {
      version: 1,
      inDim: MLP_IN_DIM,
      h1Dim: MLP_H1_DIM,
      h2Dim: MLP_H2_DIM,
      maxResidual: this.maxResidual,
      blendWeight,
      trainedHands,
      validationMseReductionPct: Number(valMseRedPct.toFixed(2)),
      w1: r4(this.w1),
      b1: r4(this.b1),
      w2: r4(this.w2),
      b2: r4(this.b2),
      w3: r4(this.w3),
      b3: Number(this.b3.toFixed(5)),
    };
  }
}

async function main() {
  const trainHands = parseNumArg('hands', 6000);
  const valHands = parseNumArg('val-hands', 1200);
  const epochs = parseNumArg('epochs', 16);
  const batchSize = parseNumArg('batch', 512);
  const blendWeight = parseNumArg('blend', 0.55);
  const outPath = path.resolve('scripts/mlp-weights.json');

  console.log('=== Pişti AI: Tiny Residual MLP (24→32→16→1) Self-Play Eğitimi ===');
  console.log(`Eğitim eli: ${trainHands} · Doğrulama eli: ${valHands} · Epoch: ${epochs}`);

  const trainSamples = generateSelfPlaySamples(trainHands, 100001);
  const valSamples = generateSelfPlaySamples(valHands, 9000001);

  const trainer = new MlpTrainer(20261225);
  const initEval = trainer.evaluateMse(valSamples);
  console.log(
    `\nBaşlangıç Doğrulama MSE — Lineer Taban: ${initEval.baselineMse.toFixed(3)} | MLP: ${initEval.mlpMse.toFixed(3)}`,
  );

  let bestValMse = Infinity;
  let bestSnapshot: MlpWeightsData | null = null;
  const shufRng = createPrng(424242);

  for (let ep = 1; ep <= epochs; ep++) {
    // Fisher-Yates shuffle train samples
    for (let i = trainSamples.length - 1; i > 0; i--) {
      const j = Math.floor(shufRng() * (i + 1));
      const tmp = trainSamples[i];
      trainSamples[i] = trainSamples[j];
      trainSamples[j] = tmp;
    }

    // Cosine learning-rate decay (calibrated for high-variance Pişti residual targets)
    const lr = 0.0006 * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * (ep - 1)) / epochs)));
    for (let i = 0; i < trainSamples.length; i += batchSize) {
      trainer.trainBatch(trainSamples.slice(i, i + batchSize), lr, 3e-3);
    }

    const ev = trainer.evaluateMse(valSamples);
    const redPct = ((ev.baselineMse - ev.mlpMse) / ev.baselineMse) * 100;
    if (ev.mlpMse < bestValMse) {
      bestValMse = ev.mlpMse;
      bestSnapshot = trainer.exportData(trainHands, redPct, blendWeight);
    }

    if (ep % 3 === 0 || ep === 1 || ep === epochs) {
      console.log(
        `Epoch ${String(ep).padStart(2, '0')}/${epochs} | lr=${lr.toFixed(4)} | ` +
          `Val MSE=${ev.mlpMse.toFixed(3)} (Taban ${ev.baselineMse.toFixed(3)}, İyileşme: ${redPct >= 0 ? '+' : ''}${redPct.toFixed(2)}%)`,
      );
    }
  }

  if (!bestSnapshot) {
    throw new Error('MLP training produced no valid checkpoint');
  }

  fs.writeFileSync(outPath, JSON.stringify(bestSnapshot, null, 2), 'utf8');
  console.log(
    `\n✓ En iyi MLP ağırlıkları kaydedildi: ${outPath} (Val MSE iyileşmesi: +${bestSnapshot.validationMseReductionPct}%)`,
  );
  console.log('Projeye uygulamak için:\n  npm run apply:mlp-weights -- scripts/mlp-weights.json --write');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
