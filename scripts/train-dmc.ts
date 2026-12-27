import fs from 'node:fs';
import path from 'node:path';
import { createDeck, getCardPoints, getCardsPoints, shuffleDeck } from '../src/engine/deck';
import { applyMove, createNewMatch } from '../src/engine/rules';
import type { GameState, PlayerId } from '../src/engine/types';
import { buildBeliefState, createPrng } from '../src/ai/belief';
import {
  DMC_H1_DIM,
  DMC_H2_DIM,
  DMC_IN_DIM,
  extractDmcActionFeatures,
} from '../src/ai/dmc';
import type { DmcWeightsData } from '../src/ai/dmcWeightsData';
import { computeMatchWinProbability } from '../src/ai/evaluator';
import { buildAdaptiveOpponentModel } from '../src/ai/opponentModel';
import { searchBestMove } from '../src/ai/search';

interface DmcSample {
  x: Float32Array;
  y: number; // Expected remaining hand point swing Q(s, a)
}

function parseNumArg(name: string, fallback: number): number {
  const prefix = `--${name}=`;
  const found = process.argv.find((a) => a.startsWith(prefix));
  if (!found) return fallback;
  const n = Number(found.slice(prefix.length));
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

function getKnownHandPts(state: GameState, targetId: PlayerId, viewerId: PlayerId): number {
  const p = state.players[0].id === targetId ? state.players[0] : state.players[1];
  const pistiPts =
    p.normalPistiCount * 10 + p.jackPistiCount * state.config.jackPistiPoints;
  if (targetId === viewerId) return getCardsPoints(p.captured) + pistiPts;
  if (
    state.initialPileCaptured &&
    state.initialPileCapturerId === targetId &&
    viewerId !== targetId
  ) {
    const hiddenIds = new Set(state.initialHiddenCards.map((c) => c.id));
    let pts = 0;
    for (const c of p.captured) {
      if (!hiddenIds.has(c.id)) pts += getCardPoints(c);
    }
    return pts + 0.75 + pistiPts;
  }
  return getCardsPoints(p.captured) + pistiPts;
}

/**
 * Generate rich state-action (s, a, Q) transitions from ε-greedy self-play hands.
 * Combines:
 * 1) Real full-hand Monte-Carlo returns `G_mc = finalHandDiff - curHandDiff` for played moves
 * 2) Counterfactual teacher action values across ALL sibling cards in hand so the Q-network
 *    learns crisp relative action rankings (Pişti vs non-Pişti, dead card vs risky card, Jack timing).
 */
function generateDmcDataset(numHands: number, seedBase: number, epsilon: number): DmcSample[] {
  const samples: DmcSample[] = [];
  const t0 = performance.now();

  for (let h = 0; h < numHands; h++) {
    const seed = seedBase + h * 137;
    const rng = createPrng(seed + 19);
    const deck = shuffleDeck(createDeck(), createPrng(seed));

    let state = createNewMatch({
      config: { targetScore: 0, jackPistiPoints: 20, allowInitialPilePisti: false },
      startingPlayerIndex: h % 2,
      customDeck: deck,
    });

    // Track played transitions to blend with exact end-of-hand Monte-Carlo return G_mc!
    const playedRecs: Array<{
      playerIdx: 0 | 1;
      curDiff: number;
      teacherQ: number;
      x: Float32Array;
    }> = [];

    let mv = 0;
    while (state.phase === 'playing') {
      const actorIdx = state.currentPlayerIndex as 0 | 1;
      const actor = state.players[actorIdx];
      const opp = state.players[1 - actorIdx];

      // Run fast 4-ply Bayesian Expectiminimax teacher (raw point scale, useMatchEquity=false)
      const teacher = searchBestMove(state, actor.id, {
        difficulty: 'intermediate',
        engineMode: 'tree-search',
        aggression: 50,
        useBayesianBelief: true,
        useMatchEquity: false,
        useMlpValue: true,
        seed: seed * 37 + mv++,
      });

      const belief = buildBeliefState(state, actor.id, 'full');
      const oppModel = buildAdaptiveOpponentModel(state, opp.id, true);
      const myKnown = getKnownHandPts(state, actor.id, actor.id);
      const oppKnown = getKnownHandPts(state, opp.id, actor.id);
      const curDiff = myKnown - oppKnown;
      const curWinProb = computeMatchWinProbability({
        myScore: actor.totalScore + myKnown,
        oppScore: opp.totalScore + oppKnown,
        targetScore: state.config.targetScore,
        remainingDeckCards: state.deck.length,
        remainingHandPlays: actor.hand.length + opp.hand.length,
        isExactHandEnd: false,
      });

      const scoreByCardId = new Map(teacher.candidates.map((c) => [c.card.id, c.score]));

      // Choose ε-greedy move so dataset covers both optimal plays and risky/suboptimal branches
      let chosenCard = teacher.chosenCard;
      if (actor.hand.length > 1 && rng() < epsilon) {
        chosenCard = actor.hand[Math.floor(rng() * actor.hand.length)];
      }

      // Record ALL legal cards at this state when hand.length >= 2 (high information density!)
      if (actor.hand.length >= 2) {
        for (const card of actor.hand) {
          const x = new Float32Array(DMC_IN_DIM);
          extractDmcActionFeatures({
            state,
            perspectiveId: actor.id,
            card,
            belief,
            myKnownHandPts: myKnown,
            oppKnownHandPts: oppKnown,
            currentWinProb: curWinProb,
            oppJackEagerness: oppModel.active ? oppModel.summary.jackEagerness : 0,
            useCounting: true,
            useBayesian: true,
            out: x,
          });
          // Teacher returns expected total hand diff after playing `card`; subtract `curDiff` for remaining swing!
          const teacherTotal = scoreByCardId.get(card.id) ?? curDiff;
          const teacherRemQ = Math.max(-24, Math.min(24, teacherTotal - curDiff));

          if (card.id === chosenCard.id) {
            playedRecs.push({
              playerIdx: actorIdx,
              curDiff,
              teacherQ: teacherRemQ,
              x,
            });
          } else {
            samples.push({ x, y: teacherRemQ });
          }
        }
      }

      state = applyMove(state, actor.id, chosenCard.id).state;
    }

    // Backfill exact full-hand Monte-Carlo outcome G_mc for all played moves!
    const finalDiff0 = state.players[0].totalScore - state.players[1].totalScore;
    for (const rec of playedRecs) {
      const finalMyDiff = rec.playerIdx === 0 ? finalDiff0 : -finalDiff0;
      const gMc = Math.max(-26, Math.min(26, finalMyDiff - rec.curDiff));
      // Blend real full-hand Monte-Carlo return (45%) + variance-reduced teacher target (55%)
      const target = 0.45 * gMc + 0.55 * rec.teacherQ;
      samples.push({ x: rec.x, y: target });
    }

    if ((h + 1) % 400 === 0 || h + 1 === numHands) {
      const sec = ((performance.now() - t0) / 1000).toFixed(1);
      console.log(
        `  DMC Veri: ${h + 1}/${numHands} el (${samples.length.toLocaleString('tr-TR')} (s,a) örneği, ${sec}s)`,
      );
    }
  }
  return samples;
}

class DmcTrainer {
  public w1 = new Float64Array(DMC_H1_DIM * DMC_IN_DIM);
  public b1 = new Float64Array(DMC_H1_DIM);
  public w2 = new Float64Array(DMC_H2_DIM * DMC_H1_DIM);
  public b2 = new Float64Array(DMC_H2_DIM);
  public w3 = new Float64Array(DMC_H2_DIM);
  public b3 = 0;
  public readonly maxQ = 28.0;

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
    const x1 = Math.sqrt(2 / (DMC_IN_DIM + DMC_H1_DIM));
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * x1;
    const x2 = Math.sqrt(2 / (DMC_H1_DIM + DMC_H2_DIM));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * x2;
    const x3 = Math.sqrt(2 / (DMC_H2_DIM + 1)) * 0.25;
    for (let i = 0; i < this.w3.length; i++) this.w3[i] = (rng() * 2 - 1) * x3;
  }

  public predict(x: Float32Array): number {
    const h1 = new Float64Array(DMC_H1_DIM);
    for (let i = 0; i < DMC_H1_DIM; i++) {
      let s = this.b1[i];
      const off = i * DMC_IN_DIM;
      for (let j = 0; j < DMC_IN_DIM; j++) s += this.w1[off + j] * x[j];
      h1[i] = Math.tanh(s);
    }
    const h2 = new Float64Array(DMC_H2_DIM);
    for (let i = 0; i < DMC_H2_DIM; i++) {
      let s = this.b2[i];
      const off = i * DMC_H1_DIM;
      for (let j = 0; j < DMC_H1_DIM; j++) s += this.w2[off + j] * h1[j];
      h2[i] = Math.tanh(s);
    }
    let z = this.b3;
    for (let i = 0; i < DMC_H2_DIM; i++) z += this.w3[i] * h2[i];
    return this.maxQ * Math.tanh(z);
  }

  public evalRmse(data: DmcSample[]): number {
    let mse = 0;
    for (const s of data) {
      const e = this.predict(s.x) - s.y;
      mse += e * e;
    }
    return Math.sqrt(mse / Math.max(1, data.length));
  }

  public trainBatch(batch: DmcSample[], lr: number, wd: number): void {
    const gw1 = new Float64Array(this.w1.length);
    const gb1 = new Float64Array(this.b1.length);
    const gw2 = new Float64Array(this.w2.length);
    const gb2 = new Float64Array(this.b2.length);
    const gw3 = new Float64Array(this.w3.length);
    let gb3 = 0;

    const h1 = new Float64Array(DMC_H1_DIM);
    const h2 = new Float64Array(DMC_H2_DIM);
    const d2 = new Float64Array(DMC_H2_DIM);
    const d1 = new Float64Array(DMC_H1_DIM);
    const invB = 1 / batch.length;
    const HUBER = 6.0;

    for (const sample of batch) {
      const x = sample.x;
      for (let i = 0; i < DMC_H1_DIM; i++) {
        let s = this.b1[i];
        const off = i * DMC_IN_DIM;
        for (let j = 0; j < DMC_IN_DIM; j++) s += this.w1[off + j] * x[j];
        h1[i] = Math.tanh(s);
      }
      for (let i = 0; i < DMC_H2_DIM; i++) {
        let s = this.b2[i];
        const off = i * DMC_H1_DIM;
        for (let j = 0; j < DMC_H1_DIM; j++) s += this.w2[off + j] * h1[j];
        h2[i] = Math.tanh(s);
      }
      let z = this.b3;
      for (let i = 0; i < DMC_H2_DIM; i++) z += this.w3[i] * h2[i];
      const thZ = Math.tanh(z);
      const pred = this.maxQ * thZ;

      const diff = pred - sample.y;
      const dL = Math.abs(diff) <= HUBER ? diff : diff > 0 ? HUBER : -HUBER;
      const dZ = dL * this.maxQ * (1 - thZ * thZ) * invB;

      gb3 += dZ;
      for (let i = 0; i < DMC_H2_DIM; i++) {
        gw3[i] += dZ * h2[i];
        d2[i] = dZ * this.w3[i] * (1 - h2[i] * h2[i]);
      }

      d1.fill(0);
      for (let i = 0; i < DMC_H2_DIM; i++) {
        gb2[i] += d2[i];
        const off = i * DMC_H1_DIM;
        for (let j = 0; j < DMC_H1_DIM; j++) {
          gw2[off + j] += d2[i] * h1[j];
          d1[j] += d2[i] * this.w2[off + j];
        }
      }

      for (let i = 0; i < DMC_H1_DIM; i++) {
        const g1 = d1[i] * (1 - h1[i] * h1[i]);
        gb1[i] += g1;
        const off = i * DMC_IN_DIM;
        for (let j = 0; j < DMC_IN_DIM; j++) {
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
        p[i] -= (lr * (m[i] / b1c)) / (Math.sqrt(v[i] / b2c) + 1e-8);
      }
    };

    adamArr(this.w1, gw1, this.mw1, this.vw1, wd);
    adamArr(this.b1, gb1, this.mb1, this.vb1, 0);
    adamArr(this.w2, gw2, this.mw2, this.vw2, wd);
    adamArr(this.b2, gb2, this.mb2, this.vb2, 0);
    adamArr(this.w3, gw3, this.mw3, this.vw3, wd);
    this.mb3 = 0.9 * this.mb3 + 0.1 * gb3;
    this.vb3 = 0.999 * this.vb3 + 0.001 * gb3 * gb3;
    this.b3 -= (lr * (this.mb3 / b1c)) / (Math.sqrt(this.vb3 / b2c) + 1e-8);
  }

  public exportData(hands: number, transitions: number, valRmse: number): DmcWeightsData {
    const r5 = (arr: Float64Array) => Array.from(arr, (v) => Number(v.toFixed(5)));
    return {
      version: 1,
      inDim: DMC_IN_DIM,
      h1Dim: DMC_H1_DIM,
      h2Dim: DMC_H2_DIM,
      maxQ: this.maxQ,
      trainedHands: hands,
      trainedTransitions: transitions,
      validationRmse: Number(valRmse.toFixed(4)),
      w1: r5(this.w1),
      b1: r5(this.b1),
      w2: r5(this.w2),
      b2: r5(this.b2),
      w3: r5(this.w3),
      b3: Number(this.b3.toFixed(5)),
    };
  }
}

async function main() {
  const trainHands = parseNumArg('hands', 1600);
  const valHands = parseNumArg('val-hands', 300);
  const epochs = parseNumArg('epochs', 16);
  const batchSize = parseNumArg('batch', 512);
  const outPath = path.resolve('scripts/dmc-weights.json');

  console.log('=== Pişti AI: DouZero-Style DMC Q(s, a) Ağı (40→64→32→1) Eğitimi ===');
  console.log(`Eğitim eli: ${trainHands} · Doğrulama eli: ${valHands} · Epoch: ${epochs}`);

  const trainSamples = generateDmcDataset(trainHands, 300001, 0.22);
  const valSamples = generateDmcDataset(valHands, 8000001, 0.15);

  const trainer = new DmcTrainer(20261226);
  const initRmse = trainer.evalRmse(valSamples);
  console.log(`\nBaşlangıç Doğrulama RMSE: ${initRmse.toFixed(3)}`);

  let bestRmse = Infinity;
  let bestData: DmcWeightsData | null = null;
  const shufRng = createPrng(991122);

  for (let ep = 1; ep <= epochs; ep++) {
    for (let i = trainSamples.length - 1; i > 0; i--) {
      const j = Math.floor(shufRng() * (i + 1));
      const tmp = trainSamples[i];
      trainSamples[i] = trainSamples[j];
      trainSamples[j] = tmp;
    }

    const lr = 0.0014 * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * (ep - 1)) / epochs)));
    for (let i = 0; i < trainSamples.length; i += batchSize) {
      trainer.trainBatch(trainSamples.slice(i, i + batchSize), lr, 1e-4);
    }

    const valRmse = trainer.evalRmse(valSamples);
    if (valRmse < bestRmse) {
      bestRmse = valRmse;
      bestData = trainer.exportData(trainHands, trainSamples.length, valRmse);
    }
    if (ep === 1 || ep % 3 === 0 || ep === epochs) {
      console.log(
        `Epoch ${String(ep).padStart(2, '0')}/${epochs} | lr=${lr.toFixed(4)} | Val RMSE=${valRmse.toFixed(3)} (En iyi: ${bestRmse.toFixed(3)})`,
      );
    }
  }

  if (!bestData) throw new Error('DMC training produced no weights');
  fs.writeFileSync(outPath, JSON.stringify(bestData, null, 2), 'utf8');
  console.log(`\n✓ DMC ağırlıkları kaydedildi: ${outPath} (Val RMSE: ${bestRmse.toFixed(3)})`);
  console.log('Projeye uygulamak için:\n  npm run apply:dmc-weights -- scripts/dmc-weights.json --write');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
