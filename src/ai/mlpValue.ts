/**
 * Tiny Residual MLP Value Network (24 -> 32 -> 16 -> 1) for Pişti
 *
 * Predicts the nonlinear residual remaining-hand point swing missed by the linear
 * heuristic evaluator (e.g. 27-card majority cliffs × remaining deals, Jack × pile-size
 * × deal-phase interactions, unseen ♦10/♣2 survival, last-capturer endgame traps).
 *
 * Pure zero-allocation Float32Array forward pass (~0.004 ms per evaluation in V8).
 */

import { getCardPoints, getCardsPoints } from '../engine/deck';
import type { Rank } from '../engine/types';
import type { SimState } from './evaluator';
import { TRAINED_MLP_WEIGHTS, type MlpWeightsData } from './mlpWeightsData';

export const MLP_IN_DIM = 24;
export const MLP_H1_DIM = 32;
export const MLP_H2_DIM = 16;

// Reusable scratch buffers to keep leaf evaluation 100% allocation-free inside search loops
const scratchIn = new Float32Array(MLP_IN_DIM);
const scratchH1 = new Float32Array(MLP_H1_DIM);
const scratchH2 = new Float32Array(MLP_H2_DIM);

export interface CompiledMlpModel {
  blendWeight: number;
  maxResidual: number;
  trainedHands: number;
  validationMseReductionPct: number;
  w1: Float32Array;
  b1: Float32Array;
  w2: Float32Array;
  b2: Float32Array;
  w3: Float32Array;
  b3: number;
}

export function compileMlpModel(data: MlpWeightsData): CompiledMlpModel {
  return {
    blendWeight: data.blendWeight,
    maxResidual: data.maxResidual,
    trainedHands: data.trainedHands,
    validationMseReductionPct: data.validationMseReductionPct,
    w1: new Float32Array(data.w1),
    b1: new Float32Array(data.b1),
    w2: new Float32Array(data.w2),
    b2: new Float32Array(data.b2),
    w3: new Float32Array(data.w3),
    b3: data.b3,
  };
}

export const DEFAULT_MLP_MODEL: CompiledMlpModel = compileMlpModel(TRAINED_MLP_WEIGHTS);

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Extract the exact 24 normalized legal features from `sim` into `out` (length >= 24).
 * Identical feature definition is shared with `scripts/train-mlp.ts` and `native-trainer/pisti_mlp_train.cpp`.
 */
export function extractMlpFeatures(
  sim: SimState,
  useCardCounting: boolean,
  matchProb: number,
  jackProb: number,
  out: Float32Array = scratchIn,
): Float32Array {
  const pileLen = sim.pile.length;
  const pilePts = pileLen > 0 ? getCardsPoints(sim.pile) + (sim.pileIsInitial ? 0.75 : 0) : 0;

  let myJacks = 0;
  let myDead = 0;
  let myNonJackPts = 0;
  let hasPair = 0;

  const hLen = sim.myHand.length;
  for (let i = 0; i < hLen; i++) {
    const c = sim.myHand[i];
    if (c.rank === 'J') {
      myJacks++;
    } else {
      if (useCardCounting && (sim.unseenByRank[c.rank] ?? 0) === 0) {
        myDead++;
      }
      myNonJackPts += getCardPoints(c);
      if (hasPair === 0) {
        for (let j = i + 1; j < hLen; j++) {
          if (sim.myHand[j].rank === c.rank) {
            hasPair = 1;
            break;
          }
        }
      }
    }
  }

  const unseen = sim.unseenByRank;
  const uJ = useCardCounting ? (unseen['J' as Rank] ?? 0) / 4 : 0.5;
  const uA = useCardCounting ? (unseen['A' as Rank] ?? 0) / 4 : 0.5;
  const u10 = useCardCounting ? (unseen['10' as Rank] ?? 0) / 4 : 0.5;
  const u2 = useCardCounting ? (unseen['2' as Rank] ?? 0) / 4 : 0.5;

  out[0] = clamp(sim.remainingDeckCards / 40, 0, 1);
  out[1] = hLen / 4;
  out[2] = sim.oppHand.length / 4;
  out[3] = clamp((sim.myCapturedCount - sim.oppCapturedCount) / 26, -1, 1);
  out[4] = clamp((27 - sim.myCapturedCount) / 27, 0, 1);
  out[5] = clamp((27 - sim.oppCapturedCount) / 27, 0, 1);
  out[6] = sim.myCapturedCount >= 27 ? 1 : 0;
  out[7] = sim.oppCapturedCount >= 27 ? 1 : 0;
  out[8] = sim.lastCapturer === 0 ? 1 : sim.lastCapturer === 1 ? -1 : 0;
  out[9] = Math.min(1, pileLen / 10);
  out[10] = pileLen === 1 ? 1 : 0;
  out[11] = Math.min(1, pilePts / 8);
  out[12] = sim.pileIsInitial ? 1 : 0;
  out[13] = sim.turn === 1 ? 1 : -1;
  out[14] = clamp(matchProb, 0, 1);
  out[15] = clamp(jackProb, 0, 1);
  out[16] = clamp(uJ, 0, 1);
  out[17] = clamp(uA, 0, 1);
  out[18] = clamp(u10, 0, 1);
  out[19] = clamp(u2, 0, 1);
  out[20] = Math.min(1, myJacks / 2);
  out[21] = myDead / 4;
  out[22] = Math.min(1, myNonJackPts / 5);
  out[23] = hasPair;

  return out;
}

/**
 * Forward pass of the 24 -> 32 -> 16 -> 1 tanh MLP returning bounded residual point correction.
 */
export function forwardMlp(
  features: Float32Array,
  model: CompiledMlpModel = DEFAULT_MLP_MODEL,
): number {
  if (model.blendWeight <= 0) return 0;

  const { w1, b1, w2, b2, w3, b3 } = model;

  // Hidden Layer 1: 24 -> 32 (tanh)
  for (let i = 0; i < MLP_H1_DIM; i++) {
    const rowOffset = i * MLP_IN_DIM;
    let sum = b1[i];
    for (let j = 0; j < MLP_IN_DIM; j++) {
      sum += w1[rowOffset + j] * features[j];
    }
    scratchH1[i] = Math.tanh(sum);
  }

  // Hidden Layer 2: 32 -> 16 (tanh)
  for (let i = 0; i < MLP_H2_DIM; i++) {
    const rowOffset = i * MLP_H1_DIM;
    let sum = b2[i];
    for (let j = 0; j < MLP_H1_DIM; j++) {
      sum += w2[rowOffset + j] * scratchH1[j];
    }
    scratchH2[i] = Math.tanh(sum);
  }

  // Output Layer: 16 -> 1 (bounded residual via maxResidual * tanh)
  let out = b3;
  for (let i = 0; i < MLP_H2_DIM; i++) {
    out += w3[i] * scratchH2[i];
  }
  return model.blendWeight * model.maxResidual * Math.tanh(out);
}

/**
 * Convenience helper called inside `evaluateSimState`: extracts features & evaluates residual.
 */
export function evaluateMlpResidual(
  sim: SimState,
  useCardCounting: boolean,
  matchProb: number,
  jackProb: number,
  model: CompiledMlpModel = DEFAULT_MLP_MODEL,
): number {
  if (model.blendWeight <= 0) return 0;
  extractMlpFeatures(sim, useCardCounting, matchProb, jackProb, scratchIn);
  return forwardMlp(scratchIn, model);
}
