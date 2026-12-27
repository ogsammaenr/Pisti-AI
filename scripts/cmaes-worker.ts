import { parentPort } from 'node:worker_threads';
import { createDeck, shuffleDeck } from '../src/engine/deck';
import { applyMove, createNewMatch, startNextHandFromState } from '../src/engine/rules';
import type { Difficulty, TargetScore } from '../src/engine/types';
import { createPrng } from '../src/ai/belief';
import type { BaseEvalWeights } from '../src/ai/evaluator';
import { searchBestMove } from '../src/ai/search';

export interface OpponentSpec {
  id: string;
  difficulty: Difficulty;
  aggression: number;
  weight: number; // Relative weight in fitness score
  pairs: number; // Number of duplicate pairs (2 matches per pair: seat A + seat B)
  pimcSamples?: number;
  baseWeights?: BaseEvalWeights;
}

export interface EvalTask {
  taskId: number;
  candidateWeights: BaseEvalWeights;
  candidateDifficulty: Difficulty;
  candidatePimcSamples?: number;
  targetScore: TargetScore;
  seedBase: number;
  opponents: OpponentSpec[];
}

export interface OpponentBreakdown {
  id: string;
  matches: number;
  wins: number;
  losses: number;
  draws: number;
  winRate: number;
  avgPointDiff: number;
}

export interface EvalResult {
  taskId: number;
  fitness: number;
  overallWinRate: number;
  overallAvgPointDiff: number;
  totalMatches: number;
  breakdown: OpponentBreakdown[];
}

function playSingleMatch(params: {
  matchSeed: number;
  candidateIsHumanSeat: boolean;
  candidateDifficulty: Difficulty;
  candidatePimcSamples?: number;
  candidateWeights: BaseEvalWeights;
  opponent: OpponentSpec;
  targetScore: TargetScore;
}): { result: 'win' | 'loss' | 'draw'; pointDiff: number } {
  const {
    matchSeed,
    candidateIsHumanSeat,
    candidateDifficulty,
    candidatePimcSamples,
    candidateWeights,
    opponent,
    targetScore,
  } = params;

  let handIdx = 0;
  const nextDeck = () =>
    shuffleDeck(createDeck(), createPrng(matchSeed * 131 + handIdx++));

  let state = createNewMatch({
    config: {
      targetScore,
      jackPistiPoints: 20,
      allowInitialPilePisti: false,
    },
    startingPlayerIndex: matchSeed % 2,
    customDeck: nextDeck(),
  });

  let moveIdx = 0;
  while (state.phase !== 'match-over') {
    if (state.phase === 'hand-over') {
      state = startNextHandFromState(state, undefined, nextDeck());
      continue;
    }

    const player = state.players[state.currentPlayerIndex];
    const isCandidate = (player.id === 'human') === candidateIsHumanSeat;

    const trace = isCandidate
      ? searchBestMove(state, player.id, {
          difficulty: candidateDifficulty,
          aggression: 50,
          pimcSamples: candidatePimcSamples,
          baseWeights: candidateWeights,
          seed: matchSeed * 997 + moveIdx++,
        })
      : searchBestMove(state, player.id, {
          difficulty: opponent.difficulty,
          aggression: opponent.aggression,
          pimcSamples: opponent.pimcSamples,
          baseWeights: opponent.baseWeights,
          seed: matchSeed * 997 + moveIdx++,
        });

    state = applyMove(state, player.id, trace.chosenCard.id).state;
  }

  const candPlayer = candidateIsHumanSeat ? state.players[0] : state.players[1];
  const oppPlayer = candidateIsHumanSeat ? state.players[1] : state.players[0];
  const pointDiff = candPlayer.totalScore - oppPlayer.totalScore;

  const result: 'win' | 'loss' | 'draw' =
    state.winnerId === 'draw'
      ? 'draw'
      : state.winnerId === candPlayer.id
        ? 'win'
        : 'loss';

  return { result, pointDiff };
}

function evaluateCandidate(task: EvalTask): EvalResult {
  const breakdown: OpponentBreakdown[] = [];
  let weightedFitness = 0;
  let totalWeight = 0;
  let totalWins = 0;
  let totalDraws = 0;
  let totalMatches = 0;
  let totalDiff = 0;

  for (let o = 0; o < task.opponents.length; o++) {
    const opp = task.opponents[o];
    let wins = 0;
    let losses = 0;
    let draws = 0;
    let diffSum = 0;

    for (let p = 0; p < opp.pairs; p++) {
      const matchSeed = task.seedBase + o * 10007 + p * 37;
      for (const seat of [true, false]) {
        const res = playSingleMatch({
          matchSeed,
          candidateIsHumanSeat: seat,
          candidateDifficulty: task.candidateDifficulty,
          candidatePimcSamples: task.candidatePimcSamples,
          candidateWeights: task.candidateWeights,
          opponent: opp,
          targetScore: task.targetScore,
        });
        if (res.result === 'win') wins++;
        else if (res.result === 'loss') losses++;
        else draws++;
        diffSum += res.pointDiff;
      }
    }

    const matches = wins + losses + draws;
    const winRate = matches > 0 ? (wins + 0.5 * draws) / matches : 0.5;
    const avgPointDiff = matches > 0 ? diffSum / matches : 0;

    // Smooth fitness combining match win rate + bounded average point-diff signal
    const oppFitness = winRate + 0.16 * Math.tanh(avgPointDiff / 22);
    weightedFitness += opp.weight * oppFitness;
    totalWeight += opp.weight;

    totalWins += wins;
    totalDraws += draws;
    totalMatches += matches;
    totalDiff += diffSum;

    breakdown.push({
      id: opp.id,
      matches,
      wins,
      losses,
      draws,
      winRate,
      avgPointDiff,
    });
  }

  return {
    taskId: task.taskId,
    fitness: totalWeight > 0 ? weightedFitness / totalWeight : 0,
    overallWinRate: totalMatches > 0 ? (totalWins + 0.5 * totalDraws) / totalMatches : 0.5,
    overallAvgPointDiff: totalMatches > 0 ? totalDiff / totalMatches : 0,
    totalMatches,
    breakdown,
  };
}

if (parentPort) {
  parentPort.on('message', (task: EvalTask) => {
    const result = evaluateCandidate(task);
    parentPort!.postMessage(result);
  });
}
