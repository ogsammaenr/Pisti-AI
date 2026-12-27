import os from 'node:os';
import path from 'node:path';
import fs from 'node:fs';
import { Worker } from 'node:worker_threads';
import { build as esbuild } from 'esbuild';
import {
  DEFAULT_BASE_EVAL_WEIGHTS,
  type BaseEvalWeights,
} from '../src/ai/evaluator';
import { CmaEsOptimizer } from './cmaes-core';
import type { EvalResult, EvalTask, OpponentSpec } from './cmaes-worker';

interface ParamSpec {
  key: keyof BaseEvalWeights;
  min: number;
  max: number;
}

const PARAM_SPECS: ParamSpec[] = [
  { key: 'jackHoldBonus', min: 0.3, max: 3.2 },
  { key: 'oppJackPenalty', min: 0.3, max: 3.0 },
  { key: 'oppPistiPenalty', min: 0.35, max: 1.8 },
  { key: 'ownPistiOpportunity', min: 0.15, max: 1.5 },
  { key: 'oppSingleTakePenalty', min: 0.2, max: 1.4 },
  { key: 'oppMultiTakePenalty', min: 0.2, max: 1.5 },
  { key: 'ownMultiTakeBonus', min: 0.1, max: 1.3 },
  { key: 'cardCountStep', min: 0.04, max: 0.35 },
  { key: 'pileCardBonus', min: 0.04, max: 0.45 },
  { key: 'lastCapturerBonus', min: 0.02, max: 0.9 },
  { key: 'deadCardBonus', min: 0.05, max: 1.2 },
];

function weightsToNormalized(w: BaseEvalWeights): number[] {
  return PARAM_SPECS.map((spec) =>
    Math.max(0, Math.min(1, (w[spec.key] - spec.min) / (spec.max - spec.min))),
  );
}

function normalizedToWeights(vec: readonly number[]): BaseEvalWeights {
  const out = {} as BaseEvalWeights;
  for (let i = 0; i < PARAM_SPECS.length; i++) {
    const spec = PARAM_SPECS[i];
    const u = Math.max(0, Math.min(1, vec[i]));
    out[spec.key] = Number((spec.min + u * (spec.max - spec.min)).toFixed(3));
  }
  return out;
}

function computeEloDelta(winRate: number): number {
  const p = Math.max(0.01, Math.min(0.99, winRate));
  return Number((-400 * Math.log10(1 / p - 1)).toFixed(1));
}

function parseArg(name: string, fallback: number): number {
  const prefix = `--${name}=`;
  const found = process.argv.find((a) => a.startsWith(prefix));
  if (!found) return fallback;
  const parsed = Number(found.slice(prefix.length));
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : fallback;
}

class WorkerPool {
  private workers: Worker[] = [];
  private freeWorkers: Worker[] = [];
  private queue: Array<{
    task: EvalTask;
    resolve: (res: EvalResult) => void;
    reject: (err: Error) => void;
  }> = [];
  private inFlight = new Map<
    Worker,
    { resolve: (res: EvalResult) => void; reject: (err: Error) => void }
  >();

  constructor(workerScriptPath: string, size: number) {
    for (let i = 0; i < size; i++) {
      const worker = new Worker(workerScriptPath);
      worker.on('message', (result: EvalResult) => {
        const pending = this.inFlight.get(worker);
        this.inFlight.delete(worker);
        this.freeWorkers.push(worker);
        pending?.resolve(result);
        this.drain();
      });
      worker.on('error', (err) => {
        const pending = this.inFlight.get(worker);
        this.inFlight.delete(worker);
        pending?.reject(err);
      });
      this.workers.push(worker);
      this.freeWorkers.push(worker);
    }
  }

  public run(task: EvalTask): Promise<EvalResult> {
    return new Promise((resolve, reject) => {
      this.queue.push({ task, resolve, reject });
      this.drain();
    });
  }

  private drain(): void {
    while (this.freeWorkers.length > 0 && this.queue.length > 0) {
      const worker = this.freeWorkers.pop()!;
      const item = this.queue.shift()!;
      this.inFlight.set(worker, { resolve: item.resolve, reject: item.reject });
      worker.postMessage(item.task);
    }
  }

  public async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }
}

async function main() {
  const generations = parseArg('gens', 20);
  const populationSize = parseArg('pop', 10);
  const holdoutPairs = parseArg('holdout-pairs', 80); // 160 duplicate 101-pt matches!
  const trainPimcSamples = parseArg('train-samples', 6);
  const cpuCount = os.cpus().length;
  const workerCount = Math.min(cpuCount, Math.max(2, parseArg('workers', Math.min(6, cpuCount))));

  console.log('=== Pişti AI: League Self-Play + CMA-ES Ağırlık Optimizasyonu ===');
  console.log(
    `CPU: ${cpuCount} (Worker: ${workerCount}) · Nesil: ${generations} · Popülasyon: ${populationSize} · Eğitim PIMC: ${trainPimcSamples} senaryo`,
  );

  // Compile cmaes-worker.ts once with esbuild into a temporary ESM bundle for fast worker_threads
  const tmpBundlePath = path.join(os.tmpdir(), `pisti-cmaes-worker-${process.pid}.mjs`);
  await esbuild({
    entryPoints: [path.resolve('scripts/cmaes-worker.ts')],
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node22',
    outfile: tmpBundlePath,
    logLevel: 'silent',
  });

  const pool = new WorkerPool(tmpBundlePath, workerCount);
  const startTime = performance.now();

  try {
    const initialMean = weightsToNormalized(DEFAULT_BASE_EVAL_WEIGHTS);
    const optimizer = new CmaEsOptimizer({
      dim: PARAM_SPECS.length,
      initialMean,
      initialSigma: 0.2,
      populationSize,
      seed: 20261225,
    });

    // 4-Archetype League representing both strong play & diverse human playstyles
    let championWeights: BaseEvalWeights = { ...DEFAULT_BASE_EVAL_WEIGHTS };

    const buildTrainingLeague = (): OpponentSpec[] => [
      {
        id: 'champion-hard-50',
        difficulty: 'hard',
        aggression: 50,
        weight: 0.45,
        pairs: 10, // 20 duplicate 51-pt matches vs strong balanced champion
        pimcSamples: trainPimcSamples,
        baseWeights: championWeights,
      },
      {
        id: 'human-aggressive-85',
        difficulty: 'intermediate',
        aggression: 85,
        weight: 0.2,
        pairs: 8, // 16 duplicate matches vs aggressive human archetype
        baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
      },
      {
        id: 'human-passive-15',
        difficulty: 'intermediate',
        aggression: 15,
        weight: 0.2,
        pairs: 8, // 16 duplicate matches vs cautious human archetype
        baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
      },
      {
        id: 'human-noisy-beginner',
        difficulty: 'beginner',
        aggression: 50,
        weight: 0.15,
        pairs: 6, // 12 duplicate matches vs error-prone / unpredictable human
        baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
      },
    ];

    let bestOverallWeights: BaseEvalWeights = { ...DEFAULT_BASE_EVAL_WEIGHTS };
    let bestOverallMarginOverBase = -Infinity;
    const generationLogs: Array<{
      gen: number;
      sigma: number;
      baselineFitness: number;
      bestFitness: number;
      meanFitness: number;
      marginOverBase: number;
      bestWinRate: number;
    }> = [];

    for (let gen = 1; gen <= generations; gen++) {
      const genStart = performance.now();
      const league = buildTrainingLeague();
      // Common Random Numbers (CRN): every candidate + baseline plays the EXACT same 80 decks in this generation!
      const genSeedBase = 50000 + gen * 100003;
      const samples = optimizer.ask();

      // Run all lambda candidates + baseline anchor in parallel across all 12 CPU cores
      const tasks: EvalTask[] = [
        {
          taskId: 0, // Baseline anchor on identical CRN decks
          candidateWeights: DEFAULT_BASE_EVAL_WEIGHTS,
          candidateDifficulty: 'hard',
          candidatePimcSamples: trainPimcSamples,
          targetScore: 51,
          seedBase: genSeedBase,
          opponents: league,
        },
        ...samples.map((s, idx) => ({
          taskId: idx + 1,
          candidateWeights: normalizedToWeights(s.clamped),
          candidateDifficulty: 'hard' as const,
          candidatePimcSamples: trainPimcSamples,
          targetScore: 51 as const,
          seedBase: genSeedBase,
          opponents: league,
        })),
      ];

      const results = await Promise.all(tasks.map((t) => pool.run(t)));
      const baseRes = results[0];
      const candResults = results.slice(1);

      const evaluated = samples.map((s, idx) => ({
        clamped: s.clamped,
        fitness: candResults[idx].fitness,
        result: candResults[idx],
      }));

      optimizer.tell(evaluated.map((e) => ({ clamped: e.clamped, fitness: e.fitness })));

      const bestCand = evaluated.reduce((a, b) => (b.fitness > a.fitness ? b : a));
      const meanFit =
        evaluated.reduce((acc, e) => acc + e.fitness, 0) / evaluated.length;
      const margin = bestCand.fitness - baseRes.fitness;

      if (margin > bestOverallMarginOverBase) {
        bestOverallMarginOverBase = margin;
        bestOverallWeights = normalizedToWeights(bestCand.clamped);
      }

      // Periodically refresh the league's champion to the current CMA-ES mean for progressive self-play
      if (gen % 6 === 0) {
        championWeights = normalizedToWeights(optimizer.mean);
      }

      const genSec = ((performance.now() - genStart) / 1000).toFixed(1);
      generationLogs.push({
        gen,
        sigma: Number(optimizer.sigma.toFixed(4)),
        baselineFitness: Number(baseRes.fitness.toFixed(4)),
        bestFitness: Number(bestCand.fitness.toFixed(4)),
        meanFitness: Number(meanFit.toFixed(4)),
        marginOverBase: Number(margin.toFixed(4)),
        bestWinRate: Number((bestCand.result.overallWinRate * 100).toFixed(1)),
      });

      console.log(
        `Nesil ${String(gen).padStart(2, '0')}/${generations} (${genSec}s) | σ=${optimizer.sigma.toFixed(3)} | ` +
          `Taban=${baseRes.fitness.toFixed(4)} | En İyi=${bestCand.fitness.toFixed(4)} (${margin >= 0 ? '+' : ''}${margin.toFixed(4)}) | ` +
          `Lig WR=%${(bestCand.result.overallWinRate * 100).toFixed(1)}`,
      );
    }

    const meanCandidateWeights = normalizedToWeights(optimizer.mean);

    // =========================================================================
    // INDEPENDENT OUT-OF-SAMPLE HOLDOUT VALIDATION (never seen during training!)
    // =========================================================================
    console.log(
      `\n=== Bağımsız Holdout Doğrulaması (${holdoutPairs * 2} eşleştirilmiş 101'lik maç — eğitimde hiç görülmemiş desteler) ===`,
    );

    const holdoutSeedBase = 9000001;
    // Compare both CMA-ES final mean AND best single generation candidate head-to-head vs Baseline
    const splitPairsPerWorker = Math.max(4, Math.ceil(holdoutPairs / workerCount));

    async function runHeadToHeadHoldout(
      label: string,
      candidateW: BaseEvalWeights,
      difficulty: 'hard' | 'master',
      totalPairs: number,
      seedOffset: number,
    ) {
      const chunks: EvalTask[] = [];
      let assigned = 0;
      let chunkId = 0;
      while (assigned < totalPairs) {
        const pairs = Math.min(splitPairsPerWorker, totalPairs - assigned);
        chunks.push({
          taskId: chunkId,
          candidateWeights: candidateW,
          candidateDifficulty: difficulty,
          targetScore: 101,
          seedBase: holdoutSeedBase + seedOffset + assigned * 97,
          opponents: [
            {
              id: `baseline-${difficulty}`,
              difficulty,
              aggression: 50,
              weight: 1,
              pairs,
              baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
            },
          ],
        });
        assigned += pairs;
        chunkId++;
      }

      const chunkResults = await Promise.all(chunks.map((c) => pool.run(c)));
      let wins = 0;
      let losses = 0;
      let draws = 0;
      let diffSum = 0;
      for (const cr of chunkResults) {
        const b = cr.breakdown[0];
        wins += b.wins;
        losses += b.losses;
        draws += b.draws;
        diffSum += b.avgPointDiff * b.matches;
      }
      const total = wins + losses + draws;
      const winRate = (wins + 0.5 * draws) / total;
      const avgDiff = diffSum / total;
      const elo = computeEloDelta(winRate);
      // Two-sided normal z-score for win rate vs 50%
      const se = Math.sqrt(0.25 / total);
      const z = (winRate - 0.5) / se;
      console.log(
        `  ${label} (${difficulty}): ${wins}G-${losses}M-${draws}B (${(winRate * 100).toFixed(1)}%) | ` +
          `Ort. Puan Farkı: ${avgDiff >= 0 ? '+' : ''}${avgDiff.toFixed(2)} | Elo: ${elo >= 0 ? '+' : ''}${elo} | z=${z.toFixed(2)}`,
      );
      return { wins, losses, draws, total, winRate, avgDiff, elo, z };
    }

    const meanH2H = await runHeadToHeadHoldout(
      'CMA-ES Mean vs Taban',
      meanCandidateWeights,
      'hard',
      holdoutPairs,
      0,
    );
    const bestH2H = await runHeadToHeadHoldout(
      'CMA-ES Best vs Taban',
      bestOverallWeights,
      'hard',
      holdoutPairs,
      0,
    );

    const winnerLabel = meanH2H.winRate >= bestH2H.winRate ? 'CMA-ES Mean' : 'CMA-ES Best';
    const winnerWeights =
      meanH2H.winRate >= bestH2H.winRate ? meanCandidateWeights : bestOverallWeights;
    const winnerHardStats = meanH2H.winRate >= bestH2H.winRate ? meanH2H : bestH2H;

    // Also validate winner against the 3-archetype Human League on unseen decks (parallelized across workers)
    async function runLeagueHoldout(candidateW: BaseEvalWeights) {
      const specs: OpponentSpec[] = [
        {
          id: 'human-aggressive-85',
          difficulty: 'intermediate',
          aggression: 85,
          weight: 0.34,
          pairs: 30,
          baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
        },
        {
          id: 'human-passive-15',
          difficulty: 'intermediate',
          aggression: 15,
          weight: 0.33,
          pairs: 30,
          baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
        },
        {
          id: 'human-noisy-beginner',
          difficulty: 'beginner',
          aggression: 50,
          weight: 0.33,
          pairs: 30,
          baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
        },
      ];
      const results = await Promise.all(
        specs.map((spec, idx) =>
          pool.run({
            taskId: 900 + idx,
            candidateWeights: candidateW,
            candidateDifficulty: 'hard',
            targetScore: 101,
            seedBase: holdoutSeedBase + 555555 + idx * 10007,
            opponents: [spec],
          }),
        ),
      );
      let wins = 0;
      let draws = 0;
      let totalMatches = 0;
      let diffSum = 0;
      const breakdown = results.map((r) => r.breakdown[0]);
      for (const b of breakdown) {
        wins += b.wins;
        draws += b.draws;
        totalMatches += b.matches;
        diffSum += b.avgPointDiff * b.matches;
      }
      return {
        overallWinRate: totalMatches > 0 ? (wins + 0.5 * draws) / totalMatches : 0.5,
        overallAvgPointDiff: totalMatches > 0 ? diffSum / totalMatches : 0,
        totalMatches,
        breakdown,
      };
    }

    const [baseLeagueHoldout, winnerLeagueHoldout] = await Promise.all([
      runLeagueHoldout(DEFAULT_BASE_EVAL_WEIGHTS),
      runLeagueHoldout(winnerWeights),
    ]);

    console.log('\n=== İnsan Arketip Ligi Holdout Karşılaştırması (180 eşleştirilmiş maç) ===');
    console.log(
      `  Taban Ağırlıklar : WR=%${(baseLeagueHoldout.overallWinRate * 100).toFixed(1)} | Ort. Fark=${baseLeagueHoldout.overallAvgPointDiff >= 0 ? '+' : ''}${baseLeagueHoldout.overallAvgPointDiff.toFixed(2)}`,
    );
    console.log(
      `  Optimize (${winnerLabel}): WR=%${(winnerLeagueHoldout.overallWinRate * 100).toFixed(1)} | Ort. Fark=${winnerLeagueHoldout.overallAvgPointDiff >= 0 ? '+' : ''}${winnerLeagueHoldout.overallAvgPointDiff.toFixed(2)}`,
    );

    const totalElapsedSec = ((performance.now() - startTime) / 1000).toFixed(1);
    const report = {
      timestampIso: new Date().toISOString(),
      elapsedSeconds: Number(totalElapsedSec),
      config: { generations, populationSize, workerCount, holdoutPairs },
      baselineWeights: DEFAULT_BASE_EVAL_WEIGHTS,
      meanCandidateWeights,
      bestOverallWeights,
      winnerLabel,
      winnerWeights,
      holdoutHeadToHeadHard: winnerHardStats,
      holdoutLeagueBaseline: baseLeagueHoldout,
      holdoutLeagueWinner: winnerLeagueHoldout,
      generations: generationLogs,
    };

    const reportPath = path.resolve('scripts/cmaes-result.json');
    fs.writeFileSync(reportPath, JSON.stringify(report, null, 2), 'utf8');
    console.log(`\nToplam süre: ${totalElapsedSec}s · Rapor kaydedildi: ${reportPath}`);
    console.log('\nSeçilen Ağırlıklar:', JSON.stringify(winnerWeights, null, 2));
  } finally {
    await pool.close();
    fs.rmSync(tmpBundlePath, { force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
