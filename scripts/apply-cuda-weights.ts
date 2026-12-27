import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { Worker } from 'node:worker_threads';
import { build as esbuild } from 'esbuild';
import {
  DEFAULT_BASE_EVAL_WEIGHTS,
  type BaseEvalWeights,
} from '../src/ai/evaluator';
import type { EvalResult, EvalTask } from './cmaes-worker';

const WEIGHT_KEYS: Array<keyof BaseEvalWeights> = [
  'jackHoldBonus',
  'oppJackPenalty',
  'oppPistiPenalty',
  'ownPistiOpportunity',
  'oppSingleTakePenalty',
  'oppMultiTakePenalty',
  'ownMultiTakeBonus',
  'cardCountStep',
  'pileCardBonus',
  'lastCapturerBonus',
  'deadCardBonus',
];

function parseWeightsFromReport(filePath: string): BaseEvalWeights {
  const raw = JSON.parse(fs.readFileSync(filePath, 'utf8')) as {
    winnerWeights?: Partial<BaseEvalWeights>;
  } & Partial<BaseEvalWeights>;
  const source = raw.winnerWeights ?? raw;
  const parsed = {} as BaseEvalWeights;
  for (const key of WEIGHT_KEYS) {
    const val = Number(source[key]);
    if (!Number.isFinite(val) || val <= 0) {
      throw new Error(`Geçersiz veya eksik ağırlık anahtarı: ${key}`);
    }
    parsed[key] = Number(val.toFixed(4));
  }
  return parsed;
}

function updateEvaluatorFile(weights: BaseEvalWeights): void {
  const evalPath = path.resolve('src/ai/evaluator.ts');
  const content = fs.readFileSync(evalPath, 'utf8');
  const blockRegex =
    /export const DEFAULT_BASE_EVAL_WEIGHTS: BaseEvalWeights = \{[\s\S]*?\};/;
  if (!blockRegex.test(content)) {
    throw new Error('src/ai/evaluator.ts içinde DEFAULT_BASE_EVAL_WEIGHTS bloğu bulunamadı.');
  }
  const lines = WEIGHT_KEYS.map((k) => `  ${k}: ${weights[k]},`).join('\n');
  const replacement = `export const DEFAULT_BASE_EVAL_WEIGHTS: BaseEvalWeights = {\n${lines}\n};`;
  const updated = content.replace(blockRegex, replacement);
  fs.writeFileSync(evalPath, updated, 'utf8');
}

async function main() {
  const args = process.argv.slice(2);
  const writeFlag = args.includes('--write');
  const forceFlag = args.includes('--force');
  const pairsArg = args.find((a) => a.startsWith('--pairs='));
  const totalPairs = pairsArg ? Math.max(10, Number(pairsArg.split('=')[1])) : 80;
  const jsonArg = args.find((a) => !a.startsWith('--')) ?? 'cuda-trainer/cmaes-cuda-result.json';

  const reportPath = path.resolve(jsonArg);
  if (!fs.existsSync(reportPath)) {
    console.error(`Rapor dosyası bulunamadı: ${reportPath}`);
    process.exit(1);
  }

  const candidateWeights = parseWeightsFromReport(reportPath);
  console.log(`Yüklenen CUDA ağırlıkları (${reportPath}):`);
  console.log(JSON.stringify(candidateWeights, null, 2));

  // Verify against the actual TypeScript PIMC Alpha-Beta (hard) engine
  const tmpBundlePath = path.join(os.tmpdir(), `pisti-apply-verify-${process.pid}.mjs`);
  await esbuild({
    entryPoints: [path.resolve('scripts/cmaes-worker.ts')],
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node22',
    outfile: tmpBundlePath,
    logLevel: 'silent',
  });

  const workerCount = Math.min(4, os.cpus().length);
  const chunkSize = Math.max(4, Math.ceil(totalPairs / workerCount));
  const tasks: EvalTask[] = [];
  let assigned = 0;
  let id = 0;
  while (assigned < totalPairs) {
    const pairs = Math.min(chunkSize, totalPairs - assigned);
    tasks.push({
      taskId: id++,
      candidateWeights,
      candidateDifficulty: 'hard',
      targetScore: 101,
      seedBase: 7770001 + assigned * 97,
      opponents: [
        {
          id: 'baseline-hard',
          difficulty: 'hard',
          aggression: 50,
          weight: 1,
          pairs,
          baseWeights: DEFAULT_BASE_EVAL_WEIGHTS,
        },
      ],
    });
    assigned += pairs;
  }

  console.log(
    `\nTypeScript PIMC (Zor) motorunda ${totalPairs * 2} eşleştirilmiş 101'lik maçla doğrulanıyor...`,
  );

  try {
    const results = await Promise.all(
      tasks.map(
        (task) =>
          new Promise<EvalResult>((resolve, reject) => {
            const w = new Worker(tmpBundlePath);
            w.on('message', (res: EvalResult) => {
              w.terminate().finally(() => resolve(res));
            });
            w.on('error', (err) => {
              w.terminate().finally(() => reject(err));
            });
            w.postMessage(task);
          }),
      ),
    );

    let wins = 0;
    let losses = 0;
    let draws = 0;
    let diffSum = 0;
    for (const r of results) {
      const b = r.breakdown[0];
      wins += b.wins;
      losses += b.losses;
      draws += b.draws;
      diffSum += b.avgPointDiff * b.matches;
    }
    const total = wins + losses + draws;
    const wr = (wins + 0.5 * draws) / total;
    const avgDiff = diffSum / total;
    const p = Math.max(0.01, Math.min(0.99, wr));
    const elo = Number((-400 * Math.log10(1 / p - 1)).toFixed(1));

    console.log(
      `Sonuç (TS Hard PIMC): ${wins}G-${losses}M-${draws}B (%${(wr * 100).toFixed(1)}) | ` +
        `Ort. Fark: ${avgDiff >= 0 ? '+' : ''}${avgDiff.toFixed(2)} | Elo: ${elo >= 0 ? '+' : ''}${elo}`,
    );

    if (writeFlag) {
      if (wr > 0.5 || forceFlag) {
        updateEvaluatorFile(candidateWeights);
        console.log('✓ src/ai/evaluator.ts -> DEFAULT_BASE_EVAL_WEIGHTS güncellendi!');
      } else {
        console.log(
          '⚠ Yeni ağırlıklar TS Hard PIMC doğrulamasında %50 üzerine çıkamadı; yazılmadı. Zorlamak için --force ekleyin.',
        );
      }
    } else {
      console.log('Uygulamak için komuta --write ekleyin.');
    }
  } finally {
    fs.rmSync(tmpBundlePath, { force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
