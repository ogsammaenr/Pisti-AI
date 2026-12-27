/**
 * Pure TypeScript Hansen CMA-ES (Covariance Matrix Adaptation Evolution Strategy)
 * with exact Jacobi symmetric eigendecomposition for moderate dimensions (n <= 30).
 */

export interface CmaEsConfig {
  dim: number;
  initialMean: number[]; // Normalized in [0, 1]^dim
  initialSigma: number;
  populationSize?: number;
  seed?: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Symmetric matrix eigendecomposition via classical Jacobi rotations.
 * Returns eigenvalues `D` (sqrt of eigenvalues clamped >= 1e-12) and eigenvector matrix `B` (columns = eigenvectors).
 */
function jacobiEigenSymmetric(matrix: number[][]): { eigenvalues: number[]; B: number[][] } {
  const n = matrix.length;
  const A = matrix.map((row) => [...row]);
  const B: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );

  const maxIter = 80 * n * n;
  for (let iter = 0; iter < maxIter; iter++) {
    // Find largest off-diagonal element
    let p = 0;
    let q = 1;
    let maxVal = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = Math.abs(A[i][j]);
        if (v > maxVal) {
          maxVal = v;
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-12) break;

    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t =
      tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0;
    A[q][p] = 0;

    for (let k = 0; k < n; k++) {
      if (k === p || k === q) continue;
      const akp = A[k][p];
      const akq = A[k][q];
      A[k][p] = c * akp - s * akq;
      A[p][k] = A[k][p];
      A[k][q] = s * akp + c * akq;
      A[q][k] = A[k][q];
    }

    for (let k = 0; k < n; k++) {
      const bkp = B[k][p];
      const bkq = B[k][q];
      B[k][p] = c * bkp - s * bkq;
      B[k][q] = s * bkp + c * bkq;
    }
  }

  const eigenvalues = Array.from({ length: n }, (_, i) => Math.max(1e-12, A[i][i]));
  return { eigenvalues, B };
}

export class CmaEsOptimizer {
  public readonly dim: number;
  public readonly lambda: number;
  public readonly mu: number;
  public mean: number[];
  public sigma: number;
  public generation = 0;

  private readonly weights: number[];
  private readonly muEff: number;
  private readonly cc: number;
  private readonly cs: number;
  private readonly c1: number;
  private readonly cmu: number;
  private readonly damps: number;
  private readonly chiN: number;

  private pc: number[];
  private ps: number[];
  private C: number[][];
  private B: number[][];
  private D: number[]; // sqrt(eigenvalues)
  private invSqrtC: number[][];
  private rng: () => number;

  constructor(config: CmaEsConfig) {
    const n = config.dim;
    this.dim = n;
    this.mean = [...config.initialMean];
    this.sigma = config.initialSigma;
    this.rng = mulberry32(config.seed ?? 20261225);

    this.lambda = config.populationSize ?? Math.max(8, 4 + Math.floor(3 * Math.log(n)));
    this.mu = Math.floor(this.lambda / 2);

    // Log-linear recombination weights
    const rawW = Array.from(
      { length: this.mu },
      (_, i) => Math.log(this.mu + 0.5) - Math.log(i + 1),
    );
    const sumW = rawW.reduce((a, b) => a + b, 0);
    this.weights = rawW.map((w) => w / sumW);
    const sumW2 = this.weights.reduce((a, b) => a + b * b, 0);
    this.muEff = 1 / sumW2;

    // Strategy parameters (Hansen 2016)
    this.cc = (4 + this.muEff / n) / (n + 4 + (2 * this.muEff) / n);
    this.cs = (this.muEff + 2) / (n + this.muEff + 5);
    this.c1 = 2 / ((n + 1.3) * (n + 1.3) + this.muEff);
    this.cmu = Math.min(
      1 - this.c1,
      (2 * (this.muEff - 2 + 1 / this.muEff)) /
        ((n + 2) * (n + 2) + this.muEff),
    );
    this.damps =
      1 +
      2 * Math.max(0, Math.sqrt((this.muEff - 1) / (n + 1)) - 1) +
      this.cs;
    this.chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

    this.pc = new Array<number>(n).fill(0);
    this.ps = new Array<number>(n).fill(0);
    this.C = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
    );
    this.B = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
    );
    this.D = new Array<number>(n).fill(1);
    this.invSqrtC = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
    );
  }

  private randn(): number {
    // Box-Muller transform
    const u1 = Math.max(1e-12, this.rng());
    const u2 = this.rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  /**
   * Sample `lambda` candidate points clamped gently into [0, 1]^dim.
   */
  public ask(): Array<{ raw: number[]; clamped: number[] }> {
    const n = this.dim;
    const samples: Array<{ raw: number[]; clamped: number[] }> = [];

    for (let k = 0; k < this.lambda; k++) {
      const z = Array.from({ length: n }, () => this.randn());
      const xRaw = new Array<number>(n).fill(0);
      const xClamped = new Array<number>(n).fill(0);
      for (let i = 0; i < n; i++) {
        let sum = 0;
        for (let j = 0; j < n; j++) {
          sum += this.B[i][j] * this.D[j] * z[j];
        }
        const val = this.mean[i] + this.sigma * sum;
        xRaw[i] = val;
        xClamped[i] = Math.max(0, Math.min(1, val));
      }
      samples.push({ raw: xRaw, clamped: xClamped });
    }
    return samples;
  }

  /**
   * Update CMA-ES distribution given candidates sorted or unsorted with their fitness (HIGHER is better).
   */
  public tell(evaluated: Array<{ clamped: number[]; fitness: number }>): void {
    const n = this.dim;
    this.generation++;

    // Sort descending (we MAXIMIZE fitness)
    const sorted = [...evaluated].sort((a, b) => b.fitness - a.fitness);
    const oldMean = [...this.mean];

    // New weighted mean
    const newMean = new Array<number>(n).fill(0);
    for (let k = 0; k < this.mu; k++) {
      const w = this.weights[k];
      for (let i = 0; i < n; i++) {
        newMean[i] += w * sorted[k].clamped[i];
      }
    }
    this.mean = newMean.map((v) => Math.max(0, Math.min(1, v)));

    // Step y_w = (mean - oldMean) / sigma
    const yw = this.mean.map((v, i) => (v - oldMean[i]) / Math.max(1e-12, this.sigma));

    // Evolution path for sigma: ps
    const invSqrtCYw = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) {
        s += this.invSqrtC[i][j] * yw[j];
      }
      invSqrtCYw[i] = s;
    }
    const csCoeff = Math.sqrt(this.cs * (2 - this.cs) * this.muEff);
    for (let i = 0; i < n; i++) {
      this.ps[i] = (1 - this.cs) * this.ps[i] + csCoeff * invSqrtCYw[i];
    }

    const psNorm = Math.sqrt(this.ps.reduce((acc, v) => acc + v * v, 0));
    const hsig =
      psNorm / Math.sqrt(1 - Math.pow(1 - this.cs, 2 * this.generation)) <
      (1.4 + 2 / (n + 1)) * this.chiN
        ? 1
        : 0;

    // Evolution path for C: pc
    const ccCoeff = hsig * Math.sqrt(this.cc * (2 - this.cc) * this.muEff);
    for (let i = 0; i < n; i++) {
      this.pc[i] = (1 - this.cc) * this.pc[i] + ccCoeff * yw[i];
    }

    // Adapt covariance matrix C
    const c1a = this.c1 * (1 - (1 - hsig * hsig) * this.cc * (2 - this.cc));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let rankMu = 0;
        for (let k = 0; k < this.mu; k++) {
          const yi = (sorted[k].clamped[i] - oldMean[i]) / Math.max(1e-12, this.sigma);
          const yj = (sorted[k].clamped[j] - oldMean[j]) / Math.max(1e-12, this.sigma);
          rankMu += this.weights[k] * yi * yj;
        }
        const val =
          (1 - c1a - this.cmu) * this.C[i][j] +
          this.c1 * this.pc[i] * this.pc[j] +
          this.cmu * rankMu;
        this.C[i][j] = val;
        this.C[j][i] = val;
      }
    }

    // Adapt step-size sigma (clamped so it never explodes or collapses to 0 prematurely)
    const expArg = Math.max(-1, Math.min(1, (this.cs / this.damps) * (psNorm / this.chiN - 1)));
    this.sigma = Math.max(0.015, Math.min(0.45, this.sigma * Math.exp(expArg)));

    // Eigendecomposition of C -> update B, D, invSqrtC
    const { eigenvalues, B } = jacobiEigenSymmetric(this.C);
    this.B = B;
    this.D = eigenvalues.map((ev) => Math.sqrt(Math.max(1e-12, ev)));

    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) {
          sum += (this.B[i][k] * this.B[j][k]) / this.D[k];
        }
        this.invSqrtC[i][j] = sum;
        this.invSqrtC[j][i] = sum;
      }
    }
  }
}
