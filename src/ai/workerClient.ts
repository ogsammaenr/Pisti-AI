import type {
  AiEngineMode,
  Difficulty,
  GameState,
  PlayerId,
  SearchTrace,
} from '../engine/types';
import { computePlayerHint, searchBestMove } from './search';
import type { WorkerRequest, WorkerResponse } from './ai.worker';

interface PendingRequest {
  resolve: (trace: SearchTrace) => void;
  reject: (err: Error) => void;
}

class AiWorkerClient {
  private worker: Worker | null = null;
  private nextRequestId = 1;
  private pending = new Map<number, PendingRequest>();

  private ensureWorker(): Worker | null {
    if (typeof Worker === 'undefined') return null;
    if (!this.worker) {
      try {
        this.worker = new Worker(new URL('./ai.worker.ts', import.meta.url), {
          type: 'module',
        });
        this.worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
          const msg = event.data;
          const entry = this.pending.get(msg.requestId);
          if (!entry) return;
          this.pending.delete(msg.requestId);
          if (msg.type === 'result') {
            entry.resolve(msg.trace);
          } else {
            entry.reject(new Error(msg.message));
          }
        };
        this.worker.onerror = () => {
          // Reject any pending requests and recreate next time
          for (const [, entry] of this.pending) {
            entry.reject(new Error('AI worker error'));
          }
          this.pending.clear();
          this.worker?.terminate();
          this.worker = null;
        };
      } catch {
        return null;
      }
    }
    return this.worker;
  }

  public requestAiMove(
    state: GameState,
    playerId: PlayerId,
    difficulty: Difficulty,
    aggression = 50,
    engineMode: AiEngineMode = 'tree-search',
  ): Promise<SearchTrace> {
    const worker = this.ensureWorker();
    if (!worker) {
      return Promise.resolve(
        searchBestMove(state, playerId, { difficulty, aggression, engineMode }),
      );
    }

    const requestId = this.nextRequestId++;
    return new Promise<SearchTrace>((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject });
      const payload: WorkerRequest = {
        type: 'ai-move',
        requestId,
        state,
        playerId,
        difficulty,
        aggression,
        engineMode,
      };
      worker.postMessage(payload);
    });
  }

  public requestPlayerHint(
    state: GameState,
    playerId: PlayerId = 'human',
  ): Promise<SearchTrace> {
    const worker = this.ensureWorker();
    if (!worker) {
      return Promise.resolve(computePlayerHint(state, playerId));
    }

    const requestId = this.nextRequestId++;
    return new Promise<SearchTrace>((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject });
      const payload: WorkerRequest = {
        type: 'player-hint',
        requestId,
        state,
        playerId,
      };
      worker.postMessage(payload);
    });
  }
}

export const aiWorkerClient = new AiWorkerClient();
