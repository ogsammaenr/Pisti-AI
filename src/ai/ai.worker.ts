import { computePlayerHint, searchBestMove } from './search';
import type {
  AiEngineMode,
  Difficulty,
  GameState,
  PlayerId,
  SearchTrace,
} from '../engine/types';

export type WorkerRequest =
  | {
      type: 'ai-move';
      requestId: number;
      state: GameState;
      playerId: PlayerId;
      difficulty: Difficulty;
      aggression: number;
      engineMode: AiEngineMode;
    }
  | {
      type: 'player-hint';
      requestId: number;
      state: GameState;
      playerId: PlayerId;
    };

export type WorkerResponse =
  | {
      type: 'result';
      requestId: number;
      trace: SearchTrace;
    }
  | {
      type: 'error';
      requestId: number;
      message: string;
    };

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    const trace =
      req.type === 'ai-move'
        ? searchBestMove(req.state, req.playerId, {
            difficulty: req.difficulty,
            aggression: req.aggression,
            engineMode: req.engineMode,
          })
        : computePlayerHint(req.state, req.playerId);

    const response: WorkerResponse = {
      type: 'result',
      requestId: req.requestId,
      trace,
    };
    self.postMessage(response);
  } catch (err) {
    const response: WorkerResponse = {
      type: 'error',
      requestId: req.requestId,
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(response);
  }
};
