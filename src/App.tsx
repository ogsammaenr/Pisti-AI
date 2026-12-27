import React, { useCallback, useEffect, useRef, useState } from 'react';
import { aiWorkerClient } from './ai/workerClient';
import { soundEngine } from './audio/soundEngine';
import { AiAnalysisPanel } from './components/AiAnalysisPanel';
import {
  GameTable,
  type CelebrationBanner,
  type PendingCaptureVisual,
} from './components/GameTable';
import { HandSummaryModal } from './components/HandSummaryModal';
import { HeaderBar } from './components/HeaderBar';
import { HiddenRevealToast } from './components/HiddenRevealToast';
import { SettingsModal } from './components/SettingsModal';
import { StatsModal } from './components/StatsModal';
import {
  applyMove,
  createNewMatch,
  dealNextRound,
  startNextHandFromState,
} from './engine/rules';
import type {
  AppSettings,
  CaptureType,
  Card,
  GameSpeed,
  GameState,
  MoveResult,
  PlayerId,
  SearchTrace,
  StoredStats,
} from './engine/types';
import {
  clearStats,
  loadSettings,
  loadStats,
  recordMatchResult,
  saveSettings,
} from './storage/statsStorage';

const SPEED_TIMING: Record<
  GameSpeed,
  {
    aiMinDelayMs: number;
    captureHoldMs: number;
    sweepDurationMs: number;
    dealPauseMs: number;
  }
> = {
  slow: {
    aiMinDelayMs: 950,
    captureHoldMs: 1750,
    sweepDurationMs: 600,
    dealPauseMs: 750,
  },
  normal: {
    aiMinDelayMs: 650,
    captureHoldMs: 1350,
    sweepDurationMs: 520,
    dealPauseMs: 550,
  },
  fast: {
    aiMinDelayMs: 280,
    captureHoldMs: 750,
    sweepDurationMs: 360,
    dealPauseMs: 300,
  },
};

export const App: React.FC = () => {
  const [settings, setSettings] = useState<AppSettings>(() => {
    const loaded = loadSettings();
    soundEngine.setEnabled(loaded.soundEnabled);
    return loaded;
  });

  const [stats, setStats] = useState<StoredStats>(() => loadStats());

  const [gameState, setGameState] = useState<GameState>(() =>
    createNewMatch({
      config: {
        targetScore: settings.targetScore,
        jackPistiPoints: settings.jackPistiPoints,
      },
    }),
  );

  const [analysisOpen, setAnalysisOpen] = useState(false);
  const [openCardMode, setOpenCardMode] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [statsOpen, setStatsOpen] = useState(false);

  const [aiThinking, setAiThinking] = useState(false);
  const [lastAiTrace, setLastAiTrace] = useState<SearchTrace | null>(null);
  const [hintTrace, setHintTrace] = useState<SearchTrace | null>(null);
  const [hintLoading, setHintLoading] = useState(false);

  const [lastMoveInfo, setLastMoveInfo] = useState<{
    id: number;
    playerId: PlayerId;
    card: Card;
    captureType: CaptureType;
    capturedCount: number;
  } | null>(null);

  const [celebration, setCelebration] = useState<CelebrationBanner | null>(null);
  const [pendingCapture, setPendingCapture] = useState<PendingCaptureVisual | null>(null);
  const [revealedHiddenCards, setRevealedHiddenCards] = useState<Card[] | null>(null);

  // Track cumulative match pişti counters for stats recording
  const matchPistiRef = useRef({ humanPisti: 0, humanJackPisti: 0 });
  const matchSessionRef = useRef(1);
  const eventCounterRef = useRef(1);
  const recordedMatchSessionRef = useRef<number | null>(null);
  const activeTimersRef = useRef<number[]>([]);

  const timing = SPEED_TIMING[settings.gameSpeed];

  const clearScheduledTimers = useCallback(() => {
    for (const id of activeTimersRef.current) {
      window.clearTimeout(id);
    }
    activeTimersRef.current = [];
  }, []);

  const scheduleTimer = useCallback((fn: () => void, ms: number) => {
    const id = window.setTimeout(() => {
      activeTimersRef.current = activeTimersRef.current.filter((t) => t !== id);
      fn();
    }, ms);
    activeTimersRef.current.push(id);
    return id;
  }, []);

  useEffect(() => {
    return () => clearScheduledTimers();
  }, [clearScheduledTimers]);

  const startFreshMatch = useCallback(
    (overrideSettings?: AppSettings) => {
      const s = overrideSettings ?? settings;
      matchSessionRef.current += 1;
      clearScheduledTimers();
      matchPistiRef.current = { humanPisti: 0, humanJackPisti: 0 };
      recordedMatchSessionRef.current = null;
      setAiThinking(false);
      setLastAiTrace(null);
      setHintTrace(null);
      setLastMoveInfo(null);
      setCelebration(null);
      setPendingCapture(null);
      setRevealedHiddenCards(null);

      setGameState(
        createNewMatch({
          config: {
            targetScore: s.targetScore,
            jackPistiPoints: s.jackPistiPoints,
          },
        }),
      );
      soundEngine.playDeal();
    },
    [clearScheduledTimers, settings],
  );

  const handleSettingsChange = useCallback(
    (next: AppSettings, restartRequired: boolean) => {
      setSettings(next);
      saveSettings(next);
      soundEngine.setEnabled(next.soundEnabled);
      if (restartRequired) {
        startFreshMatch(next);
      }
    },
    [startFreshMatch],
  );

  const handleToggleSound = useCallback(() => {
    setSettings((prev) => {
      const next = { ...prev, soundEnabled: !prev.soundEnabled };
      saveSettings(next);
      soundEngine.setEnabled(next.soundEnabled);
      return next;
    });
  }, []);

  const finalizeMoveCommit = useCallback(
    (result: MoveResult, playerId: PlayerId, session: number) => {
      if (matchSessionRef.current !== session) return;

      // Realistic hidden-info reveal: ONLY show initial 3 face-down cards if HUMAN captured them!
      if (result.revealedInitialHiddenCards && playerId === 'human') {
        const revealed = result.revealedInitialHiddenCards;
        setRevealedHiddenCards(revealed);
        scheduleTimer(() => {
          if (matchSessionRef.current !== session) return;
          setRevealedHiddenCards((curr) => (curr === revealed ? null : curr));
        }, 7000);
      }

      if (result.matchFinished && result.state.lastHandSummary) {
        const won = result.state.winnerId === 'human';
        soundEngine.playMatchEnd(won);

        if (recordedMatchSessionRef.current !== session) {
          recordedMatchSessionRef.current = session;
          const humanScore = result.state.players[0].totalScore;
          const aiScore = result.state.players[1].totalScore;
          const updated = recordMatchResult({
            difficulty: settings.difficulty,
            targetScore: settings.targetScore,
            humanScore,
            aiScore,
            humanPisti: matchPistiRef.current.humanPisti,
            humanJackPisti: matchPistiRef.current.humanJackPisti,
            result:
              result.state.winnerId === 'human'
                ? 'win'
                : result.state.winnerId === 'draw'
                  ? 'draw'
                  : 'loss',
            handsPlayed: result.state.handNumber,
          });
          setStats(updated);
        }
      }

      setGameState(result.state);
    },
    [scheduleTimer, settings.difficulty, settings.targetScore],
  );

  const executeMove = useCallback(
    (currentState: GameState, playerId: PlayerId, cardId: string) => {
      const session = matchSessionRef.current;
      const previousPile = [...currentState.tablePile];
      const result = applyMove(currentState, playerId, cardId, { autoDeal: false });
      const evId = eventCounterRef.current++;

      setHintTrace(null);
      setLastMoveInfo({
        id: evId,
        playerId,
        card: result.card,
        captureType: result.captureType,
        capturedCount: result.capturedCards.length,
      });

      if (playerId === 'human') {
        if (result.captureType === 'pisti') matchPistiRef.current.humanPisti += 1;
        if (result.captureType === 'jack-pisti') matchPistiRef.current.humanJackPisti += 1;
      }

      // Non-capture move: card lands on table immediately
      if (result.captureType === 'none') {
        soundEngine.playCardSnap();
        finalizeMoveCommit(result, playerId, session);
        return;
      }

      // Capture / Pişti move: 2-Stage visual sequence!
      // Stage 1: Card visibly lands on top of the pile & pauses (1.35s) so user clearly sees what was played.
      if (result.captureType === 'pisti' || result.captureType === 'jack-pisti') {
        soundEngine.playPisti(result.captureType === 'jack-pisti');
        setCelebration({
          id: evId,
          type: result.captureType,
          byPlayer: playerId,
          points: result.pistiBonus,
        });
        scheduleTimer(() => {
          if (matchSessionRef.current !== session) return;
          setCelebration((curr) => (curr?.id === evId ? null : curr));
        }, timing.captureHoldMs + timing.sweepDurationMs + 250);
      } else {
        soundEngine.playCardSnap();
      }

      setPendingCapture({
        id: evId,
        stage: 'landed',
        playerId,
        playedCard: result.card,
        previousPile,
        captureType: result.captureType,
        capturedCount: result.capturedCards.length,
        pistiBonus: result.pistiBonus,
      });

      // Stage 2: After hold pause, slide/sweep the entire stack smoothly toward the capturing player's side pile
      scheduleTimer(() => {
        if (matchSessionRef.current !== session) return;
        soundEngine.playCapture();
        setPendingCapture((curr) =>
          curr && curr.id === evId ? { ...curr, stage: 'sweeping' } : curr,
        );

        // Stage 3: Commit state cleanly once the sweep reaches the side stack
        scheduleTimer(() => {
          if (matchSessionRef.current !== session) return;
          setPendingCapture((curr) => (curr && curr.id === evId ? null : curr));
          finalizeMoveCommit(result, playerId, session);
        }, timing.sweepDurationMs);
      }, timing.captureHoldMs);
    },
    [finalizeMoveCommit, scheduleTimer, timing.captureHoldMs, timing.sweepDurationMs],
  );

  const canHumanPlay =
    !pendingCapture &&
    gameState.phase === 'playing' &&
    gameState.currentPlayerIndex === 0 &&
    !aiThinking;

  const handleHumanPlayCard = useCallback(
    (cardId: string) => {
      if (!canHumanPlay) return;
      executeMove(gameState, 'human', cardId);
    },
    [canHumanPlay, executeMove, gameState],
  );

  // Keyboard shortcuts 1-4 for playing human cards
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!canHumanPlay || settingsOpen || statsOpen) return;
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;

      const idx = ['1', '2', '3', '4'].indexOf(e.key);
      if (idx !== -1) {
        const card = gameState.players[0].hand[idx];
        if (card) {
          e.preventDefault();
          handleHumanPlayCard(card.id);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canHumanPlay, gameState.players, handleHumanPlayCard, settingsOpen, statsOpen]);

  // Automatic deal pause when hands become empty and deck has cards
  useEffect(() => {
    if (gameState.phase !== 'awaiting-deal' || pendingCapture) return;
    const session = matchSessionRef.current;
    const timer = window.setTimeout(() => {
      if (matchSessionRef.current !== session) return;
      soundEngine.playDeal();
      setGameState((prev) => (prev.phase === 'awaiting-deal' ? dealNextRound(prev) : prev));
    }, timing.dealPauseMs);
    return () => window.clearTimeout(timer);
  }, [gameState.phase, pendingCapture, timing.dealPauseMs]);

  // AI Turn Loop via Web Worker
  useEffect(() => {
    if (
      pendingCapture ||
      gameState.phase !== 'playing' ||
      gameState.currentPlayerIndex !== 1
    ) {
      return;
    }

    const session = matchSessionRef.current;
    let cancelled = false;
    setAiThinking(true);
    const startTs = performance.now();

    aiWorkerClient
      .requestAiMove(
        gameState,
        'ai',
        settings.difficulty,
        settings.aggression,
        settings.aiEngine,
      )
      .then((trace) => {
        if (cancelled || matchSessionRef.current !== session) return;
        const elapsed = performance.now() - startTs;
        const waitMs = Math.max(0, timing.aiMinDelayMs - elapsed);

        window.setTimeout(() => {
          if (cancelled || matchSessionRef.current !== session) return;
          setAiThinking(false);
          setLastAiTrace(trace);
          executeMove(gameState, 'ai', trace.chosenCard.id);
        }, waitMs);
      })
      .catch(() => {
        if (cancelled || matchSessionRef.current !== session) return;
        setAiThinking(false);
        const fallback = gameState.players[1].hand[0];
        if (fallback) {
          executeMove(gameState, 'ai', fallback.id);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    gameState,
    pendingCapture,
    settings.difficulty,
    settings.aggression,
    settings.aiEngine,
    timing.aiMinDelayMs,
    executeMove,
  ]);

  const handleRequestHint = useCallback(() => {
    if (!canHumanPlay || hintLoading) return;
    const session = matchSessionRef.current;
    setHintLoading(true);
    aiWorkerClient
      .requestPlayerHint(gameState, 'human')
      .then((trace) => {
        if (matchSessionRef.current !== session) return;
        setHintLoading(false);
        setHintTrace(trace);
        soundEngine.playHint();
      })
      .catch(() => {
        setHintLoading(false);
      });
  }, [canHumanPlay, gameState, hintLoading]);

  const handleNextHand = useCallback(() => {
    clearScheduledTimers();
    setPendingCapture(null);
    setHintTrace(null);
    setLastMoveInfo(null);
    setRevealedHiddenCards(null);
    soundEngine.playDeal();
    setGameState((prev) => startNextHandFromState(prev));
  }, [clearScheduledTimers]);

  const handleClearStats = useCallback(() => {
    setStats(clearStats());
  }, []);

  return (
    <div className={`app-shell ${analysisOpen ? 'is-analysis-open' : ''}`}>
      <HeaderBar
        state={gameState}
        difficulty={settings.difficulty}
        aiEngine={settings.aiEngine}
        aggression={settings.aggression}
        soundEnabled={settings.soundEnabled}
        analysisOpen={analysisOpen}
        canHint={canHumanPlay}
        hintLoading={hintLoading}
        onToggleSound={handleToggleSound}
        onToggleAnalysis={() => setAnalysisOpen((v) => !v)}
        onRequestHint={handleRequestHint}
        onOpenStats={() => setStatsOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
        onNewGame={() => startFreshMatch()}
      />

      <main className="main-stage">
        <div className="table-viewport">
          <GameTable
            state={gameState}
            difficulty={settings.difficulty}
            tableTheme={settings.tableTheme}
            cardBack={settings.cardBack}
            canHumanPlay={canHumanPlay}
            aiThinking={aiThinking}
            openCardMode={openCardMode}
            hintTrace={hintTrace}
            lastMoveInfo={lastMoveInfo}
            celebration={celebration}
            pendingCapture={pendingCapture}
            onPlayCard={handleHumanPlayCard}
            onDismissHint={() => setHintTrace(null)}
          />

          {revealedHiddenCards && (
            <HiddenRevealToast
              cards={revealedHiddenCards}
              cardBack={settings.cardBack}
              onDismiss={() => setRevealedHiddenCards(null)}
            />
          )}
        </div>

        <AiAnalysisPanel
          isOpen={analysisOpen}
          trace={lastAiTrace}
          openCardMode={openCardMode}
          onToggleOpenCardMode={() => setOpenCardMode((v) => !v)}
          onClose={() => setAnalysisOpen(false)}
        />
      </main>

      {(gameState.phase === 'hand-over' || gameState.phase === 'match-over') &&
        gameState.lastHandSummary && (
          <HandSummaryModal
            summary={gameState.lastHandSummary}
            targetScore={gameState.config.targetScore}
            onNextHand={handleNextHand}
            onNewMatch={() => startFreshMatch()}
          />
        )}

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          onChange={handleSettingsChange}
          onClose={() => setSettingsOpen(false)}
        />
      )}

      {statsOpen && (
        <StatsModal
          stats={stats}
          onClearStats={handleClearStats}
          onClose={() => setStatsOpen(false)}
        />
      )}
    </div>
  );
};
