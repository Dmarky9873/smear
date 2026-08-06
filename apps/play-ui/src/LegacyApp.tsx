import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type ReactNode,
  type TouchEvent,
} from "react";

import {
  createApiClient,
  loadOrCreateSessionId,
  sortCardsHighToLow,
  useSmearGame,
  type LegalAction,
  type LobbyState,
  type LobbyStateEvent,
  type ReadyBot,
} from "@smear/web-core";

import { BrandLogo, PageHeader, SiteFooter } from "./components/chrome";
import {
  GameTableSurface,
  createGameTableViewModel,
} from "./components/game";
import { TableSetupPreview } from "./components/setup";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";
const DEFAULT_TEAMS_INPUT = "You, North\nEast, West";
const DEFAULT_TEAM_SELECTIONS = [
  [0, 1],
  [2, 3],
];
const MOBILE_TABLE_QUERY = "(max-width: 1080px)";
const LOBBY_TOKEN_STORAGE_PREFIX = "smear-lobby-player-token:";

type AppView =
  | "home"
  | "play"
  | "learn"
  | "learn/practice"
  | "learn/tutorial"
  | "donate";
type PlayMode = "menu" | "bots" | "host" | "join" | "lobby";

function viewFromHash(hash: string): AppView {
  const route = hash.split("?")[0];

  if (route === "#play") {
    return "play";
  }
  if (route === "#learn") {
    return "learn";
  }
  if (route === "#learn/practice") {
    return "learn/practice";
  }
  if (route === "#learn/tutorial") {
    return "learn/tutorial";
  }
  if (route === "#donate") {
    return "donate";
  }
  return "home";
}

function setHashView(view: AppView) {
  const nextHash = view === "home" ? "" : `#${view}`;
  if (window.location.hash === nextHash) {
    return;
  }
  window.location.hash = nextHash;
}

function getMobileTableMode(): boolean {
  if (typeof window === "undefined") {
    return false;
  }

  return window.matchMedia(MOBILE_TABLE_QUERY).matches;
}

function useMobileTableMode(): boolean {
  const [isMobileTable, setIsMobileTable] = useState(getMobileTableMode);

  useEffect(() => {
    const mediaQuery = window.matchMedia(MOBILE_TABLE_QUERY);
    const updateMobileTableMode = () => {
      setIsMobileTable(mediaQuery.matches);
    };

    updateMobileTableMode();
    mediaQuery.addEventListener("change", updateMobileTableMode);
    window.addEventListener("resize", updateMobileTableMode);

    return () => {
      mediaQuery.removeEventListener("change", updateMobileTableMode);
      window.removeEventListener("resize", updateMobileTableMode);
    };
  }, []);

  return isMobileTable;
}



function getRoundBanner(phase: string, currentTurnName: string): string {
  if (phase === "auction") {
    return `Bid: ${currentTurnName}`;
  }

  if (phase === "play") {
    return `Turn: ${currentTurnName}`;
  }

  if (phase === "match_complete") {
    return "Match over";
  }

  return "Round over";
}

function getTurnName(state: LobbyState["game_state"]): string {
  if (!state) {
    return "-";
  }
  if (state.phase === "auction") {
    return state.auction.current_bidder_name;
  }
  if (state.phase === "play") {
    return state.round.current_player_name;
  }
  if (state.phase === "match_complete") {
    return "Match over";
  }
  return "Round over";
}

function normalizeLobbyCode(value: string): string {
  return value.trim().toUpperCase();
}

function getLobbyTokenStorageKey(lobbyCode: string): string {
  return `${LOBBY_TOKEN_STORAGE_PREFIX}${normalizeLobbyCode(lobbyCode)}`;
}

function loadLobbyPlayerToken(lobbyCode: string): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  return window.localStorage.getItem(getLobbyTokenStorageKey(lobbyCode));
}

function saveLobbyPlayerToken(lobbyCode: string, playerToken: string) {
  if (typeof window === "undefined") {
    return;
  }
  window.localStorage.setItem(getLobbyTokenStorageKey(lobbyCode), playerToken);
}

function getBidActions(actions: LegalAction[]) {
  return actions.filter(
    (action): action is Extract<LegalAction, { type: "bid" }> =>
      action.type === "bid",
  );
}

function getPlayCardActions(actions: LegalAction[]) {
  return actions.filter(
    (action): action is Extract<LegalAction, { type: "play_card" }> =>
      action.type === "play_card",
  );
}

function getPlayerDisplayName(playerNames: string[], index: number): string {
  return playerNames[index]?.trim() || `Player ${index + 1}`;
}

function buildTeamsInputFromSelections(
  teamSelections: number[][],
  playerNames: string[],
  numPlayers: number,
): string {
  return teamSelections
    .map((team) =>
      team
        .filter((playerIndex) => playerIndex >= 0 && playerIndex < numPlayers)
        .map((playerIndex) => getPlayerDisplayName(playerNames, playerIndex))
        .join(", "),
    )
    .filter(Boolean)
    .join("\n");
}

type PageNavigationProps = {
  onNavigateHome: () => void;
  onNavigatePlay: () => void;
  onNavigateLearn: () => void;
  onNavigateDonate: () => void;
};

function PlayBotsPage({
  onNavigateHome,
  onNavigateLearn,
  onNavigateDonate,
}: PageNavigationProps) {
  const [sessionId] = useState(() =>
    loadOrCreateSessionId("smear-play-session-id"),
  );
  const [showHelp, setShowHelp] = useState(false);
  const [teamsEnabled, setTeamsEnabled] = useState(true);
  const [teamSelections, setTeamSelections] = useState<number[][]>(
    DEFAULT_TEAM_SELECTIONS,
  );
  const [setupSidebarOpen, setSetupSidebarOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const isMobileTable = useMobileTableMode();
  const gameAreaRef = useRef<HTMLElement | null>(null);
  const setupDrawerPanelRef = useRef<HTMLDivElement | null>(null);
  const setupDrawerTriggerRef = useRef<HTMLButtonElement | null>(null);
  const setupDrawerTouchStart = useRef<{ x: number; y: number } | null>(null);

  const {
    availableBots,
    awaitingNextTrick,
    bidActions,
    botProgress,
    botThinkingName,
    canPassAuction,
    currentTurnName,
    error,
    handleAdvanceToNextTrick,
    handleBidPlay,
    handleNewGamePlay,
    handleNextRoundPlay,
    handlePassAuctionPlay,
    handlePlayPlay,
    handlePlayerBotChange,
    handlePlayerNameChange,
    isLoading,
    numPlayers,
    playActions,
    playerBots,
    playerNames,
    revealedTrick,
    score,
    setNumPlayers,
    setTeamsInput,
    state,
    turnPlayer,
  } = useSmearGame({
    apiBaseUrl: API_BASE_URL,
    botAutomationEnabled: true,
    initialBotActionDelayMs: 700,
    initialNumPlayers: 4,
    initialPlayerBots: [null, "greedy", "greedy", "greedy"],
    initialPlayerNames: ["You", "North", "East", "West"],
    initialTeamsInput: DEFAULT_TEAMS_INPUT,
    sessionId,
  });

  const isHumanTurn = Boolean(turnPlayer && !turnPlayer.bot_id);
  const orderedTurnCards = turnPlayer
    ? sortCardsHighToLow(turnPlayer.cards)
    : [];
  const playerOptions = useMemo(
    () =>
      Array.from({ length: numPlayers }, (_, index) => ({
        index,
        name: getPlayerDisplayName(playerNames, index),
      })),
    [numPlayers, playerNames],
  );
  const assignedPlayerIndexes = useMemo(
    () => new Set(teamSelections.flat()),
    [teamSelections],
  );
  const unassignedPlayers = playerOptions.filter(
    (player) => !assignedPlayerIndexes.has(player.index),
  );
  const teamsAreComplete = !teamsEnabled || unassignedPlayers.length === 0;
  const canUseFullscreenControl = typeof document !== "undefined";
  const useMobileGameLayout = Boolean(state && isMobileTable);
  const isRoundTerminal = Boolean(state?.round.is_terminal);
  const isMatchComplete = Boolean(state?.match.is_complete);
  const wasMobileLayout = useRef(useMobileGameLayout);
  const isSetupDrawerOpen = setupSidebarOpen && useMobileGameLayout;
  const gameTableModel = state
    ? createGameTableViewModel({
        state,
        score,
        viewerName: state.round.players[0]?.name ?? "You",
        status: awaitingNextTrick
          ? "Next trick ready"
          : (botThinkingName ?? getRoundBanner(state.phase, currentTurnName)),
        bidAmounts: bidActions.map((action) => action.amount),
        canPass: canPassAuction,
        playableCardCodes: playActions.map((action) => action.card_code),
        handOwnerName:
          turnPlayer && !turnPlayer.bot_id ? turnPlayer.name : null,
        handCards: orderedTurnCards,
        handIsActive:
          isHumanTurn && !awaitingNextTrick && !isLoading,
        handDisabledReason: awaitingNextTrick
          ? "Continue to the next trick before playing another card."
          : botThinkingName
            ? `${botThinkingName} is choosing a move.`
            : "Wait for a human turn.",
        canAdvanceTrick: awaitingNextTrick,
        revealedTrick,
        botProgress,
        botThinkingName,
        isBusy: isLoading,
      })
    : null;

  useEffect(() => {
    setTeamSelections((current) => {
      const next = current.map((team) =>
        team.filter((playerIndex) => playerIndex < numPlayers),
      );

      return next.length > 0 ? next : [[]];
    });
  }, [numPlayers]);

  useEffect(() => {
    setTeamsInput(
      teamsEnabled
        ? buildTeamsInputFromSelections(teamSelections, playerNames, numPlayers)
        : "",
    );
  }, [numPlayers, playerNames, setTeamsInput, teamSelections, teamsEnabled]);

  useEffect(() => {
    function handleFullscreenChange() {
      setIsFullscreen(document.fullscreenElement === gameAreaRef.current);
    }

    document.addEventListener("fullscreenchange", handleFullscreenChange);
    return () => {
      document.removeEventListener("fullscreenchange", handleFullscreenChange);
    };
  }, []);

  useEffect(() => {
    function handleFullscreenEscape(event: KeyboardEvent) {
      if (
        event.key === "Escape" &&
        isFullscreen &&
        document.fullscreenElement !== gameAreaRef.current
      ) {
        setIsFullscreen(false);
      }
    }

    document.addEventListener("keydown", handleFullscreenEscape);
    return () => {
      document.removeEventListener("keydown", handleFullscreenEscape);
    };
  }, [isFullscreen]);

  useEffect(() => {
    if (wasMobileLayout.current && !useMobileGameLayout) {
      setSetupSidebarOpen(false);
    }

    wasMobileLayout.current = useMobileGameLayout;
  }, [useMobileGameLayout]);

  useEffect(() => {
    if (!isSetupDrawerOpen) {
      return;
    }

    const panel = setupDrawerPanelRef.current;
    const previousFocus = document.activeElement;
    const selector =
      'button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
    const getFocusableElements = () =>
      panel ? Array.from(panel.querySelectorAll<HTMLElement>(selector)) : [];

    getFocusableElements()[0]?.focus();

    function handleDrawerKeyboard(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        setSetupSidebarOpen(false);
        return;
      }

      if (event.key !== "Tab") {
        return;
      }

      const focusable = getFocusableElements();
      if (focusable.length === 0) {
        event.preventDefault();
        return;
      }

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }

    document.addEventListener("keydown", handleDrawerKeyboard);
    return () => {
      document.removeEventListener("keydown", handleDrawerKeyboard);
      if (previousFocus instanceof HTMLElement) {
        previousFocus.focus();
      } else {
        setupDrawerTriggerRef.current?.focus();
      }
    };
  }, [isSetupDrawerOpen]);

  useEffect(() => {
    document.body.classList.toggle("mobile-game-locked", useMobileGameLayout);

    return () => {
      document.body.classList.remove("mobile-game-locked");
    };
  }, [useMobileGameLayout]);

  function confirmNewGameIfNeeded() {
    if (!state || state.match.is_complete) {
      return true;
    }

    return window.confirm("Start a fresh table with the current setup?");
  }

  async function handleStartTable(): Promise<boolean> {
    if (!confirmNewGameIfNeeded()) {
      return false;
    }

    await handleNewGamePlay();
    return true;
  }

  async function handleStartTableFromPanel() {
    const started = await handleStartTable();
    if (started) {
      setSetupSidebarOpen(false);
      window.requestAnimationFrame(() => {
        gameAreaRef.current?.scrollIntoView({ block: "start" });
      });
    }
  }

  function handleTeamsEnabledChange(enabled: boolean) {
    setTeamsEnabled(enabled);
  }

  function handleTeamMemberToggle(teamIndex: number, playerIndex: number) {
    setTeamSelections((current) => {
      const selectedInTeam = current[teamIndex]?.includes(playerIndex) ?? false;
      const withoutPlayer = current.map((team) =>
        team.filter((memberIndex) => memberIndex !== playerIndex),
      );

      if (selectedInTeam) {
        return withoutPlayer;
      }

      return withoutPlayer.map((team, index) =>
        index === teamIndex
          ? [...team, playerIndex].sort((left, right) => left - right)
          : team,
      );
    });
  }

  function handleAddTeam() {
    setTeamSelections((current) => [...current, []]);
  }

  function handleRemoveTeam(teamIndex: number) {
    setTeamSelections((current) =>
      current.filter((_, index) => index !== teamIndex),
    );
  }

  function handleCloseSetupDrawer() {
    setSetupSidebarOpen(false);
  }

  function handleToggleSetupDrawer() {
    setSetupSidebarOpen((current) => !current);
  }

  function handleNavigateHomeFromDrawer() {
    setSetupSidebarOpen(false);
    onNavigateHome();
  }

  function handleDrawerTouchStart(event: TouchEvent<HTMLDivElement>) {
    const touch = event.touches[0];
    if (!touch) {
      return;
    }

    setupDrawerTouchStart.current = {
      x: touch.clientX,
      y: touch.clientY,
    };
  }

  function handleDrawerTouchMove(event: TouchEvent<HTMLDivElement>) {
    const start = setupDrawerTouchStart.current;
    const touch = event.touches[0];
    if (!start || !touch) {
      return;
    }

    const deltaX = touch.clientX - start.x;
    const deltaY = touch.clientY - start.y;
    if (deltaX < -70 && Math.abs(deltaY) < 60) {
      handleCloseSetupDrawer();
      setupDrawerTouchStart.current = null;
    }
  }

  function handleDrawerTouchEnd() {
    setupDrawerTouchStart.current = null;
  }

  const setupPanelContent = (
    <>
      <div className="card-header">
        <div>
          <span className="eyebrow">Table setup</span>
          <h2>Players and teams</h2>
        </div>
        <button
          type="button"
          className="text-button control-card__collapse"
          onClick={handleCloseSetupDrawer}
        >
          Hide
        </button>
      </div>

      <label className="toggle-row">
        <input
          type="checkbox"
          checked={teamsEnabled}
          onChange={(event) => handleTeamsEnabledChange(event.target.checked)}
        />
        <span>Play with teams</span>
      </label>

      <label className="field">
        <span>Seats</span>
        <input
          type="number"
          min={3}
          max={8}
          value={numPlayers}
          onChange={(event) => setNumPlayers(Number(event.target.value) || 3)}
        />
      </label>

      <TableSetupPreview
        names={playerNames.slice(0, numPlayers)}
        teamSelections={teamsEnabled ? teamSelections : null}
      />

      <div className="seat-editor">
        {playerNames.map((playerName, index) => (
          <article key={index} className="seat-editor__card">
            <label className="field">
              <span>Seat {index + 1}</span>
              <input
                type="text"
                value={playerName}
                onChange={(event) =>
                  handlePlayerNameChange(index, event.target.value)
                }
              />
            </label>
            <label className="field">
              <span>Controller</span>
              <select
                value={playerBots[index] ?? ""}
                onChange={(event) =>
                  handlePlayerBotChange(index, event.target.value || null)
                }
              >
                <option value="">Human</option>
                {availableBots.map((bot) => (
                  <option key={bot.id} value={bot.id}>
                    {bot.label}
                  </option>
                ))}
              </select>
            </label>
          </article>
        ))}
      </div>

      {teamsEnabled ? (
        <div className="team-picker">
          <div className="team-picker__header">
            <span>Teams</span>
            <button
              type="button"
              className="text-button"
              onClick={handleAddTeam}
              disabled={teamSelections.length >= numPlayers}
            >
              Add team
            </button>
          </div>

          {teamSelections.map((team, teamIndex) => (
            <section key={teamIndex} className="team-picker__team">
              <div className="team-picker__team-header">
                <strong>Team {teamIndex + 1}</strong>
                {teamSelections.length > 1 ? (
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => handleRemoveTeam(teamIndex)}
                  >
                    Remove
                  </button>
                ) : null}
              </div>
              <div className="player-chip-grid">
                {playerOptions.map((player) => {
                  const isSelected = team.includes(player.index);
                  const isAssignedElsewhere =
                    !isSelected && assignedPlayerIndexes.has(player.index);

                  return (
                    <button
                      key={player.index}
                      type="button"
                      className={[
                        "player-chip",
                        isSelected ? "is-selected" : "",
                        isAssignedElsewhere ? "is-assigned-elsewhere" : "",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                      aria-pressed={isSelected}
                      onClick={() =>
                        handleTeamMemberToggle(teamIndex, player.index)
                      }
                    >
                      {player.name}
                    </button>
                  );
                })}
              </div>
            </section>
          ))}

          {unassignedPlayers.length > 0 ? (
            <div className="team-picker__unassigned">
              <span>Unassigned</span>
              <div className="team-picker__unassigned-list">
                {unassignedPlayers.map((player) => (
                  <span key={player.index}>{player.name}</span>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      <button
        type="button"
        className="cta-button"
        onClick={() => {
          void handleStartTableFromPanel();
        }}
        disabled={isLoading || !teamsAreComplete}
        title={
          teamsAreComplete
            ? undefined
            : "Assign every player before starting a team game"
        }
      >
        New game
      </button>
    </>
  );

  async function handleFullscreenToggle() {
    const gameArea = gameAreaRef.current;

    if (!gameArea) {
      return;
    }

    if (isFullscreen || document.fullscreenElement === gameArea) {
      if (document.fullscreenElement === gameArea) {
        await document.exitFullscreen();
      }
      setIsFullscreen(false);
      return;
    }

    try {
      if (document.fullscreenEnabled) {
        await gameArea.requestFullscreen();
      }
      setIsFullscreen(true);
    } catch {
      setIsFullscreen(true);
    }
  }

  return (
    <main
      id="main-content"
      className={[
        "public-shell",
        state ? "public-shell--active-game" : "",
        useMobileGameLayout ? "public-shell--mobile-game" : "",
        useMobileGameLayout && isRoundTerminal
          ? "public-shell--round-complete"
          : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Play with bots</span>
            <h1>Smear</h1>
          </div>
        </div>
        <div className="top-actions">
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateHome}
          >
            Home
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateLearn}
          >
            Learn
          </button>
          <button
            type="button"
            className="ghost-button"
            onClick={onNavigateDonate}
          >
            Donate
          </button>
          <button
            type="button"
            className="help-button"
            aria-expanded={showHelp}
            aria-controls="smear-help-panel"
            onClick={() => setShowHelp((current) => !current)}
          >
            Help
          </button>
        </div>
      </section>

      {showHelp ? (
        <section
          id="smear-help-panel"
          className="help-panel"
          aria-labelledby="smear-help-heading"
        >
          <div className="help-panel__header">
            <h2 id="smear-help-heading">Table help</h2>
            <button
              type="button"
              className="text-button"
              onClick={() => setShowHelp(false)}
            >
              Close
            </button>
          </div>
          <div className="help-panel__grid">
            <p>
              Set the players and teams on the left, then start a new game when
              every team seat is assigned.
            </p>
            <p>
              When it is your turn, playable cards are active. Cards that cannot
              be played are dimmed.
            </p>
            <p>
              Use full screen for a simpler table view with larger cards and
              fewer distractions.
            </p>
          </div>
        </section>
      ) : null}

      {error ? <div className="banner banner--error" role="alert">{error}</div> : null}

      <div
        className={[
          "experience-grid",
          setupSidebarOpen
            ? "experience-grid--setup-open"
            : state
              ? "experience-grid--setup-hidden"
              : "experience-grid--setup-collapsed",
        ]
          .filter(Boolean)
          .join(" ")}
      >
        {!state || setupSidebarOpen ? (
          <div className="setup-sidebar">
            <button
              type="button"
              className="setup-sidebar__toggle"
              aria-expanded={setupSidebarOpen}
              aria-controls="table-setup-panel"
              onClick={handleToggleSetupDrawer}
            >
              {setupSidebarOpen ? "Hide setup" : "New game"}
            </button>

            <aside id="table-setup-panel" className="control-card">
              {setupPanelContent}
            </aside>
          </div>
        ) : null}

        <section
          ref={gameAreaRef}
          className={[
            "board-column",
            "game-stage",
            isFullscreen ? "game-stage--fullscreen" : "",
            isRoundTerminal ? "game-stage--complete" : "",
          ]
            .filter(Boolean)
            .join(" ")}
        >
          <div
            className={[
              "game-toolbar",
              state ? "game-toolbar--table" : "",
            ]
              .filter(Boolean)
              .join(" ")}
          >
            <div>
              <span className="eyebrow">Game</span>
              <strong>
                {state ? getRoundBanner(state.phase, currentTurnName) : "Ready"}
              </strong>
            </div>
            <div className="game-toolbar__actions">
              {useMobileGameLayout ? (
                <button
                  ref={setupDrawerTriggerRef}
                  type="button"
                  className="ghost-button game-toolbar__drawer-toggle"
                  aria-label={
                    isSetupDrawerOpen ? "Close setup menu" : "Open setup menu"
                  }
                  aria-expanded={isSetupDrawerOpen}
                  aria-controls="mobile-setup-drawer"
                  onClick={handleToggleSetupDrawer}
                >
                  Menu
                </button>
              ) : null}
              <button
                type="button"
                className="ghost-button"
                onClick={() => {
                  void handleFullscreenToggle();
                }}
                disabled={!state || !canUseFullscreenControl}
              >
                {isFullscreen ? "Exit full screen" : "Full screen"}
              </button>
            </div>
          </div>

          {!gameTableModel ? (
            <section className="empty-state-card">
              <span className="eyebrow">No active table</span>
              <h2>Start a new game from the table setup.</h2>
              <p className="help-copy">
                Choose 3 to 8 seats, assign teams, and decide who is human or
                computer-controlled.
              </p>
            </section>
          ) : (
            <GameTableSurface
              model={gameTableModel}
              handlers={{
                onBid: handleBidPlay,
                onPass: handlePassAuctionPlay,
                onPlayCard: handlePlayPlay,
                onAdvanceTrick: handleAdvanceToNextTrick,
                onNextRound: handleNextRoundPlay,
                onNewGame: async () => {
                  await handleStartTable();
                },
                onOpenSetup: handleToggleSetupDrawer,
              }}
            />
          )}
        </section>
      </div>

      <SiteFooter />

      <div
        id="mobile-setup-drawer"
        className={["mobile-drawer", isSetupDrawerOpen ? "is-open" : ""]
          .filter(Boolean)
          .join(" ")}
        role="dialog"
        aria-modal="true"
        aria-hidden={!isSetupDrawerOpen}
        aria-label="Table setup"
      >
        <div
          className="mobile-drawer__scrim"
          onClick={handleCloseSetupDrawer}
        />
        <div
          ref={setupDrawerPanelRef}
          className="mobile-drawer__panel"
          onClick={(event) => event.stopPropagation()}
          onTouchStart={handleDrawerTouchStart}
          onTouchMove={handleDrawerTouchMove}
          onTouchEnd={handleDrawerTouchEnd}
          onTouchCancel={handleDrawerTouchEnd}
        >
          <div className="mobile-drawer__header">
            <div>
              <span className="eyebrow">Menu</span>
              <h2>Table setup</h2>
            </div>
            <button
              type="button"
              className="ghost-button mobile-drawer__close"
              onClick={handleCloseSetupDrawer}
            >
              Close
            </button>
          </div>
          <nav className="mobile-drawer__nav" aria-label="Quick navigation">
            <button
              type="button"
              className="ghost-button"
              onClick={handleNavigateHomeFromDrawer}
            >
              Home
            </button>
          </nav>
          <div className="mobile-drawer__content">
            <aside className="control-card">{setupPanelContent}</aside>
          </div>
        </div>
      </div>
    </main>
  );
}

type PlayPageProps = PageNavigationProps;

type PlayModeMenuProps = PageNavigationProps & {
  onChooseBots: () => void;
  onChooseHost: () => void;
  onChooseJoin: () => void;
};

function PlayModeMenu({
  onNavigateHome,
  onNavigateLearn,
  onNavigateDonate,
  onChooseBots,
  onChooseHost,
  onChooseJoin,
}: PlayModeMenuProps) {
  return (
    <main id="main-content" className="public-shell landing-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Play</span>
            <h1>Choose a table</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateLearn}>
            Learn
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateDonate}>
            Donate
          </button>
        </div>
      </section>

      <section className="landing-choice-grid" aria-label="Play options">
        <button type="button" className="landing-choice" onClick={onChooseBots}>
          <span>Play with bots</span>
          <strong>Start or continue a local table against computer players.</strong>
        </button>
        <button type="button" className="landing-choice" onClick={onChooseHost}>
          <span>Start a lobby</span>
          <strong>Create a lobby code, fill the seats, then start a real table.</strong>
        </button>
        <button type="button" className="landing-choice" onClick={onChooseJoin}>
          <span>Enter lobby code</span>
          <strong>Join a friend’s table from this device.</strong>
        </button>
      </section>

      <SiteFooter />
    </main>
  );
}

type HostLobbyPageProps = PageNavigationProps & {
  onBackToPlayMenu: () => void;
  onOpenLobby: (lobby: LobbyState) => void;
};

function HostLobbyPage({
  onBackToPlayMenu,
  onNavigateHome,
  onNavigateLearn,
  onNavigateDonate,
  onOpenLobby,
}: HostLobbyPageProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [hostName, setHostName] = useState("You");
  const [numPlayers, setNumPlayers] = useState(4);
  const [teamsEnabled, setTeamsEnabled] = useState(true);
  const [teamSelections, setTeamSelections] = useState<number[][]>(
    DEFAULT_TEAM_SELECTIONS,
  );
  const [isCreatingLobby, setIsCreatingLobby] = useState(false);
  const [lobbyError, setLobbyError] = useState<string | null>(null);

  const seatOptions = useMemo(
    () =>
      Array.from({ length: numPlayers }, (_, index) => ({
        index,
        name: index === 0 ? hostName.trim() || "You" : `Seat ${index + 1}`,
      })),
    [hostName, numPlayers],
  );
  const assignedSeatIndexes = useMemo(
    () => new Set(teamSelections.flat()),
    [teamSelections],
  );
  const unassignedSeats = seatOptions.filter(
    (seat) => !assignedSeatIndexes.has(seat.index),
  );
  const teamsAreComplete = !teamsEnabled || unassignedSeats.length === 0;

  useEffect(() => {
    setTeamSelections((current) => {
      const filtered = current
        .map((team) => team.filter((seatIndex) => seatIndex < numPlayers))
        .filter((team) => team.length > 0);
      return filtered.length > 0 ? filtered : [[]];
    });
  }, [numPlayers]);

  function handleTeamMemberToggle(teamIndex: number, seatIndex: number) {
    setTeamSelections((current) => {
      const selectedInTeam = current[teamIndex]?.includes(seatIndex) ?? false;
      const withoutSeat = current.map((team) =>
        team.filter((memberIndex) => memberIndex !== seatIndex),
      );

      if (selectedInTeam) {
        return withoutSeat;
      }

      return withoutSeat.map((team, index) =>
        index === teamIndex
          ? [...team, seatIndex].sort((left, right) => left - right)
          : team,
      );
    });
  }

  async function handleCreateLobby(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setIsCreatingLobby(true);
    setLobbyError(null);
    try {
      const lobby = await client.createLobby({
        host_name: hostName,
        num_players: numPlayers,
        teams: teamsEnabled ? teamSelections : null,
        host_seat_index: 0,
      });
      if (lobby.you) {
        saveLobbyPlayerToken(lobby.code, lobby.you.player_token);
      }
      onOpenLobby(lobby);
    } catch (error) {
      setLobbyError(
        error instanceof Error ? error.message : "Could not create lobby.",
      );
    } finally {
      setIsCreatingLobby(false);
    }
  }

  return (
    <main id="main-content" className="public-shell lobby-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Start a lobby</span>
            <h1>Set up the table</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onBackToPlayMenu}>
            Play
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateLearn}>
            Learn
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateDonate}>
            Donate
          </button>
        </div>
      </section>

      {lobbyError ? <div className="banner banner--error" role="alert">{lobbyError}</div> : null}

      <form className="lobby-setup-grid" onSubmit={handleCreateLobby}>
        <section className="control-card lobby-panel">
          <div className="card-header">
            <div>
              <span className="eyebrow">Seats</span>
              <h2>Lobby details</h2>
            </div>
          </div>

          <label className="field">
            <span>Your name</span>
            <input
              type="text"
              value={hostName}
              maxLength={32}
              onChange={(event) => setHostName(event.target.value)}
            />
          </label>

          <label className="field">
            <span>Seats</span>
            <input
              type="number"
              min={3}
              max={8}
              value={numPlayers}
              onChange={(event) => setNumPlayers(Number(event.target.value) || 3)}
            />
          </label>

          <label className="toggle-row">
            <input
              type="checkbox"
              checked={teamsEnabled}
              onChange={(event) => setTeamsEnabled(event.target.checked)}
            />
            <span>Play with teams</span>
          </label>

          <TableSetupPreview
            names={seatOptions.map((seat) =>
              seat.index === 0 ? hostName.trim() || "You" : seat.name
            )}
            teamSelections={teamsEnabled ? teamSelections : null}
          />

          <button
            type="submit"
            className="cta-button"
            disabled={isCreatingLobby || !teamsAreComplete}
          >
            {isCreatingLobby ? "Creating lobby" : "Create lobby"}
          </button>
        </section>

        {teamsEnabled ? (
          <section className="control-card lobby-panel">
            <div className="team-picker">
              <div className="team-picker__header">
                <span>Teams</span>
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setTeamSelections((current) => [...current, []])}
                  disabled={teamSelections.length >= numPlayers}
                >
                  Add team
                </button>
              </div>

              {teamSelections.map((team, teamIndex) => (
                <section key={teamIndex} className="team-picker__team">
                  <div className="team-picker__team-header">
                    <strong>Team {teamIndex + 1}</strong>
                    {teamSelections.length > 1 ? (
                      <button
                        type="button"
                        className="text-button"
                        onClick={() =>
                          setTeamSelections((current) =>
                            current.filter((_, index) => index !== teamIndex),
                          )
                        }
                      >
                        Remove
                      </button>
                    ) : null}
                  </div>
                  <div className="player-chip-grid">
                    {seatOptions.map((seat) => {
                      const isSelected = team.includes(seat.index);
                      const isAssignedElsewhere =
                        !isSelected && assignedSeatIndexes.has(seat.index);

                      return (
                        <button
                          key={seat.index}
                          type="button"
                          className={[
                            "player-chip",
                            isSelected ? "is-selected" : "",
                            isAssignedElsewhere ? "is-assigned-elsewhere" : "",
                          ]
                            .filter(Boolean)
                            .join(" ")}
                          aria-pressed={isSelected}
                          onClick={() =>
                            handleTeamMemberToggle(teamIndex, seat.index)
                          }
                        >
                          {seat.name}
                        </button>
                      );
                    })}
                  </div>
                </section>
              ))}

              {unassignedSeats.length > 0 ? (
                <div className="team-picker__unassigned">
                  <span>Unassigned</span>
                  <div className="team-picker__unassigned-list">
                    {unassignedSeats.map((seat) => (
                      <span key={seat.index}>{seat.name}</span>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
          </section>
        ) : null}
      </form>

      <SiteFooter />
    </main>
  );
}

type JoinLobbyPageProps = PageNavigationProps & {
  onBackToPlayMenu: () => void;
  onOpenLobby: (lobby: LobbyState) => void;
};

function JoinLobbyPage({
  onBackToPlayMenu,
  onNavigateHome,
  onNavigateLearn,
  onNavigateDonate,
  onOpenLobby,
}: JoinLobbyPageProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [lobbyCode, setLobbyCode] = useState("");
  const [playerName, setPlayerName] = useState("");
  const [foundLobby, setFoundLobby] = useState<LobbyState | null>(null);
  const [joinError, setJoinError] = useState<string | null>(null);
  const [isLoadingLobby, setIsLoadingLobby] = useState(false);

  async function handleFindLobby(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalizedCode = normalizeLobbyCode(lobbyCode);
    if (!normalizedCode) {
      setJoinError("Enter a lobby code.");
      return;
    }

    setIsLoadingLobby(true);
    setJoinError(null);
    try {
      const storedToken = loadLobbyPlayerToken(normalizedCode);
      const lobby = await client.fetchLobby(normalizedCode, storedToken);
      if (lobby.you) {
        onOpenLobby(lobby);
        return;
      }
      setFoundLobby(lobby);
    } catch (error) {
      setFoundLobby(null);
      setJoinError(
        error instanceof Error ? error.message : "Could not find that lobby.",
      );
    } finally {
      setIsLoadingLobby(false);
    }
  }

  async function handleJoinSeat(seatIndex: number) {
    const normalizedCode = normalizeLobbyCode(lobbyCode);
    setIsLoadingLobby(true);
    setJoinError(null);
    try {
      const lobby = await client.joinLobby(normalizedCode, {
        player_name: playerName,
        seat_index: seatIndex,
      });
      if (lobby.you) {
        saveLobbyPlayerToken(lobby.code, lobby.you.player_token);
      }
      onOpenLobby(lobby);
    } catch (error) {
      setJoinError(
        error instanceof Error ? error.message : "Could not join that lobby.",
      );
    } finally {
      setIsLoadingLobby(false);
    }
  }

  return (
    <main id="main-content" className="public-shell lobby-shell">
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Enter lobby code</span>
            <h1>Join a table</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onBackToPlayMenu}>
            Play
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateLearn}>
            Learn
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateDonate}>
            Donate
          </button>
        </div>
      </section>

      {joinError ? <div className="banner banner--error" role="alert">{joinError}</div> : null}

      <section className="lobby-setup-grid">
        <form className="control-card lobby-panel" onSubmit={handleFindLobby}>
          <div className="card-header">
            <div>
              <span className="eyebrow">Code</span>
              <h2>Find lobby</h2>
            </div>
          </div>

          <label className="field">
            <span>Lobby code</span>
            <input
              type="text"
              value={lobbyCode}
              autoCapitalize="characters"
              maxLength={16}
              onChange={(event) => {
                setLobbyCode(normalizeLobbyCode(event.target.value));
                setFoundLobby(null);
              }}
            />
          </label>

          <label className="field">
            <span>Your name</span>
            <input
              type="text"
              value={playerName}
              maxLength={32}
              onChange={(event) => setPlayerName(event.target.value)}
            />
          </label>

          <button
            type="submit"
            className="cta-button"
            disabled={isLoadingLobby || !normalizeLobbyCode(lobbyCode)}
          >
            {isLoadingLobby ? "Finding lobby" : "Find lobby"}
          </button>
        </form>

        {foundLobby ? (
          <section className="control-card lobby-panel">
            <div className="card-header">
              <div>
                <span className="eyebrow">Lobby {foundLobby.code}</span>
                <h2>Choose a seat</h2>
              </div>
            </div>

            {foundLobby.status !== "waiting" ? (
              <div className="empty-inline">This lobby has already started.</div>
            ) : (
              <div className="lobby-seat-list">
                {foundLobby.seats.map((seat) => (
                  <button
                    key={seat.index}
                    type="button"
                    className="lobby-seat-button"
                    disabled={
                      isLoadingLobby || seat.is_occupied || !playerName.trim()
                    }
                    onClick={() => {
                      void handleJoinSeat(seat.index);
                    }}
                  >
                    <span>Seat {seat.index + 1}</span>
                    <strong>
                      {seat.player_name ?? "Open"}
                      {seat.bot_label ? ` (${seat.bot_label})` : ""}
                    </strong>
                  </button>
                ))}
              </div>
            )}
          </section>
        ) : null}
      </section>

      <SiteFooter />
    </main>
  );
}

type MultiplayerLobbyPageProps = PageNavigationProps & {
  initialLobby: LobbyState | null;
  lobbyCode: string;
  playerToken: string;
  onBackToPlayMenu: () => void;
};

function MultiplayerLobbyPage({
  initialLobby,
  lobbyCode,
  playerToken,
  onBackToPlayMenu,
  onNavigateHome,
  onNavigateLearn,
  onNavigateDonate,
}: MultiplayerLobbyPageProps) {
  const client = useMemo(
    () => createApiClient({ apiBaseUrl: API_BASE_URL, sessionId: null }),
    [],
  );
  const [lobby, setLobby] = useState<LobbyState | null>(initialLobby);
  const [lobbyError, setLobbyError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [codeCopied, setCodeCopied] = useState(false);
  const [availableBots, setAvailableBots] = useState<ReadyBot[]>([]);
  const [botSelections, setBotSelections] = useState<Record<number, string>>({});
  const isMobileTable = useMobileTableMode();
  const state = lobby?.game_state ?? null;
  const useMobileGameLayout = Boolean(state && isMobileTable);

  const loadLobby = useCallback(async () => {
    try {
      const nextLobby = await client.fetchLobby(lobbyCode, playerToken);
      setLobby(nextLobby);
      setLobbyError(null);
    } catch (error) {
      setLobbyError(
        error instanceof Error ? error.message : "Could not load lobby.",
      );
    }
  }, [client, lobbyCode, playerToken]);

  useEffect(() => {
    void loadLobby();
  }, [loadLobby]);

  useEffect(() => {
    let isActive = true;

    void client
      .fetchBots()
      .then((payload) => {
        if (isActive) {
          setAvailableBots(payload.bots);
        }
      })
      .catch((error) => {
        if (isActive) {
          setLobbyError(
            error instanceof Error ? error.message : "Could not load bots.",
          );
        }
      });

    return () => {
      isActive = false;
    };
  }, [client]);

  useEffect(() => {
    let isClosed = false;
    let reconnectTimeoutId: number | null = null;
    let reconnectDelayMs = 500;
    let socket: WebSocket | null = null;

    function scheduleReconnect() {
      if (isClosed || reconnectTimeoutId !== null) {
        return;
      }
      reconnectTimeoutId = window.setTimeout(() => {
        reconnectTimeoutId = null;
        connect();
      }, reconnectDelayMs);
      reconnectDelayMs = Math.min(reconnectDelayMs * 2, 5000);
    }

    function connect() {
      socket = client.openLobbyEvents(lobbyCode, playerToken);
      if (socket === null) {
        return;
      }
      socket.onopen = () => {
        reconnectDelayMs = 500;
        void loadLobby();
      };
      socket.onmessage = (event) => {
        try {
          const message = JSON.parse(String(event.data)) as LobbyStateEvent;
          if (message.type === "lobby_state") {
            setLobby(message.lobby);
            setLobbyError(null);
          }
        } catch {
          setLobbyError("Received an invalid lobby update.");
        }
      };
      socket.onclose = () => {
        socket = null;
        scheduleReconnect();
      };
      socket.onerror = () => {
        socket?.close();
      };
    }

    connect();

    return () => {
      isClosed = true;
      if (reconnectTimeoutId !== null) {
        window.clearTimeout(reconnectTimeoutId);
      }
      socket?.close();
    };
  }, [client, loadLobby, lobbyCode, playerToken]);

  useEffect(() => {
    function handleVisibilityChange() {
      if (document.visibilityState === "visible") {
        void loadLobby();
      }
    }

    document.addEventListener("visibilitychange", handleVisibilityChange);
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [loadLobby]);

  useEffect(() => {
    document.body.classList.toggle("mobile-game-locked", useMobileGameLayout);
    return () => {
      document.body.classList.remove("mobile-game-locked");
    };
  }, [useMobileGameLayout]);

  useEffect(() => {
    if (lobby?.status === "active") {
      window.scrollTo({ top: 0, left: 0 });
    }
  }, [lobby?.status]);

  async function runLobbyTask(task: () => Promise<LobbyState>) {
    setIsLoading(true);
    setLobbyError(null);
    try {
      setLobby(await task());
    } catch (error) {
      setLobbyError(
        error instanceof Error ? error.message : "Lobby action failed.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  const currentTurnName = getTurnName(state);
  const isYourTurn =
    Boolean(lobby?.you?.player_name) && lobby?.you?.player_name === currentTurnName;
  const bidActions = getBidActions(lobby?.legal_actions ?? []);
  const playActions = getPlayCardActions(lobby?.legal_actions ?? []);
  const canPassAuction =
    lobby?.legal_actions.some((action) => action.type === "pass") ?? false;
  const youPlayer = state?.round.players.find(
    (player) => player.name === lobby?.you?.player_name,
  ) ?? null;
  const orderedHand = youPlayer ? sortCardsHighToLow(youPlayer.cards) : [];
  const lobbyGameTableModel = state
    ? createGameTableViewModel({
        state,
        score: lobby?.score ?? null,
        viewerName:
          lobby?.you?.player_name ?? state.round.players[0]?.name ?? "Player",
        status: getRoundBanner(state.phase, currentTurnName),
        bidAmounts: bidActions.map((action) => action.amount),
        canPass: canPassAuction,
        playableCardCodes: playActions.map((action) => action.card_code),
        handOwnerName: youPlayer?.name ?? null,
        handCards: orderedHand,
        handIsActive:
          state.phase === "play" && isYourTurn && !isLoading,
        handDisabledReason:
          state.phase === "round_complete" || state.phase === "match_complete"
            ? "The round is complete."
            : isYourTurn
              ? "Choose a legal card when play begins."
              : `Waiting for ${currentTurnName || "the next player"}.`,
        isBusy: isLoading,
      })
    : null;
  const defaultLobbyBotId =
    availableBots.find((bot) => bot.id === "greedy")?.id ??
    availableBots[0]?.id ??
    "";

  function getSelectedBotId(seatIndex: number): string {
    return botSelections[seatIndex] ?? defaultLobbyBotId;
  }

  async function handleCopyLobbyCode() {
    try {
      await navigator.clipboard?.writeText(lobby?.code ?? lobbyCode);
      setCodeCopied(true);
      window.setTimeout(() => setCodeCopied(false), 2400);
    } catch {
      setLobbyError("Could not copy the lobby code on this device.");
    }
  }

  function handleBotSelectionChange(seatIndex: number, botId: string) {
    setBotSelections((current) => ({
      ...current,
      [seatIndex]: botId,
    }));
  }

  async function handleAddBotToSeat(seatIndex: number) {
    if (!lobby) {
      return;
    }

    const botId = getSelectedBotId(seatIndex);
    if (!botId) {
      setLobbyError("No bot is available to add.");
      return;
    }

    await runLobbyTask(() =>
      client.addLobbyBot(lobby.code, {
        player_token: playerToken,
        seat_index: seatIndex,
        bot_id: botId,
      }),
    );
  }

  async function handleRemoveBotFromSeat(seatIndex: number) {
    if (!lobby) {
      return;
    }

    await runLobbyTask(() =>
      client.removeLobbyBot(lobby.code, {
        player_token: playerToken,
        seat_index: seatIndex,
      }),
    );
  }

  return (
    <main
      id="main-content"
      className={[
        "public-shell",
        "lobby-shell",
        state ? "public-shell--active-game" : "",
        useMobileGameLayout ? "public-shell--mobile-game" : "",
        useMobileGameLayout && state?.round.is_terminal
          ? "public-shell--round-complete"
          : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <section className="hero-card">
        <div className="hero-card__branding">
          <BrandLogo className="brand-logo--badge" />
          <div>
            <span className="eyebrow">Lobby {lobby?.code ?? lobbyCode}</span>
            <h1>{state ? "Smear" : "Waiting room"}</h1>
          </div>
        </div>
        <div className="top-actions">
          <button type="button" className="ghost-button" onClick={onBackToPlayMenu}>
            Play
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateHome}>
            Home
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateLearn}>
            Learn
          </button>
          <button type="button" className="ghost-button" onClick={onNavigateDonate}>
            Donate
          </button>
        </div>
      </section>

      {lobbyError ? <div className="banner banner--error" role="alert">{lobbyError}</div> : null}

      {!lobby ? (
        <section className="empty-state-card">
          <span className="eyebrow">Lobby</span>
          <h2>Loading lobby.</h2>
        </section>
      ) : lobby.status === "waiting" ? (
        <section className="lobby-room-grid">
          <div className="control-card lobby-panel">
            <div className="card-header">
              <div>
                <span className="eyebrow">Code</span>
                <h2 className="lobby-code">{lobby.code}</h2>
              </div>
              <button
                type="button"
                className="ghost-button"
                onClick={() => {
                  void handleCopyLobbyCode();
                }}
              >
                {codeCopied ? "Copied!" : "Copy code"}
              </button>
            </div>
            <p className="lobby-copy-status" role="status" aria-live="polite">
              {codeCopied ? "Lobby code copied. Send it to the people joining your table." : "Share this code with everyone joining your table."}
            </p>
            <div className="lobby-seat-list">
              {lobby.seats.map((seat) => (
                <div key={seat.index} className="lobby-seat-row">
                  <span>Seat {seat.index + 1}</span>
                  <div className="lobby-seat-row__body">
                    <strong>{seat.player_name ?? "Open"}</strong>
                    {seat.bot_label ? <small>{seat.bot_label}</small> : null}
                  </div>
                  <div className="lobby-seat-row__badges">
                    {seat.is_host ? <em>Host</em> : null}
                    {seat.is_bot ? <em>Bot</em> : null}
                  </div>
                  {lobby.you?.is_host ? (
                    <div className="lobby-seat-controls">
                      {!seat.is_occupied ? (
                        <>
                          <label className="field lobby-seat-controls__select">
                            <span>Bot</span>
                            <select
                              value={getSelectedBotId(seat.index)}
                              onChange={(event) =>
                                handleBotSelectionChange(
                                  seat.index,
                                  event.target.value,
                                )
                              }
                              disabled={availableBots.length === 0 || isLoading}
                            >
                              {availableBots.map((bot) => (
                                <option key={bot.id} value={bot.id}>
                                  {bot.label}
                                </option>
                              ))}
                            </select>
                          </label>
                          <button
                            type="button"
                            className="ghost-button"
                            disabled={
                              isLoading ||
                              availableBots.length === 0 ||
                              !getSelectedBotId(seat.index)
                            }
                            onClick={() => {
                              void handleAddBotToSeat(seat.index);
                            }}
                          >
                            Add bot
                          </button>
                        </>
                      ) : seat.is_bot ? (
                        <button
                          type="button"
                          className="ghost-button"
                          disabled={isLoading}
                          onClick={() => {
                            void handleRemoveBotFromSeat(seat.index);
                          }}
                        >
                          Remove bot
                        </button>
                      ) : null}
                    </div>
                  ) : null}
                </div>
              ))}
            </div>
          </div>

          <aside className="control-card lobby-panel">
            <div>
              <span className="eyebrow">Start</span>
              <h2>{lobby.is_full ? "Ready to play" : "Waiting for seats"}</h2>
              <p className="help-copy">
                Share the lobby code with the other players. The host can start
                once every seat is filled.
              </p>
            </div>
            <button
              type="button"
              className="cta-button"
              disabled={!lobby.you?.is_host || !lobby.is_full || isLoading}
              onClick={() => {
                void runLobbyTask(() =>
                  client.startLobby(lobby.code, playerToken),
                );
              }}
            >
              {isLoading ? "Starting" : "Start game"}
            </button>
          </aside>
        </section>
      ) : lobbyGameTableModel ? (
        <GameTableSurface
          model={lobbyGameTableModel}
          handlers={{
            onBid: (amount) =>
              runLobbyTask(() =>
                client.placeLobbyBid(lobby.code, playerToken, amount),
              ),
            onPass: () =>
              runLobbyTask(() =>
                client.passLobbyAuction(lobby.code, playerToken),
              ),
            onPlayCard: (cardCode) =>
              runLobbyTask(() =>
                client.playLobbyCard(lobby.code, playerToken, cardCode),
              ),
            onNextRound: () =>
              runLobbyTask(() =>
                client.nextLobbyRound(lobby.code, playerToken),
              ),
            onNewGame: onBackToPlayMenu,
            onExitToMenu: onBackToPlayMenu,
          }}
          ariaLabel={`Smear lobby ${lobby.code} game table`}
        />
      ) : (
        <section className="empty-state-card">
          <span className="eyebrow">Lobby</span>
          <h2>The game has not started yet.</h2>
        </section>
      )}

      <SiteFooter />
    </main>
  );
}

function PlayPage(navigation: PlayPageProps) {
  const [mode, setMode] = useState<PlayMode>("menu");
  const [activeLobbyCode, setActiveLobbyCode] = useState<string | null>(null);
  const [activePlayerToken, setActivePlayerToken] = useState<string | null>(null);
  const [initialLobby, setInitialLobby] = useState<LobbyState | null>(null);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0 });
  }, [mode]);

  function handleOpenLobby(lobby: LobbyState) {
    if (!lobby.you) {
      return;
    }
    saveLobbyPlayerToken(lobby.code, lobby.you.player_token);
    setActiveLobbyCode(lobby.code);
    setActivePlayerToken(lobby.you.player_token);
    setInitialLobby(lobby);
    setMode("lobby");
  }

  function handleBackToPlayMenu() {
    setMode("menu");
  }

  if (mode === "bots") {
    return <PlayBotsPage {...navigation} />;
  }

  if (mode === "host") {
    return (
      <HostLobbyPage
        {...navigation}
        onBackToPlayMenu={handleBackToPlayMenu}
        onOpenLobby={handleOpenLobby}
      />
    );
  }

  if (mode === "join") {
    return (
      <JoinLobbyPage
        {...navigation}
        onBackToPlayMenu={handleBackToPlayMenu}
        onOpenLobby={handleOpenLobby}
      />
    );
  }

  if (mode === "lobby" && activeLobbyCode && activePlayerToken) {
    return (
      <MultiplayerLobbyPage
        {...navigation}
        initialLobby={initialLobby}
        lobbyCode={activeLobbyCode}
        playerToken={activePlayerToken}
        onBackToPlayMenu={handleBackToPlayMenu}
      />
    );
  }

  return (
    <PlayModeMenu
      {...navigation}
      onChooseBots={() => setMode("bots")}
      onChooseHost={() => setMode("host")}
      onChooseJoin={() => setMode("join")}
    />
  );
}

export default function LegacyApp() {
  const [view, setView] = useState<AppView>(() =>
    typeof window === "undefined" ? "home" : viewFromHash(window.location.hash),
  );

  useEffect(() => {
    function handleHashChange() {
      setView(viewFromHash(window.location.hash));
    }

    window.addEventListener("hashchange", handleHashChange);
    return () => {
      window.removeEventListener("hashchange", handleHashChange);
    };
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0 });
  }, [view]);

  const navigation = {
    onNavigateHome: () => setHashView("home"),
    onNavigatePlay: () => setHashView("play"),
    onNavigateLearn: () => setHashView("learn"),
    onNavigateDonate: () => setHashView("donate"),
  };

  let content: ReactNode;

  content = view === "play" ? <PlayPage {...navigation} /> : null;

  return (
    <>
      <PageHeader
        activePage={view}
        className="legacy-global-header"
        onNavigateHome={navigation.onNavigateHome}
        onNavigatePlay={navigation.onNavigatePlay}
        onNavigateLearn={navigation.onNavigateLearn}
        actions={
          <a
            className="legacy-support-link"
            href="#donate"
            aria-current={view === "donate" ? "page" : undefined}
            onClick={(event) => {
              event.preventDefault();
              navigation.onNavigateDonate();
            }}
          >
            Support
          </a>
        }
      />
      {content}
    </>
  );
}
