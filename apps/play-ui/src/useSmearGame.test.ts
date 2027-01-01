import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { useSmearGame, type GamePhase } from "@smear/web-core";

afterEach(() => {
  vi.unstubAllGlobals();
});

it("loads legal actions during a hand and scores only after it ends", async () => {
  let phase: GamePhase = "auction";
  const requests: string[] = [];
  const actions = [{ type: "pass" }];
  const score = { trump: "D" };

  vi.stubGlobal("WebSocket", undefined);
  vi.stubGlobal("fetch", async (url: string) => {
    const path = new URL(url).pathname;
    const responses: Record<string, unknown> = {
      "/bots": { bots: [] },
      "/game/state": { phase, auction: {}, round: { players: [] } },
      "/game/score": score,
      "/game/legal-actions": { actions },
    };
    if (path === "/game/score" || path === "/game/legal-actions") {
      requests.push(path);
    }
    return Response.json(responses[path]);
  });

  const { result } = renderHook(() => useSmearGame({ sessionId: "test" }));
  await waitFor(() => expect(result.current.state?.phase).toBe("auction"));
  expect(requests.splice(0)).toEqual(["/game/legal-actions"]);
  for (const next of ["play", "round_complete", "auction", "match_complete"] as const) {
    phase = next;
    await act(() => result.current.handleRefreshState());
    const terminal = next === "round_complete" || next === "match_complete";
    expect(result.current.state?.phase).toBe(next);
    expect(requests.splice(0)).toEqual([terminal ? "/game/score" : "/game/legal-actions"]);
    expect(result.current.score).toEqual(terminal ? score : null);
    expect(result.current.legalActions).toEqual(terminal ? [] : actions);
  }
});
