"""Compare full bot_benchmark matches by deal, opponent and table format.

    python -m backend.shmir_report baseline/ candidate/ --json

Use a bot ID or exact fingerprint for --baseline and --candidate. Full fingerprints
can distinguish two historical versions registered under the same bot ID. Give
one JSONL file per benchmark invocation. Each version’s results include every
complete rotation. Paired comparisons use their intersection. Draws earn zero
wins. Latency summaries describe all timed decisions in each original shard.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
from math import sqrt
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True, order=True)
class _Format:
    players: int
    team_size: int
    alternating: bool
    target_score: int
    max_rounds: int
    timeout: float

    @property
    def rotations(self) -> int:
        return self.players // self.team_size

    def members(self, seat: int) -> list[str]:
        if self.alternating:
            indices = range(seat, self.players, self.rotations)
        else:
            indices = range(seat * self.team_size, (seat + 1) * self.team_size)
        return [f"Player {i + 1}" for i in indices]


@dataclass
class _Run:
    # A block is one opponent and seed, rotated through every team.
    blocks: dict[tuple[str, int], dict[int, tuple[str, Counter]]] = field(default_factory=dict)
    timings: list[dict] = field(default_factory=list)


def _diagnose(row: dict, table: _Format) -> Counter:
    """Use the team's pre-round score for the six-point finishing window."""
    stats = Counter()
    members = table.members(row["candidate_team"])
    team = " / ".join(members)
    if "scores" in row:
        scores = row["scores"]
        if scores[team] >= table.target_score:
            result = "win"
        elif max(scores.values()) >= table.target_score:
            result = "loss"
        else:
            result = "draw"
        if row["outcome"] != result:
            raise ValueError("match outcome disagrees with final scores")
    trace = row.get("round_trace")
    if not trace:
        return stats
    if len(trace) != row["rounds"] or trace[-1]["scores"] != row["scores"]:
        raise ValueError("round trace does not match the final result")
    stats["traced_games"] = 1
    score = 0
    for turn in trace:
        if score >= table.target_score - 6:
            stats["late_rounds"] += 1
            bidder, bid = max(turn["bids"], key=lambda item: item[1])
            if bidder in members:
                stats["late_contracts"] += 1
                stats["late_misses"] += turn["points"][team] < bid
        score = turn["scores"][team]
    if row["outcome"] == "loss":
        bids = trace[-1]["bids"]
        ours = max(amount for name, amount in bids if name in members)
        theirs = max(amount for name, amount in bids if name not in members)
        stats["traced_losses"] = 1
        stats["lost_at_cap"] = int(score == table.target_score - 1)
        stats["lost_after_late_miss"] = int(stats["late_misses"] > 0)
        stats["lost_outbid"] = int(0 < ours < theirs)
        stats["lost_four_to_five"] = int((ours, theirs) == (4, 5))
    return stats


_FINISHED = {"win", "draw", "loss"}
_FAILED = {"timeout", "error", "illegal", "illegal_move", "illegal_action"}


def _read(path: Path, selectors: dict, groups: dict, models: dict) -> bool:
    with path.open(encoding="utf-8") as stream:
        manifest = json.loads(next(stream, "null"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("event") != "manifest"
            or manifest.get("schema") != "smear.bot-benchmark.v1"
        ):
            raise ValueError("expected bot_benchmark v1 manifest")
        key = manifest["candidate"]
        identities = manifest["models"]
        fp = identities[key]["fingerprint"]
        sides = [side for side, value in selectors.items() if value in (key, fp)]
        if not sides:
            return False
        if len(sides) > 1:
            raise ValueError("both selectors match the same model")
        side = sides[0]
        table = _Format(
            manifest["players"],
            manifest["team_size"],
            manifest["alternating"],
            manifest["target_score"],
            manifest["max_rounds"],
            manifest["timeout"],
        )
        if not (0 < table.team_size < table.players and table.players % table.team_size == 0):
            raise ValueError("invalid team size")
        seeds = range(manifest["seed"], manifest["seed"] + manifest["blocks"])
        if not seeds or not manifest["opponents"]:
            raise ValueError("empty benchmark schedule")
        runs = {}
        for name in [key, *manifest["opponents"]]:
            model = identities[name]
            label = selectors[side] if name == key else name
            if models.setdefault(label, model) != model:
                raise ValueError(f"conflicting fingerprints or information classes for {label}")
        for rival in manifest["opponents"]:
            info = identities[rival]["information_class"]
            run = groups[table, info, rival][side]
            for seed in seeds:
                if (rival, seed) in run.blocks:
                    raise ValueError(f"overlapping schedules for {key} vs {rival} at seed {seed}")
                run.blocks[rival, seed] = {}
            runs[rival] = run

        summarized = set()
        for line in stream:
            row = json.loads(line)
            rival = row["opponent"]
            run = runs[rival]
            if row["event"] == "summary":
                if rival in summarized:
                    raise ValueError(f"duplicate summary for {rival}")
                summarized.add(rival)
                latency = row["candidate_latency"]
                seconds = latency["p95_seconds"]
                run.timings.append(
                    {
                        "file": str(path),
                        "opponent": rival,
                        "decisions": latency["count"],
                        "p95_ms": None if seconds is None else 1_000 * seconds,
                    }
                )
                continue
            if row["event"] != "match" or rival in summarized:
                raise ValueError("unexpected record or match after summary")
            seed, seat, outcome = row["seed"], row["candidate_team"], row["outcome"]
            if seed not in seeds or seat not in range(table.rotations):
                raise ValueError(f"match outside manifest schedule at seed {seed}, seat {seat}")
            block = run.blocks[rival, seed]
            if seat in block:
                raise ValueError(f"duplicate match at seed {seed}, seat {seat}")
            if outcome not in _FINISHED | _FAILED:
                raise ValueError(f"unknown outcome {outcome}")
            block[seat] = (outcome, _diagnose(row, table) if outcome in _FINISHED else Counter())
    return True


def _critical(df: int) -> float:
    """Two-sided t critical value at 95%, expanded around the normal for df > 30."""
    if df <= 30:
        # fmt: off
        return (
            12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060,
            2.2622, 2.2281, 2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199,
            2.1098, 2.1009, 2.0930, 2.0860, 2.0796, 2.0739, 2.0687, 2.0639,
            2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423,
        )[df - 1]
        # fmt: on
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def _estimate(observations, lower=0) -> tuple[float | None, list[float] | None]:
    """Cluster by seed even across rivals, weighting each paired game equally.

    The sandwich SE for an intercept with a finite cluster correction reduces
    to the ordinary SE of seed means when every seed has the same game count.
    A constant sample supplies no empirical variance estimate.
    """
    by_seed = defaultdict(list)
    for seed, value in observations:
        by_seed[seed].append(value)
    n = len(by_seed)
    if not n:
        return None, None
    mean = fmean(x for group in by_seed.values() for x in group)
    if n == 1:
        return mean, None
    count = sum(map(len, by_seed.values()))
    residual = sum((sum(group) - len(group) * mean) ** 2 for group in by_seed.values())
    if residual < 1e-20:
        return mean, None
    margin = _critical(n - 1) * sqrt(residual * n / (n - 1)) / count
    return mean, [max(lower, mean - margin), min(1.0, mean + margin)]


def _results(blocks: dict, keys: list) -> dict:
    outcomes, late = Counter(), Counter()
    wins = []
    for key in keys:
        for outcome, stats in blocks[key].values():
            outcomes[outcome] += 1
            late.update(stats)
            wins.append((key[1], int(outcome == "win")))
    rate, interval = _estimate(wins)
    return {
        "games": len(wins),
        "seeds": len({key[1] for key in keys}),
        "blocks": len(keys),
        "wins": outcomes["win"],
        "losses": outcomes["loss"],
        "draws": outcomes["draw"],
        "win_rate": rate,
        "ci95": interval,
        "late": dict(late),
    }


def _compare(table: _Format, info: str, rival: str | None, runs: dict[str, _Run]) -> dict:
    result = {"format": asdict(table), "information_class": info, "opponent": rival}
    complete = {}
    for side, run in runs.items():
        raw = Counter(outcome for seats in run.blocks.values() for outcome, _ in seats.values())
        complete[side] = {
            key
            for key, seats in run.blocks.items()
            if len(seats) == table.rotations
            and all(outcome in _FINISHED for outcome, _ in seats.values())
        }
        result[side] = {
            **_results(run.blocks, sorted(complete[side])),
            "expected": len(run.blocks) * table.rotations,
            "missing": len(run.blocks) * table.rotations - raw.total(),
            "timeouts": raw["timeout"],
            "errors": raw["error"],
            "illegal": sum(raw[k] for k in raw if k.startswith("illegal")),
            "raw_counts": dict(raw),
            "timings": run.timings,
        }
    keys = sorted(complete["candidate"] & complete["baseline"])
    before = runs["baseline"].blocks
    after = runs["candidate"].blocks
    changes = [
        (key[1], (after[key][i][0] == "win") - (before[key][i][0] == "win"))
        for key in keys
        for i in range(table.rotations)
    ]
    delta, interval = _estimate(changes, lower=-1)
    result["paired"] = {
        "seeds": len({key[1] for key in keys}),
        "blocks": len(keys),
        "new_wins": sum(delta > 0 for _, delta in changes),
        "lost_wins": sum(delta < 0 for _, delta in changes),
        "baseline": _results(before, keys),
        "candidate": _results(after, keys),
        "delta": delta,
        "ci95": interval,
    }
    return result


def build_report(paths, baseline="shmir", candidate="shmir-v3") -> dict:
    """Return a JSON-compatible report. Rates and intervals use fractions."""
    selectors = {"baseline": baseline, "candidate": candidate}
    groups = defaultdict(lambda: {side: _Run() for side in selectors})
    models = {}
    ignored = []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    for path in map(Path, paths):
        for file in sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]:
            try:
                if not _read(file, selectors, groups, models):
                    ignored.append(str(file))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{file}: {exc}") from exc
    if not groups:
        raise ValueError("no matching benchmark manifests")
    rivals = []
    pooled = defaultdict(lambda: {side: _Run() for side in selectors})
    for (table, info, rival), runs in sorted(groups.items()):
        rivals.append(_compare(table, info, rival, runs))
        for side, run in runs.items():
            aggregate = pooled[table, info][side]
            aggregate.blocks.update(run.blocks)
            aggregate.timings.extend(run.timings)
    totals = [_compare(table, info, None, runs) for (table, info), runs in pooled.items()]
    return {
        **selectors,
        "models": models,
        "ignored": ignored,
        "opponents": rivals,
        "totals": totals,
    }


def _rate(row: dict) -> str:
    if not row["games"]:
        return "—"
    return f"{row['wins']}/{row['games']} ({row['win_rate']:.1%})"


def _label(table: dict) -> str:
    if table["team_size"] == 1:
        seats = f"{table['players']} solo"
    else:
        layout = "alternating" if table["alternating"] else "adjacent"
        seats = f"{table['players']} in teams of {table['team_size']} ({layout})"
    limit = f", {table['timeout']:g}s limit" if table["timeout"] else ""
    return f"{seats}, to {table['target_score']}, {table['max_rounds']} rounds{limit}"


def markdown(report: dict):
    yield f"Baseline `{report['baseline']}` and candidate `{report['candidate']}`"
    yield ""
    yield "| Table | Class | Rival | Baseline | Candidate | Paired wins | Seeds | Δ pp [95% CI] |"
    yield "|---|---|---|---|---|---|---|---|"
    for row in report["opponents"] + report["totals"]:
        fmt, pair = row["format"], row["paired"]
        diff = "—" if pair["delta"] is None else f"{100 * pair['delta']:+.1f}"
        if pair["ci95"]:
            low, high = pair["ci95"]
            diff += f" [{100 * low:+.1f}, {100 * high:+.1f}]"
        yield (
            f"| {_label(fmt)} | {row['information_class']} | {row['opponent'] or 'Total'} "
            f"| {_rate(row['baseline'])} | {_rate(row['candidate'])} "
            f"| {_rate(pair['baseline'])} → {_rate(pair['candidate'])} "
            f"| {pair['seeds']} | {diff} |"
        )
    yield ""
    yield "Draws count as games. Paired columns use complete rotations in both versions."
    yield "Totals weight each game equally, so larger schedules contribute more games."
    yield "Approximate 95% intervals cluster by deal seed. Single or constant samples omit intervals."
    yield ""
    yield "| Table | Rival | Version | Draws | Timeouts | Illegal | Errors | Missing | Late misses / contracts | P95 ms by file |"
    yield "|---|---|---|---|---|---|---|---|---|---|"
    for row in report["opponents"]:
        for side in ("baseline", "candidate"):
            run = row[side]
            stats = run["late"]
            missed = "—"
            if stats.get("traced_games"):
                missed = f"{stats.get('late_misses', 0)}/{stats.get('late_contracts', 0)}"
            p95 = ", ".join(f"{t['p95_ms']:.1f}" for t in run["timings"] if t["p95_ms"] is not None)
            yield (
                f"| {_label(row['format'])} | {row['opponent']} | {side} | {run['draws']} | {run['timeouts']} "
                f"| {run['illegal']} | {run['errors']} | {run['missing']} | {missed} | {p95 or '—'} |"
            )
    yield ""
    yield "Late contracts start within six points of the target. Only traced games supply those counts."
    yield "Failure counts include all explicit failures. Missing games have unknown outcomes."
    if report["ignored"]:
        yield f"\nSkipped {len(report['ignored'])} files for other candidates."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--baseline", default="shmir")
    parser.add_argument("--candidate", default="shmir-v3")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.paths, args.baseline, args.candidate)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(report, indent=2, allow_nan=False) if args.json else "\n".join(markdown(report))
    )


if __name__ == "__main__":
    main()
