"""Hand off a single line of Shmir evolution between Mac and GitHub.

Use a disposable, clean shmir-history clone with a noninteractive origin.
Only a successful fast-forward push grants ownership. The next winner,
its heat and the lease handoff are published together. A lost push never
overwrites a newer owner's result, even after the Mac wakes from sleep.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
from tempfile import TemporaryDirectory
import time

from . import shmir_track as track

BRANCH = "shmir-history"
REF = "refs/heads/" + BRANCH
LEASE = timedelta(minutes=35)
MILESTONES = (105, 210, 240, 264)
ORIGINS = {
    prefix + "dmarky9873/smear" + suffix
    for prefix in ("git@github.com:", "https://github.com/", "ssh://git@github.com/")
    for suffix in ("", ".git")
}


def _git(data, *args):
    try:
        return subprocess.run(
            ["git", *args], cwd=data, capture_output=True, check=True, text=True,
            timeout=60, env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
        ).stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        # Never print possibly credential-bearing remote output.
        raise RuntimeError(f"git {args[0]} failed in the results clone") from exc


def _guard(data):
    if (not (data / ".git").is_dir() or _git(data, "branch", "--show-current") != BRANCH
            or _git(data, "status", "--porcelain")):
        raise RuntimeError("expected a fresh, clean shmir-history clone")
    for options in ((), ("--push",)):
        url = _git(data, "remote", "get-url", "--all", *options, "origin")
        if url.lower() not in ORIGINS:
            raise RuntimeError("unexpected results origin")
    for name in ("history.json", "checkpoint.json", "runner.json", "heats"):
        if (data / name).is_symlink():
            raise RuntimeError("unexpected symlink in results checkout")


def _refresh(data):
    _git(data, "fetch", "--quiet", "--no-tags", "origin", REF)
    _git(data, "merge", "--quiet", "--ff-only", "FETCH_HEAD")
    if _git(data, "rev-parse", "HEAD") != _git(data, "rev-parse", "FETCH_HEAD"):
        raise RuntimeError("refusing to publish local commits")
    _guard(data)
    status = data / "runner.json"
    active = json.loads(status.read_bytes()) if status.exists() else {}
    return active.get("active") and datetime.fromisoformat(active["expires"].replace(
        "Z", "+00:00")) > datetime.now(timezone.utc)


def _stamp(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _publish(data, lease, active, generation, result=None, *, completed=0):
    """Use a detached candidate so losing a race leaves the branch untouched."""
    parent = _git(data, "rev-parse", "HEAD")
    now = datetime.now(timezone.utc)
    finished = not active and result is not None
    started = _stamp(now)
    if completed or finished:
        previous = json.loads((data / "runner.json").read_bytes())
        if (previous["generation"] != generation or previous["lease_id"] != lease["lease_id"]
                or not previous["active"]):
            raise RuntimeError("unexpected generation or owner")
        started = previous["startedAt"]
    state = dict(lease, active=active, generation=generation + int(active and result is not None),
                 startedAt=started, updated=_stamp(now), total=track.TOTAL_GAMES,
                 completed=track.TOTAL_GAMES if finished else completed,
                 expires=_stamp(now + LEASE if active else now))
    paths = ["runner.json"]
    _git(data, "switch", "--quiet", "--detach")
    if result is not None:
        heat = f"heats/{generation // 1000}/{generation}.json.gz"
        target = data / heat
        if target.parent.is_symlink() or target.exists() or target.is_symlink():
            raise RuntimeError("refusing to replace an archived heat")
        target.parent.mkdir(parents=True, exist_ok=True)
        for name in ("checkpoint.json", "history.json", heat):
            shutil.copyfile(result / name, data / name)
            paths.append(name)
    (data / "runner.json").write_text(json.dumps(state, indent=2) + "\n")
    _git(data, "add", "--sparse", "--", *paths)
    staged = _git(data, "diff", "--cached", "--name-only", "--no-renames").splitlines()
    if set(paths) != set(staged):
        raise RuntimeError("unexpected staged results")
    action = "Record" if result else "Claim" if active else "Release"
    if completed:
        action = f"Report {completed} games for"
    _git(data, "commit", "--quiet", "-m", f"{action} Shmir generation {generation} ({lease['runner']})")
    candidate = _git(data, "rev-parse", "HEAD")
    try:
        _git(data, "push", "--quiet", "origin", "HEAD:" + REF)
        won = True
    except RuntimeError:
        # Reconcile a dropped response before treating the push as rejected.
        try:
            remote = _git(data, "ls-remote", "--exit-code", "origin", REF).split()[0]
        except RuntimeError:
            if not completed:
                raise
            remote = None
        if completed and remote in (None, parent):
            # Only an existing owner can queue status. Keep the candidate
            # detached so the next ordinary push includes it, or loses to a
            # newer owner without touching the last confirmed local branch.
            print("Progress update deferred until the next push.", flush=True)
            return True
        if remote == parent:
            raise
        won = remote == candidate
    _git(data, "switch", "--quiet", BRANCH)
    if won:
        _git(data, "merge", "--quiet", "--ff-only", candidate)
    return won


class _LostLease(Exception):
    pass


class _Stop:
    """Interrupt simulation immediately, but finish in-flight Git operations."""
    def __init__(self, path):
        self.path = path
        self.requested = False
        self.playing = False

    def pending(self):
        return self.requested or (self.path is not None and self.path.exists())

    def interrupt(self, signum, frame):
        if signum != signal.SIGALRM or self.pending():
            self.requested = True
            if self.playing:
                self.playing = False
                raise KeyboardInterrupt

    @contextmanager
    def watch(self):
        previous = {sig: signal.signal(sig, self.interrupt) for sig in
                    (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM)}
        try:
            if self.path is not None:
                signal.setitimer(signal.ITIMER_REAL, 1, 1)
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def run(data: Path, runner: str, workers: int, once: bool = False, stop_file: Path | None = None):
    _guard(data)
    stop = _Stop(stop_file)
    single = once or runner == "github"
    with stop.watch():
        while not stop.pending():
            if _refresh(data):
                if runner == "github":
                    print("Another runner holds the lease. Skipping this run.", flush=True)
                    return
                print("Waiting for the current generation to finish…", flush=True)
                for _ in range(15):
                    if stop.pending():
                        return
                    time.sleep(1)
                continue
            generation = len(json.loads((data / "history.json").read_bytes())["generations"])
            lease = dict(runner=runner, since=_stamp(datetime.now(timezone.utc)),
                         lease_id=secrets.token_hex(12), workers=workers)
            if stop.pending():
                return
            if not _publish(data, lease, True, generation):
                if runner == "github":
                    return
                continue
            owned = True

            def progress(completed):
                nonlocal owned
                if completed not in MILESTONES:
                    return
                stop.playing = False
                owned = False
                if not _publish(data, lease, True, generation, completed=completed):
                    raise _LostLease
                owned = True
                print(f"Generation {generation} · {completed}/{track.TOTAL_GAMES} games.", flush=True)
                if stop.pending():
                    raise KeyboardInterrupt
                stop.playing = True

            try:
                while not stop.pending():
                    print(f"Playing generation {generation} on {runner}…", flush=True)
                    # Only status is shared until all games finish and validate.
                    with TemporaryDirectory(prefix="shmir-run-") as directory:
                        draft = Path(directory)
                        for name in ("history.json", "checkpoint.json"):
                            shutil.copyfile(data / name, draft / name)
                        stop.playing = True
                        try:
                            current = track.advance(draft, workers, runner=runner, progress=progress)
                        finally:
                            stop.playing = False
                        if current["generation"] != generation:
                            raise RuntimeError("generation sequence changed")
                        more = not single and not stop.pending()
                        owned = False  # never retry an ambiguous publication
                        if not _publish(data, lease, more, generation, draft):
                            print("Another runner advanced the branch. Rechecking ownership.", flush=True)
                            if runner == "github":
                                return
                            break
                        owned = more
                        print(f"Saved generation {generation}.", flush=True)
                        if not more:
                            return
                        generation += 1
            except _LostLease:
                print("Another runner advanced the branch during training.", flush=True)
                if runner == "github":
                    return
            except KeyboardInterrupt:
                return
            finally:
                if owned:
                    _publish(data, lease, False, generation - 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runner", choices=("github", "mac"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(**vars(args))


if __name__ == "__main__":
    main()
