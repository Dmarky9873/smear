"""Local remotes, synthetic results and no gameplay or internet access."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from backend import shmir_relay as relay


def simulate(data, workers, runner, progress=None):
    path = data / "history.json"
    history = json.loads(path.read_bytes())
    g = len(history["generations"])
    row = dict(generation=g, runner=runner, workers=workers)
    history["generations"].append(row)
    path.write_text(json.dumps(history))
    (data / "checkpoint.json").write_text(json.dumps(row))
    dest = data / "heats" / str(g // 1000)
    dest.mkdir(parents=True)
    (dest / f"{g}.json.gz").write_bytes(b"heat")
    (data / "must-not-be-pushed").write_text("unrelated")
    return row


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, dict(
            GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file",
            GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@example.invalid",
            GIT_COMMITTER_NAME="test", GIT_COMMITTER_EMAIL="test@example.invalid",
        )))
        self.git = relay._git
        self.bare = self.root / "data.git"
        self.git(self.root, "init", "-q", "--bare", "-b", relay.BRANCH, str(self.bare))
        self.enterContext(patch.object(relay, "ORIGINS", {str(self.bare).lower()}))
        self.one = self.clone("first")
        (self.one / "history.json").write_text('{"generations":[{"generation":0}]}')
        (self.one / "checkpoint.json").write_text("{}")
        self.update(self.one, "Initialize")
        self.two = self.clone("second")
        self.advance = self.enterContext(patch.object(relay.track, "advance", side_effect=simulate))
        self.stop = self.root / "stop"

    def clone(self, name):
        dest = self.root / name
        shallow = ("--no-local", "--depth=1", "-b", relay.BRANCH) if name != "first" else ()
        self.git(self.root, "clone", "-q", *shallow, str(self.bare), name)
        self.git(dest, "sparse-checkout", "set", "--no-cone", "/*", "!/*/")
        return dest

    def update(self, data, message):
        self.git(data, "add", "--sparse", "--", ".")
        self.git(data, "commit", "-q", "-m", message)
        self.git(data, "push", "-q", "origin", "HEAD:" + relay.REF)

    def read(self, name):
        return json.loads(self.git(self.bare, "show", "HEAD:" + name))

    def test_sparse_mac_to_github_handoff_and_selective_push(self):
        relay.run(self.one, "mac", 3, once=True)
        relay.run(self.two, "github", 4)
        self.assertEqual(self.read("checkpoint.json"), dict(generation=2, runner="github", workers=4))
        self.assertEqual(self.read("history.json")["generations"][1]["runner"], "mac")
        self.assertFalse(self.read("runner.json")["active"])
        self.assertEqual(set(self.git(self.bare, "ls-tree", "-r", "--name-only", "HEAD").splitlines()),
                         {"checkpoint.json", "history.json", "runner.json",
                          "heats/0/1.json.gz", "heats/0/2.json.gz"})
        self.assertFalse(self.git(self.two, "status", "--porcelain"))

    def test_racing_claim_does_not_overwrite_owner(self):
        now = relay._stamp(datetime.now(timezone.utc))
        self.assertTrue(relay._publish(self.one, dict(runner="mac", since=now), True, 1))
        self.assertFalse(relay._publish(self.two, dict(runner="github", since=now), True, 1))
        relay.run(self.two, "github", 2)
        self.assertEqual(self.read("runner.json")["runner"], "mac")
        self.advance.assert_not_called()

    def test_expired_owner_cannot_overwrite_a_saved_generation(self):
        with patch.object(relay, "LEASE", relay.timedelta(minutes=-1)):
            relay._publish(self.one, dict(runner="mac"), True, 1)
        relay.run(self.two, "github", 2)
        self.assertFalse(relay._publish(self.one, dict(runner="mac"), False, 0))
        self.assertEqual(self.read("checkpoint.json")["runner"], "github")
        self.assertFalse(self.read("runner.json")["active"])

    def test_stop_during_generation_keeps_previous_checkpoint(self):
        def stop_second(data, workers, runner, progress=None):
            row = simulate(data, workers, runner)
            if row["generation"] == 2:
                self.stop.touch()
                time.sleep(2)
                self.fail("stop flag did not interrupt simulation")
            return row

        self.advance.side_effect = stop_second
        relay.run(self.one, "mac", 4, stop_file=self.stop)
        self.assertEqual(self.read("checkpoint.json")["generation"], 1)
        self.assertFalse(self.read("runner.json")["active"])
        self.assertEqual(self.read("runner.json")["generation"], 1)

    def test_response_loss_reconciles_without_a_duplicate_push(self):
        pushes = []

        def lost_response(data, *args):
            result = self.git(data, *args)
            if args[0] == "push":
                pushes.append(result)
                raise RuntimeError("server closed after accepting the push")
            return result

        with patch.object(relay, "_git", side_effect=lost_response):
            relay.run(self.two, "github", 2)
        self.assertEqual(len(pushes), 2)
        self.assertEqual(self.read("checkpoint.json")["generation"], 1)
        self.assertFalse(self.read("runner.json")["active"])

    def test_progress_is_bounded_status_only_and_resets_for_next_generation(self):
        def play(data, workers, runner, progress):
            row = simulate(data, workers, runner)
            g = row["generation"]
            start = self.read("runner.json")
            self.assertEqual((start["generation"], start["completed"], start["total"]), (g, 0, 282))
            self.assertEqual(start["startedAt"], start["updated"])
            for i in range(1, 283):
                progress(i)
                if i in (105, 210, 240, 264):
                    state = self.read("runner.json")
                    self.assertEqual(state["completed"], i)
                    self.assertEqual(state["startedAt"], start["startedAt"])
                    self.assertEqual(self.git(self.bare, "diff", "--name-only", "HEAD~1", "HEAD"), "runner.json")
                    self.assertEqual(len(self.read("history.json")["generations"]), g)
            if g == 2:
                self.stop.touch()
            return row

        self.advance.side_effect = play
        relay.run(self.one, "mac", 8, stop_file=self.stop)
        final = self.read("runner.json")
        self.assertFalse(final["active"])
        self.assertEqual(final["completed"], 282)
        self.assertEqual(self.git(self.bare, "rev-list", "--count", "HEAD"), "12")

    def test_lost_progress_connection_keeps_the_completed_generation(self):
        def play(data, workers, runner, progress):
            def offline(directory, *args):
                if args[0] in ("push", "ls-remote"):
                    raise RuntimeError("offline")
                return self.git(directory, *args)

            with patch.object(relay, "_git", side_effect=offline):
                progress(105)
            self.assertEqual(self.read("runner.json")["completed"], 0)
            progress(210)
            self.assertEqual(self.read("runner.json")["completed"], 210)
            return simulate(data, workers, runner)

        self.advance.side_effect = play
        relay.run(self.two, "github", 4)
        self.assertEqual(self.read("checkpoint.json")["generation"], 1)
        self.assertFalse(self.read("runner.json")["active"])
        self.assertEqual(self.git(self.two, "branch", "--show-current"), relay.BRANCH)

    def test_new_owner_cannot_be_overwritten_by_late_progress(self):
        def play(data, workers, runner, progress):
            self.git(self.two, "pull", "--ff-only", "origin", relay.REF)
            self.assertTrue(relay._publish(self.two, dict(runner="mac", lease_id="next"), True, 1))
            progress(105)
            self.fail("did not stop after losing lease")

        self.advance.side_effect = play
        with patch.object(relay, "LEASE", relay.timedelta(minutes=-1)):
            relay.run(self.one, "github", 4)
        self.assertEqual(self.read("runner.json")["lease_id"], "next")
        self.assertEqual(self.read("checkpoint.json"), {})

    def test_stop_during_progress_releases_without_publishing_partial_game(self):
        def play(data, workers, runner, progress):
            def stop_in_git(directory, *args):
                if args[0] == "push":
                    self.stop.touch()
                    time.sleep(1.1)
                return self.git(directory, *args)

            with patch.object(relay, "_git", side_effect=stop_in_git):
                progress(105)
            self.fail("did not stop after publishing progress")

        self.advance.side_effect = play
        relay.run(self.one, "mac", 8, stop_file=self.stop)
        self.assertFalse(self.read("runner.json")["active"])
        self.assertEqual(self.read("runner.json")["generation"], 0)
        self.assertEqual(self.read("checkpoint.json"), {})

    def test_invalid_checkpoint_and_bad_foreign_checkout_fail_closed(self):
        with patch.object(relay, "ORIGINS", set()), self.assertRaises(RuntimeError):
            relay.run(self.one, "github", 2)
        self.git(self.one, "switch", "-q", "-c", "wrong-branch")
        with self.assertRaises(RuntimeError):
            relay.run(self.one, "github", 2)
        self.git(self.one, "switch", "-q", relay.BRANCH)
        (self.one / "unrelated").touch()
        with self.assertRaises(RuntimeError):
            relay.run(self.one, "github", 2)
        self.advance.assert_not_called()
        self.advance.side_effect = ValueError("invalid checkpoint")
        with self.assertRaises(ValueError):
            relay.run(self.two, "github", 2)
        self.assertEqual(self.read("checkpoint.json"), {})
        self.assertFalse(self.read("runner.json")["active"])
