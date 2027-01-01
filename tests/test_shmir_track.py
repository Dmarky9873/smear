"""Tests for scheduled Shmir evolution. Simulate worker results to keep CI fast."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend import shmir_track as track
from backend.bots.shmir_neural import MODEL_PATH, _weights, parse_weights


class TrackerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.parent = json.loads(MODEL_PATH.read_text())
        self.fixed = dict(wins=31, draws=1, matches=48)
        self.fresh = dict(wins=14, draws=1, matches=24)
        now = "2026-12-31T23:00:00Z"
        initial = dict(generation=0, date=now, selected=0, trainingMatches=0,
                       fixed=self.fixed, fresh=None, model=track.model_hash(self.parent))
        self.history = dict(version=2, policy="test-policy", opponent="shmir", copies=2,
                            updated=now, generations=[initial])
        self.checkpoint = self.data / "checkpoint.json"
        self.log = self.data / "history.json"
        self.checkpoint.write_text(json.dumps(self.parent))
        self.log.write_text(json.dumps(self.history))
        self.enterContext(patch.object(track, "policy_hash", return_value="test-policy"))
        self.archive = self.enterContext(patch.object(track, "_archive"))

    @patch.object(track, "benchmark")
    def test_initial_batch_plays_each_distinct_network_only_once(self, benchmark):
        self.checkpoint.unlink()
        self.log.unlink()
        seeds = []
        started = deepcopy(self.parent)
        for i in range(7):
            if i:
                if i == 2:
                    started["network"][0][0] += 0.01
                started["evolution"] = dict(generation=i, selected=int(i == 2),
                                            scores=[dict(matches=42)] * 5)
            seeds.append(dict(date=self.history["updated"], checkpoint=deepcopy(started)))
        (self.data / "initial.json").write_text(json.dumps(seeds))
        benchmark.return_value = (self.fixed, None)
        track.bootstrap(self.data, 2)
        self.assertEqual(benchmark.call_count, 2)
        history = json.loads(self.log.read_text())
        self.assertEqual(history["opponent"], "shmir")
        self.assertEqual(len(history["generations"]), 7)
        track.validate(history, json.loads(self.checkpoint.read_text()))
        with self.assertRaises(FileExistsError):
            track.bootstrap(self.data, 2)

    def test_worker_uses_snapshot_without_changing_installed_model(self):
        mutated = deepcopy(self.parent)
        mutated["network"][0][0] += 0.01
        self.checkpoint.write_text(json.dumps(mutated))
        with track.get_context("spawn").Pool(1, track._setup_worker, (self.checkpoint,)) as pool:
            self.assertEqual(pool.apply(_weights), parse_weights(mutated))
        self.assertEqual(_weights(), parse_weights(self.parent))

    def test_full_policy_rotates_seats_and_separates_new_deals(self):
        def play_all(play, matches, chunksize):
            self.assertIs(play, track._play)
            for m in matches:
                self.assertEqual((m.candidate, m.opponent), ("shmir-v3", "shmir"))
                self.assertEqual((m.players, m.team_size, m.max_rounds, m.timeout), (3, 1, 100, 360))
                yield dict(event="match", seed=m.seed, candidate_team=m.candidate_team,
                           opponent=m.opponent, outcome=["win", "draw", "loss"][m.candidate_team])

        with patch.object(track, "get_context") as context:
            pool = context.return_value.Pool
            pool.return_value.__enter__.return_value.imap.side_effect = (
                lambda *a, **kw: list(play_all(*a, **kw))
            )
            generations = []
            for gen in (7, 8):
                fixed, fresh = track.benchmark(self.checkpoint, 2, gen)
                context.assert_called_with("spawn")
                pool.assert_called_with(2, track._setup_worker, (self.checkpoint.resolve(),))
                self.assertEqual(fixed, dict(matches=48, draws=16, wins=16))
                self.assertEqual(fresh, dict(matches=24, draws=8, wins=8))
                matches = pool.return_value.__enter__.return_value.imap.call_args.args[1]
                seeds = {m.seed for m in matches}
                self.assertTrue(set(range(8700000, 8700016)) <= seeds)
                self.assertTrue(seeds.isdisjoint(range(track._seed(gen), track._seed(gen) + 18)))
                generations.append(seeds)
            self.assertEqual(generations[0] & generations[1], set(range(8700000, 8700016)))

    @patch.object(track, "get_context")
    def test_progress_counts_received_games_across_both_phases(self, context):
        counts = []

        def play(play, jobs, chunksize=1):
            for job in jobs:
                count = len(counts)
                if play is track._play:
                    self.assertGreaterEqual(count, 210)
                    yield dict(event="match", opponent=job.opponent, seed=job.seed,
                               candidate_team=job.candidate_team, outcome="loss")
                else:
                    game = job[0]
                    yield dict(genome=game.genome, layout=game.layout, win=0, draw=0)
                self.assertEqual(counts[-1], count + 1)

        context.return_value.Pool.return_value.__enter__.return_value.imap.side_effect = play
        row = track.advance(self.data, 8, runner="mac", progress=counts.append)
        self.assertEqual(counts, list(range(1, 283)))
        self.assertEqual(row["trainingMatches"], 210)
        self.assertEqual(row["fixed"]["matches"] + row["fresh"]["matches"], 72)
        self.assertEqual(row["selected"], 0)

    def test_failed_games_do_not_advance_progress(self):
        counts = []
        with self.assertRaises(ValueError):
            list(track._completed([dict(outcome="win"), dict(outcome="timeout")], counts.append))
        self.assertEqual(counts, [1])

    def test_incomplete_panel_rejected_even_if_count_looks_right(self):
        rows = [dict(event="match", opponent="shmir", candidate_team=seat,
                     seed=seed, outcome="win")
                for seed in range(8700000, 8700016) for seat in range(3)]
        self.assertEqual(track.fixed_counts([{"event": "manifest"}, *rows, {"event": "summary"}]),
                         dict(matches=48, draws=0, wins=48, winsBySeed="3" * 16))
        for bad in (rows[:-1], [*rows[:-1], rows[0]], [*rows[:-1], dict(rows[-1], outcome="timeout")]):
            with self.assertRaises(ValueError):
                track.fixed_counts(bad)

    def test_wins_by_seed_preserve_deal_order_and_match_totals(self):
        rows = [dict(event="match", opponent="shmir", candidate_team=seat, seed=8700000+i,
                     outcome="win" if seat < i % 4 else "loss")
                for i in range(16) for seat in range(3)]
        panel = track.fixed_counts(reversed(rows))
        self.assertEqual(panel["winsBySeed"], "0123" * 4)
        track._check_counts(panel, 16)
        for bad in ("3", "0123" * 3 + "0024", "0" * 16, None):
            with self.assertRaises(ValueError):
                track._check_counts(dict(panel, winsBySeed=bad), 16)
        with self.assertRaises(ValueError):
            track._check_counts(dict(panel, draws=1), 16)

    def test_only_unmodified_historical_screen_can_upgrade(self):
        original = dict(self.history, policy=track.ORIGINAL_SCREEN)
        with patch.object(track, "policy_hash", return_value=track.GUARDED_SCREEN):
            track.validate(original, self.parent)
            with self.assertRaises(ValueError):
                track.validate(dict(original, generations=[
                    dict(original["generations"][0], screen=2)]), self.parent)
            modern = dict(original, policy=track.GUARDED_SCREEN)
        with patch.object(track, "policy_hash", return_value=track.SOLO_SCREEN):
            track.validate(modern, self.parent)
            with self.assertRaises(ValueError):
                track.validate(dict(modern, generations=[
                    dict(modern["generations"][0], screen=3)]), self.parent)
        with patch.object(track, "policy_hash", return_value=track.ORIGINAL_SCREEN):
            with self.assertRaises(ValueError):
                track.validate(modern, self.parent)

    def test_drift_corruption_and_missing_panel_stop_before_training(self):
        for stale in (
            dict(self.history, policy="other-rules"),
            dict(self.history, opponent="optimal-bot"),
            dict(self.history, copies=1),
            dict(self.history, generations=[]),
            dict(self.history, generations=[dict(self.history["generations"][0], generation=3)]),
        ):
            with self.assertRaises(ValueError):
                track.validate(stale, self.parent)
        mutated = deepcopy(self.parent)
        mutated["network"][0][0] += 0.01
        self.checkpoint.write_text(json.dumps(mutated))
        with patch.object(track, "_evolve") as train, self.assertRaises(ValueError):
            track.advance(self.data, 2)
        train.assert_not_called()

    @patch.object(track, "get_context")
    @patch.object(track.shmir_evolve, "evaluate")
    @patch.object(track, "benchmark")
    def test_tie_preserves_parent_and_still_runs_both_panels(self, benchmark, evaluate, context):
        evaluate.return_value = [dict(matches=42, wins=10, by_layout=[1/3, 1/6, 1/6], fitness=0.25)] * 5
        benchmark.return_value = self.fixed, self.fresh
        with patch.object(track, "monotonic", side_effect=(900.0, 976.1, 1030.2)):
            record = track.advance(self.data, 2, runner="mac")
        self.assertEqual(record["screen"], 3)
        self.assertIs(evaluate.call_args.kwargs["focus"], True)
        self.assertIs(evaluate.call_args.kwargs["floor_guard"], True)
        self.assertEqual(record["runner"], "mac")
        self.assertEqual(record["workers"], 2)
        self.assertEqual(record["trainingSeconds"], 76.1)
        self.assertEqual(record["testSeconds"], 54.1)
        self.assertEqual(evaluate.call_args.args[5:], (56000100, 6, 8, False))
        self.assertEqual(benchmark.call_args.args[1:], (2, 1))
        self.archive.assert_called_once()
        self.assertEqual(record["selected"], 0)
        self.assertEqual(record["trainingMatches"], 210)
        self.assertEqual(record["fresh"], self.fresh)
        self.assertEqual(json.loads(self.checkpoint.read_text())["network"], self.parent["network"])
        self.assertEqual(json.loads(self.log.read_text())["generations"],
                         [*self.history["generations"], record])

    @patch.object(track, "get_context")
    @patch.object(track.shmir_evolve, "evaluate")
    @patch.object(track, "benchmark")
    def test_resume_is_deterministic_and_failure_keeps_history(self, benchmark, evaluate, context):
        evaluate.return_value = [dict(matches=42, wins=10+i, by_layout=[i/18, 5/12, 5/12], fitness=i/10) for i in range(5)]
        benchmark.side_effect = [ValueError("timeout"), (self.fixed, None), (self.fixed, self.fresh)]
        for _ in range(2):
            with self.assertRaises(ValueError):
                track.advance(self.data, 2)
            self.assertEqual(json.loads(self.log.read_text()), self.history)
            self.assertEqual(json.loads(self.checkpoint.read_text()), self.parent)
        self.archive.assert_not_called()
        current = track.advance(self.data, 2)
        self.assertEqual(current["selected"], 4)
        self.assertNotEqual(current["model"], self.history["generations"][0]["model"])
        for call in evaluate.call_args_list:
            self.assertEqual(tuple(map(tuple, json.loads(self.checkpoint.read_text())["network"])),
                             call.args[3][4])
        track.validate(json.loads(self.log.read_text()), json.loads(self.checkpoint.read_text()))
