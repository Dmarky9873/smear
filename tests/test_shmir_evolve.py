"""Reproducible neuroevolution, including a completely untrained start."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.bots.shmir_neural import FORMAT, MODEL_PATH, parse_weights
from backend.shmir_evolve import Game, _play, _summary, initial, main, population, schedule, select
from backend.train_shmir_bidnet import main as train_bids


class EvolutionTests(unittest.TestCase):
    def test_solo_focus_uses_all_rotations_and_preserves_team_schedule(self):
        args = (40713000, 6, ("founder", "incumbent", "v2"), 5)
        regular = list(schedule(*args))
        focused = list(schedule(*args, focus=True))
        self.assertEqual([g for g in regular if g.layout], [g for g in focused if g.layout])
        for i in range(5):
            solo = [g for g in focused if g.genome == i and not g.layout]
            self.assertEqual(len(solo), 18)
            self.assertEqual({g.rival for g in solo}, {"v2"})
            self.assertEqual({(g.seed, g.seat) for g in solo},
                             {(args[0]+3*j, k) for j in range(6) for k in range(3)})
        parent = initial(random.Random(1), MODEL_PATH)
        base = list(population(parent, 2, .1, random.Random(3)))
        focused = list(population(parent, 2, .1, random.Random(3), focus=True))
        self.assertEqual(base[:3], focused[:3])
        self.assertNotEqual(base[3:], focused[3:])

    def test_solo_requires_more_wins_with_a_two_win_doubles_limit(self):
        def summary(solo, team):
            return dict(wins=solo + team, by_layout=[solo/18, 0, 0])
        parent = summary(6, 14)
        tied = summary(6, 22)
        unsafe = summary(10, 11)
        self.assertEqual(select([parent, tied, unsafe], focus=True), 0)
        self.assertEqual(select([parent, tied, unsafe, summary(7, 12)], focus=True), 3)
        self.assertEqual(select([parent, summary(7, 12), summary(7, 13)], focus=True), 2)
        self.assertEqual(select([parent, summary(7, 17), summary(8, 12)], focus=True), 2)

    def test_every_network_gets_identical_rotations_and_opponents(self):
        rows = list(schedule(809200, 6, ("founder", "incumbent", "v2"), 5))
        self.assertEqual(len(rows), 210)
        tables = [
            [(g.seed, g.layout, g.seat, g.rival) for g in rows if g.genome == i]
            for i in range(5)
        ]
        self.assertTrue(all(t == tables[0] for t in tables))
        self.assertEqual(len(set(tables[0])), 42)
        for layout in range(3):
            self.assertEqual({r.rival for r in rows if r.layout == layout},
                             {"founder", "incumbent", "v2"})

    def test_mutations_change_network_weights_without_breaking_monotonicity(self):
        weights = initial(random.Random(1), MODEL_PATH)
        models = list(population(weights, 2, 0.2, random.Random(47)))
        self.assertEqual(models[0], weights)
        self.assertEqual(len(set(models)), 5)
        self.assertEqual(models, list(population(weights, 2, 0.2, random.Random(47))))
        for network in models:
            self.assertEqual(parse_weights({"format": FORMAT, "network": network}), network)

    def test_scratch_mode_needs_no_trained_weights_and_preserves_deal_rng(self):
        before = random.getstate()
        with patch("pathlib.Path.read_text", side_effect=AssertionError("read a checkpoint")), \
             patch("backend.bots.shmir_bidnet._networks", side_effect=AssertionError), \
             patch("backend.bots.shmir_neural._weights", side_effect=AssertionError):
            network = initial(random.Random(2), None)
            other = initial(random.Random(3), None)
            job = (Game(127807, 0, 1, "founder", 0), network, other, 2, True)
            result = _play(job)
            self.assertEqual(result, _play(job))
            self.assertGreaterEqual(result["rounds"], 1)
            self.assertEqual(result["rounds"], len(result["hands"]))
            self.assertEqual(result["scores"], result["hands"][-1])
            self.assertEqual(result["win"], int(result["winner"] == result["seat"]))
            self.assertEqual(result["winner"] is None, bool(result["draw"]))
        self.assertEqual(before, random.getstate())

    def test_training_score_floor_and_near_miss(self):
        from backend.shmir_evolve import _Contestant
        from types import SimpleNamespace
        weights = initial(random.Random(4), MODEL_PATH)
        bot = _Contestant("Seat 0", weights, 8, False)
        obs = SimpleNamespace(auction=SimpleNamespace(dealer_index=3))
        safe = SimpleNamespace(scores=(-25, 20), units=(0, 1, 0, 1), n=4, us=0, target=21)
        old = bot._equity(safe, obs)
        bot.floor_guard = True
        new = bot._equity(safe, obs)
        self.assertEqual(old([0, 6], 0, 6), new([0, 6], 0, 6))
        tail = SimpleNamespace(scores=(-26, 20), us=0, value=object())
        self.assertIs(bot._equity(tail, obs), tail.value)

    def test_fitness_weights_each_layout_equally_and_counts_draws(self):
        rows = [dict(genome=0, layout=x, win=int(x == 1), draw=int(x == 2))
                for x in (0, 0, 0, 1, 1, 2, 2)]
        summary = _summary(rows, 0)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["draws"], 2)
        self.assertAlmostEqual(summary["fitness"], 1 / 3)

    def test_no_overwrites_or_deal_overlap(self):
        with TemporaryDirectory() as td, redirect_stderr(StringIO()):
            out = Path(td) / "candidate"
            data = Path(td) / "existing.json"
            data.write_text("preserve")
            for args in [
                ["--out", td],
                ["--out", str(out), "--seed", "5", "--evaluation-seed", "6"],
                ["--out", str(out), "--seed", "-3"],
                ["--out", str(out), "--sigma", "nan"],
            ]:
                with self.assertRaises(SystemExit):
                    main(args)
            with self.assertRaises(SystemExit):
                train_bids([str(data), "--output", str(data)])
            with self.assertRaises(SystemExit):
                train_bids([str(data), "--output", str(out), "--report", str(out)])
            self.assertFalse(out.exists())
            self.assertEqual(data.read_text(), "preserve")
