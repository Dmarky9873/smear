"""Synthetic tournament traces. No simulation or network access is needed."""

from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend import shmir_evolve as evolve, shmir_heats as heats, shmir_track as track
from backend.bots import shmir_neural as neural


def fixtures(seed, selected=0, *, focus=False):
    games = []
    for job in evolve.schedule(seed, 6, ("founder", "incumbent", "v2"), 5, focus=focus):
        size = len(set(evolve.LAYOUTS[job.layout]))
        winner = job.seat if job.genome == selected else (job.seat + 1) % size
        hands = [[value if i == winner else 0 for i in range(size)] for value in (6, 12, 18, 21)]
        games.append(dict(asdict(job), win=int(job.seat == winner), draw=0, winner=winner,
                          rounds=len(hands), hands=hands, scores=hands[-1]))
    return games


def checkpoint(generation, weights, sigma, records, selected, seed=None):
    details = dict(generation=generation, sigma=sigma, selected=selected,
                   scores=[evolve._summary(records, i) for i in range(5)])
    if seed is not None:
        details["seed"] = seed
    return dict(format=neural.FORMAT, network=weights, evolution=details)


def summary(generation, model, selected=0):
    counts = dict(matches=48, wins=16, draws=0)
    return dict(generation=generation, date="2027-01-01T00:00:00Z", selected=selected,
                trainingMatches=210 if generation else 0, model=track.model_hash(model),
                fixed=counts, fresh=dict(matches=24, wins=8, draws=0) if generation > 6 else None)


class HeatTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name)
        self.founder = json.loads(neural.MODEL_PATH.read_bytes())
        self.parent = neural.parse_weights(self.founder)
        (self.data / "checkpoint.json").write_text(json.dumps(self.founder))
        seed = 56000700
        self.games = fixtures(seed, 3)
        self.networks = list(evolve.population(self.parent, 2, 0.1, random.Random(seed)))
        self.checkpoint = checkpoint(7, self.networks[3], 0.1, self.games, 3, seed)
        self.history = dict(generations=[summary(6, self.founder), summary(7, self.checkpoint, 3)])

    def record(self):
        return heats.record(self.data, self.history, self.checkpoint, self.games)

    def test_sparse_checkout_and_exact_networks(self):
        with patch.object(evolve, "evaluate", side_effect=AssertionError("unneeded replay")):
            path = self.record()
        self.assertEqual(path, self.data / "heats/0/7.json.gz")
        self.assertEqual(heats._path(self.data, 1000), self.data / "heats/1/1000.json.gz")
        raw = path.read_bytes()
        self.assertEqual(raw[4:8], bytes(4))
        result = json.loads(gzip.decompress(raw))
        self.assertEqual(result["games"], self.games)
        self.assertEqual(result["version"], 1)
        self.assertEqual(result["selected"], 3)
        self.assertEqual(len(result["competitors"]), 5)
        for i, row in enumerate(result["competitors"]):
            self.assertEqual(row["matches"], 42)
            self.assertEqual(row["wins"], 42 if i == 3 else 0)
            self.assertEqual(row["network"], [list(r) for r in self.networks[i]])
        with self.assertRaises(FileExistsError):
            self.record()
        self.assertEqual(path.read_bytes(), raw)

    def test_corrupt_or_incomplete_replay_cannot_publish(self):
        original = self.games
        for changes in [dict(seat=1), dict(winner=None), dict(win=1), dict(hands=[]),
                        dict(scores=[0, 21]), dict(draw=1), dict(rounds=7)]:
            self.games = [dict(original[0], **changes), *original[1:]]
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.record()
        self.games = original[:-1]
        with self.assertRaises(ValueError):
            self.record()
        self.games = fixtures(56000700, 2)
        with self.assertRaises(ValueError):
            self.record()
        self.games = original
        self.checkpoint["evolution"]["scores"][3]["wins"] -= 1
        with self.assertRaises(ValueError):
            self.record()
        self.assertFalse((self.data / "heats").exists())

    def test_solo_archive_reproduces_wide_mutations_and_new_opponents(self):
        seed = 56000700
        self.games = fixtures(seed, 3, focus=True)
        weights = list(evolve.population(self.parent, 2, .1, random.Random(seed), focus=True))[3]
        self.checkpoint = checkpoint(7, weights, .1, self.games, 3, seed)
        self.history["generations"][1].update(screen=3, model=track.model_hash(self.checkpoint))
        self.record()
        saved = json.loads(gzip.decompress((self.data / "heats/0/7.json.gz").read_bytes()))
        self.assertEqual(saved["selected"], 3)
        self.assertEqual(saved["wideSigma"], .25)
        self.assertEqual(saved["screen"], 3)

    def test_different_parent_or_champion_cannot_publish(self):
        bad = deepcopy(self.founder)
        bad["network"][0][0] += 0.01
        self.history["generations"][0]["model"] = track.model_hash(bad)
        with self.assertRaisesRegex(ValueError, "parent"):
            self.record()
        self.history["generations"][0]["model"] = track.model_hash(self.founder)
        self.history["generations"][1]["model"] = track.model_hash(bad)
        self.checkpoint["network"] = bad["network"]
        with self.assertRaisesRegex(ValueError, "selected weights"):
            self.record()
        self.assertFalse((self.data / "heats").exists())

    @patch.object(track, "policy_hash", return_value="p")
    @patch.object(heats, "get_context")
    @patch.object(evolve, "evaluate")
    def test_historical_replay_preserves_mutation_stream_and_skips_existing(self, evaluate, context, _):
        def fake(mapper, output, tag, genomes, rivals, seed, blocks, samples, scratch, *, floor_guard, focus):
            self.assertFalse(focus)
            self.assertEqual(floor_guard, seed == 56000700)
            self.assertEqual(tuple(rivals), ("founder", "incumbent", "v2"))
            self.assertEqual((blocks, samples, scratch), (6, 8, False))
            games = fixtures(seed, 3 if seed == 56000700 else 0)
            (output / (tag + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in games))

        evaluate.side_effect = fake
        initial = [dict(checkpoint=self.founder)]
        rows = [summary(0, self.founder)]
        rng = random.Random(46010000)
        networks = []
        for i in range(6):
            sigma = 0.2 * 0.85 ** i
            networks.append(list(evolve.population(self.parent, 2, sigma, rng)))
            cp = checkpoint(i + 1, self.parent, sigma, fixtures(46010000 + 18*i), 0)
            initial.append(dict(checkpoint=cp))
            rows.append(summary(i + 1, cp))
        rows.append(dict(summary(7, self.checkpoint, 3), screen=2))
        history = dict(version=2, policy="p", opponent="shmir", copies=2,
                       updated=rows[-1]["date"], generations=rows)
        for key, value in (("initial", initial), ("history", history), ("checkpoint", self.checkpoint)):
            (self.data / (key + ".json")).write_text(json.dumps(value))
        heats.backfill(self.data, 4)
        self.assertEqual(evaluate.call_count, 7)
        for i, expected in enumerate(networks):
            archive = json.loads(gzip.decompress(heats._path(self.data, i+1).read_bytes()))
            self.assertEqual(archive["competitors"][4]["network"], [list(r) for r in expected[4]])
        self.assertEqual(json.loads(gzip.decompress(heats._path(self.data, 7).read_bytes()))["screen"], 2)
        self.assertEqual(json.loads(gzip.decompress(heats._path(self.data, 1).read_bytes()))["screen"], 1)
        evaluate.reset_mock()
        context.reset_mock()
        heats.backfill(self.data, 4)
        evaluate.assert_not_called()
        context.assert_not_called()
