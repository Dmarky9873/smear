"""Coverage of Shmir's private-card-free match evaluator."""

from __future__ import annotations

import importlib.util
import json
import random
import unittest

from backend.bots.shmir_neural import (
    FORMAT,
    MODEL_PATH,
    continuation,
    logit,
    order_masks,
    parse_weights,
)
from backend.shmir_train import ADJACENT, LAYOUTS, SOLO, Game, engine_game, fit, train


class EquityTests(unittest.TestCase):
    def test_scores_are_monotone_and_probabilities_normalized(self):
        for units in LAYOUTS:
            size = len(set(units))
            for dealer in range(len(units)):
                for who in range(size):
                    previous = -1
                    for score in range(-25, 22):
                        state = tuple(score if i == who else 15 for i in range(size))
                        p = [continuation(state, units, i, dealer) for i in range(size)]
                        self.assertAlmostEqual(sum(p), 1.0)
                        self.assertGreaterEqual(p[who], previous)
                        previous = p[who]
                    self.assertEqual(previous, 1.0)

    def test_team_ids_and_seat_rotation_are_equivariant(self):
        for layout in LAYOUTS:
            mapping = tuple(reversed(range(len(set(layout)))))
            remapped = tuple(mapping[unit] for unit in layout)
            scores = (11, 14, 18)[:len(mapping)]
            for dealer in range(len(layout)):
                reference = continuation(scores, layout, 0, dealer)
                self.assertEqual(
                    reference,
                    continuation(scores, layout[1:] + layout[:1], 0, (dealer - 1) % len(layout)),
                )
                self.assertAlmostEqual(
                    reference,
                    continuation(scores[::-1], remapped, mapping[0], dealer),
                )

    def test_invalid_layout_and_weights_fail_explicitly(self):
        with self.assertRaises(ValueError):
            continuation((0, 0), (0, 1, 0), 0, 0)
        with self.assertRaises(ValueError):
            continuation((0, 0, 0), SOLO, 0, 3)
        for bad in ([], [[0.0]], [[-1] * 9], [[float("nan")] * 9]):
            with self.assertRaises(ValueError):
                parse_weights({"format": FORMAT, "network": bad})

    def test_runtime_matches_serialized_network(self):
        from math import exp

        network = parse_weights(json.loads(MODEL_PATH.read_text()))
        self.assertEqual(order_masks(SOLO, 2), (1, 2, 4))
        self.assertEqual(order_masks(ADJACENT, 1), (12, 3))
        weights = [exp(logit(17, 12, network)), exp(logit(14, 3, network))]
        self.assertAlmostEqual(
            continuation((17, 14), ADJACENT, 0, 1), weights[0] / sum(weights)
        )

    def test_reproducible_self_play_preserves_global_rng(self):
        before = random.getstate()
        first = engine_game(31337, SOLO, "v2", samples=1)
        self.assertEqual(first, engine_game(31337, SOLO, "v2", samples=1))
        self.assertEqual(before, random.getstate())
        self.assertEqual(first.states[0], ((0, 0, 0), 2))
        self.assertTrue(all(max(scores) <= 20 for scores, _ in first.states))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "optional training dependency")
    def test_validation_labels_and_draws_cannot_change_weights(self):
        a = Game(SOLO, 0, (((0, 0, 0), 2), ((3, 1, 0), 0)))
        b = Game(ADJACENT, 1, (((0, 0), 3), ((2, 4), 0)))
        draw = Game(SOLO, -1, a.states)
        first, _ = train([a, b, draw, b], 1, 1, 3, "v2", 2)
        second, _ = train([a, b, draw, a], 1, 1, 3, "v2", 2)
        self.assertEqual(first, second)
        self.assertEqual(first["network"], fit([a, b], 1, 2)["network"])
        self.assertEqual(first["training"]["draws_excluded"], 1)


if __name__ == "__main__":
    unittest.main()
