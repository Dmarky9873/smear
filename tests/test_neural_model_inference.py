from __future__ import annotations

import math
import random

from backend.bots.neural_model import ScalarMLP


def _dense_reference_score(model: ScalarMLP, features: list[float]) -> float:
    hidden = [
        math.tanh(
            bias
            + sum(
                weight * value
                for weight, value in zip(row, features)
            )
        )
        for row, bias in zip(model.weights1, model.biases1)
    ]
    return model.bias2 + sum(
        weight * activation
        for weight, activation in zip(model.weights2, hidden)
    )


def test_sparse_inference_matches_dense_reference() -> None:
    model = ScalarMLP.initialize(input_dim=64, hidden_dim=19, seed=7)
    rng = random.Random(11)
    feature_sets: list[list[float]] = []
    for nonzero_count in (0, 1, 8, 32, 64):
        nonzero_indices = set(rng.sample(range(model.input_dim), nonzero_count))
        feature_sets.append(
            [
                rng.uniform(-1.0, 1.0) if index in nonzero_indices else 0.0
                for index in range(model.input_dim)
            ]
        )

    expected_scores = [
        _dense_reference_score(model, features)
        for features in feature_sets
    ]

    for features, expected_score in zip(feature_sets, expected_scores):
        assert math.isclose(
            model.score(features),
            expected_score,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    assert all(
        math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
        for actual, expected in zip(
            model.score_many(feature_sets),
            expected_scores,
        )
    )


def test_sparse_inference_validates_every_candidate() -> None:
    model = ScalarMLP.initialize(input_dim=3, hidden_dim=2, seed=0)

    try:
        model.score_many([[1.0, 0.0, 0.0], [1.0, 0.0]])
    except ValueError as exc:
        assert "expected 3 features, got 2" in str(exc)
    else:
        raise AssertionError("score_many accepted a malformed candidate")
