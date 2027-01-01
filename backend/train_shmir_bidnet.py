"""Rebuild the small three-player auction model using historical JSONL traces.

Run python -m backend.train_shmir_bidnet FILE... --output bids.json --report metrics.json.
Training uses one local PyTorch CPU thread. Runtime has no PyTorch dependency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .bots.shmir_bidnet import (
    SCHEMA, _auction, _contract, _hand, _legal, _logits,
)
from .bots.shmir_bot import _estimate
from .bots.shmir_sampling import encode_card
from .models import Card


def _examples(row):
    """Reconstruct initial hands from trick order. Discard all later context."""
    scores = [0, 0, 0]
    seats = {f"Player {i + 1}": i for i in range(3)}
    for trace in row["round_trace"]:
        hands = [[], [], []]
        for leader, codes in trace["tricks"]:
            if len(codes) != 3:
                raise ValueError("training needs three plays per trick")
            for j, code in enumerate(codes):
                hands[(seats[leader] + j) % 3].append(encode_card(Card(code)))
        if len(hands[0]) != 6 or len(set().union(*hands)) != 18:
            raise ValueError("training needs six full tricks with distinct cards")
        high, bidder = 0, -1
        for index, (name, amount) in enumerate(trace["bids"]):
            seat = seats[name]
            legal = _legal(index, high)
            if amount not in legal:
                raise ValueError("illegal observed action")
            # Shmir's own policy is not an observation of a historical rival.
            if seat != row["candidate_team"] and len(legal) > 1:
                public = _auction(scores, seat, index, high, bidder)
                hand = _hand(_estimate(hands[seat], 10, 0))
                yield "bid", public, hand, amount, legal
            if amount:
                bidder, high = seat, amount
        if not high:
            raise ValueError("missing contract")
        # Only the winning seat has an observed outcome for this contract.
        public = _contract(scores, bidder, high)
        hand = _hand(_estimate(hands[bidder], 10, 0))
        made = trace["points"][f"Player {bidder + 1}"] >= high
        yield "contract", public, hand, int(made), ()
        scores = [trace["scores"][name] for name in seats]


def _dataset(paths):
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as source:
            meta = json.loads(next(source))
            if (meta["players"], meta["team_size"], meta["target_score"]) != (3, 1, 21):
                raise ValueError("expected three individual players racing to 21")
            if not meta["trace_rounds"] or meta["candidate"] != "shmir":
                raise ValueError("expected historical Shmir benchmark with round traces")
            for line in source:
                row = json.loads(line)
                if row["event"] == "match" and "round_trace" in row:
                    rows.append(row)
    examples = {"bid": [[], []], "contract": [[], []]}
    seeds = [set(), set()]
    rounds = 0
    # All seat rotations, rounds, and opponents on a seed share the split.
    for row in sorted(rows, key=lambda r: (r["seed"], r["opponent"], r["candidate_team"])):
        split = int(row["seed"] % 5 == 0)
        seeds[split].add(row["seed"])
        rounds += len(row["round_trace"])
        for kind, *data in _examples(row):
            examples[kind][split].append(data)
    if not all(seeds):
        raise ValueError("need seeds in both training and evaluation partitions")
    return examples, {
        "matches": len(rows),
        "rounds": rounds,
        "training_seeds": len(seeds[0]),
        "test_seeds": len(seeds[1]),
        "test_rule": "seed % 5 == 0",
    }


def _fit(torch, rows, binary, public_only):
    from torch import nn

    def tensors(examples):
        x = torch.tensor([p if public_only else p + h for p, h, _, _ in examples],
                         dtype=torch.float32)
        y = torch.tensor([y for _, _, y, _ in examples])
        mask = None if binary else torch.tensor(
            [[i not in legal for i in range(7)] for _, _, _, legal in examples]
        )
        return x, y, mask

    train_x, train_y, mask = tensors(rows[0])
    net = nn.Sequential(nn.Linear(train_x.shape[1], 16), nn.Tanh(),
                        nn.Linear(16, 1 if binary else 7))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.02)
    net.train()
    for epoch in range(60):
        if epoch in (35, 50):
            optimizer.param_groups[0]["lr"] *= 0.25
        for indices in torch.randperm(len(train_y)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            logits = net(train_x[indices])
            if binary:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits.squeeze(1), train_y[indices].float()
                )
            else:
                loss = nn.functional.cross_entropy(
                    logits.masked_fill(mask[indices], -torch.inf), train_y[indices]
                )
            loss.backward()
            optimizer.step()
    weights = [p.detach().tolist() for p in net.parameters()]
    net.eval()
    with torch.no_grad():
        x, y, mask = tensors(rows[1])
        raw = net(x)
        runtime = torch.tensor([_logits(weights, row) for row in x.tolist()])
        torch.testing.assert_close(raw, runtime, atol=1e-5, rtol=1e-5)
        if binary:
            logit = runtime.squeeze(1)
            prob = torch.sigmoid(logit)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y.float())
            brier = (prob - y).square().mean()
            accuracy = ((prob >= 0.5) == y).float().mean()
            confidence, target = prob, y.float()
        else:
            logits = runtime.masked_fill(mask, -torch.inf)
            loss = nn.functional.cross_entropy(logits, y)
            prob = torch.softmax(logits, 1)
            brier = (prob - nn.functional.one_hot(y, 7)).square().sum(1).mean()
            confidence, label = prob.max(1)
            target = (label == y).float()
            accuracy = target.mean()
        bins = []
        ece = 0.0
        group = (confidence * 10).long().clamp(max=9)
        for i in range(10):
            idx = group == i
            if idx.any():
                expected = confidence[idx].mean().item()
                actual = target[idx].mean().item()
                count = int(idx.sum())
                bins.append({"decile": i, "n": count, "predicted": expected, "observed": actual})
                ece += abs(expected - actual) * count / len(y)
        stats = {
            "train_n": len(train_y), "test_n": len(y), "log_loss": loss.item(),
            "brier": brier.item(), "accuracy": accuracy.item(),
            "ece_10_bins": ece, "calibration": bins,
        }
    return weights, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    targets = [args.output] + ([args.report] if args.report else [])
    if len({path.resolve() for path in targets}) != len(targets) or any(
        path.exists() for path in targets
    ):
        parser.error("specify distinct, new model and report paths")

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    examples, metadata = _dataset(args.traces)
    networks = {}
    report = dict(metadata, sources=[p.name for p in args.traces], torch=str(torch.__version__))
    for i, (name, kind, public) in enumerate((
        ("public", "bid", True), ("bid", "bid", False),
        ("contract_public", "contract", True), ("contract", "contract", False),
    )):
        torch.manual_seed(31042 + i)
        weights, stats = _fit(torch, examples[kind], kind == "contract", public)
        if name != "contract_public":
            networks[name] = weights
        report[name] = stats
        print(name, {k: v for k, v in stats.items() if k != "calibration"}, flush=True)
    payload = {"schema": SCHEMA, "training": metadata, "networks": networks}
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(payload, separators=(",", ":"), allow_nan=False), file=f)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            print(json.dumps(report, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    main()
