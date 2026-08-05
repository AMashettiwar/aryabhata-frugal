"""Tests for benchmark generators.

The important tests here re-derive the ground truth independently of the
generator. A generator that is self-consistently wrong would pass any test that
reuses its own evaluation code.
"""
from __future__ import annotations

from collections import deque

import pytest
import torch

from foundry.benchmarks.nested_reduction import (
    CLOSE_ID,
    DIGIT_BASE,
    OP_BASE,
    OP_NAMES,
    OPEN_ID,
    PAD_ID,
    NestedReduction,
)
from foundry.benchmarks.path_planning import NODE_BASE, GraphPathPlanning


# ── independent re-implementation of NR-10 semantics ───────────────────
def _parse_eval(tokens, i=0):
    """Parse and evaluate, returning (value, depth, next_index)."""
    t = tokens[i]
    if DIGIT_BASE <= t < DIGIT_BASE + 10:
        return t - DIGIT_BASE, 0, i + 1
    op = t - OP_BASE
    assert 0 <= op < len(OP_NAMES)
    assert tokens[i + 1] == OPEN_ID
    i += 2
    vals, depths = [], []
    while tokens[i] != CLOSE_ID:
        v, d, i = _parse_eval(tokens, i)
        vals.append(v)
        depths.append(d)
    value = min(vals) if op == 0 else max(vals) if op == 1 else sum(vals) % 10
    return value, max(depths) + 1, i + 1


class TestNestedReduction:
    @pytest.fixture(scope="class")
    def splits(self):
        b = NestedReduction(max_seq_len=40)
        return b, b.build_all(
            {"train": 3000, "val_id": 500, "test_id": 500,
             "test_ood_deep": 500, "test_ood_wide": 500}, data_seed=17)

    def test_labels_match_an_independent_evaluator(self, splits):
        _bench, sp = splits
        for name, split in sp.items():
            for i in range(0, len(split), 37):
                toks = [t for t in split.x[i].tolist() if t != PAD_ID][1:]  # drop CLS
                value, depth, consumed = _parse_eval(toks)
                assert consumed == len(toks), f"{name}[{i}] did not parse fully"
                assert value == int(split.y[i]), f"{name}[{i}] label mismatch"
                assert depth == int(split.difficulty[i]), f"{name}[{i}] depth mismatch"

    def test_ood_split_holds_out_depth_entirely(self, splits):
        _, sp = splits
        train_depths = set(sp["train"].difficulty.tolist())
        ood_depths = set(sp["test_ood_deep"].difficulty.tolist())
        assert train_depths == {1, 2, 3}
        assert ood_depths == {4, 5}
        assert not (train_depths & ood_depths)

    def test_length_confound_gate_is_met(self, splits):
        """The preregistered gate: OOD-deep items must not just be longer."""
        bench, sp = splits
        rep = bench.overlap_report(sp)
        frac = rep["splits"]["test_ood_deep"]["fraction_within_train_length_range"]
        assert frac >= 0.90, f"length overlap {frac} below the preregistered 0.90 gate"

    def test_wide_split_is_the_declared_length_control(self, splits):
        bench, sp = splits
        rep = bench.overlap_report(sp)
        # It is meant to fail the length gate; that is what makes it a control.
        assert rep["splits"]["test_ood_wide"]["fraction_within_train_length_range"] < 0.90
        assert set(sp["test_ood_wide"].difficulty.tolist()) <= {2, 3}

    def test_no_duplicate_items_within_a_split(self, splits):
        _, sp = splits
        for name, split in sp.items():
            rows = {tuple(r) for r in split.x.tolist()}
            assert len(rows) == len(split), f"{name} contains duplicates"

    def test_generation_is_deterministic_in_the_data_seed(self):
        b = NestedReduction(max_seq_len=40)
        a1 = b.generate("train", 200, seed=5)
        a2 = b.generate("train", 200, seed=5)
        a3 = b.generate("train", 200, seed=6)
        assert torch.equal(a1.x, a2.x) and torch.equal(a1.y, a2.y)
        assert not torch.equal(a1.x, a3.x)

    def test_splits_do_not_shift_when_another_split_is_resized(self):
        b = NestedReduction(max_seq_len=40)
        s1 = b.build_all({"train": 500, "test_id": 100}, data_seed=3)
        s2 = b.build_all({"train": 500, "test_id": 400}, data_seed=3)
        assert torch.equal(s1["train"].x, s2["train"].x)


class TestGraphPathPlanning:
    @pytest.fixture(scope="class")
    def splits(self):
        b = GraphPathPlanning()
        return b, b.build_all(
            {"train": 2000, "val_id": 300, "test_id": 500, "test_ood_far": 500},
            data_seed=17)

    def test_every_item_has_identical_length(self, splits):
        """This benchmark removes the length confound entirely, by construction."""
        bench, sp = splits
        for _name, split in sp.items():
            assert split.x.shape[1] == bench.seq_len
            assert int(split.lengths.min()) == int(split.lengths.max()) == bench.seq_len

    def test_valid_moves_are_exactly_the_optimal_ones(self, splits):
        """Re-derive optimal moves by BFS on the stored adjacency."""
        bench, sp = splits
        for name, split in sp.items():
            adj = split.meta["adjacency"]
            for i in range(0, len(split), 23):
                A = adj[i]
                start = int(split.meta["start"][i])
                goal = int(split.meta["goal"][i])
                dist = [-1] * bench.n_nodes
                dist[goal] = 0
                q = deque([goal])
                while q:
                    u = q.popleft()
                    for v in range(bench.n_nodes):
                        if A[u, v] and dist[v] < 0:
                            dist[v] = dist[u] + 1
                            q.append(v)
                assert dist[start] == int(split.difficulty[i])
                expected = {v for v in range(bench.n_nodes)
                            if A[start, v] and dist[v] == dist[start] - 1}
                got = set(torch.nonzero(split.y_valid[i]).flatten().tolist())
                assert got == expected, f"{name}[{i}]: {got} != {expected}"

    def test_distance_is_held_out(self, splits):
        _, sp = splits
        assert set(sp["train"].difficulty.tolist()) <= {1, 2, 3}
        assert min(sp["test_ood_far"].difficulty.tolist()) >= 4

    def test_canonical_label_is_always_a_valid_move(self, splits):
        _, sp = splits
        for split in sp.values():
            idx = torch.arange(len(split))
            assert bool(split.y_valid[idx, split.y].all())

    def test_rollout_scores_a_perfect_oracle_at_one(self, splits):
        """An oracle that always plays an optimal move must reach every goal."""
        bench, sp = splits
        split = sp["test_id"]
        adjacency = split.meta["adjacency"]
        goals = split.meta["goal"]

        def oracle(x: torch.Tensor) -> torch.Tensor:
            """Decode the graph from the tokens and play an optimal move.

            Reading the graph out of the input rather than out of the metadata
            also checks that the encoding actually carries it.
            """
            out = []
            for row in x:
                toks = row.tolist()
                adj = [[False] * bench.n_nodes for _ in range(bench.n_nodes)]
                for k in range(1, 1 + 2 * bench.n_edges, 2):
                    u, v = toks[k] - NODE_BASE, toks[k + 1] - NODE_BASE
                    adj[u][v] = adj[v][u] = True
                cur = toks[-2] - NODE_BASE
                goal = toks[-1] - NODE_BASE
                dist = [-1] * bench.n_nodes
                dist[goal] = 0
                q = deque([goal])
                while q:
                    u = q.popleft()
                    for v in range(bench.n_nodes):
                        if adj[u][v] and dist[v] < 0:
                            dist[v] = dist[u] + 1
                            q.append(v)
                nxt = next((v for v in range(bench.n_nodes)
                            if adj[cur][v] and dist[v] == dist[cur] - 1), cur)
                out.append(nxt)
            return torch.tensor(out)

        # Restrict to a small slice: the oracle is deliberately slow and exact.
        small = type(split)(
            name="slice", x=split.x[:16], y=split.y[:16],
            lengths=split.lengths[:16], difficulty=split.difficulty[:16],
            y_valid=split.y_valid[:16],
            meta={"adjacency": adjacency[:16], "goal": goals[:16],
                  "start": split.meta["start"][:16]})
        m = bench.evaluate_rollout(oracle, small)
        assert m["constraint_violation_rate"] == 0.0
        assert m["goal_completion_rate"] == 1.0
        assert m["plan_optimality_rate"] == 1.0
