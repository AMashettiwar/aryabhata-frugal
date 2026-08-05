"""Graph Path Planning (GPP-12) — the replication benchmark, planning family.

An item presents an undirected graph as a shuffled edge list, then a query, and
asks for the next node on a shortest path:

    [CLS] 4 9 2 7 ... [QUERY] 3 11   ->   any neighbour v of 3 with d(v,11) = d(3,11)-1

The complexity axis is the **shortest-path distance** between start and goal.
Training draws distances 1-3; the held-out split draws 4-5.

Why this task is in the suite
-----------------------------
It replicates the primary hypothesis in a second task family under a design
that removes the confound the primary benchmark can only mitigate. Every item
has an identical token count — the graph always has the same number of edges —
so training and OOD items are *exactly* the same length and differ only in how
many reduction steps the answer requires. Any depth effect here cannot be a
length effect.

Ties are handled honestly. Several first moves are often equally optimal, so the
generator emits the full set of optimal moves as ``y_valid``; training uses a
soft target over that set and scoring credits any member. Grading against one
arbitrarily chosen tie-break would understate every model, and would understate
them unequally depending on how each breaks ties.

Beyond next-move accuracy the benchmark supports full rollout evaluation
(:meth:`GraphPathPlanning.evaluate_rollout`), which reports goal-completion,
plan validity, optimality and constraint violations by repeatedly querying the
model from its own predicted position.
"""
from __future__ import annotations

__all__ = ["GraphPathPlanning"]

import random
from collections import deque
from collections.abc import Sequence
from typing import Callable, ClassVar

import torch

from foundry.benchmarks.base import Benchmark, Split, TaskMeta

PAD_ID = 0
CLS_ID = 1
QUERY_ID = 2
NODE_BASE = 3


class GraphPathPlanning(Benchmark):
    """Shortest-path next-move prediction with held-out path lengths."""

    ood_splits = ("test_ood_far",)

    #: (min_distance, max_distance) per split.
    SPLIT_SPEC: ClassVar[dict[str, tuple[int, int]]] = {
        "train":        (1, 3),
        "val_id":       (1, 3),
        "test_id":      (1, 3),
        "test_ood_far": (4, 6),
    }

    def __init__(self, n_nodes: int = 12, n_extra_edges: int = 3):
        self.n_nodes = n_nodes
        # A spanning tree (n-1 edges) plus a fixed number of extra edges. Fixing
        # the count is what makes every item exactly the same length.
        self.n_edges = (n_nodes - 1) + n_extra_edges
        self.seq_len = 1 + 2 * self.n_edges + 1 + 2
        self.chance_accuracy = 1.0 / n_nodes
        self.meta = TaskMeta(
            name=f"graph_path_planning_{n_nodes}",
            task_family="planning",
            vocab_size=NODE_BASE + n_nodes,
            max_seq_len=self.seq_len,
            n_classes=n_nodes,
            pad_id=PAD_ID,
            cls_id=CLS_ID,
            description=(
                "Predict the next node on a shortest path in a graph given as a "
                "shuffled edge list. Complexity axis is path distance; distances "
                "4-6 are held out. All items have identical token length."
            ),
        )

    # ------------------------------------------------------------------
    def _random_graph(self, rng: random.Random) -> list[tuple[int, int]]:
        """Random spanning tree plus extra edges, so the graph is connected."""
        nodes = list(range(self.n_nodes))
        rng.shuffle(nodes)
        edges: set[tuple[int, int]] = set()
        for i in range(1, self.n_nodes):
            j = rng.randrange(i)
            a, b = nodes[i], nodes[j]
            edges.add((min(a, b), max(a, b)))
        while len(edges) < self.n_edges:
            a, b = rng.sample(range(self.n_nodes), 2)
            edges.add((min(a, b), max(a, b)))
        return sorted(edges)

    def _adjacency(self, edges: Sequence[tuple[int, int]]) -> list[list[int]]:
        adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        return adj

    def _bfs(self, adj: Sequence[Sequence[int]], src: int) -> list[int]:
        dist = [-1] * self.n_nodes
        dist[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def _encode(self, edges: Sequence[tuple[int, int]], start: int, goal: int,
                rng: random.Random) -> list[int]:
        shuffled = list(edges)
        rng.shuffle(shuffled)
        toks = [CLS_ID]
        for a, b in shuffled:
            if rng.random() < 0.5:
                a, b = b, a          # endpoint order carries no information
            toks += [NODE_BASE + a, NODE_BASE + b]
        toks += [QUERY_ID, NODE_BASE + start, NODE_BASE + goal]
        return toks

    # ------------------------------------------------------------------
    def generate(self, split: str, n: int, seed: int) -> Split:
        if split not in self.SPLIT_SPEC:
            raise KeyError(f"unknown split {split!r}; "
                           f"available: {sorted(self.SPLIT_SPEC)}")
        d_lo, d_hi = self.SPLIT_SPEC[split]
        rng = random.Random(seed)

        xs: list[list[int]] = []
        ys: list[int] = []
        diffs: list[int] = []
        valid_rows, adj_rows = [], []
        attempts, max_attempts = 0, n * 200
        while len(xs) < n and attempts < max_attempts:
            attempts += 1
            edges = self._random_graph(rng)
            adj = self._adjacency(edges)
            goal = rng.randrange(self.n_nodes)
            dist = self._bfs(adj, goal)
            candidates = [u for u in range(self.n_nodes)
                          if d_lo <= dist[u] <= d_hi]
            if not candidates:
                continue
            start = rng.choice(candidates)

            # Every neighbour one step closer to the goal is an optimal move.
            valid = torch.zeros(self.n_nodes, dtype=torch.bool)
            for v in adj[start]:
                if dist[v] == dist[start] - 1:
                    valid[v] = True
            if not bool(valid.any()):  # pragma: no cover - BFS guarantees one
                continue

            adj_mat = torch.zeros(self.n_nodes, self.n_nodes, dtype=torch.bool)
            for a, b in edges:
                adj_mat[a, b] = adj_mat[b, a] = True

            xs.append(self._encode(edges, start, goal, rng))
            ys.append(int(torch.nonzero(valid)[0]))
            diffs.append(dist[start])
            valid_rows.append(valid)
            adj_rows.append(adj_mat)

        if len(xs) < n:
            raise RuntimeError(
                f"{split}: generated only {len(xs)}/{n} items for distance range "
                f"{d_lo}-{d_hi}; the graph may be too dense to reach that distance")

        x = torch.tensor(xs, dtype=torch.long)
        starts = x[:, -2] - NODE_BASE
        goals = x[:, -1] - NODE_BASE
        return Split(
            name=split,
            x=x,
            y=torch.tensor(ys, dtype=torch.long),
            lengths=torch.full((len(xs),), self.seq_len, dtype=torch.long),
            difficulty=torch.tensor(diffs, dtype=torch.long),
            is_ood=split in self.ood_splits,
            y_valid=torch.stack(valid_rows),
            meta={"distance_range": [d_lo, d_hi], "seed": seed,
                  "adjacency": torch.stack(adj_rows),
                  "start": starts, "goal": goals},
        )

    # ------------------------------------------------------------------
    def evaluate_rollout(self, predict_next: Callable[[torch.Tensor], torch.Tensor],
                         split: Split, max_steps: int = 12,
                         batch_size: int = 256) -> dict[str, float]:
        """Roll the model's own predictions forward into a complete plan.

        At each step the query is rewritten to start from the model's previous
        prediction and the model is asked again, so errors compound exactly as
        they would in deployment. Reports the four planning metrics required by
        the protocol.

        ``predict_next`` maps a batch of token tensors to predicted node ids.
        """
        n = len(split)
        adjacency: torch.Tensor = split.meta["adjacency"]
        goals: torch.Tensor = split.meta["goal"]
        optimal_len = split.difficulty

        reached = torch.zeros(n, dtype=torch.bool)
        violated = torch.zeros(n, dtype=torch.bool)
        steps_taken = torch.zeros(n, dtype=torch.long)

        for lo in range(0, n, batch_size):
            hi = min(lo + batch_size, n)
            x = split.x[lo:hi].clone()
            adj = adjacency[lo:hi]
            goal = goals[lo:hi]
            cur = x[:, -2] - NODE_BASE
            live = torch.ones(hi - lo, dtype=torch.bool)
            for _ in range(max_steps):
                if not bool(live.any()):
                    break
                x[:, -2] = cur + NODE_BASE
                nxt = predict_next(x).to(torch.long)
                idx = torch.arange(hi - lo)
                # A move is legal only along an existing edge.
                legal = adj[idx, cur, nxt]
                newly_illegal = live & ~legal
                violated[lo:hi] |= newly_illegal
                live = live & legal
                cur = torch.where(live, nxt, cur)
                steps_taken[lo:hi] += live.long()
                at_goal = live & (cur == goal)
                reached[lo:hi] |= at_goal
                live = live & ~at_goal

        optimal = reached & (steps_taken == optimal_len)
        return {
            "goal_completion_rate": float(reached.float().mean()),
            "valid_plan_rate": float((~violated).float().mean()),
            "plan_optimality_rate": float(optimal.float().mean()),
            "constraint_violation_rate": float(violated.float().mean()),
            "mean_steps_when_reached": (
                float(steps_taken[reached].float().mean()) if bool(reached.any()) else 0.0),
            "mean_optimal_steps": float(optimal_len.float().mean()),
        }
