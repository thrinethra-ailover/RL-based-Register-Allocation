# baseline_register_allocator.py
# Baseline register allocator: simplify + potential-spill selection + greedy coloring
# Usage: run as a script to see examples and a small benchmark.

import random
import time
from collections import defaultdict, deque

def simplify_and_color(interference_adj, K, spill_costs=None, spill_selection="cost_degree"):
    """
    Perform a baseline graph-coloring register allocation.
    Args:
        interference_adj: dict[node] -> set(neighbors). Node ids can be any hashable.
        K: number of physical registers (colors).
        spill_costs: dict[node] -> positive float, higher = more expensive to spill. If None, assume 1.0 for all.
        spill_selection: which heuristic to pick when forced to pick a node to remove:
            - "cost_degree": choose node with minimum (spill_cost / max(1, degree))  i.e. cheap per-degree first
            - "degree": choose node with maximum degree
            - "random": random choice
    Returns:
        allocation: dict[node] -> register index (0..K-1) for nodes assigned a register (not spilled)
        spilled: set(nodes) decided to spill (either marked or actually couldn't be colored)
        stats: dict with stats (nodes_pushed_count, nodes_spilled_count, time_sec)
    Notes:
        This function does not insert spill code; it reports spills. To complete allocation,
        spilled variables must be rewritten into loads/stores and allocation re-run.
    """
    t0 = time.perf_counter()

    # copy graph so we can mutate degrees
    adj = {n: set(neighs) for n, neighs in interference_adj.items()}
    nodes = set(adj.keys())
    if spill_costs is None:
        spill_costs = {n: 1.0 for n in nodes}
    else:
        # ensure all nodes have entry
        for n in nodes:
            spill_costs.setdefault(n, 1.0)

    stack = []  # tuples (node, was_potential_spill_bool)
    removed = set()

    # Helper to pick a node to remove when no degree < K node exists
    def pick_spill_node():
        if spill_selection == "random":
            return random.choice(list(nodes - removed))
        elif spill_selection == "degree":
            # pick node with maximum degree
            best = None
            best_deg = -1
            for n in nodes - removed:
                d = len(adj[n])
                if d > best_deg:
                    best_deg = d
                    best = n
            return best
        else:  # "cost_degree" default: pick min(spill_cost/degree)
            best = None
            best_metric = float("inf")
            for n in nodes - removed:
                deg = len(adj[n])
                metric = spill_costs.get(n, 1.0) / max(1, deg)
                if metric < best_metric:
                    best_metric = metric
                    best = n
            return best

    # Simplify phase: remove nodes
    while len(removed) < len(nodes):
        progress = False
        # find nodes with degree < K
        low_deg_nodes = [n for n in nodes - removed if len(adj[n]) < K]
        if low_deg_nodes:
            for n in low_deg_nodes:
                # push n (not potential spill)
                stack.append((n, False))
                removed.add(n)
                # remove n from neighbors
                for m in adj[n]:
                    adj[m].discard(n)
                adj[n].clear()
                progress = True
            continue
        # no low-degree node: pick a node to potentially spill
        n = pick_spill_node()
        if n is None:
            break
        stack.append((n, True))  # mark as potential spill
        removed.add(n)
        for m in adj[n]:
            adj[m].discard(n)
        adj[n].clear()
        # continue loop

    # Color assignment phase
    allocation = {}
    spilled = set()
    # Reconstruct original adjacency for checking neighbor colors
    original_adj = {n: set(neighs) for n, neighs in interference_adj.items()}

    while stack:
        n, was_potential_spill = stack.pop()
        used_colors = set()
        for neigh in original_adj.get(n, ()):
            if neigh in allocation:
                used_colors.add(allocation[neigh])
        # pick lowest available color
        assigned = None
        for c in range(K):
            if c not in used_colors:
                assigned = c
                break
        if assigned is None:
            # couldn't color: must spill (real spill)
            spilled.add(n)
        else:
            allocation[n] = assigned
            # if previously marked potential spill but assigned successfully, it's fine.

    t1 = time.perf_counter()
    stats = {
        "nodes_total": len(nodes),
        "nodes_assigned": len(allocation),
        "nodes_spilled": len(spilled),
        "time_sec": t1 - t0
    }
    return allocation, spilled, stats


# Utilities for testing / generating graphs
def build_interference_from_live_ranges(live_ranges):
    """
    Given live_ranges: dict[var] -> list of (start, end) program points (inclusive start, exclusive end),
    produce an interference graph: two vars interfere if any of their intervals overlap.
    This is a simple interval overlap approach (works for straight-line code or per-basic-block).
    """
    vars = list(live_ranges.keys())
    adj = {v: set() for v in vars}
    for i, a in enumerate(vars):
        for b in vars[i+1:]:
            ranges_a = live_ranges[a]
            ranges_b = live_ranges[b]
            overlap = False
            for sa, ea in ranges_a:
                for sb, eb in ranges_b:
                    if sa < eb and sb < ea:  # overlap
                        overlap = True
                        break
                if overlap:
                    break
            if overlap:
                adj[a].add(b)
                adj[b].add(a)
    return adj


def random_interference_graph(n, p=0.2, seed=None):
    """
    Generate a random undirected interference graph with n nodes where each possible edge
    exists with probability p (Erdos-Renyi). Returns adjacency dict.
    """
    if seed is not None:
        random.seed(seed)
    nodes = list(range(n))
    adj = {i: set() for i in nodes}
    for i in range(n):
        for j in range(i+1, n):
            if random.random() < p:
                adj[i].add(j)
                adj[j].add(i)
    return adj


# Example and small benchmark
if __name__ == "__main__":
    # Example 1: Tiny live ranges -> interference graph
    live_ranges = {
        "a": [(0, 5)],
        "b": [(3, 7)],
        "c": [(6, 10)],
        "d": [(2, 4)],
        "e": [(8, 12)],
    }
    # a overlaps b and d; b overlaps a and c; c overlaps b and e; etc.
    adj = build_interference_from_live_ranges(live_ranges)
    print("Interference graph (example):", adj)
    allocation, spilled, stats = simplify_and_color(adj, K=2, spill_selection="cost_degree")
    print("Allocation:", allocation)
    print("Spilled:", spilled)
    print("Stats:", stats)
    print()

    # Example 2: Small random graphs with different K; and timing
    def trial(n, p, K, trials=10):
        total_spills = 0
        total_time = 0.0
        for t in range(trials):
            g = random_interference_graph(n, p, seed=t + 1234)
            # optional: set higher spill cost for lower-index nodes to simulate frequently used vars
            spill_costs = {v: (10.0 if v % 7 == 0 else 1.0) for v in g.keys()}
            alloc, sp, st = simplify_and_color(g, K, spill_costs=spill_costs)
            total_spills += st["nodes_spilled"]
            total_time += st["time_sec"]
        print(f"n={n} p={p} K={K} -> avg_spills={total_spills/trials:.2f} avg_time_ms={(total_time/trials)*1000:.3f}")

    # Run a tiny benchmark
    for K in [2, 3, 4]:
        trial(n=50, p=0.08, K=K, trials=20)
