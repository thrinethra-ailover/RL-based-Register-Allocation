import random
import time
import pandas as pd

# ---------- Baseline register allocator ----------

def simplify_and_color(interference_adj, K, spill_costs=None, spill_selection="cost_degree"):
    t0 = time.perf_counter()

    adj = {n: set(neighs) for n, neighs in interference_adj.items()}
    nodes = set(adj.keys())
    if spill_costs is None:
        spill_costs = {n: 1.0 for n in nodes}

    stack = []
    removed = set()

    def pick_spill_node():
        if spill_selection == "random":
            return random.choice(list(nodes - removed))
        elif spill_selection == "degree":
            best = max(nodes - removed, key=lambda n: len(adj[n]))
            return best
        else:  # cost_degree
            best = None
            best_metric = float("inf")
            for n in nodes - removed:
                deg = len(adj[n])
                metric = spill_costs.get(n, 1.0) / max(1, deg)
                if metric < best_metric:
                    best_metric = metric
                    best = n
            return best

    while len(removed) < len(nodes):
        low_deg_nodes = [n for n in nodes - removed if len(adj[n]) < K]
        if low_deg_nodes:
            for n in low_deg_nodes:
                stack.append((n, False))
                removed.add(n)
                for m in adj[n]:
                    adj[m].discard(n)
                adj[n].clear()
            continue
        n = pick_spill_node()
        stack.append((n, True))
        removed.add(n)
        for m in adj[n]:
            adj[m].discard(n)
        adj[n].clear()

    allocation = {}
    spilled = set()
    original_adj = {n: set(neighs) for n, neighs in interference_adj.items()}

    while stack:
        n, was_potential_spill = stack.pop()
        used_colors = {allocation.get(neigh) for neigh in original_adj.get(n, set()) if neigh in allocation}
        assigned = next((c for c in range(K) if c not in used_colors), None)
        if assigned is None:
            spilled.add(n)
        else:
            allocation[n] = assigned

    t1 = time.perf_counter()
    stats = {
        "nodes_total": len(nodes),
        "nodes_assigned": len(allocation),
        "nodes_spilled": len(spilled),
        "time_sec": t1 - t0
    }
    return allocation, spilled, stats

# ---------- Utilities ----------

def random_interference_graph(n, p=0.2, seed=None):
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

# ---------- Simulation for multiple K and p ----------

n = 50                 # number of variables
K_values = [2, 3, 4, 5]  # registers to test
p_values = [0.05, 0.08, 0.1, 0.2]  # edge densities to test
trials = 50            # number of trials per (K,p)

results = []

for p in p_values:
    for K in K_values:
        total_spills = 0
        total_time = 0.0
        for t in range(trials):
            g = random_interference_graph(n, p, seed=t + 1234)
            spill_costs = {v: (10.0 if v % 7 == 0 else 1.0) for v in g.keys()}
            alloc, sp, st = simplify_and_color(g, K, spill_costs=spill_costs)
            total_spills += st["nodes_spilled"]
            total_time += st["time_sec"]
        avg_spills = total_spills / trials
        avg_time_ms = (total_time / trials) * 1000
        results.append({
            "n": n, "p": p, "K": K,
            "avg_spills": round(avg_spills,2),
            "avg_time_ms": round(avg_time_ms,3)
        })
        print(f"n={n} p={p} K={K} -> avg_spills={avg_spills:.2f}, avg_time_ms={avg_time_ms:.3f}")

# ---------- Save results ----------
df = pd.DataFrame(results)
df.to_csv("baseline_register_allocation_results.csv", index=False)
print("Results saved to baseline_register_allocation_results.csv")
