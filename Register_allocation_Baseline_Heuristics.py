import random
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------Baseline register allocator with extensions----------
def simplify_and_color(interference_adj, K, spill_costs=None, spill_selection="cost_degree"):
    t0 = time.perf_counter()
    adj = {n: set(neighs) for n, neighs in interference_adj.items()}
    nodes = set(adj.keys())

    if spill_costs is None:
        spill_costs = {n: 1.0 for n in nodes}

    stack = []
    removed = set()

    def pick_spill_node():
        remaining = nodes - removed
        if not remaining:
            return None

        if spill_selection == "random":
            return random.choice(list(remaining))

        elif spill_selection == "degree":
            return max(remaining, key=lambda n: len(adj[n]))

        elif spill_selection == "high_cost":
            return max(remaining, key=lambda n: spill_costs.get(n, 1.0))

        elif spill_selection == "hybrid":
            return min(remaining, key=lambda n: spill_costs.get(n, 1.0) / (len(adj[n]) + 1))

        else:  # default cost/degree
            best = None
            best_metric = float("inf")
            for n in remaining:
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
        if n is None:
            break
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
        "success_ratio": round(len(allocation) / len(nodes), 3),
        "avg_degree": round(np.mean([len(v) for v in interference_adj.values()]), 3),
        "time_sec": t1 - t0
    }
    return allocation, spilled, stats


# --------- Random interference graph generator --------
def random_interference_graph(n, p=0.2, seed=None):
    if seed is not None:
        random.seed(seed)
    nodes = list(range(n))
    adj = {i: set() for i in nodes}
    for i in range(n):
        for j in range(i + 1, n):
            if random.random() < p:
                adj[i].add(j)
                adj[j].add(i)
    return adj


# ---------- Simulation for multiple K and p ----------
n = 50
K_values = [2, 3, 4, 5, 6]
p_values = [0.05, 0.1, 0.15, 0.2]
spill_strategies = ["cost_degree", "high_cost", "hybrid"]
trials = 30

results = []

for strategy in spill_strategies:
    for p in p_values:
        for K in K_values:
            total_spills = total_time = total_ratio = total_deg = 0.0
            for t in range(trials):
                g = random_interference_graph(n, p, seed=t + 1234)
                spill_costs = {v: (10.0 if v % 7 == 0 else 1.0) for v in g.keys()}
                _, spilled, st = simplify_and_color(g, K, spill_costs=spill_costs, spill_selection=strategy)
                total_spills += st["nodes_spilled"]
                total_ratio += st["success_ratio"]
                total_time += st["time_sec"]
                total_deg += st["avg_degree"]

            avg_spills = total_spills / trials
            avg_time_ms = (total_time / trials) * 1000
            avg_ratio = total_ratio / trials
            avg_deg = total_deg / trials

            results.append({
                "strategy": strategy,
                "n": n, "p": p, "K": K,
                "avg_spills": round(avg_spills, 2),
                "avg_time_ms": round(avg_time_ms, 3),
                "avg_degree": round(avg_deg, 3),
                "success_ratio": round(avg_ratio, 3)
            })

            print(f"[{strategy}] p={p:.2f} K={K} -> "
                  f"spills={avg_spills:.2f}, time={avg_time_ms:.2f} ms, success={avg_ratio:.2f}, degree={avg_deg:.2f}")

# ---------- Save results ----------
df = pd.DataFrame(results)
df.to_csv("enhanced_register_allocation_results.csv", index=False)
print("\n✅ Results saved to enhanced_register_allocation_results.csv")


# ---------- Visualization ----------
plt.figure(figsize=(10, 6))
for strategy in spill_strategies:
    subset = df[df["strategy"] == strategy]
    for p in p_values:
        data = subset[subset["p"] == p]
        plt.plot(data["K"], data["avg_spills"], marker="o", label=f"{strategy} (p={p})")
plt.title("Average Spills vs Registers (K)")
plt.xlabel("Number of Registers (K)")
plt.ylabel("Average Spills")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
