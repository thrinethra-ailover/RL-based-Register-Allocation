import networkx as nx
import random
import time
import pandas as pd

# ---------- Parameters ----------
n = 50  # number of variables (nodes)
p = 0.02  # edge probability (graph density)
K = 4  # number of registers
num_runs = 100  # how many random graphs to simulate


# ---------- Functions ----------

def generate_graph(n, p):
    """
    Generate a random interference graph using Erdos-Renyi model
    """
    G = nx.erdos_renyi_graph(n, p)
    # rename nodes to variable names: v0, v1, ...
    mapping = {i: f'v{i}' for i in G.nodes()}
    G = nx.relabel_nodes(G, mapping)
    return G


def greedy_register_allocation(G, K):
    """
    Greedy graph coloring (register allocation)
    Returns: number of spilled variables, allocation dictionary, node features
    """
    allocation = {}
    spills = 0
    node_features = {}

    # Sort nodes by degree descending (heuristic: high-degree first)
    nodes_sorted = sorted(G.nodes(), key=lambda x: G.degree[x], reverse=True)

    for node in nodes_sorted:
        neighbor_regs = {allocation.get(neigh) for neigh in G.neighbors(node) if neigh in allocation}
        # Find first available register
        assigned = False
        for reg in range(1, K + 1):
            if reg not in neighbor_regs:
                allocation[node] = reg
                assigned = True
                break
        if not assigned:
            allocation[node] = 'SPILL'
            spills += 1

        # store features for AI training
        node_features[node] = {
            'degree': G.degree[node],
            'num_neighbors_allocated': len(neighbor_regs),
            'assigned_register': allocation[node]
        }

    return spills, allocation, node_features


# ---------- Simulation ----------

total_spills = 0
total_time = 0
all_features = []

for run in range(num_runs):
    G = generate_graph(n, p)
    start = time.time()
    spills, allocation, node_feats = greedy_register_allocation(G, K)
    elapsed = (time.time() - start) * 1000  # ms
    total_spills += spills
    total_time += elapsed
    # collect features
    for feat in node_feats.values():
        all_features.append(feat)

avg_spills = total_spills / num_runs
avg_time_ms = total_time / num_runs

print(f"n={n} p={p} K={K} -> avg_spills={avg_spills:.2f} avg_time_ms={avg_time_ms:.3f}")

# Optional: save node features to CSV for future AI training
df_features = pd.DataFrame(all_features)
df_features.to_csv("node_features.csv", index=False)
print("Node features saved to node_features.csv")
