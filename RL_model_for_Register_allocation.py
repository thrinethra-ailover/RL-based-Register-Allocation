import random
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from collections import deque

# ----------------------------
# Smart RL Register Allocator
# ----------------------------

class SimpleRLAllocator:
    def __init__(self, state_size=10, action_size=100, hidden_size=50, lr=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.lr = lr

        # Simple neural network
        self.model = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        # Experience replay
        self.memory = deque(maxlen=2000)
        self.batch_size = 32

        # Exploration
        self.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995

        # Tracking
        self.success_rates = []
        self.losses = []

        print("🤖 Simple RL Register Allocator Ready")

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state, available_actions):
        if np.random.random() <= self.epsilon:
            return random.choice(available_actions)

        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor).numpy()[0]

        # Only consider available actions
        valid_q = [q_values[a] for a in available_actions if a < len(q_values)]
        if valid_q:
            best_idx = np.argmax(valid_q)
            return available_actions[best_idx]
        return random.choice(available_actions)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.BoolTensor(dones)

        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze()

        with torch.no_grad():
            next_q = self.model(next_states).max(1)[0]
            target_q = rewards + (0.95 * next_q * ~dones)

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()

    def generate_challenging_graph(self, n, p=0.35):
        """Generate more challenging interference graphs"""
        graph = {i: set() for i in range(n)}

        # Create clusters with high connectivity
        cluster_size = max(8, n // 10)
        for cluster_start in range(0, n, cluster_size):
            cluster_end = min(cluster_start + cluster_size, n)
            for i in range(cluster_start, cluster_end):
                for j in range(i + 1, cluster_end):
                    if random.random() < p * 1.5:  # Higher density within clusters
                        graph[i].add(j)
                        graph[j].add(i)

        # Add cross-cluster connections
        for i in range(n):
            # Connect to nodes in other clusters
            for _ in range(3):  # Fixed number of cross-cluster connections
                j = random.randint(0, n - 1)
                if i != j and j not in graph[i] and random.random() < p:
                    graph[i].add(j)
                    graph[j].add(i)

        return graph

    def get_spill_costs(self, n):
        """Different variables have different importance - more variation"""
        costs = {}
        for i in range(n):
            if i % 7 == 0:
                costs[i] = 15.0  # Very important variables
            elif i % 3 == 0:
                costs[i] = 8.0   # Important variables
            elif i % 2 == 0:
                costs[i] = 3.0   # Medium importance
            else:
                costs[i] = 1.0   # Low importance
        return costs

    def get_state_features(self, graph, K, remaining_nodes, allocated, spill_costs):
        """Extract important features about current situation"""
        if not remaining_nodes:
            return np.zeros(self.state_size)

        degrees = [len(graph[node]) for node in remaining_nodes]
        costs = [spill_costs[node] for node in remaining_nodes]

        features = [
            len(remaining_nodes) / len(graph),  # Progress
            max(degrees) / (K + 1) if degrees else 0,  # Max degree
            np.mean(degrees) / (K + 1) if degrees else 0,  # Avg degree
            len([d for d in degrees if d >= K]) / len(remaining_nodes) if remaining_nodes else 0,  # Pressure
            np.mean(costs) / 15.0 if costs else 0,  # Avg cost (normalized to max cost)
            len(allocated) / len(graph),  # Allocation progress
            K / 6.0,  # Register pressure (normalized)
            min(degrees) / (K + 1) if degrees else 0,  # Min degree
            np.std(degrees) / (K + 1) if len(degrees) > 1 else 0,  # Degree spread
            len(remaining_nodes) / K,  # Remaining pressure
        ]

        # Ensure fixed size
        while len(features) < self.state_size:
            features.append(0.0)

        return np.array(features[:self.state_size], dtype=np.float32)

    def allocate_registers(self, graph, K, spill_costs=None, training=True):
        """Main allocation using RL for smart spilling"""
        if spill_costs is None:
            spill_costs = {node: 1.0 for node in graph}

        working_graph = {node: set(neighbors) for node, neighbors in graph.items()}
        nodes = set(graph.keys())
        stack = []
        removed = set()
        allocation = {}
        spilled = set()

        experiences = []

        # Build stack with RL-guided spills
        while nodes - removed:
            # First try to remove low-degree nodes
            low_degree_nodes = [node for node in nodes - removed if len(working_graph[node]) < K]

            if low_degree_nodes:
                # Process a few at a time
                for node in low_degree_nodes[:2]:  # Smaller batch for harder problems
                    stack.append((node, False))  # Not a spill
                    removed.add(node)
                    for neighbor in working_graph[node]:
                        working_graph[neighbor].discard(node)
                    working_graph[node].clear()
            else:
                # Need to spill - use RL to choose
                remaining_nodes = list(nodes - removed)

                # Limit to most promising candidates
                if len(remaining_nodes) > self.action_size:
                    # Sort by degree/cost ratio for better candidates
                    remaining_nodes.sort(key=lambda n: len(working_graph[n]) / max(1, spill_costs[n]), reverse=True)
                    remaining_nodes = remaining_nodes[:self.action_size]

                state = self.get_state_features(working_graph, K, remaining_nodes, allocation, spill_costs)
                available_actions = list(range(len(remaining_nodes)))

                action_idx = self.act(state, available_actions)
                chosen_node = remaining_nodes[action_idx]

                stack.append((chosen_node, True))  # Potential spill
                removed.add(chosen_node)
                spilled.add(chosen_node)  # Mark as spilled immediately

                # Remove from graph
                for neighbor in working_graph[chosen_node]:
                    working_graph[neighbor].discard(chosen_node)
                working_graph[chosen_node].clear()

                # Better reward calculation
                node_degree = len(graph[chosen_node])
                node_cost = spill_costs[chosen_node]

                # Reward based on strategic value
                if node_degree >= K * 1.2 and node_cost <= 5.0:
                    reward = 0.8  # Good strategic spill
                elif node_degree >= K:
                    reward = 0.3  # Necessary spill
                else:
                    reward = -0.5  # Bad spill - low degree

                next_state = self.get_state_features(working_graph, K, nodes - removed, allocation, spill_costs)
                experiences.append((state, action_idx, reward, next_state, False))

        # Color the stack - spilled nodes don't get colored
        necessary_spills = 0
        unnecessary_spills = 0
        temp_allocation = {}

        while stack:
            node, was_spill_candidate = stack.pop()

            # Skip spilled nodes
            if node in spilled:
                if was_spill_candidate:
                    necessary_spills += 1
                else:
                    unnecessary_spills += 1
                continue

            used_colors = set()
            for neighbor in graph[node]:
                if neighbor in temp_allocation:
                    used_colors.add(temp_allocation[neighbor])

            # Try to assign register
            for color in range(K):
                if color not in used_colors:
                    temp_allocation[node] = color
                    allocation[node] = color
                    break
            else:
                # Couldn't color - must spill
                spilled.add(node)
                if was_spill_candidate:
                    necessary_spills += 1
                else:
                    unnecessary_spills += 1

        success_ratio = len(allocation) / len(graph)
        total_spills = len(spilled)
        spill_efficiency = 1.0 - (unnecessary_spills / max(1, total_spills))

        stats = {
            'success_ratio': success_ratio,
            'total_spills': total_spills,
            'necessary_spills': necessary_spills,
            'unnecessary_spills': unnecessary_spills,
            'spill_efficiency': spill_efficiency
        }

        return allocation, spilled, stats, experiences

    def train(self, num_episodes=100):
        """Training with progressively harder problems"""
        print(f"📚 Training on {num_episodes} episodes...")

        for episode in range(num_episodes):
            # Progressive difficulty
            if episode < 30:
                size = random.randint(30, 50)
                K = 3
                p = 0.25
            elif episode < 70:
                size = random.randint(40, 70)
                K = 4
                p = 0.3
            else:
                size = random.randint(50, 80)
                K = 4
                p = 0.35

            graph = self.generate_challenging_graph(size, p)
            spill_costs = self.get_spill_costs(size)

            allocation, spilled, stats, experiences = self.allocate_registers(
                graph, K, spill_costs, training=True
            )

            # Learn from experiences
            for exp in experiences:
                self.remember(*exp)

            loss = self.replay()

            # Track progress
            self.success_rates.append(stats['success_ratio'])
            self.losses.append(loss)

            if episode % 20 == 0:
                recent_success = np.mean(self.success_rates[-20:]) if len(self.success_rates) >= 20 else stats['success_ratio']
                print(f"📊 Episode {episode}: Success = {recent_success:.3f}, Epsilon = {self.epsilon:.3f}")

        print("✅ Training completed!")
        return self.success_rates

    def compare_with_baseline(self, num_tests=50):
        """Compare with baseline heuristic on challenging problems"""
        print("\n🔬 Comparing with baseline on challenging problems...")

        rl_results = []
        baseline_results = []
        rl_times = []
        baseline_times = []

        for test in range(num_tests):
            # Use challenging parameters
            size = random.randint(60, 100)
            K = 4  # Fewer registers for more challenge
            graph = self.generate_challenging_graph(size, 0.35)  # Denser graphs
            spill_costs = self.get_spill_costs(size)

            # Our RL method
            start_time = time.time()
            allocation, spilled, stats, _ = self.allocate_registers(graph, K, spill_costs, training=False)
            rl_time = time.time() - start_time
            rl_results.append(stats['success_ratio'])
            rl_times.append(rl_time)

            # Baseline heuristic
            start_time = time.time()
            baseline_allocation = self.baseline_allocate(graph, K, spill_costs)
            baseline_time = time.time() - start_time
            baseline_success = len(baseline_allocation) / len(graph)
            baseline_results.append(baseline_success)
            baseline_times.append(baseline_time)

        rl_avg = np.mean(rl_results)
        baseline_avg = np.mean(baseline_results)
        rl_time_avg = np.mean(rl_times) * 1000  # Convert to ms
        baseline_time_avg = np.mean(baseline_times) * 1000

        print(f"📈 RL Method:        {rl_avg:.3f} success, {rl_time_avg:.2f} ms")
        print(f"📈 Baseline Heuristic: {baseline_avg:.3f} success, {baseline_time_avg:.2f} ms")

        if baseline_avg > 0:
            improvement = ((rl_avg - baseline_avg) / baseline_avg * 100)
        else:
            improvement = 0.0

        print(f"💪 Improvement:      {improvement:.1f}%")

        if rl_time_avg > 0:
            speedup = baseline_time_avg / rl_time_avg
            print(f"⚡ Speed Ratio:      {speedup:.1f}x")
        else:
            print(f"⚡ Speed Ratio:      N/A")

        return rl_avg, baseline_avg

    def baseline_allocate(self, graph, K, spill_costs):
        """Improved baseline that considers spill costs"""
        working_graph = {node: set(neighbors) for node, neighbors in graph.items()}
        nodes = set(graph.keys())
        stack = []
        removed = set()
        spilled = set()

        while nodes - removed:
            low_degree_nodes = [node for node in nodes - removed if len(working_graph[node]) < K]

            if low_degree_nodes:
                for node in low_degree_nodes[:2]:  # Smaller batches
                    stack.append(node)
                    removed.add(node)
                    for neighbor in working_graph[node]:
                        working_graph[neighbor].discard(node)
                    working_graph[node].clear()
            else:
                # Spill node with worst degree/cost ratio
                remaining_nodes = list(nodes - removed)
                node_to_spill = min(remaining_nodes,
                                  key=lambda n: spill_costs[n] / max(1, len(working_graph[n])))
                stack.append(node_to_spill)
                removed.add(node_to_spill)
                spilled.add(node_to_spill)
                for neighbor in working_graph[node_to_spill]:
                    working_graph[neighbor].discard(node_to_spill)
                working_graph[node_to_spill].clear()

        # Color the stack (skip spilled nodes)
        allocation = {}
        while stack:
            node = stack.pop()
            if node in spilled:
                continue

            used_colors = set()
            for neighbor in graph[node]:
                if neighbor in allocation:
                    used_colors.add(allocation[neighbor])

            for color in range(K):
                if color not in used_colors:
                    allocation[node] = color
                    break

        return allocation

    def plot_results(self):
        """Simple plotting"""
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.success_rates, 'b-', alpha=0.7)
        plt.xlabel('Training Episode')
        plt.ylabel('Success Rate')
        plt.title('Learning Progress')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.05)

        plt.subplot(1, 2, 2)
        # Only plot positive losses
        positive_losses = [loss for loss in self.losses if loss > 0]
        if positive_losses:
            plt.plot(range(len(positive_losses)), positive_losses, 'r-', alpha=0.7)
            plt.xlabel('Training Episode')
            plt.ylabel('Training Loss')
            plt.title('Loss Over Time')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'No positive losses to plot',
                    horizontalalignment='center', verticalalignment='center',
                    transform=plt.gca().transAxes)
            plt.title('Loss Over Time')

        plt.tight_layout()
        plt.show()


# ----------------------------
# Demo and Testing
# ----------------------------

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    print("🎓 TOACD Project: RL for Register Allocation")
    print("=" * 50)

    # Initialize our smart allocator
    allocator = SimpleRLAllocator(
        state_size=10,
        action_size=80,
        hidden_size=50,
        lr=0.001
    )

    # Train the model
    print("Starting training...")
    success_rates = allocator.train(num_episodes=80)

    # Compare with baseline
    rl_score, baseline_score = allocator.compare_with_baseline(num_tests=30)

    # Show results
    allocator.plot_results()

    print(f"\n🎯 Final Results:")
    print(f"   • RL Method Success Rate: {rl_score:.3f}")
    print(f"   • Baseline Success Rate:  {baseline_score:.3f}")

    if baseline_score > 0:
        improvement = ((rl_score - baseline_score) / baseline_score * 100)
        print(f"   • Improvement: {improvement:.1f}%")

    # Test on a challenging problem
    print(f"\n🧪 Challenging Problem Test:")
    test_graph = allocator.generate_challenging_graph(60, 0.4)
    allocation, spilled, stats, _ = allocator.allocate_registers(test_graph, 4, training=False)
    print(f"   • Nodes: 60, Registers: 4, Density: High")
    print(f"   • Success: {stats['success_ratio']:.1%}")
    print(f"   • Spills: {stats['total_spills']}")
    print(f"   • Spill Efficiency: {stats['spill_efficiency']:.1%}")