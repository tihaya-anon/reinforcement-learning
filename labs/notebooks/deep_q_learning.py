# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: labs (3.12.3)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Deep Q-Learning: DQN with Replay and a Target Network
#
# This notebook implements a small Deep Q-Network (DQN) on the stochastic gridworld. DQN replaces the tabular action-value table with a neural network $q_w(s,a)$ and stabilizes training with two ideas from the deep Q-learning notes:
#
# 1. **Experience replay** — store transitions in a buffer and sample random mini-batches.
# 2. **Target network** — compute bootstrap targets with a delayed copy $q_{w^-}$ of the online network.
#
# The reusable code lives in the `rl_labs` package:
#
# - `rl_labs/gridworld.py` defines the stochastic gridworld environment and its transition tensors.
# - `rl_labs/algorithms.py` contains shared action-value and policy helpers.
# - `rl_labs/plotting.py` contains the Plotly visualizations.
#
# The mathematical notation follows the deep Q-learning notes: $q_w(s,a)$ is the online action-value estimate, $q_{w^-}(s,a)$ is the target network, and the TD target is
# $$
# y = r + \gamma (1 - d)\max_{a'} q_{w^-}(s',a'),
# $$
# where $d=1$ if the next state is terminal and $d=0$ otherwise.

# %%
from __future__ import annotations

import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import plotly.io as pio
import torch
from IPython.display import Markdown, display
from torch import nn
from torch.nn import functional as F

# Allow imports whether the kernel starts in notebooks/, labs/, or the repository root.
for candidate in (Path.cwd(), Path.cwd().parent, Path.cwd() / "labs"):
    if (candidate / "rl_labs").exists():
        sys.path.insert(0, str(candidate))
        break

from rl_labs.algorithms import optimal_action_fraction, q_values
from rl_labs.gridworld import ACTIONS, ACTION_ARROWS, GridWorld
from rl_labs.plotting import plot_loss_curve, plot_mc_learning, plot_value_policy

pio.renderers.default = "plotly_mimetype"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)

print(f"torch {torch.__version__} | numpy {np.__version__} | renderer: {pio.renderers.default}")


# %% [markdown]
# ## 1. Gridworld environment
#
# We use the same $4 \times 4$ stochastic gridworld as the TD lab. A non-terminal step gives reward $-1$, the discount factor is $\gamma=0.9$, and the intended action slips to a neighboring direction with probability $0.1$.
#
# The agent receives a one-hot state vector and chooses among four actions. The environment model is used only to sample transitions and to compute reference values; DQN itself only sees sampled transitions.

# %%
def make_dqn_env() -> GridWorld:
    """Small gridworld used by the DQN lab."""
    return GridWorld(
        n=4,
        obstacles={(1, 1), (2, 2)},
        terminal=(3, 3),
        start=(0, 0),
        gamma=0.9,
        step_reward=-1.0,
        slip_prob=0.1,
    )


env = make_dqn_env()
start_state = env.state_to_idx[env.start]
state_features = torch.eye(env.num_states)

print(env)
print()
print(env.ascii_map())
print()
print(f"states: {env.num_states} | actions: {len(ACTIONS)} | gamma: {env.gamma}")


# %% [markdown]
# ## 2. Reference solution
#
# To evaluate the learned network, we compute the exact optimal action values with value iteration. These reference values are never used in the DQN update.

# %%
@torch.no_grad()
def value_iteration(env: GridWorld, tol: float = 1e-10, max_iter: int = 10_000):
    """Return (q*, v*) for the gridworld."""
    v = torch.zeros(env.num_states)
    for _ in range(max_iter):
        q = q_values(v, env)
        v_new = q.max(dim=1).values
        if (v_new - v).abs().max().item() < tol:
            v = v_new
            break
        v = v_new
    return q_values(v, env), v


q_star, v_star = value_iteration(env)
pi_star = q_star.argmax(dim=1)
optimal_start_value = v_star[start_state].item()

print(f"Optimal value range: [{v_star.min():.3f}, {v_star.max():.3f}]")
print(f"Optimal action at start: {ACTION_ARROWS[int(pi_star[start_state])]}")


# %% [markdown]
# ## 3. DQN components
#
# ### Network
#
# Because the state space is small, we feed a one-hot state vector into a two-hidden-layer MLP with 64 units per layer. The network outputs one action value per action.
#
# ### Replay buffer
#
# Each transition $(s,a,r,s',d)$ is stored in a replay buffer. Training samples a random mini-batch, which breaks the strong correlation between consecutive transitions.
#
# ### Target network
#
# The target network $q_{w^-}$ is a delayed copy of the online network. Its parameters are copied from $q_w$ every fixed number of gradient steps. Keeping the target fixed between copies reduces the moving-target problem.

# %%
class QNetwork(nn.Module):
    """MLP that maps a one-hot state to one action value per action."""

    def __init__(self, num_states: int, num_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_states, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity replay buffer for one-hot transitions."""

    def __init__(self, capacity: int) -> None:
        self.memory: deque[tuple[torch.Tensor, int, float, torch.Tensor, float]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.memory)

    def add(
        self,
        state: torch.Tensor,
        action: int,
        reward: float,
        next_state: torch.Tensor,
        done: float,
    ) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.stack(states),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards),
            torch.stack(next_states),
            torch.tensor(dones),
        )


@dataclass
class DQNResult:
    """Output of a DQN run."""

    name: str
    Q: torch.Tensor
    policy: torch.Tensor
    episode_index: list[int]
    q_errors: list[float]
    opt_fracs: list[float]
    loss_index: list[int]
    losses: list[float]
    wall_time: float
    updates: int
    gradient_steps: int
    history: list[tuple[int, torch.Tensor, torch.Tensor]] = field(default_factory=list)

    @property
    def V(self) -> torch.Tensor:
        return self.Q.max(dim=1).values

    @property
    def episodes(self) -> int:
        return self.episode_index[-1]


# %% [markdown]
# ### DQN update
#
# For a sampled mini-batch, the online network predicts $q_w(s,a)$ and the target network forms
# $$
# y = r + \gamma(1-d)\max_{a'} q_{w^-}(s',a').
# $$
# The loss is the smooth $L_1$ loss between $y$ and $q_w(s,a)$:
# $$
# L(w) = \mathbb{E}\left[\operatorname{smoothL1}\left(y - q_w(s,a)\right)\right].
# $$
# The behavior policy is ε-greedy with respect to the online network. The target network is updated by copying the online weights.

# %%
@torch.no_grad()
def choose_action(
    network: QNetwork,
    state: int,
    epsilon: float,
    generator: torch.Generator,
) -> int:
    """Sample an ε-greedy action from the online network."""
    if epsilon > 0.0 and torch.rand((), generator=generator).item() < epsilon:
        return int(torch.randint(len(ACTIONS), (), generator=generator).item())
    q_values_state = network(state_features[state])
    return int(q_values_state.argmax().item())


@torch.no_grad()
def evaluate_network(network: QNetwork, env: GridWorld, q_star: torch.Tensor, v_star: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Return the full Q table, greedy policy, Q error, and optimal-action fraction."""
    Q = torch.stack([network(state_features[s]) for s in range(env.num_states)])
    policy = Q.argmax(dim=1)
    q_error = (Q - q_star).abs().max().item()
    opt_frac = optimal_action_fraction(policy, v_star, env)
    return Q, policy, q_error, opt_frac


def epsilon_at(episode: int, start: float, end: float, decay_episodes: int) -> float:
    """Linear ε schedule."""
    fraction = min(1.0, (episode - 1) / decay_episodes) if decay_episodes > 0 else 1.0
    return start + (end - start) * fraction


def train_dqn(
    env: GridWorld,
    q_star: torch.Tensor,
    v_star: torch.Tensor,
    n_episodes: int = 2_000,
    max_steps: int = 100,
    gamma: float = 0.9,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    replay_capacity: int = 10_000,
    target_sync: int = 250,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: int = 1_200,
    checkpoint_every: int = 100,
    loss_every: int = 50,
    seed: int = 0,
) -> DQNResult:
    """Train a DQN on the gridworld and record evaluation checkpoints."""
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    online = QNetwork(env.num_states, len(ACTIONS))
    target = QNetwork(env.num_states, len(ACTIONS))
    target.load_state_dict(online.state_dict())

    optimizer = torch.optim.Adam(online.parameters(), lr=learning_rate)
    buffer = ReplayBuffer(replay_capacity)

    episode_index: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    loss_index: list[int] = []
    losses: list[float] = []
    history: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    updates = 0
    gradient_steps = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        epsilon = epsilon_at(episode, epsilon_start, epsilon_end, epsilon_decay)
        state = start_state

        for _ in range(max_steps):
            action = choose_action(online, state, epsilon, generator)
            reward = float(env.r[state, action])
            next_state = int(torch.multinomial(env.P[state, action], 1, generator=generator).item())
            done = next_state == env.terminal_idx
            updates += 1

            buffer.add(state_features[state], action, reward, state_features[next_state], float(done))
            state = next_state

            if len(buffer) >= batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(batch_size)
                with torch.no_grad():
                    next_values = target(next_states).max(dim=1).values
                    targets = rewards + gamma * (1.0 - dones) * next_values
                predictions = online(states).gather(1, actions[:, None]).squeeze(1)
                loss = F.smooth_l1_loss(predictions, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                gradient_steps += 1

                if gradient_steps % target_sync == 0:
                    target.load_state_dict(online.state_dict())

                if gradient_steps % loss_every == 0:
                    loss_index.append(gradient_steps)
                    losses.append(loss.item())

            if done:
                break

        if episode % checkpoint_every == 0 or episode == n_episodes:
            Q, policy, q_error, opt_frac = evaluate_network(online, env, q_star, v_star)
            episode_index.append(episode)
            q_errors.append(q_error)
            opt_fracs.append(opt_frac)
            history.append((episode, Q.clone(), policy.clone()))

    Q, policy, _, _ = evaluate_network(online, env, q_star, v_star)
    return DQNResult(
        name="DQN",
        Q=Q,
        policy=policy,
        episode_index=episode_index,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        loss_index=loss_index,
        losses=losses,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
        gradient_steps=gradient_steps,
        history=history,
    )


# %% [markdown]
# ## 4. Train DQN
#
# The run below uses 2,000 episodes, a replay buffer of 10,000 transitions, and a target-network copy every 250 gradient steps. The ε-greedy schedule starts at 1.0 and decays linearly to 0.05.

# %%
dqn_result = train_dqn(env, q_star, v_star)

display(
    Markdown(
        "\n".join(
            [
                "| Algorithm | Episodes | Transitions | Gradient steps | Time (s) | Q error | Optimal actions |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| {dqn_result.name} | {dqn_result.episodes} | {dqn_result.updates} | "
                f"{dqn_result.gradient_steps} | {dqn_result.wall_time:.1f} | "
                f"{dqn_result.q_errors[-1]:.3f} | {dqn_result.opt_fracs[-1] * 100:.0f}% |",
            ]
        )
    )
)


# %% [markdown]
# ## 5. Learning curves
#
# The left panel tracks the maximum Q error against the exact $q^*$. The right panel tracks the fraction of states whose greedy action is optimal. The DQN estimates are noisy because the target depends on a simultaneously trained network.

# %%
plot_mc_learning([dqn_result]).show()


# %% [markdown]
# The TD loss is also noisy, but it should decrease over the run as the online network becomes a better approximation of the Bellman target.

# %%
plot_loss_curve([dqn_result], title="Smooth L1 TD loss").show()


# %% [markdown]
# ## 6. Learned values and greedy policy
#
# The heatmap below shows the greedy value $\max_a q_w(s,a)$ and the corresponding greedy action learned by the network.

# %%
plot_value_policy(
    env,
    [dqn_result],
    title="DQN greedy values and policies (★ terminal, S start)",
).show()


# %% [markdown]
# ## 7. Discussion
#
# DQN combines three ingredients:
#
# - a neural action-value function $q_w(s,a)$;
# - a replay buffer that breaks temporal correlation;
# - a target network that stabilizes the bootstrap target.
#
# On this small gridworld, a tabular method is more sample-efficient and easier to debug. The DQN lab is useful because it exposes the additional machinery needed for function approximation: replay, target copies, mini-batches, and a differentiable TD loss.
#
# A few practical observations:
#
# - Without a target network, the target changes at every update and the loss can oscillate more strongly.
# - The replay buffer needs to contain transitions from many states before gradient updates become informative.
# - The greedy policy can become optimal even while some rarely visited state–action values remain inaccurate.
# - The one-hot input keeps the network small; a larger environment would require feature vectors or an image encoder.
