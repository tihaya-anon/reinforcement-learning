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
# # Policy Gradient: REINFORCE and a State-Value Baseline
#
# This notebook implements the Monte Carlo policy-gradient algorithm REINFORCE on the stochastic gridworld. It also adds a learned state-value baseline to show how a baseline reduces the variance of the gradient estimate without changing its expectation.
#
# The policy is a tabular softmax policy
# $$
# \pi_\theta(a \mid s) = \frac{\exp(\theta_{s,a})}{\sum_{a'} \exp(\theta_{s,a'})}.
# $$
# For an episode $(s_0,a_0,r_1,\ldots,s_{T-1},a_{T-1},r_T)$, the return from time $t$ is
# $$
# G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_{k+1}.
# $$
# The policy-gradient update is
# $$
# \theta \leftarrow \theta + \alpha \sum_{t=0}^{T-1} \nabla_\theta \ln \pi_\theta(a_t \mid s_t)\,(G_t - b(s_t)),
# $$
# where $b(s)$ is either zero (plain REINFORCE) or a learned state-value baseline.

# %%
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import plotly.io as pio
import torch
from IPython.display import Markdown, display
from torch.nn import functional as F

# Allow imports whether the kernel starts in notebooks/, labs/, or the repository root.
for candidate in (Path.cwd(), Path.cwd().parent, Path.cwd() / "labs"):
    if (candidate / "rl_labs").exists():
        sys.path.insert(0, str(candidate))
        break

from rl_labs.algorithms import optimal_action_fraction, q_values
from rl_labs.gridworld import ACTIONS, ACTION_ARROWS, GridWorld
from rl_labs.plotting import plot_policy_learning, plot_value_policy

pio.renderers.default = "plotly_mimetype"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)

print(f"torch {torch.__version__} | numpy {np.__version__} | renderer: {pio.renderers.default}")


# %% [markdown]
# ## 1. Gridworld environment
#
# The environment is the same $4 \times 4$ stochastic gridworld used in the Monte Carlo and TD labs. A non-terminal step gives reward $-1$, the discount factor is $\gamma=0.9$, and the intended action slips with probability $0.1$.

# %%
def make_pg_env() -> GridWorld:
    """Small gridworld used by the policy-gradient lab."""
    return GridWorld(
        n=4,
        obstacles={(1, 1), (2, 2)},
        terminal=(3, 3),
        start=(0, 0),
        gamma=0.9,
        step_reward=-1.0,
        slip_prob=0.1,
    )


env = make_pg_env()
start_state = env.state_to_idx[env.start]

print(env)
print()
print(env.ascii_map())
print()
print(f"states: {env.num_states} | actions: {len(ACTIONS)} | gamma: {env.gamma}")


# %% [markdown]
# ## 2. Reference solution
#
# Value iteration gives the optimal action values $q^*$ and state values $v^*$. We use them only for evaluation: to measure the exact value of the current policy and the fraction of states where its greedy action is optimal.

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
optimal_start_value = v_star[start_state].item()

print(f"Optimal value range: [{v_star.min():.3f}, {v_star.max():.3f}]")
print(f"Optimal value at start: {optimal_start_value:.3f}")


# %% [markdown]
# ## 3. Policy, episodes, and exact evaluation
#
# A tabular softmax policy stores one logit per state–action pair. Sampling an action is inexpensive, and the policy gradient with respect to the logits is also simple.
#
# At evaluation checkpoints we compute the exact policy value by solving
# $$
# v_\pi = r_\pi + \gamma P_\pi v_\pi.
# $$
# This gives a low-variance measure of how good the current policy is, independent of the latest episode.

# %%
def policy_probs(logits: torch.Tensor) -> torch.Tensor:
    """Softmax policy for every state."""
    return torch.softmax(logits, dim=1)


def sample_action(probs: torch.Tensor, state: int, generator: torch.Generator) -> int:
    """Sample an action from the policy at the given state."""
    return int(torch.multinomial(probs[state], 1, generator=generator).item())


@torch.no_grad()
def policy_state_values(env: GridWorld, probs: torch.Tensor) -> torch.Tensor:
    """Solve v_pi = r_pi + gamma P_pi v_pi for the current policy."""
    P_pi = torch.einsum("sa,sap->sp", probs, env.P)
    r_pi = (probs * env.r).sum(dim=1)
    A = torch.eye(env.num_states) - env.gamma * P_pi
    return torch.linalg.solve(A, r_pi)


@torch.no_grad()
def evaluate_policy(env: GridWorld, probs: torch.Tensor, v_star: torch.Tensor) -> tuple[float, float]:
    """Return the exact policy value at start and the optimal-action fraction."""
    v_pi = policy_state_values(env, probs)
    greedy_policy = probs.argmax(dim=1)
    return v_pi[start_state].item(), optimal_action_fraction(greedy_policy, v_star, env)


@dataclass
class PolicyGradientResult:
    """Output of a policy-gradient run."""

    name: str
    policy: torch.Tensor
    state_values: torch.Tensor
    episode_index: list[int]
    eval_returns: list[float]
    opt_fracs: list[float]
    wall_time: float
    updates: int
    history: list[tuple[int, torch.Tensor]] = field(default_factory=list)

    @property
    def episodes(self) -> int:
        return self.episode_index[-1]

    @property
    def V(self) -> torch.Tensor:
        return self.state_values


# %% [markdown]
# ## 4. REINFORCE
#
# REINFORCE samples a complete episode, computes the Monte Carlo returns, and applies the policy-gradient update. The implementation also supports an optional state-value baseline $b(s)=v(s)$. The baseline is learned from the same returns and does not change the expected gradient.
#
# The loop below records:
#
# - the exact policy value at the start state;
# - the fraction of states whose greedy action is optimal;
# - the number of sampled transitions.

# %%
def train_policy_gradient(
    env: GridWorld,
    v_star: torch.Tensor,
    use_baseline: bool = False,
    n_episodes: int = 2_000,
    max_steps: int = 100,
    gamma: float = 0.9,
    learning_rate: float = 0.02,
    baseline_rate: float = 0.05,
    checkpoint_every: int = 100,
    seed: int = 0,
) -> PolicyGradientResult:
    """Train a tabular softmax policy with REINFORCE or REINFORCE with baseline."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    logits = torch.zeros(env.num_states, len(ACTIONS), requires_grad=True)
    baseline = torch.zeros(env.num_states)
    optimizer = torch.optim.Adam([logits], lr=learning_rate)

    episode_index: list[int] = []
    eval_returns: list[float] = []
    opt_fracs: list[float] = []
    history: list[tuple[int, torch.Tensor]] = []
    updates = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        probs = policy_probs(logits)
        state = start_state
        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []

        for _ in range(max_steps):
            action = sample_action(probs, state, generator)
            reward = float(env.r[state, action])
            next_state = int(torch.multinomial(env.P[state, action], 1, generator=generator).item())
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            updates += 1
            if next_state == env.terminal_idx:
                break
            state = next_state

        returns: list[float] = []
        G = 0.0
        for reward in reversed(rewards):
            G = reward + gamma * G
            returns.append(G)
        returns.reverse()

        log_probs = F.log_softmax(logits, dim=1)
        advantages = []
        for state, G in zip(states, returns):
            baseline_value = baseline[state].item() if use_baseline else 0.0
            advantages.append(G - baseline_value)
        per_step = torch.stack(
            [log_probs[state, action] * advantage for state, action, advantage in zip(states, actions, advantages)]
        )
        loss = -per_step.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if use_baseline:
            with torch.no_grad():
                for state, G in zip(states, returns):
                    baseline[state] += baseline_rate * (G - baseline[state])

        if episode % checkpoint_every == 0 or episode == n_episodes:
            probs = policy_probs(logits).detach()
            value, opt_frac = evaluate_policy(env, probs, v_star)
            episode_index.append(episode)
            eval_returns.append(value)
            opt_fracs.append(opt_frac)
            history.append((episode, probs.clone()))

    final_policy = policy_probs(logits).detach()
    return PolicyGradientResult(
        name="REINFORCE + baseline" if use_baseline else "REINFORCE",
        policy=final_policy.argmax(dim=1),
        state_values=policy_state_values(env, final_policy),
        episode_index=episode_index,
        eval_returns=eval_returns,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
        history=history,
    )


# %% [markdown]
# ## 5. Train both variants
#
# We run plain REINFORCE and REINFORCE with a learned state-value baseline under the same episode budget and step size.

# %%
plain_result = train_policy_gradient(env, v_star, use_baseline=False, seed=0)
baseline_result = train_policy_gradient(env, v_star, use_baseline=True, seed=0)

display(
    Markdown(
        "\n".join(
            [
                "| Algorithm | Episodes | Transitions | Time (s) | Policy value | Optimal actions |",
                "|---|---:|---:|---:|---:|---:|",
                *[
                    f"| {res.name} | {res.episodes} | {res.updates} | {res.wall_time:.1f} | "
                    f"{res.eval_returns[-1]:.3f} | {res.opt_fracs[-1] * 100:.0f}% |"
                    for res in (plain_result, baseline_result)
                ],
            ]
        )
    )
)


# %% [markdown]
# ## 6. Learning curves
#
# The left panel shows the exact value of the current policy at the start state. The dashed line is the optimal value. The right panel shows the fraction of states where the greedy action is optimal.
#
# The baseline should reduce the variance of the gradient estimate. On this small problem, both variants may reach a good policy; the difference is most visible in the smoothness of the learning curve.

# %%
plot_policy_learning([plain_result, baseline_result], optimal_start_value=optimal_start_value).show()


# %% [markdown]
# ## 7. Learned stochastic policies
#
# The heatmap shows the exact policy value at each state and the greedy action of the final policy. Because the policy is stochastic, the full policy still assigns positive probability to other actions; the heatmap only shows the most likely action at each state.

# %%
plot_value_policy(
    env,
    [plain_result, baseline_result],
    title="Values and greedy actions of learned policies (★ terminal, S start)",
).show()


# %% [markdown]
# ## 8. Discussion
#
# Policy-gradient methods optimize the policy directly. REINFORCE needs complete episodes, so its updates have high variance. Adding a state-value baseline $b(s)$ leaves the expected gradient unchanged but can reduce this variance substantially.
#
# A few observations from this implementation:
#
# - The softmax parameterization keeps every action possible, so exploration is built into the policy.
# - The exact policy evaluation at checkpoints avoids confusing policy quality with the noise of a single episode's return.
# - The baseline is learned from Monte Carlo returns here. The actor-critic lab replaces this Monte Carlo baseline with a bootstrapped TD estimate.
# - The greedy action can become optimal before the policy probabilities themselves become sharply concentrated.
