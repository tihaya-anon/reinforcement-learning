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
# # Monte Carlo: MC Basic, Exploring Starts, and ε-Greedy
#
# This notebook implements three Monte Carlo control algorithms on the same finite MDP:
#
# 1. **MC Basic** — estimate every state–action value from fresh episodes, then improve the policy.
# 2. **MC Exploring Starts** — reuse every suffix of an episode and improve the policy at every step.
# 3. **MC ε-Greedy** — replace exploring starts with a stochastic behavior policy.
#
# The reusable code lives in the `rl_labs` package:
#
# - `rl_labs/gridworld.py` defines the stochastic gridworld environment and its transition tensors.
# - `rl_labs/algorithms.py` contains the shared action-value and policy helpers.
# - `rl_labs/plotting.py` contains the Plotly visualizations.
#
# The mathematical notation follows the Monte Carlo notes: $q_{\pi_k}(s,a)$ is the action value under the current policy, $\hat q_k(s,a)$ is its sample estimate, and $N(s,a)$ counts how many returns have been observed for a pair.
#
# MC Basic is sample-hungry, so this lab uses a smaller $4 \times 4$ grid than the dynamic-programming lab. This keeps the full state–action sweep affordable while preserving the structure of the algorithms.

# %%
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.io as pio
import torch
from IPython.display import Markdown, display

# Allow imports whether the kernel starts in notebooks/, labs/, or the repository root.
for candidate in (Path.cwd(), Path.cwd().parent, Path.cwd() / "labs"):
    if (candidate / "rl_labs").exists():
        sys.path.insert(0, str(candidate))
        break

from rl_labs.algorithms import optimal_action_fraction, q_values
from rl_labs.gridworld import ACTIONS, ACTION_ARROWS, GridWorld
from rl_labs.plotting import plot_epsilon_sweep, plot_mc_learning, plot_value_policy

pio.renderers.default = "plotly_mimetype"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)

print(f"torch {torch.__version__} | numpy {np.__version__} | renderer: {pio.renderers.default}")


# %% [markdown]
# ## 1. Gridworld environment
#
# The environment is a $4 \times 4$ stochastic gridworld with two obstacles, one terminal state, and a start state. Each non-terminal step gives reward $-1$, and the discount factor is $\gamma = 0.9$.
#
# The transition tensor `env.P` stores $p(s' \mid s,a)$ and `env.r` stores the expected immediate reward $r(s,a)$. Episodes are sampled directly from this model, which lets us focus on the Monte Carlo estimators rather than on environment interaction code.

# %%
def make_mc_env() -> GridWorld:
    """Small gridworld used by the Monte Carlo lab."""
    return GridWorld(
        n=4,
        obstacles={(1, 1), (2, 2)},
        terminal=(3, 3),
        start=(0, 0),
        gamma=0.9,
        step_reward=-1.0,
        slip_prob=0.1,
    )


env = make_mc_env()
print(env)
print()
print(env.ascii_map())
print()
print(f"P: {tuple(env.P.shape)} | r: {tuple(env.r.shape)}")


# %% [markdown]
# ## 2. Reference solution
#
# To measure learning, we first compute the optimal action values with value iteration. These are used only for evaluation; the Monte Carlo algorithms do not see the model beyond sampling transitions.

# %%
@torch.no_grad()
def value_iteration(env: GridWorld, tol: float = 1e-10, max_iter: int = 10_000):
    """Return (Q*, V*) for the gridworld."""
    V = torch.zeros(env.num_states)
    for _ in range(max_iter):
        Q = q_values(V, env)
        V_new = Q.max(dim=1).values
        if (V_new - V).abs().max().item() < tol:
            V = V_new
            break
        V = V_new
    return q_values(V, env), V


Q_star, V_star = value_iteration(env)
pi_star = Q_star.argmax(dim=1)

print(f"Optimal value range: [{V_star.min():.3f}, {V_star.max():.3f}]")
print(f"Optimal action at start: {ACTION_ARROWS[int(pi_star[env.state_to_idx[env.start]])]}")


# %% [markdown]
# ## 3. Shared Monte Carlo machinery
#
# An episode is a sequence of states, actions, and rewards. `sample_episode` supports three modes:
#
# - a forced first action, used by MC Basic and MC Exploring Starts;
# - a deterministic policy after the first step;
# - an ε-greedy behavior policy for MC ε-Greedy.
#
# Each algorithm stores its estimates in an `MCResult`. The `V` property is the greedy value $\max_a \hat q(s,a)$, which lets us reuse the same value/policy heatmap as the planning lab.

# %%
@dataclass
class MCResult:
    """Output of a Monte Carlo control run."""

    name: str
    Q: torch.Tensor
    policy: torch.Tensor
    episode_index: list[int]
    q_errors: list[float]
    opt_fracs: list[float]
    wall_time: float
    N: torch.Tensor

    @property
    def V(self) -> torch.Tensor:
        return self.Q.max(dim=1).values

    @property
    def episodes(self) -> int:
        return self.episode_index[-1]


def choose_action(
    policy: torch.Tensor,
    state: int,
    epsilon: float,
    generator: torch.Generator | None,
) -> int:
    """Sample an action from a deterministic policy with optional ε-exploration."""
    if epsilon > 0.0 and torch.rand((), generator=generator).item() < epsilon:
        return int(torch.randint(len(ACTIONS), (), generator=generator).item())
    return int(policy[state])


@torch.no_grad()
def sample_episode(
    env: GridWorld,
    policy: torch.Tensor,
    start_state: int,
    start_action: int | None = None,
    epsilon: float = 0.0,
    max_steps: int = 100,
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[int], list[float]]:
    """Sample one episode from the model, following policy (or an ε-greedy variant)."""
    states: list[int] = []
    actions: list[int] = []
    rewards: list[float] = []

    state = start_state
    action = (
        start_action
        if start_action is not None
        else choose_action(policy, state, epsilon, generator)
    )

    for _ in range(max_steps):
        states.append(state)
        actions.append(action)
        rewards.append(float(env.r[state, action]))

        state = int(torch.multinomial(env.P[state, action], 1, generator=generator).item())
        if state == env.terminal_idx:
            break
        action = choose_action(policy, state, epsilon, generator)

    return states, actions, rewards


def discounted_return(rewards: list[float], gamma: float) -> float:
    """Compute G = sum_k gamma^k r_{k+1} for one episode."""
    G = 0.0
    for reward in reversed(rewards):
        G = gamma * G + reward
    return G


def q_error(Q: torch.Tensor, Q_star: torch.Tensor) -> float:
    """Maximum absolute error over all state–action pairs."""
    return (Q - Q_star).abs().max().item()


# %% [markdown]
# ## 4. MC Basic
#
# MC Basic performs a full policy-evaluation sweep for every policy iteration:
#
# - for each pair $(s,a)$, generate $N$ independent episodes starting from $(s,a)$;
# - average their returns to obtain $\hat q_k(s,a)$;
# - improve the policy greedily;
# - repeat.
#
# This is the most expensive algorithm because each episode contributes only one sample: the return of the pair at its start.

# %%
@torch.no_grad()
def mc_basic(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n_episodes: int = 20,
    outer_iterations: int = 5,
    max_steps: int = 100,
    seed: int = 0,
) -> MCResult:
    """MC Basic: evaluate every state–action pair from fresh episodes."""
    generator = torch.Generator().manual_seed(seed)
    num_actions = len(ACTIONS)

    Q = torch.zeros(env.num_states, num_actions)
    policy = torch.zeros(env.num_states, dtype=torch.long)

    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    total_episodes = 0
    start_time = time.perf_counter()

    for _ in range(outer_iterations):
        for state in range(env.num_states):
            for action in range(num_actions):
                returns = []
                for _ in range(n_episodes):
                    _, _, rewards = sample_episode(
                        env,
                        policy,
                        state,
                        start_action=action,
                        generator=generator,
                        max_steps=max_steps,
                    )
                    returns.append(discounted_return(rewards, env.gamma))
                    total_episodes += 1
                Q[state, action] = sum(returns) / len(returns)

        policy = Q.argmax(dim=1)
        checkpoints.append(total_episodes)
        q_errors.append(q_error(Q, Q_star))
        opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    N = torch.full((env.num_states, num_actions), float(n_episodes * outer_iterations))
    return MCResult(
        name="MC Basic",
        Q=Q,
        policy=policy,
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        N=N,
    )


# %% [markdown]
# ## 5. MC Exploring Starts
#
# MC Exploring Starts generates one episode from a randomly chosen start pair $(s_0,a_0)$. Every suffix of that episode is a sample for the pair at its start, so one episode updates many entries of $\hat q$.
#
# The implementation follows the notes: the backward pass computes suffix returns, updates the running average for each visited pair, and improves the policy at every step.

# %%
@torch.no_grad()
def mc_exploring_starts(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n_episodes: int = 5_000,
    max_steps: int = 100,
    checkpoint_every: int = 250,
    seed: int = 0,
) -> MCResult:
    """MC Exploring Starts with every-visit updates and per-step policy improvement."""
    generator = torch.Generator().manual_seed(seed)
    num_actions = len(ACTIONS)

    Q = torch.zeros(env.num_states, num_actions)
    N = torch.zeros(env.num_states, num_actions)
    policy = torch.zeros(env.num_states, dtype=torch.long)

    nonterminal = [i for i in range(env.num_states) if i != env.terminal_idx]
    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        start_state = nonterminal[int(torch.randint(len(nonterminal), (), generator=generator).item())]
        start_action = int(torch.randint(num_actions, (), generator=generator).item())

        states, actions, rewards = sample_episode(
            env,
            policy,
            start_state,
            start_action=start_action,
            generator=generator,
            max_steps=max_steps,
        )

        G = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            G = env.gamma * G + rewards[t]
            state, action = states[t], actions[t]

            N[state, action] += 1
            Q[state, action] += (G - Q[state, action]) / N[state, action]
            policy[state] = Q[state].argmax()

        if episode % checkpoint_every == 0 or episode == n_episodes:
            checkpoints.append(episode)
            q_errors.append(q_error(Q, Q_star))
            opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    return MCResult(
        name="MC Exploring Starts",
        Q=Q,
        policy=policy,
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        N=N,
    )


# %% [markdown]
# ## 6. MC ε-Greedy
#
# MC ε-Greedy removes the exploring-starts requirement. Episodes start from the environment's initial state, and the behavior policy is ε-greedy:
#
# $$
# \pi_\epsilon(a \mid s) =
# \begin{cases}
# 1 - \frac{|\mathcal{A}(s)|-1}{|\mathcal{A}(s)|}\epsilon & a = a^*(s), \\
# \frac{\epsilon}{|\mathcal{A}(s)|} & a \neq a^*(s).
# \end{cases}
# $$
#
# The target policy is still greedy. We decay ε from $0.2$ to $0$: early episodes explore, while later episodes exploit the learned estimates.

# %%
@torch.no_grad()
def mc_epsilon_greedy(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n_episodes: int = 5_000,
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.0,
    decay_episodes: int = 3_000,
    max_steps: int = 100,
    checkpoint_every: int = 250,
    seed: int = 0,
    name: str | None = None,
) -> MCResult:
    """On-policy MC control with an ε-greedy behavior policy."""
    generator = torch.Generator().manual_seed(seed)
    num_actions = len(ACTIONS)

    Q = torch.zeros(env.num_states, num_actions)
    N = torch.zeros(env.num_states, num_actions)
    policy = torch.zeros(env.num_states, dtype=torch.long)

    start_state = env.state_to_idx[env.start]
    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        fraction = min(1.0, (episode - 1) / decay_episodes) if decay_episodes > 0 else 1.0
        epsilon = epsilon_start + (epsilon_end - epsilon_start) * fraction

        states, actions, rewards = sample_episode(
            env,
            policy,
            start_state,
            epsilon=epsilon,
            generator=generator,
            max_steps=max_steps,
        )

        G = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            G = env.gamma * G + rewards[t]
            state, action = states[t], actions[t]

            N[state, action] += 1
            Q[state, action] += (G - Q[state, action]) / N[state, action]
            policy[state] = Q[state].argmax()

        if episode % checkpoint_every == 0 or episode == n_episodes:
            checkpoints.append(episode)
            q_errors.append(q_error(Q, Q_star))
            opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    if name is None:
        name = f"MC ε-Greedy (ε: {epsilon_start:g} → {epsilon_end:g})"

    return MCResult(
        name=name,
        Q=Q,
        policy=policy,
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        N=N,
    )


# %% [markdown]
# ## 7. Experiments
#
# We run all three algorithms once with the same seed. The table reports:
#
# - total sampled episodes;
# - mean number of samples per state–action pair;
# - fraction of pairs that were visited at least once;
# - wall-clock time;
# - maximum Q error against the value-iteration reference;
# - fraction of states whose greedy action is optimal (ties count as correct).
#
# The episode counts are not a controlled sample-efficiency comparison: MC Basic assumes that the agent can reset to every state–action pair, while Exploring Starts and ε-Greedy must discover pairs from trajectories.

# %%
def result_table(results: list[MCResult], Q_star: torch.Tensor, V_star: torch.Tensor, env: GridWorld) -> str:
    lines = [
        "| Algorithm | Episodes | Samples/pair | Visited pairs | Time (ms) | Q error | Optimal actions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        visited = (res.N > 0).double().mean().item()
        lines.append(
            f"| {res.name} | {res.episodes} | {res.N.mean().item():.1f} | "
            f"{visited * 100:.1f}% | {res.wall_time * 1000:.0f} | "
            f"{q_error(res.Q, Q_star):.2f} | {res.opt_fracs[-1] * 100:.1f}% |"
        )
    return "\n".join(lines)


mc_basic_result = mc_basic(env, Q_star, V_star)
mc_es_result = mc_exploring_starts(env, Q_star, V_star)
mc_eps_result = mc_epsilon_greedy(env, Q_star, V_star)

all_results = [mc_basic_result, mc_es_result, mc_eps_result]
display(Markdown(result_table(all_results, Q_star, V_star, env)))


# %% [markdown]
# ### Learning curves
#
# The left panel shows $\|\hat q - q^*\|_\infty$ against sampled episodes. The right panel shows the fraction of states whose greedy action is optimal. MC Basic has fewer checkpoints because it updates the policy only after a full evaluation sweep.

# %%
plot_mc_learning(all_results).show()


# %% [markdown]
# ### Learned values and greedy policies
#
# Each heatmap shows the greedy value $\max_a \hat q(s,a)$ and the corresponding action. ★ marks the terminal state, S marks the start, and dark cells are obstacles.

# %%
plot_value_policy(
    env,
    all_results,
    title="Learned values and greedy policies (★ terminal, S start)",
).show()


# %% [markdown]
# ### ε sweep
#
# To isolate the effect of exploration, we run fixed-ε variants for 3000 episodes and average over three seeds. With too little exploration, many pairs stay unvisited; larger ε improves coverage. In this short run, a fairly large ε gives the best final policy, but it would be wasteful over a long horizon---hence the decaying schedule used above.

# %%
epsilons = [0.0, 0.05, 0.1, 0.2, 0.5]
sweep_rows = []
for epsilon in epsilons:
    runs = [
        mc_epsilon_greedy(
            env,
            Q_star,
            V_star,
            n_episodes=3_000,
            epsilon_start=epsilon,
            epsilon_end=epsilon,
            decay_episodes=1,
            checkpoint_every=3_000,
            seed=seed,
            name=f"ε={epsilon:g}",
        )
        for seed in range(3)
    ]
    q_runs = [q_error(res.Q, Q_star) for res in runs]
    opt_runs = [res.opt_fracs[-1] for res in runs]
    sweep_rows.append(
        (epsilon, float(np.mean(q_runs)), float(np.std(q_runs)), float(np.mean(opt_runs)))
    )

display(
    Markdown(
        "\n".join(
            [
                "| ε | Q error (mean ± std) | Optimal actions (mean) |",
                "|---:|---:|---:|",
                *[
                    f"| {epsilon:g} | {q_mean:.2f} ± {q_std:.2f} | {opt_mean * 100:.1f}% |"
                    for epsilon, q_mean, q_std, opt_mean in sweep_rows
                ],
            ]
        )
    )
)

plot_epsilon_sweep(
    epsilons,
    [q_mean for _, q_mean, _, _ in sweep_rows],
    [opt_mean for _, _, _, opt_mean in sweep_rows],
).show()


# %% [markdown]
# ## 8. Discussion
#
# The experiments show the same progression as the notes:
#
# - **MC Basic** is the easiest algorithm to reason about. It gives accurate per-pair estimates because every pair is sampled from a targeted reset, but it needs a full evaluation sweep for every policy iteration and the ability to start at any state–action pair.
# - **MC Exploring Starts** reuses every suffix of an episode, so one trajectory updates many pairs. It still assumes that every state–action pair can be selected as a starting point. In this run it reaches the same fraction of optimal actions as MC Basic, with noisier estimates for pairs that are visited less often.
# - **MC ε-Greedy** removes the exploring-starts assumption. With a decaying ε, the behavior policy explores early and becomes almost greedy later. It can learn a comparable policy from episodes that all start at the same state, although rarely visited pairs keep noisy estimates.
#
# The Q-error column should be read carefully. It is a maximum over all state–action pairs, including pairs that an algorithm may visit only a few times. The optimal-action column is often the more useful measure of control performance. The comparison also reflects nonstationarity: MC Basic evaluates a fixed policy in each sweep, while Exploring Starts and ε-Greedy update the policy as they learn. Their estimates are therefore collected under changing behavior, which makes per-pair errors noisier even when the final greedy policy is equally good.
#
# In this lab the grid is deliberately small. MC Basic's cost grows with the number of state–action pairs, the number of episodes per pair, and the number of policy iterations; a $6 \times 6$ grid would require substantially more samples.
#
# ### Takeaways
#
# - Use MC Basic to understand the estimator, not as a practical control algorithm.
# - Use Exploring Starts when every state–action pair can be initialized and you want to reuse trajectory suffixes.
# - Use ε-greedy when exploring starts are impossible or undesirable, and decay ε to reduce the variance of the final policy.
# - Report policy quality together with value error: a noisy Q-table can still induce an optimal greedy policy.
#
# ### Possible extensions
#
# - Compare first-visit and every-visit updates.
# - Try constant-step-size updates instead of running averages.
# - Tune the ε schedule and the number of episodes.
# - Add off-policy importance sampling.
# - Scale the grid and measure how sample complexity grows with the number of state–action pairs.
