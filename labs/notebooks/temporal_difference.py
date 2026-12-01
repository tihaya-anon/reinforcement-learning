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
# # Temporal-Difference Learning: TD(0), Sarsa, n-step Sarsa, and Q-learning
#
# This notebook implements four temporal-difference (TD) methods on the same finite MDP:
#
# 1. **TD(0) prediction** — estimate the state value of a fixed policy from single transitions.
# 2. **Sarsa** — on-policy TD control with an ε-greedy behavior policy.
# 3. **n-step Sarsa** — a family that interpolates between one-step Sarsa and Monte Carlo.
# 4. **Q-learning** — off-policy TD control that learns optimal action values directly.
#
# The reusable code lives in the `rl_labs` package:
#
# - `rl_labs/gridworld.py` defines the stochastic gridworld environment and its transition tensors.
# - `rl_labs/algorithms.py` contains shared action-value and policy helpers.
# - `rl_labs/plotting.py` contains the Plotly visualizations.
#
# The mathematical notation follows the TD notes. For a fixed policy $\pi$, $v_\pi(s)$ is the state value and $q_\pi(s,a)$ is the action value. The TD estimate at time $t$ is written $V_t(s)$ or $Q_t(s,a)$, and the TD error is $\delta_t = \text{target} - \text{estimate}$.
#
# TD methods learn from experience and do not need the model. The gridworld model is used here only to sample transitions and to compute reference values for evaluation.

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
from rl_labs.plotting import plot_mc_learning, plot_td_prediction, plot_value_policy

pio.renderers.default = "plotly_mimetype"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
np.set_printoptions(precision=3, suppress=True)

print(f"torch {torch.__version__} | numpy {np.__version__} | renderer: {pio.renderers.default}")


# %% [markdown]
# ## 1. Gridworld environment
#
# The environment is a $4 \times 4$ stochastic gridworld with two obstacles, one terminal state, and a start state. It is the same grid used by the Monte Carlo lab, which keeps the learning curves easy to read within a few thousand episodes. Each non-terminal step gives reward $-1$, and the discount factor is $\gamma = 0.9$.
#
# The transition tensor `env.P` stores $p(s' \mid s,a)$ and `env.r` stores the expected immediate reward $r(s,a)$. The TD algorithms below interact with the model one transition at a time, exactly as they would with a simulator.

# %%
def make_td_env() -> GridWorld:
    """Small gridworld used by the temporal-difference lab."""
    return GridWorld(
        n=4,
        obstacles={(1, 1), (2, 2)},
        terminal=(3, 3),
        start=(0, 0),
        gamma=0.9,
        step_reward=-1.0,
        slip_prob=0.1,
    )


env = make_td_env()

print(env)
print()
print(env.ascii_map())
print()
print(f"P: {tuple(env.P.shape)} | r: {tuple(env.r.shape)}")

assert torch.allclose(env.P.sum(dim=-1), torch.ones(env.num_states, len(ACTIONS)))

start_state = env.state_to_idx[env.start]


# %% [markdown]
# ## 2. Reference values
#
# Two reference quantities are used for evaluation:
#
# - the optimal action values $Q^*$ and state values $V^*$, computed by value iteration;
# - the state value $v_\pi$ of a fixed policy, computed by solving the linear Bellman equation
#   $$
#   v_\pi = r_\pi + \gamma P_\pi v_\pi.
#   $$
#
# The TD algorithms themselves do not see these values; the references are used only to measure learning.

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
print(f"Optimal action at start: {ACTION_ARROWS[int(pi_star[start_state])]}")


# %% [markdown]
# For TD(0) prediction we use a fixed ε-greedy policy derived from $Q^*$ with $\epsilon = 0.3$. The exploration keeps every state visited often enough to estimate its value.

# %%
def epsilon_greedy_probs(Q: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Return the action probabilities of an ε-greedy policy derived from Q."""
    num_states, num_actions = Q.shape
    probs = torch.full((num_states, num_actions), epsilon / num_actions)
    best = Q.argmax(dim=1)
    probs[torch.arange(num_states), best] += 1.0 - epsilon
    return probs


def evaluate_policy(env: GridWorld, policy_probs: torch.Tensor) -> torch.Tensor:
    """Solve v_pi = r_pi + gamma P_pi v_pi for a stochastic policy."""
    P_pi = torch.einsum("sa,sap->sp", policy_probs, env.P)
    r_pi = (policy_probs * env.r).sum(dim=1)
    A = torch.eye(env.num_states) - env.gamma * P_pi
    return torch.linalg.solve(A, r_pi)


prediction_probs = epsilon_greedy_probs(Q_star, epsilon=0.3)
V_pi = evaluate_policy(env, prediction_probs)

print(f"Fixed-policy value range: [{V_pi.min():.3f}, {V_pi.max():.3f}]")


# %% [markdown]
# ## 3. Shared TD machinery
#
# TD control stores one action value per state–action pair. The result types below mirror the Monte Carlo lab so the same plotting helpers can be reused.
#
# The epsilon schedule is linear:
# $$
# \epsilon_k = \epsilon_{\text{start}} + \frac{\min(k, K_\epsilon)}{K_\epsilon}(\epsilon_{\text{end}} - \epsilon_{\text{start}}),
# $$
# where $k$ is the episode index and $K_\epsilon$ is the exploration horizon. Early episodes explore; later episodes exploit. The step size decays as
# $$
# \alpha_k = \frac{\alpha_0}{1 + k/K_\alpha},
# $$
# so early updates move quickly and later updates average out the noise.

# %%
@dataclass
class TDResult:
    """Output of a TD control run."""

    name: str
    Q: torch.Tensor
    policy: torch.Tensor
    episode_index: list[int]
    q_errors: list[float]
    opt_fracs: list[float]
    wall_time: float
    updates: int

    @property
    def V(self) -> torch.Tensor:
        return self.Q.max(dim=1).values

    @property
    def episodes(self) -> int:
        return self.episode_index[-1]


@dataclass
class TDPredictionResult:
    """Output of a TD(0) prediction run."""

    name: str
    V: torch.Tensor
    episode_index: list[int]
    value_errors: list[float]
    wall_time: float
    updates: int


def choose_action(
    Q: torch.Tensor,
    state: int,
    epsilon: float,
    generator: torch.Generator,
) -> int:
    """Sample an action from an ε-greedy policy derived from Q."""
    if epsilon > 0.0 and torch.rand((), generator=generator).item() < epsilon:
        return int(torch.randint(len(ACTIONS), (), generator=generator).item())
    return int(Q[state].argmax().item())


def sample_next_state(
    env: GridWorld,
    state: int,
    action: int,
    generator: torch.Generator,
) -> int:
    """Sample s' ~ p(s' | s, a) from the model."""
    return int(torch.multinomial(env.P[state, action], 1, generator=generator).item())


def q_error(Q: torch.Tensor, Q_star: torch.Tensor) -> float:
    """Maximum absolute error over all state–action pairs."""
    return (Q - Q_star).abs().max().item()


def epsilon_at(episode: int, start: float, end: float, decay_episodes: int) -> float:
    """Linear ε schedule."""
    fraction = min(1.0, (episode - 1) / decay_episodes) if decay_episodes > 0 else 1.0
    return start + (end - start) * fraction


def alpha_at(episode: int, start: float, decay_episodes: int) -> float:
    """Decaying step size α_k = α_0 / (1 + k / K_α)."""
    return start / (1.0 + episode / decay_episodes)


# %% [markdown]
# ## 4. TD(0) prediction
#
# For a fixed policy, TD(0) updates the state value after every transition:
# $$
# V(S_t) \leftarrow V(S_t) + \alpha \left[ R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right].
# $$
# The quantity in brackets is the TD error. When $S_{t+1}$ is terminal, no bootstrap term is added, so the target is just $R_{t+1}$.
#
# The implementation below follows the fixed ε-greedy policy and updates $V$ online. The reference $v_\pi$ is the exact solution of the policy's Bellman equation.

# %%
@torch.no_grad()
def td0_prediction(
    env: GridWorld,
    policy_probs: torch.Tensor,
    V_pi: torch.Tensor,
    n_episodes: int = 5_000,
    alpha: float = 0.05,
    max_steps: int = 200,
    checkpoint_every: int = 100,
    seed: int = 0,
) -> TDPredictionResult:
    """TD(0) prediction for a fixed stochastic policy."""
    generator = torch.Generator().manual_seed(seed)
    V = torch.zeros(env.num_states)
    checkpoints: list[int] = []
    value_errors: list[float] = []
    updates = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        state = start_state
        for _ in range(max_steps):
            action = int(torch.multinomial(policy_probs[state], 1, generator=generator).item())
            reward = float(env.r[state, action])
            next_state = sample_next_state(env, state, action, generator)
            updates += 1

            if next_state == env.terminal_idx:
                V[state] += alpha * (reward - V[state])
                break

            target = reward + env.gamma * V[next_state]
            V[state] += alpha * (target - V[state])
            state = next_state

        if episode % checkpoint_every == 0 or episode == n_episodes:
            checkpoints.append(episode)
            value_errors.append((V - V_pi).abs().max().item())

    return TDPredictionResult(
        name=f"TD(0), α={alpha:g}",
        V=V,
        episode_index=checkpoints,
        value_errors=value_errors,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
    )


td0_result = td0_prediction(env, prediction_probs, V_pi)

display(
    Markdown(
        "\n".join(
            [
                "| Algorithm | Episodes | Updates | Time (ms) | Value error |",
                "|---|---:|---:|---:|---:|",
                f"| {td0_result.name} | {td0_result.episode_index[-1]} | {td0_result.updates} | "
                f"{td0_result.wall_time * 1000:.0f} | {td0_result.value_errors[-1]:.2f} |",
            ]
        )
    )
)

plot_td_prediction([td0_result]).show()


# %% [markdown]
# TD(0) converges toward $v_\pi$, but the error remains noisy because the estimate is updated from one transition at a time. The plot uses a log scale; the value error is a maximum over states, so it is dominated by the least-visited states.

# %% [markdown]
# ## 5. Sarsa: on-policy TD control
#
# Sarsa estimates the action value of the policy it follows. After observing $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$, it applies
# $$
# Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \left[ R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t) \right].
# $$
# The next action $A_{t+1}$ is sampled from the same ε-greedy behavior policy, so the behavior policy and the target policy coincide: Sarsa is **on-policy**.
#
# The implementation improves the greedy policy implicitly by taking the argmax of $Q$ whenever a policy is needed.

# %%
@torch.no_grad()
def sarsa(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n_episodes: int = 10_000,
    alpha_start: float = 0.05,
    alpha_decay: int = 7_000,
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.0,
    decay_episodes: int = 7_000,
    max_steps: int = 200,
    checkpoint_every: int = 200,
    seed: int = 0,
) -> TDResult:
    """On-policy TD control with an ε-greedy behavior policy."""
    generator = torch.Generator().manual_seed(seed)
    Q = torch.zeros(env.num_states, len(ACTIONS))
    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    updates = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        alpha = alpha_at(episode, alpha_start, alpha_decay)
        epsilon = epsilon_at(episode, epsilon_start, epsilon_end, decay_episodes)
        state = start_state
        action = choose_action(Q, state, epsilon, generator)

        for _ in range(max_steps):
            reward = float(env.r[state, action])
            next_state = sample_next_state(env, state, action, generator)
            updates += 1

            if next_state == env.terminal_idx:
                Q[state, action] += alpha * (reward - Q[state, action])
                break

            next_action = choose_action(Q, next_state, epsilon, generator)
            target = reward + env.gamma * Q[next_state, next_action]
            Q[state, action] += alpha * (target - Q[state, action])
            state, action = next_state, next_action

        if episode % checkpoint_every == 0 or episode == n_episodes:
            policy = Q.argmax(dim=1)
            checkpoints.append(episode)
            q_errors.append(q_error(Q, Q_star))
            opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    return TDResult(
        name="Sarsa",
        Q=Q,
        policy=Q.argmax(dim=1),
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
    )


sarsa_result = sarsa(env, Q_star, V_star)
print(f"Sarsa: {sarsa_result.episodes} episodes, {sarsa_result.updates} updates")


# %% [markdown]
# ## 6. n-step Sarsa
#
# n-step Sarsa replaces the one-step target by an $n$-step return:
# $$
# G_{t:t+n} = R_{t+1} + \gamma R_{t+2} + \cdots + \gamma^{n-1} R_{t+n} + \gamma^n Q(S_{t+n}, A_{t+n}).
# $$
# The update for a state–action pair at time $\tau$ is
# $$
# Q(S_\tau,A_\tau) \leftarrow Q(S_\tau,A_\tau) + \alpha \left[ G_{\tau:\tau+n} - Q(S_\tau,A_\tau) \right].
# $$
#
# The implementation keeps the last $n$ transitions in lists and updates one pair at a time. If the episode terminates before $n$ steps, the return is truncated and no bootstrap term is used. With $n=1$ this reduces to Sarsa; as $n \to \infty$ it approaches Monte Carlo.

# %%
@torch.no_grad()
def n_step_sarsa(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n: int = 3,
    n_episodes: int = 10_000,
    alpha_start: float = 0.05,
    alpha_decay: int = 7_000,
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.0,
    decay_episodes: int = 7_000,
    max_steps: int = 200,
    checkpoint_every: int = 200,
    seed: int = 0,
) -> TDResult:
    """On-policy n-step Sarsa with an ε-greedy behavior policy."""
    assert n >= 1
    generator = torch.Generator().manual_seed(seed)
    Q = torch.zeros(env.num_states, len(ACTIONS))
    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    updates = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        alpha = alpha_at(episode, alpha_start, alpha_decay)
        epsilon = epsilon_at(episode, epsilon_start, epsilon_end, decay_episodes)
        state = start_state
        states = [state]
        actions = [choose_action(Q, state, epsilon, generator)]
        rewards: list[float] = []
        T: int | None = None
        t = 0

        while True:
            # Safety guard: the gridworld episodes terminate well before max_steps.
            if T is None and t >= max_steps:
                break

            if T is None or t < T:
                state_t = states[t]
                action_t = actions[t]
                reward = float(env.r[state_t, action_t])
                next_state = sample_next_state(env, state_t, action_t, generator)
                rewards.append(reward)
                states.append(next_state)
                updates += 1

                if next_state == env.terminal_idx:
                    T = t + 1
                else:
                    actions.append(choose_action(Q, next_state, epsilon, generator))

            tau = t - n + 1
            T_eff = T if T is not None else float("inf")

            if tau >= 0:
                G = 0.0
                upper = min(tau + n, T_eff)
                for i in range(tau + 1, int(upper) + 1):
                    G += (env.gamma ** (i - tau - 1)) * rewards[i - 1]
                if tau + n < T_eff:
                    G += (env.gamma**n) * Q[states[tau + n], actions[tau + n]].item()
                Q[states[tau], actions[tau]] += alpha * (G - Q[states[tau], actions[tau]])

            if T is not None and tau == T - 1:
                break
            t += 1

        if episode % checkpoint_every == 0 or episode == n_episodes:
            policy = Q.argmax(dim=1)
            checkpoints.append(episode)
            q_errors.append(q_error(Q, Q_star))
            opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    return TDResult(
        name=f"n-step Sarsa (n={n})",
        Q=Q,
        policy=Q.argmax(dim=1),
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
    )


n_step_results = [n_step_sarsa(env, Q_star, V_star, n=n) for n in (3, 5, 10)]
for result in n_step_results:
    print(f"{result.name}: {result.episodes} episodes, {result.updates} updates")


# %% [markdown]
# ## 7. Q-learning: off-policy TD control
#
# Q-learning uses the maximum action value at the next state:
# $$
# Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha \left[ R_{t+1} + \gamma \max_a Q(S_{t+1},a) - Q(S_t,A_t) \right].
# $$
# The behavior policy is still ε-greedy, but the target is the greedy policy. Since the behavior and target policies can differ, Q-learning is **off-policy**.

# %%
@torch.no_grad()
def q_learning(
    env: GridWorld,
    Q_star: torch.Tensor,
    V_star: torch.Tensor,
    n_episodes: int = 10_000,
    alpha_start: float = 0.05,
    alpha_decay: int = 7_000,
    epsilon_start: float = 0.2,
    epsilon_end: float = 0.0,
    decay_episodes: int = 7_000,
    max_steps: int = 200,
    checkpoint_every: int = 200,
    seed: int = 0,
) -> TDResult:
    """Off-policy TD control with an ε-greedy behavior policy."""
    generator = torch.Generator().manual_seed(seed)
    Q = torch.zeros(env.num_states, len(ACTIONS))
    checkpoints: list[int] = []
    q_errors: list[float] = []
    opt_fracs: list[float] = []
    updates = 0
    start_time = time.perf_counter()

    for episode in range(1, n_episodes + 1):
        alpha = alpha_at(episode, alpha_start, alpha_decay)
        epsilon = epsilon_at(episode, epsilon_start, epsilon_end, decay_episodes)
        state = start_state

        for _ in range(max_steps):
            action = choose_action(Q, state, epsilon, generator)
            reward = float(env.r[state, action])
            next_state = sample_next_state(env, state, action, generator)
            updates += 1

            if next_state == env.terminal_idx:
                target = reward
            else:
                target = reward + env.gamma * Q[next_state].max().item()

            Q[state, action] += alpha * (target - Q[state, action])

            if next_state == env.terminal_idx:
                break
            state = next_state

        if episode % checkpoint_every == 0 or episode == n_episodes:
            policy = Q.argmax(dim=1)
            checkpoints.append(episode)
            q_errors.append(q_error(Q, Q_star))
            opt_fracs.append(optimal_action_fraction(policy, V_star, env))

    return TDResult(
        name="Q-learning",
        Q=Q,
        policy=Q.argmax(dim=1),
        episode_index=checkpoints,
        q_errors=q_errors,
        opt_fracs=opt_fracs,
        wall_time=time.perf_counter() - start_time,
        updates=updates,
    )


q_result = q_learning(env, Q_star, V_star)
print(f"Q-learning: {q_result.episodes} episodes, {q_result.updates} updates")


# %% [markdown]
# ## 8. Experiments
#
# All control algorithms use 10,000 episodes, the same decaying step size, and the same ε schedule. The table reports:
#
# - total episodes;
# - total updates (one per observed transition);
# - wall-clock time;
# - maximum Q error against $Q^*$;
# - fraction of states whose greedy action is optimal (ties count as correct).
#
# The Q error is a maximum over all state–action pairs, including pairs that are rarely visited. The optimal-action fraction is often the more useful measure of control performance.

# %%
def control_table(results: list[TDResult], Q_star: torch.Tensor, V_star: torch.Tensor, env: GridWorld) -> str:
    lines = [
        "| Algorithm | Episodes | Updates | Time (ms) | Q error | Optimal actions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        lines.append(
            f"| {res.name} | {res.episodes} | {res.updates} | {res.wall_time * 1000:.0f} | "
            f"{q_error(res.Q, Q_star):.2f} | {res.opt_fracs[-1] * 100:.1f}% |"
        )
    return "\n".join(lines)


control_results = [sarsa_result, *n_step_results, q_result]
display(Markdown(control_table(control_results, Q_star, V_star, env)))


# %% [markdown]
# In this run, Sarsa and Q-learning reach an optimal greedy action in every state. The n-step variants are also strong: n=3 and n=10 are optimal in every state, and n=5 is optimal in all but one. Their Q error is larger than one-step Sarsa's, showing that a noisier Q-table need not hurt the greedy policy.

# %% [markdown]
# ### Learning curves
#
# The left panel shows $\|Q - Q^*\|_\infty$ against episodes. The right panel shows the fraction of states whose greedy action is optimal. The n-step curves are noisier because their targets sum several random rewards; larger $n$ increases variance but propagates reward information faster.

# %%
plot_mc_learning([sarsa_result, *n_step_results, q_result]).show()


# %% [markdown]
# ### Learned values and greedy policies
#
# The heatmaps show the greedy value $\max_a Q(s,a)$ and the corresponding action. ★ marks the terminal state, S marks the start, and dark cells are obstacles.

# %%
plot_value_policy(
    env,
    [sarsa_result, n_step_results[-1], q_result],
    title="Learned values and greedy policies (★ terminal, S start)",
).show()


# %% [markdown]
# ## 9. Discussion
#
# The experiments show the expected behavior:
#
# - **TD(0) prediction** converges toward the fixed policy's value. The residual error is largest in rarely visited states, which is why the fixed policy uses a fairly large ε.
# - **Sarsa** is on-policy: it evaluates the same ε-greedy policy that generates the data. It is stable and usually reaches a good greedy policy.
# - **n-step Sarsa** interpolates between Sarsa and Monte Carlo. Small $n$ has low variance and a short delay; large $n$ propagates rewards farther but has higher variance. The Q-error curves are noisier for larger $n$, while the greedy policy can remain good.
# - **Q-learning** is off-policy: it follows an ε-greedy behavior policy but bootstraps from the greedy target. It can learn optimal values even when the behavior policy explores, at the cost of noisier updates from the maximum.
#
# The comparison is deliberately simple. The algorithms use the same step size and exploration schedule, and the grid is small. The operation counts and wall-clock times are indicative only.
#
# ### Takeaways
#
# - TD updates combine a sampled reward with a bootstrapped estimate; there is no need to wait for the end of an episode.
# - Sarsa's target uses the action actually taken, so it is on-policy. Q-learning's target uses a maximum, so it is off-policy.
# - The parameter $n$ in n-step Sarsa trades bias for variance and controls how quickly reward information propagates.
# - Always separate value error from policy quality: a noisy Q-table can still induce an optimal greedy policy.
#
# ### Possible extensions
#
# - Compare expected Sarsa with Sarsa and Q-learning.
# - Add eligibility traces (TD(λ)).
# - Use a cliff-walking environment to make the on-policy/off-policy difference more visible.
# - Replace the tabular update with linear function approximation.
# - Tune the step size, ε schedule, and number of episodes.
