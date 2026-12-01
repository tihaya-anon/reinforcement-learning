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
# # Dynamic Programming: VI, PI, and TPI
#
# This notebook implements and compares three dynamic-programming methods on a finite MDP:
#
# 1. **Value iteration (VI)**
# 2. **Policy iteration (PI)**
# 3. **Truncated policy iteration (TPI)**
#
# The rest of the notebook uses these abbreviations consistently:
#
# - **PIM** — policy improvement (the greedy step)
# - **PE** — policy evaluation
# - **VU** — value update
# - **VI / PI / TPI** — value / policy / truncated policy iteration
#
# We use PIM for the greedy step in both VI and PI, so PI always means policy iteration.
#
# The reusable code lives in the `rl_labs` package:
#
# - `rl_labs/gridworld.py` defines the stochastic gridworld environment and its transition tensors.
# - `rl_labs/algorithms.py` contains shared result types and Bellman helpers.
# - `rl_labs/plotting.py` contains the Plotly visualizations.
#
# This notebook focuses on the concrete iteration implementations and the comparison experiments. The implementation uses **PyTorch**, **NumPy**, and **Plotly**; no reinforcement-learning library (such as Gym) is used.
#
# The mathematical notation follows the Bellman equation notes: $v_\pi(s)$ for the state value, $q_\pi(s,a)$ for the action value, $v(s)$ for the optimal state value, and $v^*$ for the fixed-point solution.

# %%
from __future__ import annotations

import sys
import time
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

from rl_labs.algorithms import (
    Result,
    greedy_policy,
    optimal_action_fraction,
    q_values,
)
from rl_labs.gridworld import ACTION_ARROWS, GridWorld, make_default_env
from rl_labs.plotting import plot_convergence, plot_value_policy, plot_work

pio.renderers.default = "plotly_mimetype"
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)  # small tensors: avoid thread overhead
np.set_printoptions(precision=3, suppress=True)

print(f"torch {torch.__version__} | numpy {np.__version__} | renderer: {pio.renderers.default}")

# %% [markdown]
# ## 1. Gridworld MDP and notation
#
# The grid has $n \times n$ cells. Some cells are obstacles and cannot be entered; one cell is a terminal state. At each non-terminal state $s \in \mathcal{S}$, the agent chooses an action $a \in \mathcal{A}(s)$: **up**, **right**, **down**, or **left**.
#
# - The intended action is executed with probability $0.9$.
# - With probability $0.05$ each, the agent slips to the left or right of the intended direction.
# - If the resulting move is into a wall, an obstacle, or outside the grid, the agent stays in place.
# - Every non-terminal transition gives expected reward $r(s,a) = -1$.
# - The terminal state is absorbing and gives reward $0$.
# - The discount factor is $\gamma = 0.9$.
#
# The transition tensor `env.P` stores $p(s' \mid s,a)$, and `env.r` stores $r(s,a)$. The model is known, so all three algorithms are **planning** methods: they do not interact with a simulator or collect samples.
#
# Let $r(s,a) = \sum_r p(r \mid s,a)r$ be the expected immediate reward. The return is $G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$, and the state and action values are
#
# $$
# v_\pi(s) = \mathbb{E}_\pi[G_t \mid S_t = s],
# \qquad
# q_\pi(s,a) = \mathbb{E}_\pi[G_t \mid S_t = s, A_t = a].
# $$
#
# For a deterministic policy they satisfy
#
# $$
# v_\pi(s) = r(s,\pi(s)) + \gamma \sum_{s'} p(s' \mid s,\pi(s)) \, v_\pi(s'),
# $$
#
# $$
# q_\pi(s,a) = r(s,a) + \gamma \sum_{s'} p(s' \mid s,a) \, v_\pi(s').
# $$
#
# The Bellman optimality equation is
#
# $$
# v(s) = \max_\pi \sum_a \pi(a \mid s) \, q(s,a)
#      = \max_{a \in \mathcal{A}(s)} q(s,a),
# $$
#
# where $v(s)$ denotes the optimal state value and $v^*$ denotes the fixed-point vector. In matrix–vector form,
#
# $$
# v_\pi = r_\pi + \gamma P_\pi v_\pi,
# \qquad
# v_{k+1} = \max_\pi \left( r_\pi + \gamma P_\pi v_k \right).
# $$
#
# A deterministic policy is stored as one action index per state. Equivalently, $\pi(a \mid s) = 1$ for the chosen action and $0$ otherwise.

# %%
env = make_default_env()

print(env)
print()
print(env.ascii_map())
print()
print(f"P: {tuple(env.P.shape)} | r: {tuple(env.r.shape)}")

# Sanity check: each state-action row is a probability distribution.
assert torch.allclose(env.P.sum(dim=-1), torch.ones(env.num_states, env.P.shape[1]))


# %% [markdown]
# ## 2. One loop, three algorithms (VI, PI, TPI)
#
# All three algorithms are the same iterative loop. The only parameter is the number of PE backups before the next PIM.
#
# Given a current value $v$, compute the action values
# $$
# q(s,a) = r(s,a) + \gamma \sum_{s'} p(s' \mid s,a) \, v(s')
# $$
# and perform the **policy improvement (PIM)**
# $$
# \pi'(a \mid s) = 1[a = a^*(s)],
# \qquad
# a^*(s) = \arg\max_a q(s,a).
# $$
#
# Then perform **policy evaluation (PE)** for $m$ backups:
# $$
# v \leftarrow r_{\pi'} + \gamma P_{\pi'} v
# \qquad \text{($m$ times)}.
# $$
#
# The algorithms differ only in $m$:
#
# - **VI:** $m=1$. The PE backup is exactly the value update (VU):
# $$
# v_{k+1}(s) = \max_a q_k(s,a).
# $$
# - **PI:** $m\to\infty$, i.e. PE each greedy policy until $\|v_{\text{new}}-v\|<\epsilon$. No linear solve is used.
# - **TPI:** finite $m$. VI and PI are the two extremes.
#
# In the lecture-slide notation, for VI:
# $$
# q_k(s,a) = \sum_r p(r \mid s,a)r + \gamma \sum_{s'} p(s' \mid s,a) \, v_k(s'),
# $$
# $$
# \pi_{k+1}(a \mid s) = 1[a = a_k^*(s)],
# \qquad
# a_k^*(s) = \arg\max_a q_k(s,a),
# $$
# $$
# v_{k+1}(s) = \max_a q_k(s,a).
# $$
#
# In matrix–vector form,
# $$
# \pi_{k+1} = \arg\max_\pi \left( r_\pi + \gamma P_\pi v_k \right),
# \qquad
# v_{k+1} = r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k.
# $$
#
# The notebook implements this unified loop in `run_policy_iteration`; the experiments call it with `pe_steps=1`, `pe_steps=None`, and finite `pe_steps`.

# %%
@torch.no_grad()
def run_policy_iteration(
    env: GridWorld,
    pe_steps: int | None = None,
    tol: float = 1e-8,
    max_outer: int = 10_000,
    max_pe_steps: int = 100_000,
) -> Result:
    """Unified VI / PI / TPI loop.

    pe_steps=1     -> VI
    pe_steps=None  -> PI (PE to convergence)
    pe_steps=m     -> TPI
    """
    if pe_steps is not None:
        assert pe_steps >= 1

    V = torch.zeros(env.num_states)
    idx = torch.arange(env.num_states)

    deltas: list[float] = []
    V_history: list[torch.Tensor] = []
    backup_index: list[int] = []
    outer_V_history: list[torch.Tensor] = []
    outer_index: list[int] = []

    total_backups = 0
    outer_iterations = 0
    start_time = time.perf_counter()

    for _ in range(max_outer):
        outer_iterations += 1

        # Policy improvement (PIM): pi'(s) = argmax_a q(s, a).
        policy = greedy_policy(V, env)
        P_pi = env.P[idx, policy]
        r_pi = env.r[idx, policy]

        # Policy evaluation (PE): m Bellman backups. m=1 gives the VU of VI;
        # m=None evaluates the greedy policy to convergence (PI).
        delta = float("inf")
        pe_count = 0
        while True:
            V_new = r_pi + env.gamma * (P_pi @ V)
            delta = (V_new - V).abs().max().item()
            V = V_new
            total_backups += 1
            V_history.append(V.clone())
            backup_index.append(total_backups)
            deltas.append(delta)
            pe_count += 1

            if pe_steps is not None and pe_count >= pe_steps:
                break
            if pe_steps is None and delta < tol:
                break
            if pe_count >= max_pe_steps:
                break

        outer_V_history.append(V.clone())
        outer_index.append(outer_iterations)

        # Stop when the greedy policy is stable and the value has converged.
        new_policy = greedy_policy(V, env)
        if torch.equal(new_policy, policy) and delta < tol:
            break

    wall_time = time.perf_counter() - start_time

    if pe_steps is None:
        name = "PI (m=∞)"
    elif pe_steps == 1:
        name = "VI (m=1)"
    else:
        name = f"TPI (m={pe_steps})"

    return Result(
        name=name,
        V=V,
        policy=greedy_policy(V, env),
        outer_iterations=outer_iterations,
        bellman_backups=total_backups,
        wall_time=wall_time,
        deltas=deltas,
        V_history=V_history,
        backup_index=backup_index,
        outer_V_history=outer_V_history,
        outer_index=outer_index,
        pe_steps=pe_steps,
    )


# %% [markdown]
# ## 3. Experiments
#
# First compute a reference solution with PI. Then run VI and TPI with different PE depths. Each timing is the median of 5 runs on CPU. The value error is $\|v - v^*\|_\infty$, where $v^*$ is the reference solution from PI; "optimal actions" is the fraction of states whose chosen action is optimal (ties count as correct). Because the problem is tiny, treat the operation counts as the main comparison and the wall-clock times as indicative only.

# %%
def benchmark(run, repeats: int = 5) -> Result:
    """Run an algorithm several times and keep the median wall time."""
    results = [run() for _ in range(repeats)]
    best = results[-1]
    best.wall_time = float(np.median([r.wall_time for r in results]))
    return best


pi_result = benchmark(lambda: run_policy_iteration(env, pe_steps=None))
V_star = pi_result.V
pi_star = pi_result.policy

vi_result = benchmark(lambda: run_policy_iteration(env, pe_steps=1))
truncated_results = [
    benchmark(lambda m=m: run_policy_iteration(env, pe_steps=m))
    for m in (2, 5, 10, 20, 50)
]

print(f"Reference value range: [{V_star.min():.3f}, {V_star.max():.3f}]")
print(f"Optimal action at start: {ACTION_ARROWS[pi_star[env.state_to_idx[env.start]]]}")


# %%
def result_table(results: list[Result], V_star: torch.Tensor, env: GridWorld) -> str:
    lines = [
        "| Algorithm | Outer iterations | Bellman backups | PE steps | Time (ms) | Value error | Optimal actions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        value_error = (res.V - V_star).abs().max().item()
        opt_frac = optimal_action_fraction(res.policy, V_star, env)
        pe_steps = "∞" if res.pe_steps is None else str(res.pe_steps)
        lines.append(
            f"| {res.name} | {res.outer_iterations} | {res.bellman_backups} | {pe_steps} | "
            f"{res.wall_time * 1000:.2f} | {value_error:.2e} | {opt_frac * 100:.1f}% |"
        )
    return "\n".join(lines)


all_results = [vi_result, pi_result, *truncated_results]
display(Markdown(result_table(all_results, V_star, env)))

# %% [markdown]
# ### Convergence
#
# The left panel compares value error against total Bellman backups on a log scale; the right panel compares it against outer iterations. PI uses many PE backups per outer iteration but very few outer iterations, VI uses one PE backup per outer iteration, and TPI sits in between. The dotted line marks the tolerance $10^{-8}$.

# %%
tpi_m5 = next(res for res in truncated_results if res.pe_steps == 5)
tpi_m20 = next(res for res in truncated_results if res.pe_steps == 20)

plot_convergence([vi_result, pi_result, tpi_m5, tpi_m20], V_star).show()

# %% [markdown]
# ### Optimal values and greedy policies
#
# The three square heatmaps share one colorbar. Each cell shows $v(s)$ and the greedy action; ★ marks the terminal state, S marks the start, and dark cells are obstacles.

# %%
plot_value_policy(env, [vi_result, pi_result, tpi_m5]).show()

# %% [markdown]
# ### Runtime and work
#
# The left panel compares wall-clock time. In the right panel, Bellman backups use the left axis and outer iterations use the right axis.

# %%
plot_work(truncated_results, vi_result, pi_result).show()

# %% [markdown]
# ## 4. Discussion
#
# All three methods are the same loop with a different value of `pe_steps`:
#
# - **VI** (`m=1`) uses one PE backup per PIM. It needs many outer iterations, but each iteration is cheap.
# - **PI** (`m=∞`) evaluates each greedy policy to convergence with PE backups. It needs very few outer iterations, but each iteration can use many PE backups. No linear solve is involved.
# - **TPI** (finite `m`) interpolates between them. In the run above, small values such as `m=2` or `m=5` reduced the number of outer iterations relative to VI, at the cost of more total PE backups; large values such as `m=50` did much more work without a corresponding benefit.
#
# The table and figures make the trade-off visible. In this run, VI used 28 Bellman backups over 28 outer iterations, PI used 373 backups over 6 outer iterations, and TPI with $m=5$ used 50 backups over 10 outer iterations.
#
# - The left convergence panel uses total Bellman backups on the x-axis; it shows how much computation each method spends.
# - The right convergence panel uses outer iterations; it shows how many outer iterations each method needs.
# - All three methods eventually reach the same optimal values and an optimal greedy policy. Differences in the reported policy are only ties between equally optimal actions.
#
# The wall-clock times are only a few milliseconds on this tiny grid and vary between runs, so the operation counts are the more reliable comparison.
#
# ### Takeaways
#
# - Use **VI** when a single PE backup is cheap and many outer iterations are acceptable.
# - Use **PI** when PE to convergence is affordable and few outer iterations are desired.
# - Use **TPI** to trade off the number of outer iterations against the cost of each PE round.
# - Since all three share the same loop, changing `pe_steps` is enough to switch between them.
#
# ### Possible extensions
#
# - Vary the slip probability and compare how the methods respond to stochasticity.
# - Vary the PE tolerance and study its effect on TPI.
# - Scale the grid and measure runtime as a function of the number of states.
# - Compare with modified PI, which also uses a finite number of PE backups.
