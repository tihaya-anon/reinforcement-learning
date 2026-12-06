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
# # Robbins–Monro: Stochastic Root Finding
#
# The Robbins–Monro (RM) algorithm finds a root of $g(w)=0$ when only noisy observations of $g$ are available:
# $$
# w_{k+1} = w_k - \alpha_k \tilde g(w_k,\eta_k),
# $$
# where $\tilde g(w_k,\eta_k)=g(w_k)+\eta_k$ and $\mathbb{E}[\eta_k \mid \mathcal{H}_k]=0$.
#
# This notebook studies the simplest example: estimating an unknown mean. Let $X\sim\mathcal{N}(\mu,\sigma^2)$ and
# $$
# g(w) = \mathbb{E}[X] - w.
# $$
# The root is $w^*=\mu$. Each iteration observes a sample $x_k$ and applies
# $$
# w_{k+1} = w_k + \alpha_k(x_k-w_k).
# $$
# The step-size schedule determines whether the iterates converge, how fast they converge, and how much noise remains at the end.

# %%
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.io as pio

# Allow imports whether the kernel starts in notebooks/, labs/, or the repository root.
for candidate in (Path.cwd(), Path.cwd().parent, Path.cwd() / "labs"):
    if (candidate / "rl_labs").exists():
        sys.path.insert(0, str(candidate))
        break

from rl_labs.plotting import plot_robbins_monro

pio.renderers.default = "plotly_mimetype"
np.set_printoptions(precision=3, suppress=True)

print(f"numpy {np.__version__} | renderer: {pio.renderers.default}")


# %% [markdown]
# ## 1. Root-finding problem
#
# We set the true mean to $\mu=3$ and the noise standard deviation to $\sigma=1$. The initial estimate is deliberately far from the root: $w_1=0$.
#
# The noisy observation is
# $$
# \tilde g(w_k,\eta_k) = w_k - x_k,
# $$
# since $g(w_k)-w_k=\mu-w_k$ and $x_k=\mu+\eta_k$. Therefore
# $$
# w_{k+1}=w_k-\alpha_k(w_k-x_k)=w_k+\alpha_k(x_k-w_k).
# $$

# %%
TRUE_MEAN = 3.0
NOISE_STD = 1.0
INITIAL_ESTIMATE = 0.0
N_ITERATIONS = 500
N_RUNS = 100


def step_size(name: str, k: int) -> float:
    """Step size schedule for iteration k = 1, 2, ..."""
    if name == "1/k":
        return 1.0 / k
    if name == "1/sqrt(k)":
        return 1.0 / np.sqrt(k)
    if name == "constant 0.05":
        return 0.05
    raise ValueError(f"unknown schedule: {name}")


# %% [markdown]
# ## 2. Three step-size schedules
#
# We compare three choices:
#
# - $\alpha_k=1/k$ satisfies both Robbins–Monro conditions.
# - $\alpha_k=1/\sqrt{k}$ decays more slowly; it has high variance but moves quickly at the beginning.
# - A constant step size violates $\sum \alpha_k^2<\infty$, so it does not converge exactly. It settles into a noise floor and is useful when the target may change over time.
#
# Each schedule is run for 100 independent seeds, and we report the average estimate and average absolute error at each iteration.

# %%
@dataclass
class RMResult:
    """Averaged Robbins–Monro run for one step-size schedule."""

    name: str
    iterations: list[int]
    mean_path: list[float]
    mean_error: list[float]


def run_schedule(name: str) -> RMResult:
    """Average many independent Robbins–Monro runs for one schedule."""
    rng = np.random.default_rng(0)
    paths = np.zeros((N_RUNS, N_ITERATIONS + 1))
    paths[:, 0] = INITIAL_ESTIMATE

    for run in range(N_RUNS):
        w = INITIAL_ESTIMATE
        for k in range(1, N_ITERATIONS + 1):
            sample = rng.normal(TRUE_MEAN, NOISE_STD)
            w += step_size(name, k) * (sample - w)
            paths[run, k] = w

    iterations = list(range(1, N_ITERATIONS + 1))
    mean_path = paths[:, 1:].mean(axis=0)
    mean_error = np.abs(paths[:, 1:] - TRUE_MEAN).mean(axis=0)
    return RMResult(
        name=name,
        iterations=iterations,
        mean_path=mean_path.tolist(),
        mean_error=mean_error.tolist(),
    )


results = [run_schedule(name) for name in ("1/k", "1/sqrt(k)", "constant 0.05")]

for res in results:
    print(f"{res.name:>14}: final mean estimate = {res.mean_path[-1]:.3f}, final error = {res.mean_error[-1]:.3f}")


# %% [markdown]
# ## 3. Convergence curves
#
# The left panel shows the average estimate over 100 runs. The right panel shows the average absolute error on a log scale.
#
# The $1/k$ schedule converges to the root. The $1/\sqrt{k}$ schedule is slower to settle because its step sizes remain large for longer. The constant step size reaches a noise floor instead of converging exactly.

# %%
plot_robbins_monro(results, true_value=TRUE_MEAN).show()


# %% [markdown]
# ## 4. Connection to TD and Q-learning
#
# Robbins–Monro is the stochastic-approximation template behind many RL updates. For example, the incremental mean update
# $$
# \bar x_{k+1} = \bar x_k + \frac{1}{k}(x_k-\bar x_k)
# $$
# is exactly RM with $\alpha_k=1/k$. TD learning and Q-learning use the same form:
# $$
# w_{k+1} = w_k + \alpha_k\left(\text{target}_k - w_k\right),
# $$
# where the target contains a sampled reward and a bootstrapped value estimate.
#
# The important practical lesson is that the target can be noisy, but the update should still move in the direction of the current error. The step-size schedule controls the trade-off between fast initial progress and low final variance.

# %% [markdown]
# ## 5. Discussion
#
# - **Unbiased noise** keeps the expected update pointed toward the root.
# - **Finite variance** keeps the iterates from being dominated by rare samples.
# - **Step-size decay** is necessary for exact convergence. Too-fast decay stops the algorithm before it reaches the root; too-slow decay leaves persistent noise.
# - **Constant step sizes** are useful for tracking a moving target, which is common when the environment or policy changes during learning.
#
# The same reasoning explains why tabular TD methods often use decaying step sizes, while deep RL methods frequently use constant or slowly decaying learning rates.
