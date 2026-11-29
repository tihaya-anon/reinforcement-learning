# Reinforcement Learning Labs

Tabular reinforcement-learning labs built on a shared stochastic gridworld environment.

The current notebook compares three dynamic-programming methods:

- value iteration
- policy iteration
- truncated policy iteration

All three share one iterative policy-evaluation loop: value iteration uses one backup per policy update, policy iteration evaluates to convergence, and truncated policy iteration uses a finite number of backups.

The implementation uses **PyTorch**, **NumPy**, and **Plotly** only; it does not use Gym or any other reinforcement-learning library.

The gridworld is stochastic by default (`slip_prob=0.1`); pass `slip_prob=0` to `GridWorld` for deterministic transitions.

The notebook notation follows `../notes/bellman-equation.typ`; the value-iteration section follows the L4 lecture slides and splits each iteration into a policy update (PU) and a value update (VU). The Plotly palette matches `../notes/colors.typ`.

## Environment

This directory is a [uv](https://docs.astral.sh/uv/) project. Python 3.12 is pinned for PyTorch compatibility, and PyTorch is resolved from the CPU-only index configured in `pyproject.toml`.

```bash
cd labs
uv sync

# Register the project-local Jupyter kernel (only needed once).
uv run python -m ipykernel install --sys-prefix \
  --name gridworld \
  --display-name "Python (gridworld uv)"

uv run jupyter lab
```

Open `dynamic_programming.ipynb` and select the **Python (gridworld uv)** kernel. The visualizations use Plotly's notebook MIME renderer, so they are interactive in JupyterLab.

To execute the notebook from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace dynamic_programming.ipynb
```

## Structure

- `gridworld.py` — the shared gridworld environment and its dense transition tensors.
- `algorithms.py` — shared `Result` type and Bellman helpers.
- `plotting.py` — Plotly visualizations (value/policy heatmaps, convergence, runtime).
- `dynamic_programming.ipynb` — value iteration, policy iteration, and truncated policy iteration.

The environment module is intentionally separate so future labs (for example Monte Carlo or Q-table methods) can reuse it.

## Notebook contents

1. Gridworld MDP with obstacles, a terminal state, and slippery transitions.
2. From-scratch implementations of value iteration (split into policy update and value update), policy iteration, and truncated policy iteration.
3. Interactive Plotly comparison of value error, optimal actions, wall time, and work (Bellman backups / outer iterations).
4. Discussion of the trade-offs and when each method is preferable.
