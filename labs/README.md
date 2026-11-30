# Reinforcement Learning Labs

Tabular reinforcement-learning labs built on a shared stochastic gridworld environment.

The labs currently cover two families of tabular methods:

- **Dynamic programming:** value iteration (VI), policy iteration (PI), and truncated policy iteration (TPI).
- **Monte Carlo control:** MC Basic, MC Exploring Starts, and MC ε-Greedy.

All dynamic-programming methods share one iterative PE loop: VI uses one PE backup per PIM, PI evaluates to convergence, and TPI uses a finite number of PE backups. We use PIM for the greedy step in both VI and PI, so PI always means policy iteration.

The Monte Carlo lab samples episodes from the model, estimates action values from returns, and compares greedy improvement with exploring starts and with an ε-greedy behavior policy. It uses a smaller $4 \times 4$ grid because MC Basic needs a full state–action sweep per policy iteration.

The implementation uses **PyTorch**, **NumPy**, and **Plotly** only; it does not use Gym or any other reinforcement-learning library.

The gridworld is stochastic by default (`slip_prob=0.1`); pass `slip_prob=0` to `GridWorld` for deterministic transitions.

The lab notation follows the notes; the VI section follows the L4 lecture slides, using PIM for the greedy step (called a policy update in the slides) and VU for the value update. The Plotly palette matches `../notes/colors.typ`.

## Environment

This directory is a [uv](https://docs.astral.sh/uv/) project. Python 3.12 is pinned for PyTorch compatibility, and PyTorch is resolved from the CPU-only index configured in `pyproject.toml`.

```bash
cd labs
uv sync

# Register the project-local Jupyter kernel (only needed once).
uv run python -m ipykernel install --sys-prefix \
  --name gridworld \
  --display-name "Python (gridworld uv)"
```

The notebooks are generated from the `.py` sources; edit the Python files, not the notebooks. To generate both notebooks and open them:

```bash
uv run jupytext --to notebook dynamic_programming.py monte_carlo.py

uv run jupyter lab
```

Open either generated notebook and select the **Python (gridworld uv)** kernel. The visualizations use Plotly's notebook MIME renderer, so they are interactive in JupyterLab.

To regenerate and execute a notebook from the command line:

```bash
uv run jupytext --to notebook --execute dynamic_programming.py
uv run jupytext --to notebook --execute monte_carlo.py
```

## Structure

- `gridworld.py` — the shared gridworld environment and its dense transition tensors.
- `algorithms.py` — shared `Result` type and Bellman helpers.
- `plotting.py` — Plotly visualizations (value/policy heatmaps, convergence, runtime, MC learning curves).
- `dynamic_programming.py` — the source for the VI, PI, and TPI lab.
- `monte_carlo.py` — the source for the MC Basic, Exploring Starts, and ε-Greedy lab.
- `dynamic_programming.ipynb`, `monte_carlo.ipynb` — generated notebooks (ignored by git; do not edit by hand).

The environment module is intentionally separate so future labs (for example Q-table or function-approximation methods) can reuse it.

## Lab contents

### Dynamic programming

1. Gridworld MDP with obstacles, a terminal state, and slippery transitions.
2. From-scratch implementations of VI (split into PIM and VU), PI, and TPI.
3. Interactive Plotly comparison of value error, optimal actions, wall time, and work (Bellman backups / outer iterations).
4. Discussion of the trade-offs and when each method is preferable.

### Monte Carlo control

1. Episode sampling from the gridworld model.
2. MC Basic, MC Exploring Starts, and MC ε-Greedy with a shared running-average estimator.
3. Learning curves for Q error and optimal actions, plus value/policy heatmaps.
4. A fixed-ε sweep showing the exploration/exploitation trade-off.
5. Discussion of exploring starts, behavior policies, and noisy estimates for rarely visited pairs.
