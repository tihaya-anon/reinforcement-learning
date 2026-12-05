# Reinforcement Learning Labs

Tabular reinforcement-learning labs built on a shared stochastic gridworld environment.

The labs currently cover three families of tabular methods:

- **Dynamic programming:** value iteration (VI), policy iteration (PI), and truncated policy iteration (TPI).
- **Monte Carlo control:** MC Basic, MC Exploring Starts, and MC ε-Greedy.
- **Temporal-difference learning:** TD(0) prediction, Sarsa, n-step Sarsa, and Q-learning.

All dynamic-programming methods share one iterative PE loop: VI uses one PE backup per PIM, PI evaluates to convergence, and TPI uses a finite number of PE backups. We use PIM for the greedy step in both VI and PI, so PI always means policy iteration.

The Monte Carlo lab samples episodes from the model, estimates action values from returns, and compares greedy improvement with exploring starts and with an ε-greedy behavior policy. It uses a smaller $4 \times 4$ grid because MC Basic needs a full state–action sweep per policy iteration.

The temporal-difference lab updates values from single transitions. It first uses TD(0) to estimate the value of a fixed policy, then compares Sarsa, n-step Sarsa, and Q-learning for control. Sarsa is on-policy, Q-learning is off-policy, and n-step Sarsa interpolates between one-step TD and Monte Carlo. It uses the same $4 \times 4$ grid as the Monte Carlo lab, with 10,000 episodes and a decaying step size.

The implementation uses **PyTorch**, **NumPy**, and **Plotly** only; it does not use Gym or any other reinforcement-learning library.

The gridworld is stochastic by default (`slip_prob=0.1`); pass `slip_prob=0` to `GridWorld` for deterministic transitions.

The lab notation follows the notes; the VI section follows the L4 lecture slides, using PIM for the greedy step (called a policy update in the slides) and VU for the value update. The Plotly palette matches `../notes/common/colors.typ`.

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

The notebooks are generated from the `.py` sources in `notebooks/`; edit those Python files, not the notebooks. To generate all notebooks and open them:

```bash
uv run jupytext --to notebook notebooks/dynamic_programming.py notebooks/monte_carlo.py notebooks/temporal_difference.py

uv run jupyter lab
```

Open a generated notebook from `notebooks/` and select the **Python (gridworld uv)** kernel. The visualizations use Plotly's notebook MIME renderer, so they are interactive in JupyterLab.

To regenerate and execute a notebook from the command line:

```bash
uv run jupytext --to notebook --execute notebooks/dynamic_programming.py
uv run jupytext --to notebook --execute notebooks/monte_carlo.py
uv run jupytext --to notebook --execute notebooks/temporal_difference.py
```

## Structure

```sh
labs/
├── rl_labs/                  # shared, importable code
│   ├── __init__.py
│   ├── gridworld.py          # gridworld environment and transition tensors
│   ├── algorithms.py         # Result type and Bellman helpers
│   └── plotting.py           # Plotly visualizations
└── notebooks/                # jupytext sources for the notebooks
    ├── dynamic_programming.py
    ├── monte_carlo.py
    └── temporal_difference.py
```

- `rl_labs/gridworld.py` — the shared gridworld environment and its dense transition tensors.
- `rl_labs/algorithms.py` — shared `Result` type and Bellman helpers.
- `rl_labs/plotting.py` — Plotly visualizations (value/policy heatmaps, convergence, runtime, MC and TD learning curves, TD prediction curves).
- `notebooks/dynamic_programming.py` — the source for the VI, PI, and TPI lab.
- `notebooks/monte_carlo.py` — the source for the MC Basic, Exploring Starts, and ε-Greedy lab.
- `notebooks/temporal_difference.py` — the source for the TD(0), Sarsa, n-step Sarsa, and Q-learning lab.
- `notebooks/*.ipynb` — generated notebooks (ignored by git; do not edit by hand).

Each notebook adds the repository's `labs/` directory to `sys.path`, so `rl_labs` is importable whether the kernel starts in `notebooks/`, in `labs/`, or at the repository root. The shared package is intentionally separate so future labs (for example function-approximation methods) can reuse it.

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

### Temporal-difference learning

1. TD(0) prediction for a fixed ε-greedy policy, compared with the exact policy value.
2. Sarsa, n-step Sarsa, and Q-learning with a shared ε-greedy behavior policy.
3. Learning curves for Q error and optimal actions, plus value/policy heatmaps.
4. Discussion of bootstrapping, on-policy versus off-policy learning, and the bias–variance trade-off in n-step returns.
