"""Plotly visualizations for the tabular RL labs.

The palette matches `notes/common/colors.typ` so the lab and the Typst notes share
the same visual language.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from plotly.subplots import make_subplots

from .algorithms import Result, outer_value_errors, value_errors
from .gridworld import ACTION_ARROWS, GridWorld

pio.renderers.default = "plotly_mimetype"

PALETTE = {
    "key": "#2563eb",       # main quantities / policy arrows
    "warm": "#b45309",      # intermediate terms
    "muted": "#64748b",     # annotations
    "rule": "#cbd5e1",      # grid lines
    "ink": "#111827",       # text
    "obstacle": "#374151",  # blocked cells
}

VALUE_COLORSCALE = [
    [0.0, "#eff6ff"],
    [0.5, "#bfdbfe"],
    [1.0, "#60a5fa"],
]


def plot_value_policy(
    env: GridWorld,
    results: list,
    title: str = "Optimal values and greedy policies (★ terminal, S start)",
) -> go.Figure:
    """Interactive heatmaps of state values with greedy-policy arrows."""
    vmin = min(float(res.V.min()) for res in results)
    vmax = max(float(res.V.max()) for res in results)

    fig = make_subplots(
        rows=1,
        cols=len(results),
        horizontal_spacing=0.035,
        subplot_titles=[res.name for res in results],
    )

    for col, res in enumerate(results, start=1):
        values = np.full((env.n, env.n), np.nan)
        for i, (r, c) in enumerate(env.states):
            values[r, c] = res.V[i].item()

        fig.add_trace(
            go.Heatmap(
                z=values,
                x=list(range(env.n)),
                y=list(range(env.n)),
                colorscale=VALUE_COLORSCALE,
                zmin=vmin,
                zmax=vmax,
                coloraxis="coloraxis",
                showscale=False,
                hoverongaps=False,
                xgap=2,
                ygap=2,
                hovertemplate="value=%{z:.3f}<extra></extra>",
            ),
            row=1,
            col=col,
        )

        arrow_x, arrow_y, arrow_text = [], [], []
        for i, (r, c) in enumerate(env.states):
            if (r, c) == env.terminal:
                fig.add_annotation(
                    x=c,
                    y=r,
                    text="★",
                    showarrow=False,
                    font=dict(size=16, color=PALETTE["ink"]),
                    row=1,
                    col=col,
                )
                continue

            fig.add_annotation(
                x=c,
                y=r - 0.22,
                text=f"{res.V[i].item():.2f}",
                showarrow=False,
                font=dict(size=9, color=PALETTE["ink"]),
                row=1,
                col=col,
            )
            arrow_x.append(c)
            arrow_y.append(r + 0.22)
            arrow_text.append(ACTION_ARROWS[int(res.policy[i])])

        for r, c in env.obstacles:
            fig.add_shape(
                type="rect",
                x0=c - 0.5,
                x1=c + 0.5,
                y0=r - 0.5,
                y1=r + 0.5,
                line=dict(width=0),
                fillcolor=PALETTE["obstacle"],
                layer="above",
                row=1,
                col=col,
            )
            fig.add_annotation(
                x=c,
                y=r,
                text="✕",
                showarrow=False,
                font=dict(size=10, color="white"),
                row=1,
                col=col,
            )

        fig.add_trace(
            go.Scatter(
                x=arrow_x,
                y=arrow_y,
                mode="text",
                text=arrow_text,
                textfont=dict(size=15, color=PALETTE["ink"]),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )

        sr, sc = env.start
        fig.add_annotation(
            x=sc - 0.34,
            y=sr - 0.34,
            text="S",
            showarrow=False,
            font=dict(size=10, color=PALETTE["ink"]),
            row=1,
            col=col,
        )

        fig.update_xaxes(visible=False, row=1, col=col)
        fig.update_yaxes(visible=False, autorange="reversed", row=1, col=col)

        xref = "x" if col == 1 else f"x{col}"
        fig.update_xaxes(
            visible=False,
            row=1,
            col=col,
        )
        fig.update_yaxes(
            visible=False,
            autorange="reversed",
            scaleanchor=xref,
            scaleratio=1,
            row=1,
            col=col,
        )

    fig.update_layout(
        coloraxis=dict(
            colorscale=VALUE_COLORSCALE,
            cmin=vmin,
            cmax=vmax,
            colorbar=dict(
                title="state value",
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.17,
                len=0.45,
                thickness=10,
            ),
        ),
        title=title,
        template="plotly_white",
        height=560,
        width=420 * len(results),
        margin=dict(l=10, r=10, t=70, b=120),
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_convergence(
    results: list[Result],
    V_star: torch.Tensor,
) -> go.Figure:
    """Value-error curves versus Bellman backups and outer iterations."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Value error vs. Bellman backups",
            "Value error vs. outer iterations",
        ),
        horizontal_spacing=0.10,
    )

    for res in results:
        if res.pe_steps == 1:
            color, dash = PALETTE["key"], "solid"
        elif res.pe_steps is None:
            color, dash = PALETTE["ink"], "solid"
        elif res.pe_steps == 5:
            color, dash = "#d97706", "dash"
        else:
            color, dash = "#92400e", "dot"

        fig.add_trace(
            go.Scatter(
                x=res.backup_index,
                y=value_errors(res, V_star),
                mode="lines",
                name=res.name,
                line=dict(color=color, width=2.0, dash=dash),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.outer_index,
                y=outer_value_errors(res, V_star),
                mode="lines",
                name=res.name,
                line=dict(color=color, width=2.0, dash=dash),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||v - v*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||v - v*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(
        type="log",
        title_text="Bellman backups (log scale)",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Outer iterations", gridcolor=PALETTE["rule"], row=1, col=2)
    for col in (1, 2):
        fig.add_hline(
            y=1e-8,
            line=dict(color=PALETTE["muted"], dash="dot", width=1),
            row=1,  # pyright: ignore[reportArgumentType]
            col=col,  # pyright: ignore[reportArgumentType]
            annotation_text="tol = 1e-8",
            annotation_position="top left",
            annotation_font=dict(size=9, color=PALETTE["muted"]),
        )
    fig.update_layout(
        template="plotly_white",
        height=500,
        width=1150,
        margin=dict(l=60, r=20, t=60, b=125),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_work(
    truncated_results: list[Result],
    vi_result: Result,
    pi_result: Result,
) -> go.Figure:
    """Runtime and backup-count trade-offs for truncated policy iteration."""
    ms: list[int] = []
    times: list[float] = []
    backups: list[int] = []
    outer: list[int] = []
    for res in truncated_results:
        if res.pe_steps is None:
            continue
        ms.append(int(res.pe_steps))
        times.append(res.wall_time * 1000)
        backups.append(res.bellman_backups)
        outer.append(res.outer_iterations)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Runtime", "Work per algorithm"),
        horizontal_spacing=0.14,
        specs=[[{"type": "xy"}, {"type": "xy", "secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=ms,
            y=times,
            mode="lines+markers",
            name="TPI",
            line=dict(color=PALETTE["key"], width=2.2),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[min(ms), max(ms)],
            y=[vi_result.wall_time * 1000] * 2,
            mode="lines",
            name=vi_result.name,
            line=dict(color=PALETTE["warm"], dash="dash", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[min(ms), max(ms)],
            y=[pi_result.wall_time * 1000] * 2,
            mode="lines",
            name=pi_result.name,
            line=dict(color=PALETTE["muted"], dash="dot", width=1.6),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=ms,
            y=backups,
            mode="lines+markers",
            name="Bellman backups",
            line=dict(color=PALETTE["warm"], width=2.0),
            marker=dict(size=7),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=ms,
            y=outer,
            mode="lines+markers",
            name="Outer iterations",
            line=dict(color=PALETTE["key"], width=2.0),
            marker=dict(size=7),
        ),
        row=1,
        col=2,
        secondary_y=True,
    )

    fig.update_xaxes(
        title_text="PE backups per outer iteration (m)",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="PE backups per outer iteration (m)",
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="Median wall time (ms)", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_yaxes(
        title_text="Bellman backups",
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Outer iterations",
        color=PALETTE["key"],
        showgrid=False,
        row=1,
        col=2,
        secondary_y=True,
    )
    fig.update_layout(
        template="plotly_white",
        height=500,
        width=1150,
        margin=dict(l=60, r=20, t=60, b=125),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_mc_learning(results: list) -> go.Figure:
    """Q-error and optimal-action curves for Monte Carlo algorithms."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Q error vs. episodes",
            "Optimal actions vs. episodes",
        ),
        horizontal_spacing=0.10,
    )

    colors = [PALETTE["key"], PALETTE["warm"], "#d97706", PALETTE["muted"], "#7c3aed"]
    for i, res in enumerate(results):
        color = colors[i % len(colors)]
        q_hist = np.maximum(np.asarray(res.q_errors), 1e-12)

        fig.add_trace(
            go.Scatter(
                x=res.episode_index,
                y=q_hist,
                mode="lines+markers",
                name=res.name,
                line=dict(color=color, width=2.0),
                marker=dict(size=4),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.episode_index,
                y=res.opt_fracs,
                mode="lines+markers",
                name=res.name,
                line=dict(color=color, width=2.0),
                marker=dict(size=4),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||Q - Q*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Optimal action fraction",
        tickformat=".0%",
        range=[0, 1.02],
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Episodes", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_xaxes(title_text="Episodes", gridcolor=PALETTE["rule"], row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=470,
        width=1150,
        margin=dict(l=60, r=20, t=60, b=120),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_td_prediction(results: list) -> go.Figure:
    """Value-error curves for TD(0) prediction on a fixed policy."""
    fig = go.Figure()
    colors = [PALETTE["key"], PALETTE["warm"], "#d97706", PALETTE["muted"]]

    for i, res in enumerate(results):
        fig.add_trace(
            go.Scatter(
                x=res.episode_index,
                y=np.maximum(np.asarray(res.value_errors), 1e-12),
                mode="lines",
                name=res.name,
                line=dict(color=colors[i % len(colors)], width=2.0),
            )
        )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||V - v<sub>π</sub>||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
    )
    fig.update_xaxes(title_text="Episodes", gridcolor=PALETTE["rule"])
    fig.update_layout(
        template="plotly_white",
        height=450,
        width=900,
        margin=dict(l=70, r=20, t=40, b=90),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_policy_learning(
    results: list,
    optimal_start_value: float | None = None,
) -> go.Figure:
    """Policy-value and optimal-action curves for policy-gradient methods."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Policy value at start",
            "Optimal actions vs. episodes",
        ),
        horizontal_spacing=0.10,
    )

    colors = [PALETTE["key"], PALETTE["warm"], "#d97706", PALETTE["muted"], "#7c3aed"]
    for i, res in enumerate(results):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=res.episode_index,
                y=res.eval_returns,
                mode="lines+markers",
                name=res.name,
                line=dict(color=color, width=2.0),
                marker=dict(size=4),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.episode_index,
                y=res.opt_fracs,
                mode="lines+markers",
                name=res.name,
                line=dict(color=color, width=2.0),
                marker=dict(size=4),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    if optimal_start_value is not None:
        fig.add_hline(
            y=optimal_start_value,
            line=dict(color=PALETTE["muted"], dash="dot", width=1.2),
            annotation_text="optimal",
            annotation_position="top left",
            annotation_font=dict(size=9, color=PALETTE["muted"]),
            row=1,  # pyright: ignore[reportArgumentType]
            col=1,  # pyright: ignore[reportArgumentType]
        )

    fig.update_yaxes(title_text="Expected return", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_yaxes(
        title_text="Optimal action fraction",
        tickformat=".0%",
        range=[0, 1.02],
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Episodes", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_xaxes(title_text="Episodes", gridcolor=PALETTE["rule"], row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=470,
        width=1150,
        margin=dict(l=70, r=20, t=60, b=120),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_loss_curve(results: list, title: str = "TD loss") -> go.Figure:
    """Training-loss curves for deep value-based methods."""
    fig = go.Figure()
    colors = [PALETTE["key"], PALETTE["warm"], "#d97706", PALETTE["muted"]]

    for i, res in enumerate(results):
        fig.add_trace(
            go.Scatter(
                x=res.loss_index,
                y=res.losses,
                mode="lines",
                name=res.name,
                line=dict(color=colors[i % len(colors)], width=1.8),
            )
        )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text=title,
        gridcolor=PALETTE["rule"],
    )
    fig.update_xaxes(title_text="Gradient steps", gridcolor=PALETTE["rule"])
    fig.update_layout(
        template="plotly_white",
        height=420,
        width=900,
        margin=dict(l=70, r=20, t=40, b=90),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_robbins_monro(results: list, true_value: float = 0.0) -> go.Figure:
    """Mean estimate and error curves for Robbins–Monro step-size schedules."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Mean estimate", "Mean absolute error"),
        horizontal_spacing=0.10,
    )
    colors = [PALETTE["key"], PALETTE["warm"], "#d97706", PALETTE["muted"]]

    for i, res in enumerate(results):
        color = colors[i % len(colors)]
        fig.add_trace(
            go.Scatter(
                x=res.iterations,
                y=res.mean_path,
                mode="lines",
                name=res.name,
                line=dict(color=color, width=2.0),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=res.iterations,
                y=np.maximum(np.asarray(res.mean_error), 1e-12),
                mode="lines",
                name=res.name,
                line=dict(color=color, width=2.0),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.add_hline(
        y=true_value,
        line=dict(color=PALETTE["muted"], dash="dot", width=1.2),
        annotation_text="true value",
        annotation_position="top left",
        annotation_font=dict(size=9, color=PALETTE["muted"]),
        row=1,  # pyright: ignore[reportArgumentType]
        col=1,  # pyright: ignore[reportArgumentType]
    )
    fig.update_yaxes(title_text="estimate", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="|estimate - true value|",
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Iteration", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_xaxes(title_text="Iteration", gridcolor=PALETTE["rule"], row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=450,
        width=1050,
        margin=dict(l=60, r=20, t=60, b=100),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        hovermode="x unified",
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig


def plot_epsilon_sweep(
    epsilons: list[float],
    q_errors: list[float],
    opt_fracs: list[float],
) -> go.Figure:
    """Final performance of fixed-epsilon MC control as epsilon varies."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Final Q error", "Final optimal action fraction"),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(
            x=epsilons,
            y=np.maximum(np.asarray(q_errors), 1e-12),
            mode="lines+markers",
            name="Q error",
            line=dict(color=PALETTE["warm"], width=2.2),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=epsilons,
            y=opt_fracs,
            mode="lines+markers",
            name="Optimal actions",
            line=dict(color=PALETTE["key"], width=2.2),
            marker=dict(size=7),
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||Q - Q*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Optimal action fraction",
        tickformat=".0%",
        range=[0, 1.02],
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="ε", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_xaxes(title_text="ε", gridcolor=PALETTE["rule"], row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        height=440,
        width=1000,
        margin=dict(l=60, r=20, t=60, b=90),
        showlegend=False,
        font=dict(family="Inter, system-ui, sans-serif", color=PALETTE["ink"]),
    )
    return fig
