"""Plotly visualizations for the tabular RL labs.

The palette matches `notes/colors.typ` so the lab and the Typst notes share
the same visual language.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from plotly.subplots import make_subplots

from algorithms import Result, value_errors
from gridworld import ACTION_ARROWS, GridWorld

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
    results: list[Result],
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
    vi_result: Result,
    truncated_results: list[Result],
    pi_result: Result,
    V_star: torch.Tensor,
) -> go.Figure:
    """Value-error curves for value iteration, truncated PI, and policy iteration."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Value iteration vs. truncated PI", "Policy iteration"),
        horizontal_spacing=0.10,
    )

    fig.add_trace(
        go.Scatter(
            x=vi_result.backup_index,
            y=value_errors(vi_result, V_star),
            mode="lines",
            name="Value iteration",
            line=dict(color=PALETTE["key"], width=2.2),
        ),
        row=1,
        col=1,
    )

    selected = [res for res in truncated_results if res.eval_steps in (5, 20)]
    colors = {5: "#d97706", 20: "#92400e"}
    dashes = {5: "dash", 20: "solid"}
    for res in selected:
        fig.add_trace(
            go.Scatter(
                x=res.backup_index,
                y=value_errors(res, V_star),
                mode="lines",
                name=res.name,
                line=dict(
                    color=colors.get(res.eval_steps, PALETTE["warm"]),
                    width=1.6,
                    dash=dashes.get(res.eval_steps, "solid"),
                ),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=pi_result.backup_index,
            y=value_errors(pi_result, V_star),
            mode="lines+markers",
            name="Policy iteration",
            line=dict(color=PALETTE["key"], width=2.2),
            marker=dict(size=6),
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||v<sub>k</sub> − v*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_yaxes(
        type="log",
        exponentformat="power",
        title_text="||v<sub>k</sub> − v*||<sub>∞</sub>",
        gridcolor=PALETTE["rule"],
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Bellman backups", gridcolor=PALETTE["rule"], row=1, col=1)
    fig.update_xaxes(title_text="Policy iteration round", gridcolor=PALETTE["rule"], row=1, col=2)
    for col in (1, 2):
        fig.add_hline(
            y=1e-8,
            line=dict(color=PALETTE["muted"], dash="dot", width=1),
            row=1,
            col=col,
            annotation_text="tol = 1e-8",
            annotation_position="top left",
            annotation_font=dict(size=9, color=PALETTE["muted"]),
        )
    fig.update_layout(
        template="plotly_white",
        height=500,
        width=1100,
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
    ms = [int(res.eval_steps) for res in truncated_results]
    times = [res.wall_time * 1000 for res in truncated_results]
    backups = [res.bellman_backups for res in truncated_results]
    outer = [res.outer_iterations for res in truncated_results]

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
            name="Truncated PI",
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
            name="Value iteration",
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
            name="Policy iteration",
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
        title_text="Evaluation sweeps per outer iteration (m)",
        gridcolor=PALETTE["rule"],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Evaluation sweeps per outer iteration (m)",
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
