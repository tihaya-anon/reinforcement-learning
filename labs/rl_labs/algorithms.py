"""Shared result types and Bellman helpers for the tabular RL labs.

The iteration algorithms themselves live in the notebooks. Policy evaluation is
iterative too: this keeps value iteration, policy iteration, and truncated
policy iteration structurally identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .gridworld import GridWorld


@dataclass
class Result:
    """Output of a planning algorithm."""

    name: str
    V: torch.Tensor
    policy: torch.Tensor
    outer_iterations: int
    bellman_backups: int
    wall_time: float
    deltas: list[float] = field(default_factory=list)
    V_history: list[torch.Tensor] = field(default_factory=list)
    backup_index: list[int] = field(default_factory=list)
    outer_V_history: list[torch.Tensor] = field(default_factory=list)
    outer_index: list[int] = field(default_factory=list)
    pe_steps: Optional[int] = None


def q_values(V: torch.Tensor, env: GridWorld) -> torch.Tensor:
    """Return q(s, a) = r(s, a) + gamma * sum_s' p(s' | s, a) v(s')."""
    return env.r + env.gamma * (env.P @ V)


def greedy_policy(V: torch.Tensor, env: GridWorld) -> torch.Tensor:
    """Return the deterministic greedy policy pi(s) = argmax_a q(s, a)."""
    return q_values(V, env).argmax(dim=1)


def optimal_action_fraction(
    policy: torch.Tensor,
    V_star: torch.Tensor,
    env: GridWorld,
    tol: float = 1e-8,
) -> float:
    """Fraction of states whose chosen action is optimal (ties count as correct)."""
    Q_star = q_values(V_star, env)
    best = Q_star.max(dim=1, keepdim=True).values
    chosen = Q_star.gather(1, policy[:, None])
    return (chosen >= best - tol).double().mean().item()


def value_errors(result: Result, V_star: torch.Tensor) -> np.ndarray:
    """Return ||v_k - v*||_infinity for every stored Bellman backup."""
    errors = [torch.max(torch.abs(Vk - V_star)).item() for Vk in result.V_history]
    return np.maximum(np.asarray(errors), 1e-12)


def outer_value_errors(result: Result, V_star: torch.Tensor) -> np.ndarray:
    """Return ||v - v*||_infinity after each outer iteration."""
    errors = [torch.max(torch.abs(Vk - V_star)).item() for Vk in result.outer_V_history]
    return np.maximum(np.asarray(errors), 1e-12)
