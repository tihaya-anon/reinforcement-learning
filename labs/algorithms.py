"""Shared result types and Bellman helpers for the planning lab.

The iteration functions themselves live in the notebook; this module contains
the pieces they share and the exact policy-evaluation routine used by policy
iteration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from gridworld import GridWorld


@dataclass
class Result:
    """Output of a planning algorithm."""

    name: str
    V: torch.Tensor
    policy: torch.Tensor
    outer_iterations: int
    bellman_backups: int
    linear_solves: int
    wall_time: float
    deltas: list[float] = field(default_factory=list)
    V_history: list[torch.Tensor] = field(default_factory=list)
    backup_index: list[int] = field(default_factory=list)
    eval_steps: Optional[int] = None


def q_values(V: torch.Tensor, env: GridWorld) -> torch.Tensor:
    """Return q(s, a) = r(s, a) + gamma * sum_s' p(s' | s, a) v(s')."""
    return env.r + env.gamma * (env.P @ V)


def greedy_policy(V: torch.Tensor, env: GridWorld) -> torch.Tensor:
    """Return the deterministic greedy policy pi(s) = argmax_a q(s, a)."""
    return q_values(V, env).argmax(dim=1)


def policy_evaluation(policy: torch.Tensor, env: GridWorld) -> torch.Tensor:
    """Exact policy evaluation by solving (I - gamma P_pi) v_pi = r_pi."""
    idx = torch.arange(env.num_states)
    P_pi = env.P[idx, policy]
    r_pi = env.r[idx, policy]
    A = torch.eye(env.num_states) - env.gamma * P_pi
    return torch.linalg.solve(A, r_pi)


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
    """Return ||v_k - v*||_infinity for every stored value iterate."""
    errors = [torch.max(torch.abs(Vk - V_star)).item() for Vk in result.V_history]
    return np.maximum(np.asarray(errors), 1e-12)
