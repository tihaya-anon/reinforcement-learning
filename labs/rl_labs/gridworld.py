"""A small stochastic gridworld MDP used by the tabular RL labs.

The environment model is exposed as dense tensors:

    P[s, a, s'] = p(s' | s, a)
    r[s, a]     = r(s, a) = E[R_t | S_t = s, A_t = a]

Actions are deterministic indices (up, right, down, left), but the transition
is stochastic: the intended action is executed with probability 1 - slip_prob,
and the agent slips to the left or right with probability slip_prob / 2 each.
"""

from __future__ import annotations

import torch

ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
ACTION_NAMES = ["up", "right", "down", "left"]
ACTION_ARROWS = ["↑", "→", "↓", "←"]

DEFAULT_N = 6
DEFAULT_OBSTACLES = frozenset({
    (1, 1), (1, 2), (1, 3),
    (2, 3), (3, 3),
    (4, 1), (4, 2), (4, 4),
})
DEFAULT_TERMINAL = (5, 5)
DEFAULT_START = (0, 0)


class GridWorld:
    """A small stochastic gridworld MDP with obstacles and one terminal state."""

    def __init__(
        self,
        n: int,
        obstacles: set[tuple[int, int]] | frozenset[tuple[int, int]],
        terminal: tuple[int, int],
        start: tuple[int, int] = (0, 0),
        gamma: float = 0.9,
        step_reward: float = -1.0,
        terminal_reward: float = 0.0,
        slip_prob: float = 0.1,
    ) -> None:
        self.n = n
        self.obstacles = frozenset(obstacles)
        self.terminal = terminal
        self.start = start
        self.gamma = gamma
        self.step_reward = step_reward
        self.terminal_reward = terminal_reward
        self.slip_prob = slip_prob

        assert start not in self.obstacles and terminal not in self.obstacles
        assert start != terminal
        assert 0 <= slip_prob < 1

        self.states = [
            (r, c)
            for r in range(n)
            for c in range(n)
            if (r, c) not in self.obstacles
        ]
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.idx_to_state = self.states
        self.num_states = len(self.states)
        self.terminal_idx = self.state_to_idx[terminal]

        self.P, self.r = self._build_mdp()

    def _move(self, state: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = ACTIONS[action]
        r, c = state[0] + dr, state[1] + dc
        if not (0 <= r < self.n and 0 <= c < self.n):
            return state
        if (r, c) in self.obstacles:
            return state
        return (r, c)

    def _build_mdp(self) -> tuple[torch.Tensor, torch.Tensor]:
        S, A = self.num_states, len(ACTIONS)
        P = torch.zeros((S, A, S))
        r = torch.zeros((S, A))

        for i, state in enumerate(self.states):
            if state == self.terminal:
                P[i, :, i] = 1.0
                r[i, :] = self.terminal_reward
                continue

            for a in range(A):
                outcomes = [
                    (a, 1.0 - self.slip_prob),
                    ((a - 1) % 4, self.slip_prob / 2),
                    ((a + 1) % 4, self.slip_prob / 2),
                ]
                for actual_action, prob in outcomes:
                    if prob == 0:
                        continue
                    nxt = self._move(state, actual_action)
                    j = self.state_to_idx[nxt]
                    P[i, a, j] += prob
                r[i, a] = self.step_reward

        return P, r

    def ascii_map(self) -> str:
        rows = []
        for r in range(self.n):
            row = []
            for c in range(self.n):
                if (r, c) == self.start:
                    row.append("S")
                elif (r, c) == self.terminal:
                    row.append("T")
                elif (r, c) in self.obstacles:
                    row.append("#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)

    def __repr__(self) -> str:
        return (
            f"GridWorld(n={self.n}, states={self.num_states}, "
            f"obstacles={len(self.obstacles)}, terminal={self.terminal}, "
            f"gamma={self.gamma}, slip={self.slip_prob})"
        )


def make_default_env() -> GridWorld:
    """Create the gridworld used in the notebook."""
    return GridWorld(
        n=DEFAULT_N,
        obstacles=DEFAULT_OBSTACLES,
        terminal=DEFAULT_TERMINAL,
        start=DEFAULT_START,
        gamma=0.9,
        step_reward=-1.0,
        slip_prob=0.1,
    )
