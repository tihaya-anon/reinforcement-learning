---
title: Bellman Equation
linkTitle: Bellman Equation
book_number: 2
weight: 200
description: Returns, state and action values, and the matrix–vector form of the Bellman equation.
---

## State–Action–Reward Chain

The agent interacts with the environment through a sequence of states, actions, and rewards:

$$
S_t \xrightarrow{A_t} R_{t+1}, \quad
S_{t+1} \xrightarrow{A_{t+1}} R_{t+2}, \quad
S_{t+2} \xrightarrow{A_{t+2}} R_{t+3}, \quad
\dots
$$

## Return \(G_t\)

The return is the discounted sum of future rewards:

$$
\begin{aligned}
G_t &= R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots \\
&= R_{t+1} + \gamma (R_{t+2} + \gamma R_{t+3} + \dots) \\
&= R_{t+1} + \gamma G_{t+1},
\end{aligned}
$$
where \(\gamma \in [0, 1)\) is the discount factor.

## State Value \(v_\pi(s)\)

The state value is the expected return starting from state \(s\) under policy \(\pi\):

$$
\begin{aligned}
v_\pi(s) &= \mathbb{E}[G_t \mid S_t = s] \\
&= \mathbb{E}[R_{t+1} + \gamma G_{t+1} \mid S_t = s] \\
&= \mathbb{E}[R_{t+1} \mid S_t = s] + \gamma \mathbb{E}[G_{t+1} \mid S_t = s].
\end{aligned}
$$

The first expectation is
$$
\begin{aligned}
\mathbb{E}[R_{t+1} \mid S_t = s] &= \sum_a \pi(a \mid s) \mathbb{E}[R_{t+1} \mid S_t = s, A_t = a] \\
&= \sum_a \pi(a \mid s) \sum_r p(r \mid s, a) r.
\end{aligned}
$$

The second expectation is
$$
\begin{aligned}
\mathbb{E}[G_{t+1} \mid S_t = s] &= \sum_{s'} \mathbb{E}[G_{t+1} \mid S_t = s, S_{t+1} = s'] p(s' \mid s) \\
&= \sum_{s'} \mathbb{E}[G_{t+1} \mid S_{t+1} = s'] p(s' \mid s) \\
&= \sum_{s'} v_\pi(s') \sum_a p(s' \mid s, a) \pi(a \mid s) \\
&= \sum_a \pi(a \mid s) \sum_{s'} p(s' \mid s, a) v_\pi(s').
\end{aligned}
$$

Substituting these back into the decomposition yields
$$
\begin{aligned}
v_\pi(s) &= \underbrace{\sum_a \pi(a \mid s) \sum_r p(r \mid s, a) r}_{\text{mean immediate reward}} + \gamma \underbrace{\sum_a \pi(a \mid s) \sum_{s'} p(s' \mid s, a) v_\pi(s')}_{\text{mean future reward}} \\
&= \sum_a \pi(a \mid s) \left[\sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v_\pi(s')\right], \quad \forall s \in \mathcal{S}.
\end{aligned}
$$

## Matrix–Vector Form

Define the expected immediate reward and the state transition probability by
$$
\begin{aligned}
r_\pi(s) &:= \sum_a \pi(a \mid s) \sum_r p(r \mid s, a) r, \\
p_\pi(s' \mid s) &:= \sum_a \pi(a \mid s) p(s' \mid s, a).
\end{aligned}
$$

Then the state value satisfies
$$
\begin{aligned}
v_\pi(s) &= \sum_a \pi(a \mid s) \sum_r p(r \mid s, a) r + \gamma \sum_a \pi(a \mid s) \sum_{s'} p(s' \mid s, a) v_\pi(s') \\
&= r_\pi(s) + \gamma \sum_{s'} p_\pi(s' \mid s) v_\pi(s').
\end{aligned}
$$

In elementwise form,
$$
v_\pi(s_i) = r_\pi(s_i) + \gamma \sum_{s_j} p_\pi(s_j \mid s_i) v_\pi(s_j).
$$

In matrix–vector form,
$$
v_\pi = r_\pi + \gamma P_\pi v_\pi,
$$
where

- \(v_\pi = [v_\pi(s_1), \dots, v_\pi(s_n)]^T \in \mathbb{R}^n\),
- \(r_\pi = [r_\pi(s_1), \dots, r_\pi(s_n)]^T \in \mathbb{R}^n\),
- \(P_\pi \in \mathbb{R}^{n \times n}\) with \([P_\pi]_{ij} = p_\pi(s_j \mid s_i)\) is the *state transition matrix*.

## Solving for State Values

Given
$$
v_\pi = r_\pi + \gamma P_\pi v_\pi,
$$
the state value has the closed-form solution
$$
v_\pi = (I - \gamma P_\pi)^{-1} r_\pi.
$$
To avoid computing a matrix inverse, we can iterate:
$$
v_{k+1} = r_\pi + \gamma P_\pi v_k, \quad
\lim_{k \to \infty} v_k = (I - \gamma P_\pi)^{-1} r_\pi.
$$

## Action Value \(q_\pi(s, a)\)

The state value measures the average return starting from a state. The action value measures the average return starting from a state and taking an action:

- *State value:* the average return obtained by *starting from a state*.
- *Action value:* the average return obtained by *starting from a state* and *taking an action*.

The action value is defined as
$$
q_\pi(s, a) = \mathbb{E}[G_t \mid S_t = s, A_t = a].
$$

By the law of total expectation, the state value decomposes into action values:
$$
\underbrace{\mathbb{E}[G_t \mid S_t = s]}_{v_\pi(s)} = \sum_a \underbrace{\mathbb{E}[G_t \mid S_t = s, A_t = a]}_{q_\pi(s, a)} \pi(a \mid s).
$$
Hence,
$$
v_\pi(s) = \sum_a \pi(a \mid s) q_\pi(s, a).
$$
{#eq-2-1 num="2-1"}

Recall that
$$
v_\pi(s) = \sum_a \pi(a \mid s) \underbrace{\left[\sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v_\pi(s')\right]}_{q_\pi(s, a)}.
$$
{#eq-2-2 num="2-2"}

Comparing {{< xref eq="2-1" />}} and {{< xref eq="2-2" />}}, we obtain
$$
q_\pi(s, a) = \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v_\pi(s').
$$
{#eq-2-3 num="2-3"}

{{< xref eq="2-1" />}} gives state values from action values; {{< xref eq="2-3" />}} gives the converse.

> [!NOTE] Values are description tools
> State value and action value summarize the expected return from a state and from a state–action pair, respectively. They are *description tools*, not ends in themselves: they describe how good a situation is, but they do not prescribe what to do. Whenever a new value-like quantity appears, ask what decision it helps make.
