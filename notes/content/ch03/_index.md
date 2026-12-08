---
title: Bellman Optimality Equation (BOE)
linkTitle: Bellman Optimality Equation (BOE)
book_number: 3
weight: 300
description: The Bellman optimality equation, its contraction properties, and value iteration.
---

## BOE

The Bellman optimality equation (BOE) characterizes the optimal state value \(v(s)\) and the corresponding optimal action value \(q(s, a)\). The optimal action value is
$$
q(s, a) = \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v(s').
$$
{#eq-3-1 num="3-1"}
Taking the maximum over all policies \(\pi\), the BOE in elementwise form is
$$
v(s) = \max_\pi \sum_a \pi(a \mid s) q(s, a), \quad s \in \mathcal{S}.
$$
{#eq-3-2 num="3-2"}

In matrix–vector form,
$$
v = \max_\pi (r_\pi + \gamma P_\pi v).
$$
{#eq-3-3 num="3-3"}

Since \(\sum_a \pi(a \mid s) = 1\), the maximum is attained by a deterministic greedy policy:
$$
\begin{aligned}
v(s) &= \max_{a \in \mathcal{A}(s)} q(s, a), \\
\pi(a \mid s) &=
\begin{cases}
1 \quad a = a^*, \\
0 \quad a \ne a^*.
\end{cases}
\end{aligned}
$$
{#eq-3-4 num="3-4"}
where \(a^* = \arg\max_{a \in \mathcal{A}(s)} q(s, a)\) and \(\mathcal{A}(s)\) is the set of actions available in state \(s\).

Equivalently, the BOE is the fixed-point equation
$$
v = f(v), \quad
f(v) := \max_\pi (r_\pi + \gamma P_\pi v).
$$
{#eq-3-5 num="3-5"}

## Properties of the BOE

The key properties of the BOE are that it has a unique solution and that value iteration converges to it. Both follow from the contraction mapping theorem.

### Fixed Points and Contractions

A point \(x^*\) is a *fixed point* of \(f\) if \(f(x^*) = x^*\). A mapping \(f: X \to X\) on a metric space is a *contraction* if there is a constant \(\gamma \in (0, 1)\) such that
$$
\lVert f(x_1) - f(x_2) \rVert \le \gamma \lVert x_1 - x_2 \rVert, \quad \forall x_1, x_2 \in X.
$$

*Contraction Mapping Theorem.* Let \(f\) be a contraction on a complete metric space. Then:

- *Existence:* \(f\) has a fixed point \(x^*\).
- *Uniqueness:* the fixed point is unique.
- *Algorithm:* for any \(x_0\), the sequence \(x_{k+1} = f(x_k)\) converges to \(x^*\), and the convergence is exponentially fast.

The proof is given in {{< xref page="/appendix/" anchor="app-contraction-mapping" >}}Appendix A.1{{< /xref >}}.

### Uniqueness of the BOE Solution

To apply the theorem to the BOE, it is enough to show that \(f\) in {{< xref eq="3-5" />}} is a contraction on \(\mathbb{R}^{\lvert \mathcal{S}\rvert}\) with the infinity norm. This is proved in {{< xref page="/appendix/" anchor="app-contraction-property" >}}Appendix A.2{{< /xref >}}. Consequently, the BOE has a unique solution \(v^*\).

### Value Iteration

The fixed-point iteration for the BOE is *value iteration*. Starting from any \(v_0\), iterate
$$
v_{k+1} = f(v_k) = \max_\pi (r_\pi + \gamma P_\pi v_k).
$$
{#eq-3-6 num="3-6"}
Elementwise,
$$
v_{k+1}(s) = \max_{a \in \mathcal{A}(s)} \left[\sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v_k(s')\right], \quad \forall s \in \mathcal{S}.
$$
By the contraction mapping theorem, \(v_k \to v^*\) exponentially fast for any initial \(v_0\). In practice, one stops when \(\lVert v_{k+1} - v_k\rVert\) is below a chosen tolerance. The greedy policy in {{< xref eq="3-4" />}} with respect to \(v^*\) is then an optimal policy.

In summary, the BOE has a unique fixed point \(v^*\), and value iteration provides a simple iterative method for computing it.
