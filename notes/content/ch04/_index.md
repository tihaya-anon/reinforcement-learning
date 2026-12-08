---
title: Value Iteration and Policy Iteration
linkTitle: Value Iteration and Policy Iteration
book_number: 4
weight: 400
description: Value iteration, policy iteration, and truncated policy iteration as alternating policy improvement and policy evaluation.
---

## Value Iteration (VI)

Recall BOE
$$
v = \max_\pi (r_\pi + \gamma P_\pi v)
$$
The *contraction mapping theorem* suggests an iterative algorithm:
$$
v_{k+1} = f(v_k) = \max_\pi (r_\pi + \gamma P_\pi v), \quad k = 0,1,2\dots
$$
This iteration can be decomposed into two steps. Here PIM denotes the greedy policy improvement step; the L4 slides call this operation a policy update.
- *Step 1: policy improvement (PIM).* This step solves

  $$
  \pi_{k+1} = \arg\max_\pi (r_\pi + \gamma P_\pi v_k)
  $$

  where \(v_k\) is given.
- *Step 2: value update (VU).* This step computes

  $$
  v_{k+1} = r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k
  $$

  Initialize with a guess \(v_0\).

## VI - Elementwise Form

### Step 1: policy improvement

$$
\begin{aligned}
\pi_{k+1} &= \arg\max_\pi (r_\pi + \gamma P_\pi v_k) \\
&\Longleftrightarrow \pi_{k+1}(s) = \arg\max_\pi \sum_a \pi(a \mid s) \underbrace{\left[\sum_r p(r \mid s, a)r + \gamma \sum_{s'} p(s' \mid s, a) v_k (s')\right]}_{q_k(s,a)}, \quad s \in \mathcal{S}
\end{aligned}
$$

The optimal policy is
$$
\pi_{k+1} (a \mid s) = \begin{cases}
1 & a = a_k^*(s), \\
0 & a \ne a_k^*(s)
\end{cases}
$$
where \(a_k^*(s) = \arg\max_a q_k (a,s)\). \(\pi_{k+1}\) is called a *greedy policy*.

### Step 2: value update

$$
\begin{aligned}
v_{k+1} &= r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k \\
&\Longleftrightarrow v_{k+1}(s) = \sum_a \pi_{k+1} (a \mid s) \underbrace{\left[\sum_r p(r \mid s, a)r + \gamma \sum_{s'} p(s' \mid s, a) v_k (s')\right]}_{q_k(s,a)}, \quad s \in \mathcal{S}
\end{aligned}
$$

Because \(\pi_{k+1}\) is greedy, this simplifies to
$$
v_{k+1}(s) = \max_a q_k (a,s)
$$

### Procedure Summary

$$
v_k (s) \xrightarrow{\text{PIM}} \pi_{k+1} (a \mid s) \xrightarrow{\text{VU}} v_{k+1} (s) \xrightarrow{\text{PIM}} \dots
$$

## Policy Iteration (PI)

Recall Bellman Equation
$$
v_\pi = r_\pi + \gamma P_\pi v_\pi
$$
Given a \(\pi\), we can get its state value \(v_\pi\) by solving the Bellman Equation. Policy iteration starts here.
- *Step 1: policy evaluation (PE).* This step computes the state value of \(\pi_k\)

  $$
  v_{\pi_k} = r_{\pi_k} + \gamma P_{\pi_k} v_{\pi_k}
  $$

  where \(\pi_k\) is given.

- *Step 2: policy improvement (PIM).*

  $$
  \pi_{k+1} = \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_k})
  $$

## PI - Elementwise Form

### Step 1: policy evaluation

$$
\begin{aligned}
v_{\pi_k}^{(j+1)} &= r_{\pi_k} + \gamma P_{\pi_k} v_{\pi_k}^{(j)}, \quad j = 0,1,2\dots \\
&\Longleftrightarrow v_{\pi_k}^{(j+1)} (s) = \sum_a \pi_k (a \mid s) \left[ \sum_r p(r \mid s, a)r + \gamma \sum_{s'} p(s' \mid s, a) v_{\pi_k}^{(j)} (s')\right], \quad s \in \mathcal{S}
\end{aligned}
$$

Stop when \(j\) is sufficiently large or \(\lVert v_{\pi_k}^{(j+1)} - v_{\pi_k}^{(j)} \rVert\) is sufficiently small.

### Step 2: policy improvement

$$
\begin{aligned}
\pi_{k+1} &= \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_k}) \\
&\Longleftrightarrow \pi_{k+1} (s) = \arg\max_\pi \sum_a \pi(a \mid s) \underbrace{\left[\sum_r p(r \mid s,a)r + \gamma \sum_{s'} p(s' \mid s,a) v_{\pi_k} (s')\right]}_{q_{\pi_k}(s,a)}, \quad s \in \mathcal{S}
\end{aligned}
$$

The resulting greedy policy is
$$
\pi_{k+1} (a \mid s) = \begin{cases}
1 & a = a_k^*(s), \\
0 & a \ne a_k^*(s)
\end{cases}
$$
where \(a_k^*(s) = \arg\max_a q_{\pi_k}(s,a)\).

### Procedure Summary

$$
\pi_k \xrightarrow{\text{PE}} v_{\pi_k} \xrightarrow{\text{PIM}} \pi_{k+1} \xrightarrow{\text{PE}} \dots
$$

## Truncated Policy Iteration (TPI)

### Compare VI and PI

The two algorithms are closely related:
$$
\begin{aligned}
\text{PI} &: \pi_0 \xrightarrow{\text{PE}} & v_{\pi_0} &\xrightarrow{\text{PIM}} & \pi_1 &\xrightarrow{\text{PE}} & v_{\pi_1} &\xrightarrow{\text{PIM}} & \pi_2 &\xrightarrow{\text{PE}} & v_{\pi_2} &\xrightarrow{\text{PIM}} \dots\\
\text{VI} &: & v_0 &\xrightarrow{\text{PIM}} & \pi'_1 &\xrightarrow{\text{VU}} & v_1 &\xrightarrow{\text{PIM}} & \pi'_2 &\xrightarrow{\text{VU}} & v_2 &\xrightarrow{\text{PIM}} \dots
\end{aligned}
$$

More precisely:

|  | PI | VI | Comments |
| --- | --- | --- | --- |
| \(1)\ \text{Policy}\) | \(\pi_0\) | - |  |
| \(2)\ \text{Value}\) | \(v_{\pi_0} = r_{\pi_0} + \gamma P_{\pi_0} v_{\pi_0}\) | \(v_0 = v_{\pi_0}\) |  |
| \(3)\ \text{Policy}\) | \(\pi_1 = \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_0})\) | \(\pi_1 = \arg\max_\pi (r_\pi + \gamma P_\pi v_0)\) | The two policies are the same |
| \(4)\ \text{Value}\) | \(v_{\pi_1} = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}\) | \(v_1 = r_{\pi_1} + \gamma P_{\pi_1} v_0\) | \(v_{\pi_1} \ge v_1 \text{ since } v_{\pi_1} \ge v_{\pi_0}\) |
| \(5)\ \text{Policy}\) | \(\pi_2 = \arg\max_\pi (r_\pi + \gamma P_\pi v_{\pi_1})\) | \(\pi_2 = \arg\max_\pi (r_\pi + \gamma P_\pi v_1)\) |  |
| \(\vdots\) | \(\vdots\) | \(\vdots\) | \(\vdots\) |
{#tbl-4-1 num="4-1" caption="Comparison of policy iteration (PI) and value iteration (VI)."}

Initializing with \(v_0 = v_{\pi_0}\), VI and PI differ at step \(4\). More specifically, consider the step of *solving* \(v_{\pi_1} = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}\):
$$
\begin{aligned}
v_{\pi_1}^{(0)} & = v_0 \\
\text{VI} \longleftarrow v_1 \longleftarrow v_{\pi_1}^{(1)} & = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}^{(0)} \\
v_{\pi_1}^{(2)} & = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}^{(1)} \\
& \vdots \\
\text{TPI} \longleftarrow \bar{v}_1 \longleftarrow v_{\pi_1}^{(j)} & = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}^{(j-1)} \\
& \vdots \\
\text{PI} \longleftarrow v_{\pi_1} \longleftarrow v_{\pi_1}^{(\infty)} & = r_{\pi_1} + \gamma P_{\pi_1} v_{\pi_1}^{(\infty)}
\end{aligned}
$$

- *VI* computes *once*.
- *PI* computes *an infinite number of iterations*.
- *TPI* computes *a finite number of iterations* (say \(j\)). The remaining iterations from \(j\) to \(\infty\) are truncated.

## Unified View

In VI, the update
$$
v_{k+1} = r_{\pi_{k+1}} + \gamma P_{\pi_{k+1}} v_k
$$
was previously called a *value update*. Comparing it with {{< xref tbl="4-1" />}}, however, reveals that it is actually a policy evaluation of \(\pi_{k+1}\): it solves the Bellman equation by iteration, but performs only *one* iteration. We therefore also call this step *policy evaluation*. It follows that VI and TPI are simply *weak* (truncated) versions of PI: all three alternate between the same two operations.
$$
v_k \xrightarrow{\text{PIM}} \pi_{k+1} \xrightarrow{\text{PE}} v_{k+1} \xrightarrow{\text{PIM}} \dots
$$

Policy improvement consists of two substeps. Given the current state value \(v_k\), we first compute the action value
$$
q_k (s,a) = \sum_r p(r \mid s,a) r + \gamma \sum_{s'} p(s' \mid s,a) v_k (s'), \quad \forall (s,a) \in \mathcal{S} \times \mathcal{A},
$$
and then act greedily:
$$
\pi_{k+1}(a \mid s) = \begin{cases}
1 & a = a_k^*(s), \\
0 & a \ne a_k^*(s)
\end{cases}, \quad a_k^*(s) = \arg\max_a q_k (s,a).
$$

{{< eg num="4-1" caption="Value iteration, truncated policy iteration, and policy iteration." >}}
1. *Initialization.* Choose an arbitrary state value \(v_0\) for every state.
2. *Policy improvement (PIM).* Form \(q_k\) from \(v_k\), then act greedily with respect to it.
3. *Policy evaluation (PE).* Evaluate the resulting policy \(\pi_{k+1}\) by computing its state value:
   - *VI*: one iteration;
   - *TPI*: \(j\) iterations, with the remainder truncated;
   - *PI*: infinitely many iterations.
4. *Repeat.* Set \(k \leftarrow k+1\) and return to policy improvement.
5. *Termination.* Stop when the iteration budget is exhausted (VI, TPI), or when the state value or the policy has converged (PI).
{{< /eg >}}

> [!NOTE] A remark on greedy policies
> Every policy in this note is greedy: at each state it takes the action with the largest action value. This is a convenient assumption, not a universal rule—later we will encounter policies that deliberately randomize their actions. Before then, it is worth pausing to ask why a policy *must* always choose the best \(q\). The action value is only an estimate, and it is recomputed at every iteration; is the action that currently looks best really the one we should commit to?
