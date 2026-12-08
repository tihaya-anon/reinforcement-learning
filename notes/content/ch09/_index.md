---
title: Policy Gradient Methods
linkTitle: Policy Gradient Methods
book_number: 9
weight: 900
description: Policy-gradient methods built on average state value and average reward, with the REINFORCE algorithm.
---

In deep Q-learning, we define the loss function

$$
J(w) = \mathbb{E}[(R + \gamma \max_{a'} q_w(S',a') - q_w(S,A))^2],
$$
{#eq-9-1 num="9-1"}

and try to minimize the difference between \(R + \gamma \max_{a'} q_w(S',a')\) and \(q_w(S,A)\). The goal of deep Q-learning is to approximate a function that gives us the action values. Recall the goal of RL: we want to find a policy that is good enough. With the help of action values (the q-function), a good policy chooses, in every state, the action with the highest action value. What if we define some metrics that measure how good a policy is? Then we can use machine learning to optimize that metric (or, equivalently, minimize the "loss" — minus the metric).

## Metric 1: Average State Value

The policy \(\pi\) is a function of \(\theta\) (the weights updated in machine learning); for conciseness, we suppress this dependence in the notation.

Intuitively, a good policy should maximize the state values, so their average can serve as a metric:

$$
\bar{v}_\pi = \sum_{s \in \mathcal{S}} d(s) v_\pi(s),
$$
{#eq-9-2 num="9-2"}

where \(d(s)\) is the weight of state \(s\). Since \(d(s) \ge 0\) and \(\sum_{s \in \mathcal{S}} d(s) = 1\), we can interpret \(d(s)\) as a probability distribution. Then

$$
\bar{v}_\pi = \mathbb{E}_{S \sim d}[v_\pi(S)].
$$
{#eq-9-3 num="9-3"}

We do not know the distribution \(d\), so we can assume it is either the uniform distribution or the stationary distribution. We choose the latter.

$$
\begin{aligned}
\bar{v}_\pi &= \sum_{s \in \mathcal{S}} d_\pi(s) v_\pi(s) \\
&= \sum_{s \in \mathcal{S}} d_\pi(s) \mathbb{E}\left[\sum_{t=0}^\infty \gamma^t R_{t+1} \mid S_0 = s\right] \\
&= \mathbb{E}\left[\sum_{t=0}^\infty \gamma^t R_{t+1}\right].
\end{aligned}
$$
{#eq-9-4 num="9-4"}

The first line is the definition of the average state value, the second expands \(v_\pi(s)\), and the third uses the composition of expectations. For some problems there is only one legal start state \(s_0\), so it is reasonable to focus on that state value alone. Its distribution is then

$$
d_0(s_0) = 1, \quad d_0(s \ne s_0) = 0,
$$
{#eq-9-5 num="9-5"}

and hence the average state value is denoted by

$$
\bar{v}_\pi^0 = \sum_{s \in \mathcal{S}} d_0(s) v_\pi(s).
$$
{#eq-9-6 num="9-6"}

It is convenient for later proofs to write these values in vector-matrix form, so we introduce that notation now. Let

$$
\begin{aligned}
v_\pi &= [\dots, v_\pi(s), \dots]^T \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times 1}, \\
d_\pi &= [\dots, d_\pi(s), \dots]^T \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times 1},
\end{aligned}
$$
{#eq-9-7 num="9-7"}

so

$$
\bar{v}_\pi = \sum_{s \in \mathcal{S}} d_\pi(s) v_\pi(s) = d_\pi^T v_\pi.
$$
{#eq-9-8 num="9-8"}

## Metric 2: Average One-step Reward

Another metric is the average reward. Below we give its form in terms of the one-step (immediate) reward, and then prove that it is equivalent to the average of all rewards:

$$
\bar{r}_\pi = \sum_{s \in \mathcal{S}} d_\pi(s) r_\pi(s) = \mathbb{E}_{S \sim d_\pi}[r_\pi(S)],
$$
{#eq-9-9 num="9-9"}

where

$$
r_\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) r(s,a) = \mathbb{E}_{A \sim \pi(s)}[r(s,A) \mid s],
$$
{#eq-9-10 num="9-10"}

with

$$
r(s,a) = \mathbb{E}[R \mid s,a] = \sum_r r\, p(r \mid s,a).
$$
{#eq-9-11 num="9-11"}

Then we have the following identity:

$$
\lim_{n \to \infty} \frac{1}{n} \mathbb{E}\left[\sum_{t=0}^{n-1} R_{t+1}\right] = \sum_{s \in \mathcal{S}} d_\pi(s) r_\pi(s) = \bar{r}_\pi.
$$
{#eq-9-12 num="9-12"}

This is nontrivial; see the proof in the appendix.

Just as with state values, let

$$
r_\pi = [\dots, r_\pi(s), \dots]^T \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times 1},
$$
{#eq-9-13 num="9-13"}

so

$$
\bar{r}_\pi = \sum_{s \in \mathcal{S}} d_\pi(s) r_\pi(s) = d_\pi^T r_\pi.
$$
{#eq-9-14 num="9-14"}

## Comparison and Relation between \(\bar{v}_\pi\) and \(\bar{r}_\pi\)

| Metric | Expression 1 | Expression 2 | Expression 3 |
| --- | --- | --- | --- |
| \(\bar{v}_\pi\) | \(\sum_{s\in\mathcal{S}} d_\pi(s) v_\pi(s)\) | \(\mathbb{E}_{S\sim d_\pi}[v_\pi(S)]\) | \(\lim_{n\to\infty} \mathbb{E}\left[\sum_{t=0}^n \gamma^t R_{t+1}\right]\) |
| \(\bar{r}_\pi\) | \(\sum_{s\in\mathcal{S}} d_\pi(s) r_\pi(s)\) | \(\mathbb{E}_{S\sim d_\pi}[r_\pi(S)]\) | \(\lim_{n\to\infty} \frac{1}{n} \mathbb{E}\left[\sum_{t=0}^n R_{t+1}\right]\) |
{#tbl-9-1 num="9-1" caption="Average state value versus average one-step reward."}

> [!NOTE] Remarks
> - All these metrics are functions of \(\pi\). Since \(\pi\) is parameterized by \(\theta\), these metrics are functions of \(\theta\). In other words, different values of \(\theta\) can generate different metric values. Therefore, we can search for the optimal values of \(\theta\) to maximize these metrics. This is the basic idea of *policy gradient methods*.
> - The two metrics \(\bar{v}_\pi\) and \(\bar{r}_\pi\) are equivalent in the discounted case where \(\gamma < 1\). Proof:
>   $$ \begin{aligned} v_\pi &= r_\pi + \gamma P_\pi v_\pi \quad (\text{Bellman equation}) \\ d_\pi^T v_\pi &= d_\pi^T r_\pi + \gamma d_\pi^T P_\pi v_\pi \\ d_\pi^T v_\pi &= d_\pi^T r_\pi + \gamma d_\pi^T v_\pi \quad (\text{stationarity of } d_\pi) \\ \bar{v}_\pi &= \bar{r}_\pi + \gamma \bar{v}_\pi \\ \bar{r}_\pi &= (1-\gamma) \bar{v}_\pi \end{aligned} $$

Now it is time to derive the gradients of these metrics.

## Gradient of \(v_\pi(s)\)

$$
\begin{aligned}
\nabla_\theta v_\pi(s) &= \sum_{s' \in \mathcal{S}} \operatorname{Pr}_\pi(s' \mid s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s') q_\pi(s',a) \\
\operatorname{Pr}_\pi(s' \mid s) &= \sum_{k=0}^\infty \gamma^k [P_\pi^k]_{(s,s')} = [(I - \gamma P_\pi)^{-1}]_{(s,s')}
\end{aligned}
$$
{#eq-9-15 num="9-15"}

Here, \([\cdot]_{(s,s')}\) denotes the entry in the \(s\)th row and \(s'\)th column, and \([P_\pi^k]_{(s,s')}\) is the probability of transitioning from \(s\) to \(s'\) using exactly \(k\) steps under \(\pi\). The latter equality follows from the standard series expansion of \((I - \gamma P_\pi)^{-1} = \sum_{k=0}^\infty \gamma^k P_\pi^k\). We now prove the first equality.

$$
\begin{aligned}
\nabla_\theta v_\pi(s) &= \nabla_\theta \left[\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) q_\pi(s,a)\right] \\
&= \sum_{a \in \mathcal{A}} \left[\nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) + \pi_\theta(a \mid s) \nabla_\theta q_\pi(s,a)\right]
\end{aligned}
$$
{#eq-9-16 num="9-16"}

Expand \(\nabla_\theta q_\pi(s,a)\):

$$
\begin{aligned}
q_\pi(s,a) &= r(s,a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s,a) v_\pi(s') \\
\nabla_\theta q_\pi(s,a) &= \nabla_\theta r(s,a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s,a) \nabla_\theta v_\pi(s')
\end{aligned}
$$
{#eq-9-17 num="9-17"}

Note that \(r(s,a)\) is given by the environment, not by the policy \(\pi\); therefore \(\nabla_\theta r(s,a) = 0\), and hence

$$
\nabla_\theta q_\pi(s,a) = \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s,a) \nabla_\theta v_\pi(s').
$$
{#eq-9-18 num="9-18"}

Substituting this back into {{< xref eq="9-16" />}} gives

$$
\begin{aligned}
\nabla_\theta v_\pi(s) &= \sum_{a \in \mathcal{A}} \left[\nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) + \pi_\theta(a \mid s) \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s,a) \nabla_\theta v_\pi(s')\right] \\
&= \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) + \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s,a) \nabla_\theta v_\pi(s').
\end{aligned}
$$
{#eq-9-19 num="9-19"}

Let

$$
u(s) = \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a)
$$
{#eq-9-20 num="9-20"}

and

$$
\begin{aligned}
\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \sum_{s' \in \mathcal{S}} p(s' \mid s,a) \nabla_\theta v_\pi(s')
&= \sum_{s' \in \mathcal{S}} p(s' \mid s) \nabla_\theta v_\pi(s') \\
&= \sum_{s' \in \mathcal{S}} [P_\pi]_{(s,s')} \nabla_\theta v_\pi(s').
\end{aligned}
$$
{#eq-9-21 num="9-21"}

Then {{< xref eq="9-19" />}} becomes

$$
\nabla_\theta v_\pi(s) = u(s) + \gamma \sum_{s' \in \mathcal{S}} [P_\pi]_{(s,s')} \nabla_\theta v_\pi(s').
$$
{#eq-9-22 num="9-22"}

This is an equation for the state-indexed gradient \(\nabla_\theta v_\pi(s)\) for every \(s \in \mathcal{S}\). To solve it, collect these gradients into a column vector, with one entry per state:

$$
\nabla_\theta v_\pi := [\nabla_\theta v_\pi(s)]_{s \in \mathcal{S}} \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times 1}, \quad u := [u(s)]_{s \in \mathcal{S}} \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times 1},
$$
{#eq-9-23 num="9-23"}

with the transition matrix \(P_\pi \in \mathbb{R}^{\lvert\mathcal{S}\rvert \times \lvert\mathcal{S}\rvert}\), where \([P_\pi]_{(s,s')} = p(s' \mid s)\). Then {{< xref eq="9-22" />}} becomes

$$
\begin{aligned}
\nabla_\theta v_\pi &= u + \gamma P_\pi \nabla_\theta v_\pi, \\
\nabla_\theta v_\pi &= (I - \gamma P_\pi)^{-1} u.
\end{aligned}
$$
{#eq-9-24 num="9-24"}

Putting the elementwise form back,

$$
\begin{aligned}
\nabla_\theta v_\pi(s) &= \sum_{s' \in \mathcal{S}} [(I - \gamma P_\pi)^{-1}]_{(s,s')} u(s') \\
&= \sum_{s' \in \mathcal{S}} \operatorname{Pr}_\pi(s' \mid s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s') q_\pi(s',a).
\end{aligned}
$$
{#eq-9-25 num="9-25"}

QED

## Gradient of \(\bar{v}_\pi^0\)

When \(\gamma \in (0, 1)\), the gradient of \(\bar{v}_\pi^0\) is

$$
\nabla_\theta \bar{v}_\pi^0 = \mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)],
$$
{#eq-9-26 num="9-26"}

where \(S \sim \rho_\pi\) and \(A \sim \pi_\theta(A \mid S)\), with

$$
\rho_\pi(s) = \sum_{s' \in \mathcal{S}} d_0(s') \operatorname{Pr}_\pi(s \mid s').
$$
{#eq-9-27 num="9-27"}

We now prove this.

Since \(d_0(s)\) is independent of \(\pi\), we have

$$
\nabla_\theta \bar{v}_\pi^0 = \nabla_\theta \sum_{s \in \mathcal{S}} d_0(s) v_\pi(s) = \sum_{s \in \mathcal{S}} d_0(s) \nabla_\theta v_\pi(s).
$$
{#eq-9-28 num="9-28"}

We have already obtained \(\nabla_\theta v_\pi(s)\) above, so

$$
\begin{aligned}
\nabla_\theta \bar{v}_\pi^0 &= \sum_{s \in \mathcal{S}} d_0(s) \sum_{s' \in \mathcal{S}} \operatorname{Pr}_\pi(s' \mid s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s') q_\pi(s',a) \\
&= \sum_{s' \in \mathcal{S}} \left(\sum_{s \in \mathcal{S}} d_0(s) \operatorname{Pr}_\pi(s' \mid s)\right) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s') q_\pi(s',a) \\
&= \sum_{s' \in \mathcal{S}} \rho_\pi(s') \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s') q_\pi(s',a) \\
&= \sum_{s \in \mathcal{S}} \rho_\pi(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) \quad (\text{change } s' \text{ to } s) \\
&= \sum_{s \in \mathcal{S}} \rho_\pi(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \nabla_\theta \ln \pi_\theta(a \mid s) q_\pi(s,a) \\
&= \mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)].
\end{aligned}
$$
{#eq-9-29 num="9-29"}

Note that

$$
\begin{aligned}
\nabla_\theta \ln \pi_\theta &= (\nabla_\theta \pi_\theta) / \pi_\theta \\
\pi_\theta \nabla_\theta \ln \pi_\theta &= \nabla_\theta \pi_\theta.
\end{aligned}
$$
{#eq-9-30 num="9-30"}

This chain rule is elementary. The motivation behind it is that \(A \sim \pi_\theta(A \mid S)\), so if we can produce \(\pi_\theta(A \mid S)\), we can write the expression in expectation form.

## Gradient of \(\bar{r}_\pi\) and \(\bar{v}_\pi\)

When \(\gamma \in (0,1)\),

$$
\begin{aligned}
\nabla_\theta \bar{v}_\pi &= \nabla_\theta \sum_{s \in \mathcal{S}} d_\pi(s) v_\pi(s) \\
&= \sum_{s \in \mathcal{S}} \nabla_\theta d_\pi(s) v_\pi(s) + \sum_{s \in \mathcal{S}} d_\pi(s) \nabla_\theta v_\pi(s).
\end{aligned}
$$
{#eq-9-31 num="9-31"}

We have already obtained \(\nabla_\theta v_\pi\), so

$$
\begin{aligned}
\sum_{s \in \mathcal{S}} d_\pi(s) \nabla_\theta v_\pi(s) &= d_\pi^T \nabla_\theta v_\pi \\
&= d_\pi^T (I - \gamma P_\pi)^{-1} u \\
&= \frac{1}{1-\gamma} d_\pi^T u.
\end{aligned}
$$
{#eq-9-32 num="9-32"}

We quickly prove that \(d_\pi^T (I - \gamma P_\pi)^{-1} = \frac{1}{1-\gamma} d_\pi^T\):

$$
\begin{aligned}
d_\pi^T (I - \gamma P_\pi)^{-1} &= \frac{1}{1-\gamma} d_\pi^T \\
\Longleftrightarrow d_\pi^T (I - \gamma P_\pi)^{-1} (I - \gamma P_\pi) &= \frac{1}{1-\gamma} d_\pi^T (I - \gamma P_\pi) \\
\Longleftrightarrow d_\pi^T &= \frac{1}{1-\gamma} (d_\pi^T - \gamma d_\pi^T P_\pi) \\
\Longleftrightarrow d_\pi^T &= \frac{1}{1-\gamma} (d_\pi^T - \gamma d_\pi^T) \quad (d_\pi^T P_\pi = d_\pi^T).
\end{aligned}
$$
{#eq-9-33 num="9-33"}

Thus

$$
\begin{aligned}
\nabla_\theta \bar{v}_\pi &= \sum_{s \in \mathcal{S}} \nabla_\theta d_\pi(s) v_\pi(s) + \sum_{s \in \mathcal{S}} d_\pi(s) \nabla_\theta v_\pi(s) \\
&= \sum_{s \in \mathcal{S}} \nabla_\theta d_\pi(s) v_\pi(s) + \frac{1}{1-\gamma} d_\pi^T u \\
&\approx \frac{1}{1-\gamma} d_\pi^T u \quad (\text{when } \gamma \to 1).
\end{aligned}
$$
{#eq-9-34 num="9-34"}

So

$$
\begin{aligned}
\nabla_\theta \bar{r}_\pi = (1-\gamma)\nabla_\theta \bar{v}_\pi &\approx d_\pi^T u \\
&= \sum_{s \in \mathcal{S}} d_\pi(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) \\
&= \sum_{s \in \mathcal{S}} d_\pi(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \nabla_\theta \ln \pi_\theta(a \mid s) q_\pi(s,a) \\
&= \mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)].
\end{aligned}
$$
{#eq-9-35 num="9-35"}

## Gradient of \(\bar{r}_\pi\) in the Undiscounted Case

You may wonder why we now consider the undiscounted case after working with the discounted case so far. The reason is that the gradient of \(\bar{r}_\pi\) is cleaner in the undiscounted setting:

$$
\nabla_\theta \bar{r}_\pi = \mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)],
$$

where \(S \sim d_\pi\) and \(A \sim \pi_\theta(A \mid S)\). Unlike the discounted approximation in {{< xref eq="9-35" />}}, this identity is exact. We prove it below.

### State Values and the Poisson Equation

In the undiscounted case, it is necessary to redefine state and action values. Since the undiscounted sum of the rewards, \(\mathbb{E}[R_{t+1} + R_{t+2} + R_{t+3} + \dots \mid S_t = s]\), may diverge, the state and action values are defined in a special way:

$$
\begin{aligned}
v_\pi(s) &= \mathbb{E}[(R_{t+1} - \bar{r}_\pi) + (R_{t+2} - \bar{r}_\pi) + (R_{t+3} - \bar{r}_\pi) + \dots \mid S_t = s] \\
q_\pi(s,a) &= \mathbb{E}[(R_{t+1} - \bar{r}_\pi) + (R_{t+2} - \bar{r}_\pi) + (R_{t+3} - \bar{r}_\pi) + \dots \mid S_t = s, A_t = a]
\end{aligned}
$$

As shown in {{< xref eq="9-12" />}}, the average reward \(\bar{r}_\pi\) depends solely on the policy \(\pi\) and is independent of the initial state. The corresponding value function satisfies

$$
v_\pi = r_\pi - \mathbf{1} \bar{r}_\pi + P_\pi v_\pi,
$$
{#eq-9-36 num="9-36"}

where \(\mathbf{1} = [1, \dots, 1]^T \in \mathbb{R}^{\lvert\mathcal{S}\rvert}\) is the all-ones vector. {{< xref eq="9-36" />}}, analogous to the Bellman equation in the discounted reward setting, is known as the *Poisson equation*. Like the Bellman equation, the Poisson equation gives the elementwise form of the state and action values under the definitions above:

$$
\begin{aligned}
v_\pi(s) &= \sum_a \pi(a \mid s) \left[\sum_r p(r \mid s, a) (r - \bar{r}_\pi) + \sum_{s'} p(s' \mid s, a) v_\pi(s')\right] \\
q_\pi(s,a) &= \sum_r p(r \mid s, a) (r - \bar{r}_\pi) + \sum_{s'} p(s' \mid s, a) v_\pi(s')
\end{aligned}
$$

Using \(\bar{r}_\pi = d_\pi^T r_\pi\), we can rewrite the Poisson equation as

$$
\begin{aligned}
v_\pi &= r_\pi - \mathbf{1} d_\pi^T r_\pi + P_\pi v_\pi \\
\Longleftrightarrow \quad (I - P_\pi) v_\pi &= (I - \mathbf{1} d_\pi^T) r_\pi.
\end{aligned}
$$
{#eq-9-37 num="9-37"}

Unlike the discounted case, the coefficient matrix \(I - P_\pi\) is singular. Since \(P_\pi\) is a row-stochastic matrix, we have

$$
P_\pi \mathbf{1} = \mathbf{1}.
$$

Consequently,

$$
(I - P_\pi)\mathbf{1} = \mathbf{1} - P_\pi \mathbf{1} = \mathbf{0}, \quad \mathbf{1} \ne \mathbf{0}.
$$

Thus, \(I - P_\pi\) has a non-trivial null space and is therefore singular.

Although \(I - P_\pi\) is singular, the matrix

$$
A := I - P_\pi + \mathbf{1} d_\pi^T
$$

is invertible under the standard assumption that \(P_\pi\) is irreducible; the proof is given in {{< xref page="/appendix/" anchor="app-pg-poisson" >}}Appendix A.3{{< /xref >}}. We may therefore define the candidate particular solution

$$
v_\pi^* := A^{-1} r_\pi = (I - P_\pi + \mathbf{1} d_\pi^T)^{-1} r_\pi
$$
{#eq-9-38 num="9-38"}

and verify directly that it satisfies {{< xref eq="9-37" />}}. Since \(d_\pi^T P_\pi = d_\pi^T\) and \(d_\pi^T \mathbf{1} = 1\),

$$
d_\pi^T A = d_\pi^T (I - P_\pi + \mathbf{1} d_\pi^T) = d_\pi^T - d_\pi^T + d_\pi^T = d_\pi^T.
$$

Multiplying \(d_\pi^T A = d_\pi^T\) on the right by \(A^{-1}\) gives \(d_\pi^T = d_\pi^T A^{-1}\), and hence

$$
d_\pi^T v_\pi^* = d_\pi^T A^{-1} r_\pi = d_\pi^T r_\pi = \bar{r}_\pi.
$$

Using \(A v_\pi^* = r_\pi\), we obtain

$$
(I - P_\pi) v_\pi^* + \mathbf{1} d_\pi^T v_\pi^* = r_\pi \Longleftrightarrow (I - P_\pi) v_\pi^* = r_\pi - \mathbf{1} \bar{r}_\pi = (I - \mathbf{1} d_\pi^T) r_\pi,
$$

so \(v_\pi^*\) is indeed a particular solution of the Poisson equation.

The general solution is obtained by adding the null space of \(I - P_\pi\). As shown in {{< xref page="/appendix/" anchor="app-pg-poisson" >}}Appendix A.3{{< /xref >}}, \(\ker(I - P_\pi) = \operatorname{span}\left\{\mathbf{1}\right\}\), so

$$
v_\pi = v_\pi^* + c \mathbf{1}, \quad c \in \mathbb{R}.
$$
{#eq-9-39 num="9-39"}

Thus the Poisson equation admits infinitely many solutions, and the differential value function is unique up to an additive constant.

### Proof of the Gradient of \(\bar{r}_\pi\)

The proof follows the same pattern as that of \(\nabla_\theta v_\pi(s)\). First, the policy-gradient expansion

$$
\nabla_\theta v_\pi(s) = \sum_{a \in \mathcal{A}} [\nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) + \pi_\theta(a \mid s) \nabla_\theta q_\pi(s,a)]
$$

holds in both the discounted and undiscounted cases; this is {{< xref eq="9-16" />}}. Next, from the differential action value,

$$
\begin{aligned}
q_\pi(s,a) &= \sum_r p(r \mid s, a) (r - \bar{r}_\pi) + \sum_{s' \in \mathcal{S}} p(s' \mid s, a) v_\pi(s') \\
&= r(s,a) - \bar{r}_\pi + \sum_{s' \in \mathcal{S}} p(s' \mid s, a) v_\pi(s').
\end{aligned}
$$

Since \(r(s,a)\) depends on the environment rather than on \(\theta\),

$$
\nabla_\theta q_\pi(s,a) = -\nabla_\theta \bar{r}_\pi + \sum_{s' \in \mathcal{S}} p(s' \mid s, a) \nabla_\theta v_\pi(s').
$$

Substituting this back into the expansion and using \(\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) = 1\),

$$
\begin{aligned}
\nabla_\theta v_\pi(s) &= \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) - \left(\sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\right) \nabla_\theta \bar{r}_\pi + \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \sum_{s' \in \mathcal{S}} p(s' \mid s, a) \nabla_\theta v_\pi(s') \\
&= u(s) - \nabla_\theta \bar{r}_\pi + \sum_{s' \in \mathcal{S}} [P_\pi]_{(s,s')} \nabla_\theta v_\pi(s').
\end{aligned}
$$

Collecting these equations over all states, as in {{< xref eq="9-22" />}}, gives

$$
\nabla_\theta v_\pi = u - \mathbf{1} \nabla_\theta \bar{r}_\pi + P_\pi \nabla_\theta v_\pi,
$$

where \(u = [u(s)]_{s \in \mathcal{S}}\) and \(\mathbf{1}\) is the all-ones vector. Rearranging,

$$
\mathbf{1} \nabla_\theta \bar{r}_\pi = u + (P_\pi - I) \nabla_\theta v_\pi.
$$

Premultiplying by \(d_\pi^T\) and using \(d_\pi^T \mathbf{1} = 1\) and \(d_\pi^T P_\pi = d_\pi^T\),

$$
\begin{aligned}
\nabla_\theta \bar{r}_\pi &= d_\pi^T u + d_\pi^T (P_\pi - I) \nabla_\theta v_\pi \\
&= d_\pi^T u + (d_\pi^T P_\pi - d_\pi^T) \nabla_\theta v_\pi \\
&= d_\pi^T u.
\end{aligned}
$$

Finally, expanding \(u\) and applying the log-derivative trick {{< xref eq="9-30" />}},

$$
\begin{aligned}
\nabla_\theta \bar{r}_\pi &= \sum_{s \in \mathcal{S}} d_\pi(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) q_\pi(s,a) \\
&= \sum_{s \in \mathcal{S}} d_\pi(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \nabla_\theta \ln \pi_\theta(a \mid s) q_\pi(s,a) \\
&= \mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)],
\end{aligned}
$$

where \(S \sim d_\pi\) and \(A \sim \pi_\theta(A \mid S)\).

QED

## Gradient-Ascent Algorithm

The gradient expressions above differ by metric, but they all lead to updates based on the same policy-gradient expectation:

$$
\mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)].
$$

Thus the idealized update is

$$
\theta_{t+1} = \theta_t + \alpha \mathbb{E}[\nabla_\theta \ln \pi_{\theta_t}(A \mid S) q_\pi(S,A)].
$$

The true expectation is unknown, so in practice we use a stochastic estimate:

$$
\theta_{t+1} = \theta_t + \alpha \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t) q_\pi(s_t,a_t).
$$

Since \(q_\pi(s_t,a_t)\) is also unknown, we replace it with an estimate \(q_t(s_t,a_t)\):

$$
\theta_{t+1} = \theta_t + \alpha \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t) q_t(s_t,a_t).
$$

When \(q_t(s_t,a_t)\) is the Monte Carlo return, the resulting algorithm is called *REINFORCE*, one of the earliest and simplest policy-gradient methods. Its procedure is as follows.

{{< eg num="9-1" caption="REINFORCE." >}}
1. *Initialization:* parameter \(\theta\); discount factor \(\gamma \in (0,1)\); step size \(\alpha > 0\).
2. *For each episode:*
   - Generate an episode \(\{s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T\}\) by following \(\pi_\theta\).
   - *For* \(t = 0, 1, \dots, T-1\):
     - *Policy evaluation:*
       $$
       q_t(s_t,a_t) = \sum_{k=t+1}^T \gamma^{k-t-1} r_k.
       $$
     - *Policy improvement:*
       $$
       \theta \leftarrow \theta + \alpha \nabla_\theta \ln \pi_\theta(a_t \mid s_t) q_t(s_t,a_t).
       $$
{{< /eg >}}

### Remarks

*1. How should we sample?*
In \(\mathbb{E}[\nabla_\theta \ln \pi_\theta(A \mid S) q_\pi(S,A)]\), we have \(S \sim d_\pi\) and \(A \sim \pi_\theta(A \mid S)\).

- \(S\) should follow the stationary distribution \(d_\pi\). In practice, it is usually approximated by the states encountered during on-policy rollouts, and people often do not enforce this explicitly.
- \(A\) must follow \(\pi_\theta(A \mid S)\), so \(a_t\) should be sampled from \(\pi_{\theta_t}(a \mid s_t)\) at \(s_t\). Therefore, *policy gradient methods* are *on-policy*.

*2. How should we interpret the update?*
First, rewrite the estimated gradient as

$$
\begin{aligned}
\nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t) q_t(s_t,a_t)
&= \frac{\nabla_\theta \pi_{\theta_t}(a_t \mid s_t)}{\pi_{\theta_t}(a_t \mid s_t)} q_t(s_t,a_t) \\
&= \frac{q_t(s_t,a_t)}{\pi_{\theta_t}(a_t \mid s_t)} \nabla_\theta \pi_{\theta_t}(a_t \mid s_t) \\
&= \beta_t \nabla_\theta \pi_{\theta_t}(a_t \mid s_t),
\end{aligned}
$$

where

$$
\beta_t := \frac{q_t(s_t,a_t)}{\pi_{\theta_t}(a_t \mid s_t)}.
$$

The update then becomes

$$
\theta_{t+1} = \theta_t + \alpha \beta_t \nabla_\theta \pi_{\theta_t}(a_t \mid s_t).
$$

*2.1 Effect on the action probability.*
For sufficiently small \(\theta_{t+1} - \theta_t\), a first-order Taylor expansion gives

$$
\begin{aligned}
\pi_{\theta_{t+1}}(a_t \mid s_t) &\approx \pi_{\theta_t}(a_t \mid s_t) + (\nabla_\theta \pi_{\theta_t}(a_t \mid s_t))^T (\theta_{t+1} - \theta_t) \\
&= \pi_{\theta_t}(a_t \mid s_t) + \alpha \beta_t \lVert \nabla_\theta \pi_{\theta_t}(a_t \mid s_t)\rVert^2.
\end{aligned}
$$

Hence, if \(\beta_t > 0\) (equivalently, \(q_t(s_t,a_t) > 0\), since \(\pi_{\theta_t}(a_t \mid s_t) > 0\)), then

$$
\pi_{\theta_{t+1}}(a_t \mid s_t) > \pi_{\theta_t}(a_t \mid s_t).
$$

In words, an action with positive value becomes more likely to be selected; if \(\beta_t < 0\), it becomes less likely.

*2.2 Automatic exploration.*
Since \(\beta_t = \frac{q_t(s_t,a_t)}{\pi_{\theta_t}(a_t \mid s_t)}\), a larger action value increases \(\beta_t\), making the update stronger for that action. If an action is currently unlikely to be chosen (\(\pi\) is small), \(\beta_t\) is also larger, which encourages exploration. In this sense, policy gradient methods perform a form of automatic exploration, somewhat like an \(\epsilon\)-greedy policy.
