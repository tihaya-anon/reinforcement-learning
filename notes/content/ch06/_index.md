---
title: Robbins–Monro Algorithm
linkTitle: Robbins–Monro Algorithm
book_number: 6
weight: 600
description: The Robbins–Monro stochastic approximation algorithm, its step-size conditions, and convergence properties.
---

## Problem Statement

We want to find a root of the equation
$$
g(w) = 0,
$$
where \(w \in \mathbb{R}\) is the unknown and \(g: \mathbb{R} \to \mathbb{R}\) is a function. In many applications \(g\) is not available exactly: we can only observe noisy evaluations of it.

## Algorithm

The Robbins–Monro (RM) algorithm solves this problem iteratively:
$$
w_{k+1} = w_k - \alpha_k \tilde{g}(w_k, \eta_k), \quad k = 1,2,\dots
$$
where
- \(w_k\) is the \(k\)-th estimate of the root;
- \(\tilde{g}(w_k, \eta_k) = g(w_k) + \eta_k\) is a noisy observation of \(g(w_k)\);
- \(\alpha_k > 0\) is the step size (learning rate).

The noise term \(\eta_k\) is what distinguishes RM from ordinary root finding. For example, if \(g(w) = \mathbb{E}[X] - w\) for some random variable \(X\), each iteration observes a sample of \(X\) instead of the expectation.

## Convergence Properties

Suppose the following conditions hold:
1. \(0 < c_1 \le \nabla_w g(w) \le c_2\) for all \(w\);
2. \(\sum_{k=1}^\infty \alpha_k = \infty\) and \(\sum_{k=1}^\infty \alpha_k^2 < \infty\);
3. \(\mathbb{E}[\eta_k \mid \mathcal{H}_k] = 0\) and \(\mathbb{E}[\eta_k^2 \mid \mathcal{H}_k] < \infty\), where \(\mathcal{H}_k = \{w_k, w_{k-1}, \dots\}\).

Then \(w_k\) converges with probability one (almost surely) to the unique root \(w^*\) satisfying \(g(w^*) = 0\). We now examine the three conditions in turn.

### Monotonicity and bounded slope

The first condition,
$$
0 < c_1 \le \nabla_w g(w) \le c_2 \quad \text{for all } w,
$$
means that \(g\) is *strictly increasing* and that its slope is bounded both above and below. Hence \(g(w) = 0\) has at most one root, and the sign of \(g(w)\) always points toward it.

### Step-size conditions

The second condition,
$$
\sum_{k=1}^\infty \alpha_k = \infty,
\quad
\sum_{k=1}^\infty \alpha_k^2 < \infty,
$$
is the standard Robbins–Monro step-size condition. It requires the step sizes to go to zero, but not so fast that the algorithm stops moving.

#### \(\sum_{k=1}^\infty \alpha_k^2 < \infty\)

Since \(\sum_{k=1}^\infty \alpha_k^2 < \infty\), we must have \(\alpha_k \to 0\) as \(k \to \infty\). From
$$
w_{k+1} - w_k = - \alpha_k \tilde{g}(w_k, \eta_k),
$$
it follows that \(w_{k+1} - w_k \to 0\): the iterates eventually make vanishingly small moves.

#### \(\sum_{k=1}^\infty \alpha_k = \infty\)

The condition \(\sum_{k=1}^\infty \alpha_k = \infty\) prevents the step sizes from decaying too quickly. Summing the updates gives
$$
\begin{aligned}
w_2 & = w_1 - a_1 \tilde{g}(w_1, \eta_1), \\
w_3 & = w_2 - a_2 \tilde{g}(w_2, \eta_2), \\
    & \vdots \\
w_{k+1} & = w_k - \alpha_k \tilde{g}(w_k, \eta_k), \\
    & \vdots \\
\Rightarrow \quad w_1 - w_\infty & = \sum_{k=1}^\infty \alpha_k \tilde{g}(w_k, \eta_k).
\end{aligned}
$$
If \(\sum_{k=1}^\infty \alpha_k < \infty\), the right-hand side may remain bounded, so RM may stop short of \(w^*\) when the initial guess \(w_1\) is far away. Divergence of the step-size sum ensures that the total movement can be arbitrarily large.

### Zero-mean, finite-variance noise

The third condition,
$$
\mathbb{E}[\eta_k \mid \mathcal{H}_k] = 0,
\quad
\mathbb{E}[\eta_k^2 \mid \mathcal{H}_k] < \infty,
$$
says that the noise is unbiased and has finite conditional variance. Unbiasedness prevents the noise from systematically pushing the iterates away from the root, while finite variance keeps the stochastic fluctuations controllable.

> [!NOTE] A common choice of step size
> The choice \(\alpha_k = 1/k\) satisfies both Robbins–Monro conditions, since \(\sum 1/k = \infty\) and \(\sum 1/k^2 < \infty\). Constant step sizes violate \(\sum \alpha_k^2 < \infty\), but they remain useful when the root moves over time and the algorithm must track it rather than converge exactly.
