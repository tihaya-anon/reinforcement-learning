---
title: Generalized Advantage Estimation
linkTitle: Generalized Advantage Estimation
book_number: 11
weight: 1100
description: Generalized advantage estimation, its exponential weighting, recursion, and relation to the lambda-return.
---

In Actor-Critic, we use the advantage function

$$
A_\pi (s, a) = q_\pi(s, a) - v_\pi(s)
$$

as the weight of the policy-gradient update. We write \(A_\pi (s, a)\) for the true advantage under policy \(\pi\), and \(\hat{A}_t\) for an estimate of the advantage at time \(t\); a superscript identifies the estimator. We estimate the advantage with the TD(0) error

$$
\delta_t = r_{t+1} + \gamma v(s_{t+1}) - v(s_t).
$$

The one-step estimate has low variance, but it relies heavily on the current value estimate \(v\). At the other extreme, the Monte Carlo estimate uses the full sampled return and therefore relies much less on \(v\), at the cost of much higher variance. Generalized advantage estimation (GAE) introduces a parameter \(\lambda \in [0, 1]\) that interpolates between these two extremes.

## From One-Step to \(n\)-Step Advantages

For a current value estimate \(v\), define the TD error

$$
\delta_t = r_{t+1} + \gamma v(s_{t+1}) - v(s_t).
$$
{#eq-11-1 num="11-1"}

The one-step TD advantage is simply

$$
\hat{A}_t^{(1)} = \delta_t.
$$
{#eq-11-2 num="11-2"}

Expanding the definition once gives the two-step advantage:

$$
\begin{aligned}
\hat{A}_t^{(2)}
& = r_{t+1} + \gamma r_{t+2} + \gamma^2 v(s_{t+2}) - v(s_t) \\
& = \delta_t + \gamma \delta_{t+1}.
\end{aligned}
$$
{#eq-11-3 num="11-3"}

Repeating this expansion yields the \(n\)-step advantage

$$
\begin{aligned}
\hat{A}_t^{(n)}
& = \sum_{k=0}^{n-1} \gamma^k \delta_{t+k} \\
& = \sum_{k=0}^{n-1} \gamma^k r_{t+k+1} + \gamma^n v(s_{t+n}) - v(s_t).
\end{aligned}
$$
{#eq-11-4 num="11-4"}

Thus every \(n\) gives a different estimate of the same advantage, with a different amount of sampling and bootstrapping. In an episodic task of length \(T\) with \(v(s_T) = 0\), choosing \(n = T-t\) removes the bootstrap term and gives the Monte Carlo advantage

$$
\hat{A}_t^{(T-t)} = G_t - v(s_t),
\quad
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k+1}.
$$
{#eq-11-5 num="11-5"}

## Generalized Advantage Estimation

Instead of committing to a single horizon \(n\), GAE averages all \(n\)-step advantages with geometrically decaying weights. Its definition is

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)}
= \sum_{k=0}^{\infty} (\gamma \lambda)^k \delta_{t+k},
\quad \lambda \in [0, 1].
$$
{#eq-11-6 num="11-6"}

For \(\lambda < 1\) the sum converges whenever the TD errors are bounded; at \(\lambda = 1\) it is finite for episodic tasks because the episode terminates. In an episode ending at time \(T\), we take \(\delta_t = 0\) for \(t \ge T\), or equivalently truncate the sums at \(T - 1\).

### Exponential Weighting of \(n\)-Step Advantages

The definition {{< xref eq="11-6" />}} is equivalent to

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)}
= (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_t^{(n)}.
$$
{#eq-11-7 num="11-7"}

The weights

$$
w_n = (1 - \lambda) \lambda^{n-1}
$$

are nonnegative and sum to one. Hence GAE is an exponentially weighted average of the \(n\)-step advantages. A small \(\lambda\) places most of the weight on short horizons, while a large \(\lambda\) places more weight on long horizons. The equivalence is proved in {{< xref page="/appendix/" anchor="app-gae-weights" >}}Appendix A.4{{< /xref >}}.

The two endpoints recover the familiar estimators:

$$
\hat{A}_t^{\text{GAE}(\gamma, 0)} = \delta_t
\quad \text{and} \quad
\hat{A}_t^{\text{GAE}(\gamma, 1)} = G_t - v(s_t).
$$
{#eq-11-8 num="11-8"}

The first is the TD(0) advantage used by A2C; the second is the Monte Carlo advantage. Intermediate values of \(\lambda\) interpolate between them.

> [!NOTE] The case \(\lambda = 0\)
> The factor \(1 - \lambda\) normalizes the weights; it is not an extra factor that makes the whole expression vanish. At \(\lambda = 0\), the weights have the limiting values
> $$
> w_1 = \lim_{\lambda \longrightarrow 0} (1 - \lambda) = 1,
> \quad
> w_n = \lim_{\lambda \longrightarrow 0} (1 - \lambda) \lambda^{n-1} = 0 \quad (n \ge 2).
> $$
> Hence only the \(n = 1\) term survives, and
> $$
> \hat{A}_t^{\text{GAE}(\gamma, 0)} = \hat{A}_t^{(1)} = \delta_t.
> $$
> The advantage is therefore the one-step TD advantage, not zero. This is exactly the advantage estimate used by A2C.

### Recursive Computation

The definition {{< xref eq="11-6" />}} also gives a backward recursion. Separating the \(k=0\) term,

$$
\begin{aligned}
\hat{A}_t^{\text{GAE}(\gamma, \lambda)}
& = \delta_t + \sum_{k=1}^{\infty} (\gamma \lambda)^k \delta_{t+k} \\
& = \delta_t + \gamma \lambda \hat{A}_{t+1}^{\text{GAE}(\gamma, \lambda)}.
\end{aligned}
$$
{#eq-11-9 num="11-9"}

With the convention \(\hat{A}_T^{\text{GAE}} = 0\) at a terminal time \(T\), all GAE advantages can therefore be computed in one backward pass.

{{< eg num="11-1" caption="Computing GAE for an Episode." >}}
1. Collect a trajectory \(s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T\), and compute the value estimates \(v(s_0), \dots, v(s_{T-1})\); set \(v(s_T) = 0\).
2. Set \(\hat{A}_T^{\text{GAE}} \leftarrow 0\).
3. For \(t = T-1, T-2, \dots, 0\):
   - Compute the TD error
     $$
     \delta_t = r_{t+1} + \gamma v(s_{t+1}) - v(s_t).
     $$
   - Compute the GAE advantage
     $$
     \hat{A}_t^{\text{GAE}} \leftarrow \delta_t + \gamma \lambda \hat{A}_{t+1}^{\text{GAE}}.
     $$
{{< /eg >}}

## Bias-Variance Trade-off

When the value estimate is exact, \(v = v_\pi\), every TD error is centered on the advantage:

$$
\mathbb{E}[\delta_t \mid S_t = s, A_t = a] = q_\pi(s, a) - v_\pi(s) = A_\pi (s, a).
$$

Moreover, for \(k \ge 1\) the future TD errors have conditional mean zero:

$$
\mathbb{E}[\delta_{t+k} \mid S_t = s, A_t = a] = 0.
$$

Hence

$$
\mathbb{E}[\hat{A}_t^{\text{GAE}(\gamma, \lambda)} \mid S_t = s, A_t = a] = A_\pi (s, a)
$$

for every \(\lambda \in [0, 1]\). With an exact critic, all choices of \(\lambda\) are therefore unbiased; they differ only in variance. See {{< xref page="/appendix/" anchor="app-gae-unbiased" >}}Appendix A.5{{< /xref >}} for the derivation.

With an imperfect critic, the bootstrapped terms are biased, and \(\lambda\) controls how strongly the estimate relies on them:

- A small \(\lambda\) puts most of the weight on the one-step TD error. It has low variance, but it is sensitive to errors in \(v\).
- A large \(\lambda\) puts more weight on sampled rewards and less on bootstrapping. It has higher variance, but it is less sensitive to errors in \(v\).
- At \(\lambda = 1\), the advantage is \(G_t - v(s_t)\). In the policy-gradient estimate, \(G_t\) is an unbiased estimate of \(q_\pi(S_t, A_t)\), while \(v(s_t)\) enters only as a state-dependent baseline. Thus the policy gradient remains unbiased even if the critic is imperfect, at the cost of the largest variance.

In this sense, GAE separates the horizon of the objective from the amount of bootstrapping used to estimate the advantage. The discount factor \(\gamma\) defines the objective; \(\lambda\) only controls the bias-variance trade-off of the advantage estimate.

## Relation to the \(\lambda\)-Return

The construction above is the advantage form of the \(\lambda\)-return. Define the \(n\)-step return

$$
G_t^{(n)}
= \sum_{k=0}^{n-1} \gamma^k r_{t+k+1} + \gamma^n v(s_{t+n}).
$$
{#eq-11-10 num="11-10"}

Then \(\hat{A}_t^{(n)} = G_t^{(n)} - v(s_t)\), and the \(\lambda\)-return is

$$
G_t^\lambda
= (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_t^{(n)}.
$$
{#eq-11-11 num="11-11"}

Subtracting \(v(s_t)\) from both sides and using {{< xref eq="11-7" />}} gives

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = G_t^\lambda - v(s_t).
$$
{#eq-11-12 num="11-12"}

Thus GAE is the forward-view \(\lambda\)-return expressed as an advantage, while the recursion {{< xref eq="11-9" />}} is its backward-view implementation.

## GAE in Actor-Critic

GAE is used in actor-critic methods by replacing the TD error in the actor update with the GAE advantage:

$$
\theta_{t+1}
= \theta_t + \alpha_\theta \hat{A}_t^{\text{GAE}(\gamma, \lambda)}
  \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t).
$$
{#eq-11-13 num="11-13"}

The critic is still learned as before, for example by following the TD error:

$$
w_{t+1}
= w_t + \alpha_w \delta_t \nabla_w v_{w_t}(s_t).
$$
{#eq-11-14 num="11-14"}

The choice \(\lambda = 0\) recovers A2C exactly, since then \(\hat{A}_t^{\text{GAE}} = \delta_t\). Larger values of \(\lambda\) move the method toward Monte Carlo policy gradients. In practice, \(\lambda\) is often chosen close to \(1\) (for example, \(\lambda = 0.95\)) to reduce the bias of an imperfect critic while keeping the variance manageable.
