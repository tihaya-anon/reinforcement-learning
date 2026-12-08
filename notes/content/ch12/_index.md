---
title: Proximal Policy Optimization
linkTitle: Proximal Policy Optimization
book_number: 12
weight: 1200
description: TRPO's performance difference lemma, surrogate objectives, and the PPO-Penalty and PPO-Clip algorithms.
---

Policy-gradient methods update the policy parameters by

$$
\theta_{t+1} = \theta_t + \alpha \nabla_\theta J(\theta_t),
$$

where the step size \(\alpha\) controls the change in the parameters. However, a small parameter change does not necessarily imply a small change in the policy distribution:

$$
\lVert \theta_{t+1} - \theta_t \rVert \text{ small}
\not\to
D_{\mathrm{KL}} (\pi_{\theta_t}(\cdot \mid s) \,\|\, \pi_{\theta_{t+1}}(\cdot \mid s)) \text{ small}.
$$

A small step in parameter space can therefore produce a large change in action probabilities. Proximal policy optimization (PPO) addresses this by controlling the change in the policy itself, rather than only the change in its parameters.

## Performance Difference Lemma

Let \(\rho_0\) be the distribution of the initial state and define the objective

$$
J(\pi) = \mathbb{E}_{S_0 \sim \rho_0} [v_\pi(S_0)].
$$

For a policy \(\pi'\), define its discounted state-visitation distribution

$$
d_{\pi'}(s)
= (1 - \gamma) \sum_{t=0}^{\infty} \gamma^t \Pr(S_t = s \mid \pi'),
$$
{#eq-12-1 num="12-1"}

which is a probability distribution over states. Recall the advantage function

$$
A_\pi (s, a) = q_\pi(s, a) - v_\pi(s).
$$

The following identity is the performance difference lemma:

$$
J(\pi') - J(\pi)
= \frac{1}{1 - \gamma}
  \mathbb{E}_{S \sim d_{\pi'},\, A \sim \pi'(\cdot \mid S)} [A_\pi (S, A)].
$$
{#eq-12-2 num="12-2"}

It expresses the improvement of \(\pi'\) over \(\pi\) directly, without differentiating \(J\).

**Proof.** Sample a trajectory \(\tau = (S_0, A_0, R_1, S_1, A_1, R_2, \dots)\) from \(\pi'\). By the definition of the advantage and the Bellman equation,

$$
\begin{aligned}
\mathbb{E}_{\tau \sim \pi'} \left[\sum_{t=0}^{\infty} \gamma^t A_\pi (S_t, A_t)\right]
& = \mathbb{E}_{\tau \sim \pi'} \left[\sum_{t=0}^{\infty} \gamma^t (R_{t+1} + \gamma v_\pi(S_{t+1}) - v_\pi(S_t))\right] \\
& = J(\pi') + \mathbb{E}_{\tau \sim \pi'} \left[\sum_{t=0}^{\infty} \gamma^{t+1} v_\pi(S_{t+1}) - \sum_{t=0}^{\infty} \gamma^t v_\pi(S_t)\right] \\
& = J(\pi') - \mathbb{E}_{S_0 \sim \rho_0} [v_\pi(S_0)] \\
& = J(\pi') - J(\pi).
\end{aligned}
$$
{#eq-12-3 num="12-3"}

The telescoping sum leaves only \(-v_\pi(S_0)\) because \(\gamma < 1\) and the values are bounded.

On the other hand, conditioning on the state at each time gives

$$
\begin{aligned}
\mathbb{E}_{\tau \sim \pi'} \left[\sum_{t=0}^{\infty} \gamma^t A_\pi (S_t, A_t)\right]
& = \sum_{t=0}^{\infty} \gamma^t \mathbb{E}[A_\pi (S_t, A_t)] \\
& = \sum_{t=0}^{\infty} \gamma^t \sum_{s \in \mathcal{S}} \Pr(S_t = s \mid \pi') \sum_{a \in \mathcal{A}} \pi'(a \mid s) A_\pi (s, a) \\
& = \frac{1}{1 - \gamma} \sum_{s \in \mathcal{S}} d_{\pi'}(s) \sum_{a \in \mathcal{A}} \pi'(a \mid s) A_\pi (s, a) \\
& = \frac{1}{1 - \gamma} \mathbb{E}_{S \sim d_{\pi'},\, A \sim \pi'(\cdot \mid S)} [A_\pi (S, A)].
\end{aligned}
$$
{#eq-12-4 num="12-4"}

Combining {{< xref eq="12-3" />}} and {{< xref eq="12-4" />}} proves the lemma. QED

## TRPO Surrogate Objective

The lemma still contains an expectation under \(d_{\pi'}\) and \(\pi'\), which are the quantities we want to optimize. Importance sampling rewrites it as an expectation under the old policy \(\pi\):

$$
J(\pi') - J(\pi)
= \frac{1}{1 - \gamma}
  \mathbb{E}_{S \sim d_\pi,\, A \sim \pi}
  \left[\frac{d_{\pi'}(S)}{d_\pi(S)} \frac{\pi'(A \mid S)}{\pi(A \mid S)} A_\pi (S, A)\right].
$$
{#eq-12-5 num="12-5"}

The action ratio \(\pi'(A \mid S) / \pi(A \mid S)\) is easy to compute from the two policy networks. The state ratio \(d_{\pi'}(S) / d_\pi(S)\) is difficult, since it depends on the entire state-visitation distribution of the new policy.

TRPO therefore makes the approximation

$$
d_{\pi'}(S) \approx d_\pi(S),
$$

which is reasonable when \(\pi'\) is close to \(\pi\). This gives

$$
J(\pi') - J(\pi)
\approx \frac{1}{1 - \gamma}
  \mathbb{E}_{S \sim d_\pi,\, A \sim \pi}
  \left[\frac{\pi'(A \mid S)}{\pi(A \mid S)} A_\pi (S, A)\right].
$$
{#eq-12-6 num="12-6"}

Based on this approximation, define the surrogate objective

$$
L_\pi (\pi')
= J(\pi) + \frac{1}{1 - \gamma}
  \mathbb{E}_{S \sim d_\pi,\, A \sim \pi}
  \left[\frac{\pi'(A \mid S)}{\pi(A \mid S)} A_\pi (S, A)\right].
$$
{#eq-12-7 num="12-7"}

Since \(J(\pi)\) and \(\gamma\) are constants, maximizing \(L_\pi(\pi')\) is equivalent to maximizing the expected importance-weighted advantage.

In practice, the data are collected by an old policy \(\pi_{\text{old}}\), and the new policy is \(\pi_\theta\). With the ratio

$$
\rho_\theta (S, A) = \frac{\pi_\theta (A \mid S)}{\pi_{\text{old}} (A \mid S)},
$$

the surrogate objective becomes

$$
L(\theta)
= \mathbb{E}_{S, A \sim \pi_{\text{old}}} [\rho_\theta (S, A) A_{\pi_{\text{old}}} (S, A)].
$$
{#eq-12-8 num="12-8"}

The approximation is valid only while \(\pi_\theta\) stays close to \(\pi_{\text{old}}\). TRPO enforces this with a trust-region constraint on the average KL divergence:

$$
\begin{aligned}
\max_\theta \quad & \mathbb{E}_{S, A \sim \pi_{\text{old}}} [\rho_\theta (S, A) A_{\pi_{\text{old}}} (S, A)] \\
\text{s.t.} \quad & \mathbb{E}_{S \sim d_{\pi_{\text{old}}}} [D_{\mathrm{KL}} (\pi_{\text{old}} (\cdot \mid S) \,\|\, \pi_\theta (\cdot \mid S))] \le \delta.
\end{aligned}
$$
{#eq-12-9 num="12-9"}

TRPO solves this constrained problem using a second-order approximation of the constraint. Although effective, this makes each update more complicated than ordinary gradient ascent.

## PPO

PPO keeps the trust-region idea of TRPO but avoids solving a constrained optimization problem. It offers two main approximations of the trust region:

1. PPO-Penalty: add a KL penalty to the objective.
2. PPO-Clip: clip the importance ratio in the objective.

PPO remains an on-policy method, but it collects a batch with \(\pi_{\text{old}}\) and reuses it for several epochs. The ratio \(\rho_\theta\) corrects for the policy change, while the penalty or clipping keeps this reuse within a trust region.

### PPO-Penalty

PPO-Penalty turns the constraint in {{< xref eq="12-9" />}} into a soft penalty:

$$
L^{\text{PEN}} (\theta)
= \mathbb{E}_{S, A \sim \pi_{\text{old}}} [\rho_\theta (S, A) A_{\pi_{\text{old}}} (S, A)]
    - \beta \mathbb{E}_{S \sim d_{\pi_{\text{old}}}} [D_{\mathrm{KL}} (\pi_{\text{old}} (\cdot \mid S) \,\|\, \pi_\theta (\cdot \mid S))].
$$
{#eq-12-10 num="12-10"}

The coefficient \(\beta\) controls the strength of the penalty. It can be adapted during training:

- If the observed KL divergence is too large, increase \(\beta\).
- If the observed KL divergence is too small, decrease \(\beta\).

This keeps the effective policy change near a target level without explicitly solving a constrained problem. The main difficulty is that \(\beta\) must be tuned, and its appropriate value can change during training.

### PPO-Clip

PPO-Clip avoids both the constraint and the KL penalty by clipping the importance ratio. Its objective is

$$
L^{\text{CLIP}} (\theta)
= \mathbb{E}_{S, A \sim \pi_{\text{old}}}
  \left[ \min(\rho_\theta (S, A) \hat{A}, \operatorname{clip}(\rho_\theta (S, A), 1 - \epsilon, 1 + \epsilon) \hat{A}) \right],
$$
{#eq-12-11 num="12-11"}

where \(\hat{A} = A_{\pi_{\text{old}}} (S, A)\) is treated as a constant with respect to \(\theta\). The function \(\operatorname{clip}(x, a, b)\) returns \(a\) for \(x < a\), \(b\) for \(x > b\), and \(x\) otherwise.

For a single sample, the expression inside the expectation is

$$
\min(\rho_\theta \hat{A}, \operatorname{clip}(\rho_\theta, 1 - \epsilon, 1 + \epsilon) \hat{A})
= \begin{cases}
\max(\rho_\theta, 1 - \epsilon) \hat{A}, & \hat{A} < 0, \\
\min(\rho_\theta, 1 + \epsilon) \hat{A}, & \hat{A} \ge 0.
\end{cases}
$$
{#eq-12-12 num="12-12"}

{{< fig num="12-1" caption="Clipped objective vs advantage A. Solid: clipped objective; dashed: unclipped rho A. The gap between each pair is the amount removed by clipping." >}}
```echarts {height="340px" class="d-print-none"}
aria:
  enabled: true
  label:
    description: "Clipped and unclipped PPO objective as a function of advantage A, for rho = 0.2 and rho = 1.8."
tooltip:
  trigger: axis
legend:
  bottom: 0
  data: ["ρ = 0.2, clipped", "ρ = 0.2, unclipped", "ρ = 1.8, clipped", "ρ = 1.8, unclipped"]
grid:
  left: 56
  right: 24
  top: 32
  bottom: 56
xAxis:
  type: value
  name: A
  min: -0.9
  max: 0.9
  axisLine:
    onZero: true
yAxis:
  type: value
  name: g(A)
  min: -1.7
  max: 1.7
  axisLine:
    onZero: true
series:
  - name: "ρ = 0.2, clipped"
    type: line
    symbol: none
    data: [[-0.9, -0.72], [0, 0], [0.9, 0.18]]
    lineStyle:
      color: "#3b82f6"
      width: 2
    itemStyle:
      color: "#3b82f6"
  - name: "ρ = 0.2, unclipped"
    type: line
    symbol: none
    data: [[-0.9, -0.18], [0.9, 0.18]]
    lineStyle:
      color: "#3b82f6"
      width: 1
      type: dashed
    itemStyle:
      color: "#3b82f6"
  - name: "ρ = 1.8, clipped"
    type: line
    symbol: none
    data: [[-0.9, -1.62], [0, 0], [0.9, 1.08]]
    lineStyle:
      color: "#f59e0b"
      width: 2
    itemStyle:
      color: "#f59e0b"
  - name: "ρ = 1.8, unclipped"
    type: line
    symbol: none
    data: [[-0.9, -1.62], [0.9, 1.62]]
    lineStyle:
      color: "#f59e0b"
      width: 1
      type: dashed
    itemStyle:
      color: "#f59e0b"
```

<img src="/images/ppo-clip.svg" alt="Clipped objective versus advantage" class="d-none d-print-block" />
{{< /fig >}}

Thus:

- If \(\hat{A} > 0\), increasing the ratio \(\rho_\theta\) increases the objective, but only up to \(\rho_\theta = 1 + \epsilon\). Beyond that point the objective is flat, so there is no further incentive to increase the action probability.
- If \(\hat{A} < 0\), decreasing the ratio \(\rho_\theta\) increases the objective, but only down to \(\rho_\theta = 1 - \epsilon\). Below that point the objective is flat, so there is no further incentive to decrease the action probability.
- When \(\rho_\theta\) lies inside \([1 - \epsilon, 1 + \epsilon]\), the objective is the usual importance-weighted surrogate \(\rho_\theta \hat{A}\).

The clip range is usually small, for example \(\epsilon = 0.2\). The clipped regions keep each update within a trust region while retaining simple first-order optimization, which is why PPO-Clip is the variant most often used in practice.

### PPO-Clip Algorithm

{{< eg num="12-1" caption="PPO-Clip (Actor-Critic)." >}}
1. *Initialization:* policy \(\pi_\theta(a \mid s)\) with parameter \(\theta\); state-value function \(v_w(s)\) with parameter \(w\); discount factor \(\gamma \in (0, 1)\); GAE parameter \(\lambda\); clip range \(\epsilon\); learning rates \(\alpha_\theta, \alpha_w > 0\); number of epochs \(K\).
2. *For each iteration:*
   - *Rollout:* run the old policy \(\pi_{\theta_{\text{old}}}\) to collect trajectories. Store the states \(s_t\), actions \(a_t\), rewards \(r_{t+1}\), and old log-probabilities \(\ln \pi_{\theta_{\text{old}}}(a_t \mid s_t)\).
   - *Targets:* compute the returns \(R_t\) and the advantages \(\hat{A}_t\), for example with GAE.
   - *Optimization:* for \(K\) epochs, iterate over minibatches of the collected data:
     - Compute the ratio
       $$
       \rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}.
       $$
     - *Actor update:* update \(\theta\) in the direction of the gradient of \(L^{\text{CLIP}}(\theta)\).
     - *Critic update:* update \(w\) to reduce the squared error
       $$
       \frac{1}{N} \sum_t (v_w(s_t) - R_t)^2.
       $$
   - *Synchronize:* set \(\theta_{\text{old}} \leftarrow \theta\).
{{< /eg >}}
