---
title: Actor-Critic
linkTitle: Actor-Critic
book_number: 10
weight: 1000
description: Q actor-critic, advantage actor-critic, and off-policy actor-critic with importance sampling.
---

In policy-gradient methods, REINFORCE estimates the action value \(q_\pi\) from Monte Carlo returns. TD learning, introduced after the Monte Carlo chapter, estimates values incrementally from bootstrapped targets. Replacing the Monte Carlo estimate in REINFORCE with a TD estimate gives the simplest actor-critic method, Q Actor-Critic (QAC). The policy is the actor, while the estimated value function is the critic.

## Q Actor-Critic

Let \(\pi_\theta (a \mid s)\) be the policy and \(q_w (s, a)\) the action-value estimate. QAC alternates between an actor update, which follows the policy gradient using \(q_w (s_t, a_t)\), and a critic update, which fits \(q_w\) by TD learning.

{{< eg num="10-1" caption="Q Actor-Critic (QAC)." >}}
1. *Initialization:* policy \(\pi_\theta (a \mid s)\) with parameter \(\theta\); action-value function \(q_w (s, a)\) with parameter \(w\); discount factor \(\gamma \in (0, 1)\); learning rates \(\alpha_\theta, \alpha_w > 0\).
2. *For each episode:*
   - At state \(s_t\), sample \(a_t \sim \pi_{\theta_t}(a \mid s_t)\), observe \(r_{t+1}\) and \(s_{t+1}\), and sample \(a_{t+1} \sim \pi_{\theta_t}(a \mid s_{t+1})\).
   - *Actor (policy update):*
     $$
     \theta_{t+1}
     = \theta_t + \alpha_\theta \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t) q_{w_t}(s_t, a_t).
     $$
   - *Critic (policy evaluation):*
     $$
     w_{t+1}
     = w_t + \alpha_w [r_{t+1} + \gamma q_{w_t}(s_{t+1}, a_{t+1}) - q_{w_t}(s_t, a_t)] \nabla_w q_{w_t}(s_t, a_t).
     $$
{{< /eg >}}

## Advantage Actor-Critic (A2C)

The policy gradient is invariant to adding a state-dependent baseline \(b(s)\):

$$
\begin{aligned}
& \mathbb{E}_{S \sim \eta, A \sim \pi}[\nabla_\theta \ln \pi_\theta (A \mid S) q_\pi(S, A)] \\
& = \mathbb{E}_{S \sim \eta, A \sim \pi}[\nabla_\theta \ln \pi_\theta (A \mid S) (q_\pi(S, A) - b(S))],
\end{aligned}
$$

where \(b: \mathcal{S} \to \mathbb{R}\) and \(\eta\) is a state distribution that is treated as fixed under differentiation. To see this, note that

$$
\begin{aligned}
\mathbb{E}_{S \sim \eta, A \sim \pi}[\nabla_\theta \ln \pi_\theta (A \mid S) b(S)]
& = \sum_{s \in \mathcal{S}} \eta(s) \sum_{a \in \mathcal{A}} \pi_\theta (a \mid s) \nabla_\theta \ln \pi_\theta (a \mid s) b(s) \\
& = \sum_{s \in \mathcal{S}} \eta(s) b(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta (a \mid s) \\
& = \sum_{s \in \mathcal{S}} \eta(s) b(s) \nabla_\theta \sum_{a \in \mathcal{A}} \pi_\theta (a \mid s) \\
& = \sum_{s \in \mathcal{S}} \eta(s) b(s) \nabla_\theta 1 \\
& = 0.
\end{aligned}
$$

Thus a baseline does not change the expected gradient, but it can reduce its variance.

For a random vector \(X\), the trace of its variance is

$$
\operatorname{tr} \operatorname{Var}[X] = \mathbb{E}[X^T X] - \bar{X}^T \bar{X},
\quad \bar{X} = \mathbb{E}[X].
$$

Since the mean is baseline invariant, we only need to examine \(\mathbb{E}[X^T X]\). Here

$$
X = \nabla_\theta \ln \pi_\theta (A \mid S) (q_\pi(S, A) - b(S)),
$$

so

$$
\begin{aligned}
\mathbb{E}[X^T X]
& = \mathbb{E}[(\nabla_\theta \ln \pi_\theta)^T (\nabla_\theta \ln \pi_\theta) (q_\pi(S, A) - b(S))^2] \\
& = \mathbb{E}[\lVert \nabla_\theta \ln \pi_\theta \rVert^2 (q_\pi(S, A) - b(S))^2].
\end{aligned}
$$

Hence a baseline \(b(S)\) close to the action value reduces the variance. Ideally, the baseline should approximate the conditional mean

$$
v_\pi(S) = \mathbb{E}_{A \sim \pi}[q_\pi(S, A) \mid S],
$$

which depends only on the state. The resulting quantity

$$
A_\pi (S, A) = q_\pi(S, A) - v_\pi(S)
$$

is called the advantage function: it measures how much better action \(A\) is than the average action at state \(S\).

Using TD(0) to estimate the advantage gives the TD error

$$
\delta_t = r_{t+1} + \gamma v_{w_t}(s_{t+1}) - v_{w_t}(s_t)
\approx q_\pi (s_t, a_t) - v_\pi (s_t).
$$
{#eq-10-1 num="10-1"}

Indeed,

$$
\mathbb{E}[q_\pi(S, A) - v_\pi(S) \mid S = s_t, A = a_t]
= \mathbb{E}[R + \gamma v_\pi(S') - v_\pi(S) \mid S = s_t, A = a_t].
$$

This substitution also reduces the number of networks: we only need \(v_w (s)\), rather than separate networks for \(q_w (s, a)\) and \(v_w (s)\). The A2C procedure is as follows.

{{< eg num="10-2" caption="Advantage Actor-Critic (A2C)." >}}
1. *Initialization:* policy \(\pi_\theta (a \mid s)\) with parameter \(\theta\); state-value function \(v_w (s)\) with parameter \(w\); discount factor \(\gamma \in (0, 1)\); learning rates \(\alpha_\theta, \alpha_w > 0\).
2. *For each episode:*
   - At state \(s_t\), sample \(a_t \sim \pi_{\theta_t}(a \mid s_t)\) and observe \(r_{t+1}\) and \(s_{t+1}\).
   - *Advantage (TD error):*
     $$
     \delta_t = r_{t+1} + \gamma v_{w_t}(s_{t+1}) - v_{w_t}(s_t).
     $$
   - *Actor (policy update):*
     $$
     \theta_{t+1}
     = \theta_t + \alpha_\theta \delta_t \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t).
     $$
   - *Critic (policy evaluation):*
     $$
     w_{t+1}
     = w_t + \alpha_w \delta_t \nabla_w v_{w_t}(s_t).
     $$
{{< /eg >}}

## Off-Policy Actor-Critic

The policy gradient is on-policy because its expectation is taken with \(A \sim \pi_\theta\). Importance sampling allows samples from a behavior policy \(\pi_b\) to be used to estimate an expectation under a target policy \(\pi\).

### Importance Sampling

Suppose \({x_i}\) are sampled from \(p_a\), but we want to estimate \(\mathbb{E}_{X \sim p_b}[X]\). Since

$$
\begin{aligned}
\mathbb{E}_{X \sim p_b}[X]
& = \sum_x p_b (x) x \\
& = \sum_x p_a (x) \frac{p_b (x)}{p_a (x)} x \\
& = \mathbb{E}_{X \sim p_a}[f(X)],
\end{aligned}
$$

where

$$
f(x) = x \frac{p_b (x)}{p_a (x)},
$$

we can estimate the target expectation by averaging \(f(x_i)\) over samples from \(p_a\):

$$
\bar{f} = \frac{1}{n} \sum_{i=1}^n f(x_i),
\quad x_i \sim p_a,
$$

and \(\bar{f} \to \mathbb{E}_{X \sim p_a}[f(X)]\) as \(n \to \infty\). This is called importance sampling, and \(p_b (x) / p_a (x)\) is called the importance weight. The construction requires \(p_a (x) > 0\) whenever \(p_b (x) > 0\).

### Algorithm

Applying importance sampling to the policy gradient gives

$$
\begin{aligned}
\nabla_\theta J(\theta)
& = \mathbb{E}_{S \sim \eta, A \sim \pi}[\nabla_\theta \ln \pi_\theta (A \mid S) q_\pi(S, A)] \\
& = \mathbb{E}_{S \sim \eta, A \sim \pi_b}\left[\frac{\pi_\theta (A \mid S)}{\pi_b (A \mid S)} \nabla_\theta \ln \pi_\theta (A \mid S) q_\pi(S, A)\right],
\end{aligned}
$$

where \(\pi\) is the target policy and \(\pi_b\) is the behavior policy. The identity holds provided \(\pi_b(a \mid s) > 0\) whenever \(\pi_\theta (a \mid s) > 0\). The corresponding off-policy actor-critic algorithm is:

{{< eg num="10-3" caption="Off-Policy Actor-Critic." >}}
1. *Initialization:* behavior policy \(\pi_b (a \mid s)\); target policy \(\pi_\theta (a \mid s)\) with parameter \(\theta\); state-value function \(v_w (s)\) with parameter \(w\); discount factor \(\gamma \in (0, 1)\); learning rates \(\alpha_\theta, \alpha_w > 0\).
2. *For each episode:*
   - At state \(s_t\), sample \(a_t \sim \pi_b (a \mid s_t)\) and observe \(r_{t+1}\) and \(s_{t+1}\).
   - *Advantage (TD error):*
     $$
     \delta_t = r_{t+1} + \gamma v_{w_t}(s_{t+1}) - v_{w_t}(s_t).
     $$
   - *Actor (policy update):*
     $$
     \theta_{t+1}
     = \theta_t + \alpha_\theta \frac{\pi_{\theta_t}(a_t \mid s_t)}{\pi_b(a_t \mid s_t)} \delta_t \nabla_\theta \ln \pi_{\theta_t}(a_t \mid s_t).
     $$
   - *Critic (policy evaluation):*
     $$
     w_{t+1}
     = w_t + \alpha_w \frac{\pi_{\theta_t}(a_t \mid s_t)}{\pi_b(a_t \mid s_t)} \delta_t \nabla_w v_{w_t}(s_t).
     $$
{{< /eg >}}
