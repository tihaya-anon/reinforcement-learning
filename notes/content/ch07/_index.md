---
title: Temporal-Difference Learning
linkTitle: Temporal-Difference Learning
book_number: 7
weight: 700
description: TD learning for state and action values, Sarsa, n-step Sarsa, Q-learning, and on-policy versus off-policy control.
---

Temporal-difference (TD) learning solves equations iteratively, much like the Robbins–Monro (RM) algorithm. Although the updates look similar, TD learning is *not* a special case of RM; the resemblance is structural.

## TD Learning for State Values

### A New Expression of the Bellman Equation

Recall the state value under policy \(\pi\):
$$
v_\pi(s) = \mathbb{E}[G_t \mid S_t = s]
= \mathbb{E}[R_{t+1} + \gamma G_{t+1} \mid S_t = s], \quad s \in \mathcal{S}.
$$
{#eq-7-1 num="7-1"}

Now expand \(\mathbb{E}[G_{t+1} \mid S_t = s]\) using the law of total expectation:
$$
\begin{aligned}
\mathbb{E}[G_{t+1} \mid S_t = s] &= \sum_{s'} \mathbb{E}[G_{t+1} \mid S_t = s, S_{t+1} = s'] p(s' \mid s) \\
&= \sum_{s'} \mathbb{E}[G_{t+1} \mid S_{t+1} = s'] p(s' \mid s) \\
&= \sum_{s'} v_\pi(s') p(s' \mid s) \\
&= \mathbb{E}[v_\pi(S_{t+1}) \mid S_t = s].
\end{aligned}
$$
{#eq-7-2 num="7-2"}

Substituting {{< xref eq="7-2" />}} into {{< xref eq="7-1" />}} gives
$$
v_\pi(s) = \mathbb{E}[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s], \quad s \in \mathcal{S}.
$$
{#eq-7-3 num="7-3"}

{{< xref eq="7-3" />}} is another form of the Bellman equation, often called the **Bellman expectation equation**.

To remove the time index, write \(S\) for the current state, \(R\) for the next reward, and \(S'\) for the next state. Then
$$
v_\pi(s) = \mathbb{E}[R + \gamma v_\pi(S') \mid S = s], \quad s \in \mathcal{S}.
$$
{#eq-7-4 num="7-4"}

### Applying the Robbins–Monro Algorithm

We now solve {{< xref eq="7-4" />}} with the RM algorithm. Define
$$
g(v(s)) = v(s) - \mathbb{E}[R + \gamma v_\pi(S') \mid S = s].
$$
{#eq-7-5 num="7-5"}

Then {{< xref eq="7-4" />}} is equivalent to
$$
g(v(s)) = 0, \quad s \in \mathcal{S}.
$$
{#eq-7-6 num="7-6"}

Since only samples \(r\) and \(s'\) of \(R\) and \(S'\) are available, the noisy observation of \(g(v(s))\) is
$$
\begin{aligned}
\tilde{g}(v(s)) &= v(s) - [r + \gamma v_\pi(s')] \\
&= \underbrace{v(s) - \mathbb{E}[R + \gamma v_\pi(S') \mid S = s]}_{g(v(s))} + \underbrace{\mathbb{E}[R + \gamma v_\pi(S') \mid S = s] - [r + \gamma v_\pi(s')]}_{\eta}.
\end{aligned}
$$
{#eq-7-7 num="7-7"}

Therefore, the RM update for {{< xref eq="7-6" />}} is
$$
\begin{aligned}
v_{k+1}(s) &= v_k(s) - \alpha_k \tilde{g}(v_k(s)) \\
&= v_k(s) - \alpha_k [v_k(s) - [r_k + \gamma v_\pi(s'_k)]], \quad k = 1,2,\dots
\end{aligned}
$$
{#eq-7-8 num="7-8"}

where \(v_k(s)\) is the estimate of \(v_\pi(s)\) after \(k\) updates, and \(r_k, s'_k\) are the samples of \(R, S'\) observed at step \(k\).

The RM update {{< xref eq="7-8" />}} looks very similar to TD learning, but there are two differences.

*Difference 1: many samples versus one trajectory.* RM fixes a state \(s\) and uses many independent samples \((r_k, s'_k)\) to update \(v(s)\). TD instead uses the sequential sample \((s_t, r_{t+1}, s_{t+1})\) from an episode. One visit to \(s_t\) provides one update, so a single trajectory can update many states without resampling from each state.

*Difference 2: true versus estimated next value.* RM requires the true value \(v_\pi(s'_k)\). TD replaces it with the current estimate \(v_t(s_{t+1})\).

Making these two replacements in {{< xref eq="7-8" />}} gives the TD update for state values:
$$
v_{t+1}(s_t) = v_t(s_t) - \alpha_t(s_t) [v_t(s_t) - [r_{t+1} + \gamma v_t(s_{t+1})]].
$$
{#eq-7-9 num="7-9"}

### Properties of TD Learning

TD learning inherits the RM form, so it is also a stochastic root-finding algorithm. The following terminology is standard.

Write the TD target and TD error as
$$
\bar{v}_t := r_{t+1} + \gamma v_t(s_{t+1}), \quad \delta_t := v_t(s_t) - \bar{v}_t.
$$
{#eq-7-10 num="7-10"}

Then {{< xref eq="7-9" />}} becomes
$$
\underbrace{v_{t+1}(s_t)}_{\text{new estimate}}
= \underbrace{v_t(s_t)}_{\text{current estimate}} - \alpha_t(s_t) \underbrace{\delta_t}_{\text{TD error}}.
$$
{#eq-7-11 num="7-11"}

#### TD Target

The target \(\bar{v}_t\) plays the role of a one-step lookahead estimate. To see how the update moves \(v_t(s_t)\) toward it, subtract \(\bar{v}_t\) from both sides of {{< xref eq="7-9" />}}:
$$
\begin{aligned}
v_{t+1}(s_t) - \bar{v}_t &= v_t(s_t) - \bar{v}_t - \alpha_t(s_t) [v_t(s_t) - \bar{v}_t] \\
&= [1 - \alpha_t(s_t)] [v_t(s_t) - \bar{v}_t].
\end{aligned}
$$

Taking absolute values,
$$
\lvert v_{t+1}(s_t) - \bar{v}_t\rvert
= \lvert 1 - \alpha_t(s_t)\rvert \lvert v_t(s_t) - \bar{v}_t\rvert.
$$

If \(0 < \alpha_t(s_t) < 1\), then \(0 < 1 - \alpha_t(s_t) < 1\), and hence
$$
\lvert v_{t+1}(s_t) - \bar{v}_t\rvert
\le \lvert v_t(s_t) - \bar{v}_t\rvert.
$$

Thus the update moves the estimate \(v(s_t)\) toward the target \(\bar{v}_t\).

#### TD Error

The TD error is
$$
\delta_t = v_t(s_t) - [r_{t+1} + \gamma v_t(s_{t+1})] = v_t(s_t) - \bar{v}_t.
$$
{#eq-7-12 num="7-12"}

It measures two related gaps:

- It compares the estimate before observing the next transition with the one-step target formed after observing it.
- It is a noisy measure of the gap between the current estimate and the true value \(v_\pi\).

To see the second interpretation, define
$$
\delta_{\pi,t} = v_\pi(s_t) - [r_{t+1} + \gamma v_\pi(s_{t+1})].
$$

By the Bellman expectation equation,
$$
\mathbb{E}[\delta_{\pi,t} \mid S_t = s_t]
= v_\pi(s_t) - \mathbb{E}[R_{t+1} + \gamma v_\pi(S_{t+1}) \mid S_t = s_t]
= 0.
$$

Hence, if \(v_t = v_\pi\), then \(\delta_t\) has mean zero: the TD error is an unbiased sample of the Bellman error. This is why TD updates can drive the estimate toward the true value.

## TD Learning for Action Values: Sarsa

Recall the action value under policy \(\pi\):
$$
q_\pi(s, a) = \mathbb{E}[G_t \mid S_t = s, A_t = a] = \mathbb{E}[R_{t+1} + \gamma G_{t+1} \mid S_t = s, A_t = a], \quad s \in \mathcal{S}, a \in \mathcal{A}(s).
$$
{#eq-7-13 num="7-13"}

As we did for state values, expand \(\mathbb{E}[G_{t+1} \mid S_t = s, A_t = a]\) using the law of total expectation over the next state–action pair:
$$
\begin{aligned}
\mathbb{E}[G_{t+1} \mid S_t = s, A_t = a]
&= \sum_{s'} \sum_{a'} \mathbb{E}[G_{t+1} \mid S_t = s, S_{t+1} = s', A_t = a, A_{t+1} = a'] p(s', a' \mid s, a) \\
&= \sum_{s'} \sum_{a'} \mathbb{E}[G_{t+1} \mid S_{t+1} = s', A_{t+1} = a'] p(s', a' \mid s, a) \\
&= \sum_{s'} \sum_{a'} q_\pi(s', a') p(s', a' \mid s, a),
\end{aligned}
$$
{#eq-7-14 num="7-14"}

where the second equality uses the Markov property: once the next state–action pair is fixed, the future return no longer depends on the earlier state \(s\) and action \(a\).

It remains to factor the joint probability \(p(s', a' \mid s, a)\). By the chain rule,
$$
p(s', a' \mid s, a) = p(s' \mid s, a) p(a' \mid s', s, a).
$$

Conditioned on the next state \(S_{t+1} = s'\), the next action \(A_{t+1}\) is drawn from the policy and does not depend on the earlier state \(s\) or action \(a\), so
$$
p(a' \mid s', s, a) = p(a' \mid s') = \pi(a' \mid s').
$$

Hence
$$
p(s', a' \mid s, a) = p(s' \mid s, a) \pi(a' \mid s').
$$
{#eq-7-15 num="7-15"}

Substituting {{< xref eq="7-15" />}} into {{< xref eq="7-14" />}} gives
$$
\begin{aligned}
\mathbb{E}[G_{t+1} \mid S_t = s, A_t = a] &= \sum_{s'} \sum_{a'} q_\pi(s', a') p(s' \mid s, a) \pi(a' \mid s') \\
&= \sum_{s'} p(s' \mid s, a) \sum_{a'} \pi(a' \mid s') q_\pi(s', a') \\
&= \mathbb{E}[q_\pi(S_{t+1}, A_{t+1}) \mid S_t = s, A_t = a].
\end{aligned}
$$
{#eq-7-16 num="7-16"}

Substituting {{< xref eq="7-16" />}} into {{< xref eq="7-13" />}} gives
$$
q_\pi(s, a) = \mathbb{E}[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid S_t = s, A_t = a], \quad s \in \mathcal{S}, a \in \mathcal{A}(s).
$$
{#eq-7-17 num="7-17"}

{{< xref eq="7-17" />}} is the **Bellman expectation equation** for action values.

To remove the time index, write \(S, A\) for the current state–action pair, \(R\) for the next reward, and \(S', A'\) for the next state–action pair. Then
$$
q_\pi(s, a) = \mathbb{E}[R + \gamma q_\pi(S', A') \mid S = s, A = a], \quad s \in \mathcal{S}, a \in \mathcal{A}(s).
$$
{#eq-7-18 num="7-18"}

Comparing {{< xref eq="7-18" />}} with {{< xref eq="7-4" />}}, and applying the same Robbins–Monro argument that led to {{< xref eq="7-9" />}}, we obtain the TD update for action values:
$$
q_{t+1}(s_t, a_t) = q_t(s_t, a_t) - \alpha_t(s_t, a_t) [q_t(s_t, a_t) - [r_{t+1} + \gamma q_t(s_{t+1}, a_{t+1})]].
$$
{#eq-7-19 num="7-19"}

This gives an iterative way to estimate action values. Recall that policy iteration and Monte Carlo (MC) control both alternate policy evaluation and policy improvement; in their action-value forms, the evaluation step estimates \(q_\pi\). If we take an MC control procedure and replace its policy-evaluation step by {{< xref eq="7-19" />}}, we obtain the following episode-based procedure.

{{< eg num="7-1" caption="Episode-Based MC-Style Control with TD Updates." >}}
1. *Initialization.* Initialize \(q(s, a)\) arbitrarily for all \((s, a)\), and let \(\pi\) be \(\epsilon\)-greedy with respect to \(q\).
2. *For each episode:*
   - Generate an episode from the environment's initial state by following the current policy \(\pi\):
     $$
     s_0, a_0, r_1, s_1, a_1, r_2, \dots, s_{T-1}, a_{T-1}, r_T,
     $$
     where \(s_T\) is terminal and \(q(s_T, a) = 0\) for all \(a\).
   - For \(t = 0, 1, \dots, T-1\):
     - *Policy evaluation.* Update \(q(s_t, a_t)\):
       $$
       q(s_t, a_t) \leftarrow q(s_t, a_t) - \alpha [q(s_t, a_t) - [r_{t+1} + \gamma q(s_{t+1}, a_{t+1})]].
       $$
     - *Policy improvement.* Update the policy at the visited state:
       $$
       \pi(a \mid s_t) = \begin{cases}
       1 - \frac{\lvert\mathcal{A}(s_t)\rvert - 1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a = a^*(s_t), \\
       \frac{1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a \ne a^*(s_t)
       \end{cases}, \quad a^*(s_t) = \arg\max_a q(s_t, a).
       $$
3. *Repeat.* Begin the next episode with the updated policy.
4. *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
{{< /eg >}}

This is *not* the online TD procedure; it still waits for the episode to finish, so it inherits MC's main drawback. In MC control, the policy is updated only after an episode has finished, because MC estimates the action value as
$$
q_\pi(s, a) = \mathbb{E}[G_t \mid S_t = s, A_t = a] \approx \frac{1}{N} \sum_{i=1}^N g^{(i)}(s, a),
$$
where each \(g^{(i)}(s, a)\) must be a return generated by the same policy. A TD update for action values, by contrast, needs only the tuple \((s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1})\). (This TD algorithm for action values is called *Sarsa*, after the values it uses.) At time \(t\) we have \(s_t\) and \(a_t\); interacting with the environment gives \(r_{t+1}\) and \(s_{t+1}\); querying the policy gives \(a_{t+1}\) from \(\pi(a \mid s_{t+1})\). The policy is therefore used only once per time step, and it can be improved immediately afterward. In MC control, by contrast, we must wait until the episode finishes.

{{< eg num="7-2" caption="Sarsa (Online TD Control)." >}}
1. *Initialization.* Initialize \(q(s, a)\) arbitrarily for all \((s, a)\), and let \(\pi\) be \(\epsilon\)-greedy with respect to \(q\).
2. *For each episode:*
   - Observe the initial state \(s_0\), and choose \(a_0\) from \(\pi(a \mid s_0)\).
   - Repeat for \(t = 0, 1, 2, \dots\) until \(s_t\) is terminal:
     - Take action \(a_t\); the environment returns \(r_{t+1}\) and \(s_{t+1}\).
     - Choose \(a_{t+1}\) from \(\pi(a \mid s_{t+1})\) (with \(q(s_{t+1}, a) = 0\) for all \(a\) if \(s_{t+1}\) is terminal).
     - *Policy evaluation.* Update \(q(s_t, a_t)\):
       $$
       q(s_t, a_t) \leftarrow q(s_t, a_t) - \alpha [q(s_t, a_t) - [r_{t+1} + \gamma q(s_{t+1}, a_{t+1})]].
       $$
     - *Policy improvement.* Update the policy at \(s_t\):
       $$
       \pi(a \mid s_t) = \begin{cases}
       1 - \frac{\lvert\mathcal{A}(s_t)\rvert - 1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a = a^*(s_t), \\
       \frac{1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a \ne a^*(s_t)
       \end{cases}, \quad a^*(s_t) = \arg\max_a q(s_t, a).
       $$
     - Set \(s_t \leftarrow s_{t+1}\) and \(a_t \leftarrow a_{t+1}\).
{{< /eg >}}

## \(n\)-Step Sarsa

\(n\)-step Sarsa interpolates between Sarsa and Monte Carlo (MC) learning.

Recall the action value:
$$
q_\pi(s, a) = \mathbb{E}[G_t \mid S_t = s, A_t = a].
$$
{#eq-7-20 num="7-20"}

The discounted return \(G_t\) can be estimated by bootstrapping after \(n\) steps. For \(n = 1, 2, \dots, \infty\), define the \(n\)-step return estimate
$$
\begin{aligned}
\text{1-step Sarsa} \longrightarrow \quad G_t^{(1)} &= R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}), \\
\text{2-step Sarsa} \longrightarrow \quad G_t^{(2)} &= R_{t+1} + \gamma R_{t+2} + \gamma^2 q_\pi(S_{t+2}, A_{t+2}), \\
&\vdots \\
\text{n-step Sarsa} \longrightarrow \quad G_t^{(n)} &= R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n q_\pi(S_{t+n}, A_{t+n}), \\
&\vdots \\
\text{MC} \longrightarrow \quad G_t^{(\infty)} &= R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots.
\end{aligned}
$$
{#eq-7-21 num="7-21"}

These are different estimates of the same action value. When the bootstrapped values are the true action values \(q_\pi\), all of them have the same expectation:
$$
\mathbb{E}[G_t^{(n)} \mid S_t = s, A_t = a] = q_\pi(s, a), \quad n = 1, 2, \dots, \infty.
$$
{#eq-7-22 num="7-22"}

In particular, \(G_t^{(1)}\) gives the Sarsa target, \(G_t^{(n)}\) gives the \(n\)-step Sarsa target, and \(G_t^{(\infty)} = G_t\) gives the MC return. They are not equal pathwise; they differ in how much of the return is sampled and how much is bootstrapped.

The TD update of \(n\)-step Sarsa is, writing \(q\) for the current estimate at the time of the update,
$$
q(s_t, a_t) \leftarrow q(s_t, a_t) - \alpha_t(s_t, a_t) [q(s_t, a_t) - [r_{t+1} + \gamma r_{t+2} + \dots + \gamma^{n-1} r_{t+n} + \gamma^n q(s_{t+n}, a_{t+n})]].
$$
{#eq-7-23 num="7-23"}

Thus \(n\)-step Sarsa needs the tuple \((s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1}, \dots, r_{t+n}, s_{t+n}, a_{t+n})\), so it must wait for \(n\) steps (or for the episode to terminate) before updating. When \(n = 1\), this is Sarsa; as \(n \to \infty\), it becomes MC.

## Comparing TD/Sarsa Learning and MC Learning

With \(n\)-step Sarsa as a bridge, we can compare TD/Sarsa learning and MC learning directly.

| TD/Sarsa learning | MC learning |
| --- | --- |
| *Online:* TD learning is online. It can update the state/action values immediately after receiving a reward. | *Offline:* MC learning is offline. It must wait until an episode has been completely collected. |
| *Continuing tasks:* TD does not require a terminal state, so it can handle both episodic and continuing tasks. | *Episodic tasks:* MC requires an episode to end, so it applies only to episodic tasks with terminal states. |
| *Bootstrapping:* TD bootstraps because updating a value relies on an estimate of a subsequent value. Hence, it needs initial guesses. | *Non-bootstrapping:* MC does not bootstrap; it estimates values directly from complete returns, without using another estimate as a target. |
| *Lower variance, some bias:* The TD target \(R_{t+1} + \gamma q_t(S_{t+1}, A_{t+1})\) involves only \(R_{t+1}, S_{t+1}, A_{t+1}\), so its variance is lower than that of a long MC return. The bootstrapped estimate can, however, be biased. | *Higher variance, unbiased:* The MC target is the full return \(R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots\), a sum of many random rewards. It is unbiased for \(q_\pi(s_t, a_t)\), but its variance can be large. For an episode of length \(L\), there are already \(\lvert\mathcal{A}\rvert^L\) possible action sequences. |
{#tbl-7-1 num="7-1" caption="TD/Sarsa learning versus MC learning."}

## TD Learning for Optimal Action Values: Q-learning

Sarsa only estimates the **action values of a given policy**. It must therefore be combined with policy improvement to find optimal policies. By contrast, Q-learning directly estimates **optimal action values**, from which an optimal policy can be obtained.

TD learning solves equations iteratively. The algorithms above solve the **Bellman expectation equation** (BE), for either state values or action values. Since TD learning can solve equations, why not apply it directly to the **Bellman optimality equation** (BOE)? Doing so gives Q-learning.

### A New Expression of the BOE

Recall the elementwise form of the BOE:
$$
v(s) = \max_\pi \sum_a \pi(a \mid s) \left[ \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v(s') \right].
$$
{#eq-7-24 num="7-24"}

Since the maximizing policy is greedy, the maximum over \(\pi\) reduces to a maximum over actions:
$$
v(s) = \max_{a \in \mathcal{A}(s)} \left[ \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v(s') \right].
$$
{#eq-7-25 num="7-25"}

For the optimal values, \(v(s) = \max_{a \in \mathcal{A}(s)} q(s, a)\). Substituting this relation into both sides gives
$$
\max_{a \in \mathcal{A}(s)} q(s, a)
= \max_{a \in \mathcal{A}(s)} \left[ \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) \max_{a' \in \mathcal{A}(s')} q(s', a') \right].
$$
{#eq-7-26 num="7-26"}

The optimal action value itself satisfies
$$
\begin{aligned}
q(s, a) &= \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v(s') \\
&= \sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) \max_{a' \in \mathcal{A}(s')} q(s', a').
\end{aligned}
$$
{#eq-7-27 num="7-27"}

In expectation form,
$$
q(s, a) = \mathbb{E}\left[R_{t+1} + \gamma \max_{a' \in \mathcal{A}(S_{t+1})} q(S_{t+1}, a') \mid S_t = s, A_t = a\right].
$$
{#eq-7-28 num="7-28"}

{{< xref eq="7-28" />}} is the BOE expressed in terms of action values.

### Applying the TD Update

As before, we apply the TD update to {{< xref eq="7-28" />}}:
$$
q_{t+1}(s_t, a_t)
= q_t(s_t, a_t) - \alpha_t(s_t, a_t) [q_t(s_t, a_t) - [r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} q_t(s_{t+1}, a')]].
$$
{#eq-7-29 num="7-29"}

The update needs only \((s_t, a_t, r_{t+1}, s_{t+1})\); it no longer needs \(a_{t+1}\) from \(\pi(a \mid s_{t+1})\). This difference is important, so let us pause and examine it.

## On-policy vs Off-policy

Before studying Q-learning further, we introduce two important concepts: **on-policy learning** and **off-policy learning**.

A TD learning task involves two policies:
- The **behavior policy** generates experience samples.
- The **target policy** is the policy being learned or improved.

The relationship between them defines the two modes:
- **On-policy**: the behavior policy and the target policy are the same.
- **Off-policy**: they are different.

### Comparing \(n\)-Step Sarsa and Q-learning

\(n\)-step Sarsa needs the trajectory \((s_t, a_t, r_{t+1}, s_{t+1}, a_{t+1}, \dots, r_{t+n}, s_{t+n}, a_{t+n})\). Its target uses the actions actually taken by the behavior policy, so the behavior and target policies coincide: \(n\)-step Sarsa is on-policy.

Q-learning needs only \((s_t, a_t, r_{t+1}, s_{t+1})\). Its update does not use the next action \(a_{t+1}\); it takes a maximum over next actions instead. In the off-policy version, this maximum corresponds to a greedy target policy, so the behavior policy can differ from the target policy: Q-learning is off-policy.

## Implementation of Q-learning

Since Q-learning is off-policy, it can be implemented in either an on-policy or an off-policy fashion. In the on-policy version, the behavior policy is the same as the target policy, which is the current \(\epsilon\)-greedy policy. In the off-policy version, a separate behavior policy generates experience while the target policy is greedy. We first give the on-policy version.

{{< eg num="7-3" caption="Q-learning (on-policy version)." >}}
1. *Initialization.* Initialize \(q(s, a)\) arbitrarily for all \((s, a)\), and let \(\pi\) be \(\epsilon\)-greedy with respect to \(q\).
2. *For each episode:*
   - Observe the initial state \(s_0\), and choose \(a_0\) from \(\pi(a \mid s_0)\).
   - Repeat for \(t = 0, 1, 2, \dots\) until \(s_t\) is terminal:
     - Take action \(a_t\); the environment returns \(r_{t+1}\) and \(s_{t+1}\).
     - *Policy evaluation.* Update \(q(s_t, a_t)\):
       $$
       q(s_t, a_t) \leftarrow q(s_t, a_t) - \alpha_t(s_t, a_t) [q(s_t, a_t) - [r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} q(s_{t+1}, a')]].
       $$
     - *Policy improvement.* Update the \(\epsilon\)-greedy policy at \(s_t\):
       $$
       \pi(a \mid s_t) = \begin{cases}
       1 - \frac{\lvert\mathcal{A}(s_t)\rvert - 1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a = a^*(s_t), \\
       \frac{1}{\lvert\mathcal{A}(s_t)\rvert} \epsilon & a \ne a^*(s_t)
       \end{cases}, \quad a^*(s_t) = \arg\max_a q(s_t, a).
       $$
     - Choose \(a_{t+1}\) from \(\pi(a \mid s_{t+1})\), and set \(s_t \leftarrow s_{t+1}\), \(a_t \leftarrow a_{t+1}\).
{{< /eg >}}

Here the behavior policy is the same as the target policy, which is the current \(\epsilon\)-greedy policy. The \(\epsilon\)-greedy policy maintains exploration.

{{< eg num="7-4" caption="Q-learning (off-policy)." >}}
1. *Initialization.* Initialize \(q(s, a)\) arbitrarily for all \((s, a)\), and choose a behavior policy \(\pi_b\) (for example, \(\epsilon\)-greedy with respect to \(q\)).
2. *For each episode:*
   - Observe the initial state \(s_0\), and choose \(a_0\) from \(\pi_b(a \mid s_0)\).
   - Repeat for \(t = 0, 1, 2, \dots\) until \(s_t\) is terminal:
     - Take action \(a_t\); the environment returns \(r_{t+1}\) and \(s_{t+1}\).
     - *Policy evaluation.* Update \(q(s_t, a_t)\):
       $$
       q(s_t, a_t) \leftarrow q(s_t, a_t) - \alpha_t(s_t, a_t) [q(s_t, a_t) - [r_{t+1} + \gamma \max_{a' \in \mathcal{A}(s_{t+1})} q(s_{t+1}, a')]].
       $$
     - *Policy improvement.* Update the target policy at \(s_t\):
       $$
       \pi_T(a \mid s_t) = \begin{cases}
       1 & a = a^*(s_t), \\
       0 & a \ne a^*(s_t)
       \end{cases}, \quad a^*(s_t) = \arg\max_a q(s_t, a).
       $$
     - Choose \(a_{t+1}\) from \(\pi_b(a \mid s_{t+1})\), and set \(s_t \leftarrow s_{t+1}\), \(a_t \leftarrow a_{t+1}\).
{{< /eg >}}

Here \(\pi_b\) is the behavior policy and \(\pi_T\) is the target policy. Since they can differ, the algorithm is off-policy. In practice \(\pi_b\) is often \(\epsilon\)-greedy, so it keeps exploring while \(\pi_T\) remains greedy.

## A Unified Point of View

For all of these algorithms, we start from the equation they aim to solve and then write the TD update for its root. {{< xref tbl="7-2" />}} summarizes the comparison.

| Algorithm | TD target | Equation to solve |
| --- | --- | --- |
| Sarsa | \(r_{t+1} + \gamma q_t(s_{t+1}, a_{t+1})\) | BE: \(q_\pi(s, a) = \mathbb{E}[R_{t+1} + \gamma q_\pi(S_{t+1}, A_{t+1}) \mid S_t = s, A_t = a]\) |
| \(n\)-step Sarsa | \(r_{t+1} + \gamma r_{t+2} + \dots + \gamma^{n-1} r_{t+n} + \gamma^n q_t(s_{t+n}, a_{t+n})\) | BE: \(q_\pi(s, a) = \mathbb{E}[R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n q_\pi(S_{t+n}, A_{t+n}) \mid S_t = s, A_t = a]\) |
| Monte Carlo | \(r_{t+1} + \gamma r_{t+2} + \dots\) | BE: \(q_\pi(s, a) = \mathbb{E}[R_{t+1} + \gamma R_{t+2} + \dots \mid S_t = s, A_t = a]\) |
| Q-learning | \(r_{t+1} + \gamma \max_{a'} q_t(s_{t+1}, a')\) | BOE: \(q(s, a) = \mathbb{E}[R_{t+1} + \gamma \max_{a'} q(S_{t+1}, a') \mid S_t = s, A_t = a]\) |
{#tbl-7-2 num="7-2" caption="A unified view of the TD algorithms."}
