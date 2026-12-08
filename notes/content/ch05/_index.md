---
title: Monte Carlo Method
linkTitle: Monte Carlo Method
book_number: 5
weight: 500
description: Monte Carlo methods that estimate values by averaging sampled returns, including MC Basic, exploring starts, and epsilon-greedy policies.
---

Reinforcement learning typically assumes access to the environment model \(p(s', r \mid s, a)\). Monte Carlo (MC) methods remove this assumption: they estimate values by averaging returns from sampled episodes.

## Law of Large Numbers

Let \(X\) be a random variable and let \(x_1, x_2, \dots, x_N\) be i.i.d. samples of \(X\). The sample mean is
$$
\bar{x} = \frac{1}{N} \sum_{j=1}^N x_j.
$$
Then
$$
\begin{aligned}
\mathbb{E}[\bar{x}] & = \mathbb{E}[X], \\
\operatorname{Var}[\bar{x}] & = \frac{1}{N} \operatorname{Var}[X].
\end{aligned}
$$
{#eq-5-1 num="5-1"}
Thus \(\bar{x}\) is an unbiased estimator of \(\mathbb{E}[X]\), and its variance tends to zero as \(N \to \infty\). Moreover, by the law of large numbers,
$$
\begin{aligned}
\mathbb{E}[X] & \approx \frac{1}{N} \sum_{j=1}^N x_j, \\
\mathbb{E}[X] & = \lim_{N \to \infty} \frac{1}{N} \sum_{j=1}^N x_j \quad \text{almost surely.}
\end{aligned}
$$
This is why expectations can be estimated by averaging samples.

## MC Basic

MC Basic is the simplest Monte Carlo algorithm. It follows the policy iteration template:
- *Policy evaluation:* estimate the action values of the current policy \(\pi_k\).
- *Policy improvement:* act greedily with respect to those action values.

The policy improvement step is
$$
\begin{aligned}
\pi_{k+1}(s) & = \arg\max_\pi \sum_a \pi(a \mid s) \left[\sum_r p(r \mid s, a) r + \gamma \sum_{s'} p(s' \mid s, a) v_{\pi_k}(s')\right] \\
            & = \arg\max_\pi \sum_a \pi(a \mid s) q_{\pi_k}(s, a), \quad s \in \mathcal{S}.
\end{aligned}
$$
{#eq-5-2 num="5-2"}
The key quantity is therefore \(q_{\pi_k}(s, a)\).

By definition,
$$
q_{\pi_k}(s, a) = \mathbb{E}[G_t \mid S_t = s, A_t = a].
$$
{#eq-5-3 num="5-3"}
To estimate it by Monte Carlo, we sample returns. For each pair \((s, a)\), we generate episodes starting from \((s, a)\) and following \(\pi_k\); each episode yields a return \(g(s, a)\). The procedure below expands these loops and averages the returns to obtain an estimate of \(q_{\pi_k}(s, a)\).

{{< eg num="5-1" caption="MC Basic." >}}
1. *Initialization.* Choose an arbitrary policy \(\pi_0\).
2. *Policy evaluation.* For each state–action pair \((s, a)\):
   - Generate \(N\) independent episodes starting from \((s, a)\) and following \(\pi_k\):

     $$
     \begin{aligned}
     \text{episode 1:} \quad (s, a) & \longrightarrow s_1^{(1)} \longrightarrow \dots \Rightarrow g^{(1)}(s, a) \\
     \text{episode 2:} \quad (s, a) & \longrightarrow s_1^{(2)} \longrightarrow \dots \Rightarrow g^{(2)}(s, a) \\
                                   & \vdots \\
     \text{episode N:} \quad (s, a) & \longrightarrow s_1^{(N)} \longrightarrow \dots \Rightarrow g^{(N)}(s, a)
     \end{aligned}
     $$

   - Let \(g^{(i)}(s, a)\) be the return of episode \(i\).
3. *Policy improvement.* Update the policy greedily:

   $$
   \pi_{k+1}(a \mid s) = \begin{cases}
   1 & a = a_k^*(s), \\
   0 & a \ne a_k^*(s)
   \end{cases}, \quad a_k^*(s) = \arg\max_a \hat{q}_k (s, a).
   $$

4. *Repeat.* Set \(k \leftarrow k+1\) and return to policy evaluation.
5. *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
{{< /eg >}}

The estimate is

$$
\hat{q}_k (s, a) = \frac{1}{N} \sum_{i=1}^N g^{(i)}(s, a).
$$
{#eq-5-4 num="5-4"}

The policy is updated every *episode*.

Write \(\hat{q}_k (s,a) := \bar{g}(s,a)\) for this estimate. Every episode is used only for the pair at its start; the rest of its trajectory contributes to no other estimate.

{{< xref eq="5-4" />}} contains no state value. This is the key difference from PI: policy evaluation can be carried out using action values alone. State values are convenient descriptions, but they are not required. A better policy is one that chooses actions with larger action values.

## MC Exploring Starts

As the procedure above shows, MC Basic must generate a separate batch of \(N\) episodes for every state–action pair, and each episode yields only one sample. Exploring starts extracts more information from the same data. Consider the episode
$$
s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_4} s_1 \xrightarrow{a_2} s_2 \xrightarrow{a_3} s_5 \xrightarrow{a_1} \dots
$$
MC Basic uses only the beginning of this episode to estimate \(q_k (s_1, a_2)\), where \(q_k (s, a) := q_{\pi_k}(s, a)\). Every suffix of the episode, however, starts from some state–action pair and can provide another sample:
$$
\begin{aligned}
s_1 & \xrightarrow{a_2} & s_2 & \xrightarrow{a_4} & s_1 & \xrightarrow{a_2} & s_2 & \xrightarrow{a_3} & s_5 & \xrightarrow{a_1} & \dots & \quad \Rightarrow q_k (s_1, a_2) \\
& & s_2 & \xrightarrow{a_4} & s_1 & \xrightarrow{a_2} & s_2 & \xrightarrow{a_3} & s_5 & \xrightarrow{a_1} & \dots & \quad \Rightarrow q_k (s_2, a_4) \\
& & & & s_1 & \xrightarrow{a_2} & s_2 & \xrightarrow{a_3} & s_5 & \xrightarrow{a_1} & \dots & \quad \Rightarrow q_k (s_1, a_2) \\
& & & & & & s_2 & \xrightarrow{a_3} & s_5 & \xrightarrow{a_1} & \dots & \quad \Rightarrow q_k (s_2, a_3) \\
& & & & & & & & s_5 & \xrightarrow{a_1} & \dots & \quad \Rightarrow q_k (s_5, a_1)
\end{aligned}
$$
Each suffix contributes a sample for the pair at its start; repeated pairs simply provide additional samples.

Using only the first occurrence of each pair in an episode gives the *first-visit method*. Using every occurrence gives the *every-visit method*, which extracts more samples from the same trajectory.

{{< eg num="5-2" caption="MC Exploring Starts." >}}
1. *Initialization.* Choose an arbitrary policy \(\pi_0\); initialize \(\hat{q}_0 (s, a)\) arbitrarily and set \(N(s, a) = 0\) for all \((s, a)\).
2. For each episode:
   - Choose an exploring start \((s_0, a_0)\) such that every pair can be selected, and generate an episode following \(\pi_k\):

     $$
     s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T.
     $$

   - Set \(g \leftarrow 0\) and, for \(t = T-1, T-2, \dots, 0\):
     - \(g \leftarrow \gamma g + r_{t+1}\);
     - *Policy evaluation.* Update the estimate of \(\hat{q}_k (s_t, a_t)\):

       $$
       \hat{q}_k (s_t, a_t) \leftarrow \frac{N(s_t, a_t) \hat{q}_k (s_t, a_t) + g}{N(s_t, a_t) + 1}, \quad N(s_t, a_t) \leftarrow N(s_t, a_t) + 1.
       $$

     - *Policy improvement.* Update the policy at every step of the episode:

       $$
       \pi_{k+1}(a \mid s_t) = \begin{cases}
       1 & a = a_k^*(s_t), \\
       0 & a \ne a_k^*(s_t)
       \end{cases}, \quad a_k^*(s_t) = \arg\max_a \hat{q}_k (s_t, a)
       $$
3. *Repeat.* Set \(k \leftarrow k+1\) and return to policy evaluation.
4. *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
{{< /eg >}}

The policy is updated at every *step*. The procedure above is the every-visit version; updating only the first occurrence of each pair gives the first-visit version.

The name *exploring starts* refers to the assumption that every state–action pair can be used as a starting point, so that all pairs are visited often enough.

> [!NOTE] Policy Update Frequency
> MC Basic updates the policy once per *episode*, whereas MC Exploring Starts updates it at every *step*. The latter still has to wait for an episode to finish; it merely makes better use of the state–action pairs (experiences) collected within that episode.

## MC \(\epsilon\)-Greedy

MC Exploring Starts assumes that *every* state–action pair can be used as a starting point. This assumption is needed because, under a greedy policy, some states may never be visited. If we deliberately add stochasticity to the policy, the agent can explore state–action pairs within a single episode, so exploring starts are no longer necessary.

The key difference between MC Exploring Starts and MC \(\epsilon\)-Greedy is the policy. Instead of acting greedily, the agent sometimes chooses a non-optimal action. Let \(\epsilon \in [0, 1]\) control how often this happens.

For a state \(s\), let \(a^*(s) = \arg\max_a q(s, a)\). The \(\epsilon\)-greedy policy is
$$
\pi_\epsilon (a \mid s) = \begin{cases}
1 - \frac{\lvert \mathcal{A}(s)\rvert - 1}{\lvert \mathcal{A}(s)\rvert} \epsilon & a = a^*(s), \\
\frac{1}{\lvert \mathcal{A}(s)\rvert} \epsilon & a \ne a^*(s)
\end{cases}.
$$
Equivalently, the agent takes the greedy action with probability \(1 - \epsilon\), and with probability \(\epsilon\) it samples an action uniformly from \(\mathcal{A}(s)\). In the limiting cases,
$$
\pi_{\epsilon=0} (a \mid s) = \begin{cases}
1 & a = a^*(s), \\
0 & a \ne a^*(s)
\end{cases},
\quad
\pi_{\epsilon=1} (a \mid s) = \frac{1}{\lvert \mathcal{A}(s)\rvert}.
$$
Thus \(\epsilon = 0\) recovers the greedy policy, while \(\epsilon = 1\) gives a uniformly random policy.

We can now drop the exploring-starts assumption and use the \(\epsilon\)-greedy policy in the same every-visit MC procedure: episodes may start from any initial state, and exploration is provided by the policy itself.

{{< eg num="5-3" caption="MC ε-greedy." >}}
1. *Initialization.* Initialize \(\hat{q}_0 (s, a)\) arbitrarily, set \(N(s, a) = 0\) for all \((s, a)\), and let \(\pi_0\) be \(\epsilon\)-greedy with respect to \(\hat{q}_0\).
2. *For each episode:*
   - Generate an episode from the environment's initial state, following the current \(\epsilon\)-greedy policy \(\pi_k\):

     $$
     s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T.
     $$

   - Set \(g \leftarrow 0\) and, for \(t = T-1, T-2, \dots, 0\):
     - \(g \leftarrow \gamma g + r_{t+1}\);
     - *Policy evaluation.* Update the estimate of \(\hat{q}_k (s_t, a_t)\):

       $$
       \hat{q}_k (s_t, a_t) \leftarrow \frac{N(s_t, a_t) \hat{q}_k (s_t, a_t) + g}{N(s_t, a_t) + 1}, \quad N(s_t, a_t) \leftarrow N(s_t, a_t) + 1.
       $$

     - *Policy improvement.* Update the policy at every step:

       $$
       \pi_{k+1}(a \mid s_t) = \begin{cases}
       1 - \frac{\lvert \mathcal{A}(s_t)\rvert - 1}{\lvert \mathcal{A}(s_t)\rvert} \epsilon & a = a_k^*(s_t), \\
       \frac{1}{\lvert \mathcal{A}(s_t)\rvert} \epsilon & a \ne a_k^*(s_t)
       \end{cases}, \quad a_k^*(s_t) = \arg\max_a \hat{q}_k (s_t, a).
       $$
3. *Repeat.* Set \(k \leftarrow k+1\) and return to policy evaluation.
4. *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
{{< /eg >}}

Since \(\epsilon\)-greedy policies are stochastic, they are not necessarily optimal; in practice, \(\epsilon\) is often decayed over time.
