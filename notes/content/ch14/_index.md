---
title: Group Relative Policy Optimization (GRPO)
linkTitle: GRPO
book_number: 14
weight: 1400
description: Critic-free policy optimization for language models using group-relative advantages, PPO clipping, and reference-policy KL regularization.
---

**Group Relative Policy Optimization** (GRPO) was introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300). It retains the clipped policy objective of PPO, but replaces the learned value function with a baseline estimated from multiple responses to the same prompt.

> [!NOTE] Prerequisites
> This note assumes familiarity with PPO for large language models, the policy-gradient theorem, and KL regularization.

## Group Sampling

Let \(x \sim \mathcal{D}\) be a prompt. Instead of generating a single response, sample a group of \(G \ge 2\) responses independently from the old policy:

$$
y^{(1)}, \dots, y^{(G)} \overset{\text{i.i.d.}}{\sim} \pi_{\theta_{\text{old}}}(\cdot \mid x).
$$

Let \(T_i\) be the length of response \(y^{(i)}\). As in the previous chapter, the state at token \(t\) is \(s_{i,t} = (x,y^{(i)}_{<t})\), and the action is \(y^{(i)}_t\).

Each complete response receives a scalar reward

$$
R_i = R_\psi(x,y^{(i)}).
$$

The reward need not come from a learned reward model. For tasks with verifiable answers, it may be computed directly from a rule, such as whether a mathematical answer is correct or whether a program passes its tests. This setting is known as **reinforcement learning with verifiable rewards** (RLVR).

## Group-Relative Advantage

Recall that PPO estimates token-level advantages using a learned value function and GAE. Training the value function requires additional memory and computation.

For a sequence-level reward, the expected reward given the prompt is

$$
V^{\pi_{\text{old}}}(x)
= \mathbb{E}_{y \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)}[R_\psi(x,y)].
$$

We can estimate this quantity directly from the sampled group:

$$
\bar R = \frac{1}{G}\sum_{i=1}^{G} R_i.
$$

GRPO also computes the group standard deviation

$$
\sigma_R = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i-\bar R)^2}.
$$

Under outcome supervision, the **group-relative advantage** is

$$
\hat A_{i,t} = \hat A_i
= \frac{R_i-\bar R}{\sigma_R+\eta},
\qquad t=1,\dots,T_i,
$$
{#eq-14-1 num="14-1"}

where \(\eta>0\) is a small constant for numerical stability. The same advantage is assigned to every token of a response.

Unlike a critic, the group mean estimates the value of the initial prompt, not the value of each intermediate prefix. Thus GRPO does not explicitly estimate \(V^\pi(s_{i,t})\).

{{< eg num="14-1" caption="Group-relative advantages." >}}
Suppose four responses to the same prompt receive rewards \((1,0,1,0)\). Then \(\bar R=1/2\) and \(\sigma_R=1/2\). Ignoring \(\eta\), the advantages are

$$
(\hat A_1,\hat A_2,\hat A_3,\hat A_4)=(1,-1,1,-1).
$$

The policy update reinforces the tokens of the two successful responses and discourages the tokens of the two unsuccessful responses.
{{< /eg >}}

## GRPO Objective

Define the token-level importance ratio

$$
\rho_{i,t}(\theta)
= \frac{\pi_\theta(y^{(i)}_t \mid s_{i,t})}
{\pi_{\theta_{\text{old}}}(y^{(i)}_t \mid s_{i,t})}.
$$

As in PPO, define the clipped surrogate

$$
\ell_{i,t}(\theta)
= \min\left(
\rho_{i,t}(\theta)\hat A_i,
\operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)\hat A_i
\right).
$$

In the original GRPO formulation, the KL penalty is included directly in the objective rather than in the rewards used to compute advantages. Define

$$
u_{i,t}(\theta)
= \frac{\pi_{\text{ref}}(y^{(i)}_t \mid s_{i,t})}
{\pi_\theta(y^{(i)}_t \mid s_{i,t})},
$$

and

$$
d_{i,t}(\theta)=u_{i,t}(\theta)-\ln u_{i,t}(\theta)-1.
$$
{#eq-14-2 num="14-2"}

The **GRPO objective** is

$$
L^{\text{GRPO}}(\theta)
= \mathbb{E}_{x,\{y^{(i)}\}\sim\pi_{\theta_{\text{old}}}}
\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}
\left(\ell_{i,t}(\theta)-\beta d_{i,t}(\theta)\right)
\right].
$$
{#eq-14-3 num="14-3"}

The expectation is over prompts drawn from \(\mathcal D\) and groups of responses drawn from the old policy. The factor \(1/T_i\) gives each response equal weight in the token-loss average.

## The KL Estimator

For a fixed state \(s\), write \(p(a)=\pi_\theta(a\mid s)\) and \(q(a)=\pi_{\text{ref}}(a\mid s)\). Assuming both policies have full support, the expectation of {{< xref eq="14-2" />}} under the current policy is

$$
\begin{aligned}
\mathbb E_{a\sim p}\left[\frac{q(a)}{p(a)}-\ln\frac{q(a)}{p(a)}-1\right]
&= \sum_a q(a)-\sum_a p(a)
+\sum_a p(a)\ln\frac{p(a)}{q(a)}\\
&= D_{\mathrm{KL}}(p\,\|\,q).
\end{aligned}
$$

Moreover, since \(\ln u\le u-1\) for \(u>0\), the estimator is nonnegative for every sampled token.

This differs from the sampled log-ratio used as a reward in the previous chapter, which can be negative for individual tokens.

> [!NOTE] Sampling distribution
> The estimator is unbiased for the conditional KL when actions are sampled from the current policy. In {{< xref eq="14-3" />}}, tokens are sampled from the old policy, so this identity does not generally hold after the policy has changed. An unbiased estimate of a KL value also does not automatically imply an unbiased estimate of its gradient when differentiating at fixed sampled actions.

## GRPO Procedure

{{< eg num="14-2" caption="GRPO with outcome supervision." >}}
1. *Initialization:* policy \(\pi_\theta\); frozen reference policy \(\pi_{\text{ref}}\); reward function \(R_\psi\); group size \(G\); KL coefficient \(\beta\); clip range \(\epsilon\); learning rate \(\alpha_\theta>0\); number of epochs \(K\).
2. *For each iteration:*
   - *Rollout:* sample prompts \(x\sim\mathcal D\). For each prompt, generate \(G\) responses using \(\pi_{\theta_{\text{old}}}\) and store the tokens and their old log-probabilities.
   - *Rewards:* evaluate each complete response to obtain \(R_1,\dots,R_G\).
   - *Advantages:* compute the group-relative advantages using {{< xref eq="14-1" />}} and hold them fixed during optimization.
   - *Optimization:* for \(K\) epochs, iterate over minibatches of the collected data, compute the token-level importance ratios and KL estimators, and update \(\theta\) in the direction of the gradient of {{< xref eq="14-3" />}}.
   - *Synchronize:* set \(\theta_{\text{old}}\leftarrow\theta\).
{{< /eg >}}

## Limitations of Group-Relative Advantages

### Identical Rewards

If all responses in a group receive the same reward, then every advantage is zero. That group contributes no reward-driven gradient, although the KL penalty may still contribute.

For binary rewards, suppose the probability of a correct response to a fixed prompt is \(p\). With independent samples, the probability of obtaining a group containing both correct and incorrect responses is

$$
1-p^G-(1-p)^G.
$$

Increasing the group size makes mixed-reward groups more likely, at the cost of additional generation. Prompts that are extremely easy or extremely difficult for the current policy may still provide little learning signal.

### Reward and Length Normalization

Dividing by the group standard deviation changes the relative weighting of groups. The same reward difference can produce different advantages for different prompts.

The factor \(1/T_i\) in {{< xref eq="14-3" />}} also changes the policy gradient: for a given advantage, tokens in shorter responses receive greater weight than tokens in longer responses. In contrast, the sequence-level REINFORCE gradient involves the sum of token log-probability gradients, without dividing by the sampled response length.

These observations motivate variants that remove reward standardization and replace response-length normalization with a fixed constant, such as [Dr. GRPO](https://arxiv.org/abs/2503.20783).

> [!NOTE] Practical notes
> - GRPO requires no learned value function or GAE.
> - The old policy in the importance ratio and the reference policy in the KL penalty have different roles, just as in PPO for RLHF.
> - The original paper also considers process supervision, in which intermediate reasoning steps receive rewards. The formulation above assumes only outcome supervision.
> - Some implementations omit the reference KL penalty, particularly in RLVR. This is a modification of the original objective.