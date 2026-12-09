---
title: Group Relative Policy Optimization (GRPO)
linkTitle: GRPO
book_number: 14
weight: 1400
description: Critic-free policy optimization for language models using group-relative advantages, PPO clipping, and reference-policy KL regularization.
---

**Group Relative Policy Optimization** (GRPO) was introduced in [DeepSeekMath](https://arxiv.org/abs/2402.03300). It keeps PPO's clipped objective and drops the learned value function. Instead, it uses the average reward of a group of responses to the same prompt as the baseline.

> [!NOTE] Prerequisites
> This note assumes familiarity with PPO for large language models, the policy-gradient theorem, and KL regularization.

## Group Sampling

Let \(x \sim \mathcal{D}\) be a prompt. Instead of generating a single response, sample a group of \(G \ge 2\) responses independently from the old policy:

$$
y^{(1)}, \dots, y^{(G)} \overset{\text{i.i.d.}}{\sim} \pi_{\text{old}}(\cdot \mid x).
$$

Let \(T_i\) be the length of response \(y^{(i)}\). As in the previous chapter, the state at token \(t\) is \(s_{i,t} = (x,y^{(i)}_{<t})\), and the action is \(y^{(i)}_t\).

Each complete response receives a scalar reward

$$
R_i = R_\psi(x,y^{(i)}).
$$

The reward can come from a reward model, or from a rule. For tasks with verifiable answers, the rule may simply check whether a mathematical answer is correct or whether a program passes its tests. This setting is called **reinforcement learning with verifiable rewards** (RLVR).

## Group-Relative Advantage

PPO estimates token-level advantages with a learned value function and GAE. That critic costs extra memory and computation. GRPO skips it.

For a sequence-level reward, the expected reward for a prompt is

$$
v_{\pi_{\text{old}}}(x)
= \mathbb{E}_{y \sim \pi_{\text{old}}(\cdot \mid x)}[R_\psi(x,y)].
$$

We can estimate this quantity directly from the sampled group:

$$
\bar{R} = \frac{1}{G}\sum_{i=1}^{G} R_i.
$$

GRPO also computes the group standard deviation

$$
\sigma_R = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i-\bar{R})^2}.
$$

Under outcome supervision, the **group-relative advantage** is

$$
\hat{A}_{i,t} = \hat{A}_i
= \frac{R_i-\bar{R}}{\sigma_R+\eta},
\qquad t=1,\dots,T_i,
$$
{#eq-14-1 num="14-1"}

where \(\eta>0\) is a small constant for numerical stability. The same advantage is assigned to every token of a response.

The group mean estimates the value of the prompt. It says nothing about intermediate prefixes, so GRPO does not estimate \(v_\pi(s_{i,t})\).

{{< eg num="14-1" caption="Group-relative advantages." >}}
Suppose four responses to the same prompt receive rewards \((1,0,1,0)\). Then \(\bar{R}=1/2\) and \(\sigma_R=1/2\). Ignoring \(\eta\), the advantages are

$$
(\hat{A}_1,\hat{A}_2,\hat{A}_3,\hat{A}_4)=(1,-1,1,-1).
$$

The policy update reinforces the tokens of the two successful responses and discourages the tokens of the two unsuccessful responses.
{{< /eg >}}

## GRPO Objective

Define the token-level importance ratio

$$
\rho_{i,t}(\theta)
= \frac{\pi_\theta(y^{(i)}_t \mid s_{i,t})}
{\pi_{\text{old}}(y^{(i)}_t \mid s_{i,t})}.
$$

As in PPO, define the clipped surrogate

$$
\ell_{i,t}(\theta)
= \min\left(
\rho_{i,t}(\theta)\hat{A}_i,
\operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)\hat{A}_i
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
= \mathbb{E}_{x,\{y^{(i)}\}\sim\pi_{\text{old}}}
\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}
\left(\ell_{i,t}(\theta)-\beta d_{i,t}(\theta)\right)
\right].
$$
{#eq-14-3 num="14-3"}

The expectation is over prompts and groups of responses from the old policy. The factor \(1/T_i\) gives each response the same weight in the token average.

## The KL Estimator

For a fixed state \(s\), write \(p(a)=\pi_\theta(a\mid s)\) and \(q(a)=\pi_{\text{ref}}(a\mid s)\). Assuming both policies have full support, the expectation of {{< xref eq="14-2" />}} under the current policy is

$$
\begin{aligned}
\mathbb{E}_{a\sim p}\left[\frac{q(a)}{p(a)}-\ln\frac{q(a)}{p(a)}-1\right]
&= \sum_a q(a)-\sum_a p(a)
+\sum_a p(a)\ln\frac{p(a)}{q(a)}\\
&= D_{\mathrm{KL}}(p\,\|\,q).
\end{aligned}
$$

Also, \(\ln u\le u-1\) for \(u>0\), so the estimator is nonnegative for every sampled token. The token-level KL reward from the previous chapter could be negative.

> [!NOTE] Sampling distribution
> The identity above assumes actions come from \(\pi_\theta\). In training, the tokens come from \(\pi_{\text{old}}\), so after the policy moves this is an estimate, not an exact KL value.

## GRPO Procedure

{{< eg num="14-2" caption="GRPO with outcome supervision." >}}
1. *Initialization:* policy \(\pi_\theta\); frozen reference policy \(\pi_{\text{ref}}\); reward function \(R_\psi\); group size \(G\); KL coefficient \(\beta\); clip range \(\epsilon\); learning rate \(\alpha_\theta>0\); number of epochs \(K\).
2. *For each iteration:*
   - *Rollout:* sample prompts \(x\sim\mathcal{D}\). For each prompt, generate \(G\) responses using \(\pi_{\text{old}}\) and store the tokens and their old log-probabilities.
   - *Rewards:* evaluate each complete response to obtain \(R_1,\dots,R_G\).
   - *Advantages:* compute the group-relative advantages using {{< xref eq="14-1" />}} and hold them fixed during optimization.
   - *Optimization:* for \(K\) epochs, iterate over minibatches of the collected data, compute the token-level importance ratios and KL estimators, and update \(\theta\) in the direction of the gradient of {{< xref eq="14-3" />}}.
   - *Synchronize:* set \(\theta_{\text{old}}\leftarrow\theta\).
{{< /eg >}}

## When the Group Gives No Signal

### All rewards are equal

If every response in a group gets the same reward, all advantages are zero. The group adds no reward signal; only the KL term is left.

For binary rewards, suppose the probability of a correct response to a fixed prompt is \(p\). With independent samples, the probability of obtaining a group containing both correct and incorrect responses is

$$
1-p^G-(1-p)^G.
$$

Increasing the group size makes mixed-reward groups more likely, at the cost of additional generation. Prompts that are extremely easy or extremely difficult for the current policy may still provide little learning signal.

### Reward and length normalization

Dividing by the group standard deviation changes how groups are weighted. The same reward gap can give different advantages for different prompts.

The \(1/T_i\) factor in {{< xref eq="14-3" />}} also changes the gradient: with a fixed advantage, tokens in shorter responses get more weight. Sequence-level REINFORCE instead sums the token log-probability gradients and does not divide by response length.

These issues led to variants such as [Dr. GRPO](https://arxiv.org/abs/2503.20783), which removes reward standardization and replaces response-length normalization with a fixed constant.

> [!NOTE] Practical notes
> - GRPO needs no value function and no GAE.
> - The old policy in the ratio and the reference policy in the KL term do different jobs, just as in PPO for RLHF.
> - The original paper also covers process supervision, where intermediate reasoning steps get rewards. The version above uses outcome supervision only.
> - Some RLVR implementations drop the reference KL term. That is a change to the original objective.