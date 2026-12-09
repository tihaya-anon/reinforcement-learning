---
title: REINFORCE Leave-One-Out (RLOO)
linkTitle: RLOO
book_number: 15
weight: 1500
description: Sequence-level REINFORCE for language models with an unbiased leave-one-out baseline and its relationship to GRPO.
---

**REINFORCE Leave-One-Out** (RLOO) is a critic-free policy-gradient method studied for language-model alignment in [Back to Basics](https://arxiv.org/abs/2402.14740). Like GRPO, it samples multiple responses to the same prompt. Unlike GRPO, it constructs a separate baseline for each response by excluding that response from the baseline estimate.

> [!NOTE] Prerequisites
> This note assumes familiarity with REINFORCE, PPO for large language models, and GRPO.

## Sequence-Level Policy Gradient

Let \(x\sim\mathcal{D}\) be a prompt and \(y=(y_1,\dots,y_T)\sim\pi_\theta(\cdot\mid x)\) a response.

Instead of treating response generation as a sequence of token-level actions, we can treat the complete response \(y\) as a single action in a contextual bandit. Its probability is

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid s_t),
\qquad s_t=(x,y_{<t}).
$$

As in the PPO chapter, define the KL-regularized sequence reward

$$
\tilde{R}_\theta(x,y)=R_\psi(x,y)
-\beta\ln\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}.
$$
{#eq-15-1 num="15-1"}

The objective is

$$
J(\theta)=\mathbb{E}_{x\sim\mathcal{D},y\sim\pi_\theta}[\tilde{R}_\theta(x,y)].
$$

The explicit gradient of the reward's dependence on \(\theta\) has zero expectation, as shown in the PPO chapter. Consequently,

$$
\nabla_\theta J(\theta)
=\mathbb{E}\left[
\tilde{R}_\theta(x,y)\nabla_\theta\ln\pi_\theta(y\mid x)
\right].
$$

For any baseline \(b(x)\) independent of the sampled response given \(x\),

$$
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}
[b(x)\nabla_\theta\ln\pi_\theta(y\mid x)]
= b(x)\nabla_\theta\sum_y\pi_\theta(y\mid x)=0.
$$

Subtracting such a baseline therefore does not change the expected policy gradient.

## Leave-One-Out Baseline

For each prompt \(x\), sample \(G\ge2\) responses independently from the current policy. Write \(\tilde{R}_i=\tilde{R}_\theta(x,y^{(i)})\).

For response \(i\), define the **leave-one-out baseline**

$$
b_i=\frac{1}{G-1}\sum_{j\ne i}\tilde{R}_j.
$$

The corresponding advantage is

$$
\hat{A}_i^{\text{LOO}}
=\tilde{R}_i-b_i
=\tilde{R}_i-\frac{1}{G-1}\sum_{j\ne i}\tilde{R}_j.
$$
{#eq-15-2 num="15-2"}

Since the responses are sampled independently given the prompt, \(b_i\) is independent of \(y^{(i)}\) conditional on \(x\). It is also an unbiased estimate of the expected regularized reward given that prompt.

The RLOO gradient estimator for one prompt is

$$
\hat{g}_{\text{RLOO}}
=\frac{1}{G}\sum_{i=1}^{G}
\hat{A}_i^{\text{LOO}}\nabla_\theta\ln\pi_\theta(y^{(i)}\mid x).
$$
{#eq-15-3 num="15-3"}

Expanding the sequence log-probability gives the equivalent token-level expression

$$
\hat{g}_{\text{RLOO}}
=\frac{1}{G}\sum_{i=1}^{G}\sum_{t=1}^{T_i}
\hat{A}_i^{\text{LOO}}\nabla_\theta\ln\pi_\theta(y_t^{(i)}\mid s_{i,t}).
$$

No learned value function is needed. Every token of a response shares the same advantage, and token gradients are summed rather than averaged within each response.

{{< eg num="15-1" caption="Leave-one-out advantages." >}}
Suppose three responses receive regularized rewards \((3,1,2)\). Their leave-one-out baselines are

$$
(b_1,b_2,b_3)=(1.5,2.5,2),
$$

and the advantages are

$$
(\hat{A}_1^{\text{LOO}},\hat{A}_2^{\text{LOO}},\hat{A}_3^{\text{LOO}})
=(1.5,-1.5,0).
$$
{{< /eg >}}

## Why the RLOO Gradient Is Unbiased

For a fixed prompt, define \(z_i=\nabla_\theta\ln\pi_\theta(y^{(i)}\mid x)\).

By conditional independence,

$$
\begin{aligned}
\mathbb{E}[b_i z_i\mid x]
&=\mathbb{E}[b_i\mid x]\,\mathbb{E}[z_i\mid x]\\
&=0.
\end{aligned}
$$

It follows that

$$
\begin{aligned}
\mathbb{E}[\hat{g}_{\text{RLOO}}\mid x]
&=\frac{1}{G}\sum_{i=1}^{G}\mathbb{E}[(\tilde{R}_i-b_i)z_i\mid x]\\
&=\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}
[\tilde{R}_\theta(x,y)\nabla_\theta\ln\pi_\theta(y\mid x)].
\end{aligned}
$$

Taking the expectation over prompts yields

$$
\mathbb{E}[\hat{g}_{\text{RLOO}}]=\nabla_\theta J(\theta).
$$

This result assumes on-policy independent sampling and no additional sampled reward or response-length normalization. Although the gradient contributions within a group are dependent, their average is unbiased.

## Relationship to GRPO

Let

$$
\bar{\tilde{R}}=\frac{1}{G}\sum_{j=1}^{G}\tilde{R}_j.
$$

The leave-one-out advantage can be written as

$$
\begin{aligned}
\hat{A}_i^{\text{LOO}}
&=\tilde{R}_i-\frac{G\bar{\tilde{R}}-\tilde{R}_i}{G-1}\\
&=\frac{G}{G-1}(\tilde{R}_i-\bar{\tilde{R}}).
\end{aligned}
$$
{#eq-15-4 num="15-4"}

Thus the leave-one-out baseline is closely related to the group mean used in GRPO.

To see why the factor matters, consider the estimator that uses the group mean, including the reward of the response being evaluated:

$$
\hat{g}_{\text{mean}}
=\frac{1}{G}\sum_{i=1}^{G}(\tilde{R}_i-\bar{\tilde{R}})z_i.
$$

Since

$$
\mathbb{E}[\bar{\tilde{R}}z_i\mid x]
=\frac{1}{G}\mathbb{E}[\tilde{R}_i z_i\mid x],
$$

we have

$$
\mathbb{E}[\hat{g}_{\text{mean}}]
=\frac{G-1}{G}\nabla_\theta J(\theta).
$$

The baseline contains the current response's own reward, so it is not independent of that response. RLOO corrects the resulting multiplicative bias through {{< xref eq="15-4" />}}.

This does not mean that original GRPO and RLOO differ only by a constant. GRPO additionally divides the advantage by the sampled reward standard deviation, averages token losses within each response, uses PPO clipping, and places the KL penalty directly in its objective. The algebraic equivalence applies only to centered advantages computed from the same rewards.

## RLOO Procedure

In the original on-policy REINFORCE formulation, the gradient can be computed by maximizing the surrogate

$$
L^{\text{RLOO}}(\theta)
=\frac{1}{G}\sum_{i=1}^{G}
\hat{A}_i^{\text{LOO}}\ln\pi_\theta(y^{(i)}\mid x),
$$
{#eq-15-5 num="15-5"}

averaged over prompts, with the sampled advantages treated as constants when differentiating.

{{< eg num="15-2" caption="On-policy RLOO for language models." >}}
1. *Initialization:* policy \(\pi_\theta\); frozen reference policy \(\pi_{\text{ref}}\); reward function \(R_\psi\); group size \(G\ge2\); KL coefficient \(\beta\); learning rate \(\alpha_\theta>0\).
2. *For each iteration:*
   - *Rollout:* sample prompts \(x\sim\mathcal{D}\) and generate \(G\) independent responses per prompt using the current policy.
   - *Rewards:* compute the regularized sequence rewards using {{< xref eq="15-1" />}} with the rollout policy.
   - *Advantages:* calculate the leave-one-out advantages using {{< xref eq="15-2" />}}.
   - *Optimization:* hold the advantages fixed and perform one policy update in the direction of the gradient of {{< xref eq="15-5" />}}.
   - *Repeat:* generate fresh responses using the updated policy.
{{< /eg >}}

## Reusing Rollout Data

The preceding procedure is on-policy. If the same samples are reused after a policy update, they no longer follow the current policy.

One possible extension is a sequence-level importance ratio

$$
\rho_i(\theta)
=\frac{\pi_\theta(y^{(i)}\mid x)}
{\pi_{\text{old}}(y^{(i)}\mid x)}
=\exp\left(\sum_{t=1}^{T_i}
\ln\frac{\pi_\theta(y_t^{(i)}\mid s_{i,t})}
{\pi_{\text{old}}(y_t^{(i)}\mid s_{i,t})}\right).
$$

A PPO-style extension maximizes

$$
\frac{1}{G}\sum_{i=1}^{G}
\min\left(
\rho_i(\theta)\hat{A}_i^{\text{LOO}},
\operatorname{clip}(\rho_i(\theta),1-\epsilon,1+\epsilon)
\hat{A}_i^{\text{LOO}}
\right).
$$

Here the advantages are computed under the rollout policy and held fixed. At the beginning of optimization, when \(\theta=\theta_{\text{old}}\), the gradient agrees with {{< xref eq="15-3" />}}. After the policy changes, clipping and stale regularized rewards make this a surrogate rather than an unbiased gradient of the current KL-regularized objective.

Unlike token-level clipping in GRPO, this clips an entire response's likelihood ratio. For long responses, the product of token ratios can have high variance. This extension is not required by the original RLOO algorithm.

## Comparison

| | PPO for RLHF | GRPO | RLOO |
|---|---|---|---|
| Baseline | Learned value function | Group mean | Leave-one-out mean |
| Advantage | Token-level GAE | Standardized group reward | Centered sequence reward |
| KL regularization | Token rewards | Direct objective penalty | Sequence reward |
| Token aggregation | Token average | Per-response token average | Token sum |
| Policy update | Token-level clipping | Token-level clipping | On-policy REINFORCE |

> [!NOTE] Practical notes
> - RLOO requires at least two responses per prompt.
> - No standard-deviation normalization is required for the unbiasedness result.
> - As with GRPO, outcome-level rewards do not provide fine-grained credit assignment within a response.
> - The group size trades additional generation cost for a more accurately estimated baseline.