---
title: REINFORCE Leave-One-Out (RLOO)
linkTitle: RLOO
book_number: 15
weight: 1500
description: Sequence-level REINFORCE for language models with an unbiased leave-one-out baseline and its relationship to GRPO.
---

**REINFORCE Leave-One-Out** (RLOO) is a critic-free policy-gradient method for language-model alignment, introduced in [Back to Basics](https://arxiv.org/abs/2402.14740). Like GRPO, it samples several responses to one prompt. The difference is the baseline: RLOO leaves the current response out of it.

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

The extra \(\theta\)-dependence in the reward has zero expected gradient, as shown in the PPO chapter. So the gradient is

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

## Why the Baseline Works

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

This holds for on-policy sampling, with no extra reward or length normalization. The responses in a group are dependent, but their average is still unbiased.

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

So the leave-one-out baseline is the GRPO group mean, with the current response removed.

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

The group-mean baseline uses the current response's own reward, so it is not independent of that response. RLOO removes that term, which is where the \(G/(G-1)\) factor comes from.

The two methods differ in more than this factor. GRPO standardizes rewards by their standard deviation, averages token losses within a response, uses PPO clipping, and puts the KL penalty in the objective. The equivalence above is only for centered advantages computed from the same rewards.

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

The procedure above is on-policy. If we reuse the samples after an update, they come from an older policy.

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

The advantages are fixed for the update. At the first step, when \(\theta=\theta_{\text{old}}\), this matches the on-policy gradient. After that, clipping and old rewards make it a practical approximation.

This clips the whole response ratio, not each token. For long responses, the product of token ratios can be noisy. The extension is optional; the original RLOO algorithm stays on-policy.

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