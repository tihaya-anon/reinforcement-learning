---
title: Advances in GRPO
linkTitle: Advances in GRPO
book_number: 16
weight: 1600
description: Normalization bias, dynamic sampling, asymmetric clipping, and sequence-level policy optimization in Dr. GRPO, DAPO, and GSPO.
---

GRPO and RLOO are the starting point. This chapter looks at three follow-up methods: Dr. GRPO, DAPO, and GSPO. They adjust different parts of GRPO to make training more stable and sampling more efficient, especially for long reasoning traces.

## Revisiting GRPO

For a prompt \(x\sim\mathcal{D}\), sample \(G\) responses \(y^{(i)}\sim\pi_{\text{old}}(\cdot\mid x)\), with lengths \(T_i\) and rewards \(R_i\).

Recall the GRPO advantage

$$
\hat{A}_i=\frac{R_i-\bar{R}}{\sigma_R+\eta},
$$

where \(\bar{R}\) and \(\sigma_R\) are the mean and standard deviation of the group rewards. Define

$$
\rho_{i,t}(\theta)
=\frac{\pi_\theta(y_t^{(i)}\mid s_{i,t})}
{\pi_{\text{old}}(y_t^{(i)}\mid s_{i,t})},
$$

and the clipped surrogate

$$
\ell(\rho,A)
=\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A).
$$

Ignoring the reference-policy KL penalty, the original GRPO objective is

$$
L^{\text{GRPO}}(\theta)
=\mathbb{E}\left[
\frac1G\sum_{i=1}^G\frac1{T_i}
\sum_{t=1}^{T_i}\ell(\rho_{i,t}(\theta),\hat{A}_i)
\right].
$$
{#eq-16-1 num="16-1"}

The expectation is over prompts and responses from the old policy. The methods below change different parts of this objective: reward normalization, token aggregation, sampling, and clipping. KL regularization is a separate choice.

## Dr. GRPO

[Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) points out two sources of bias in GRPO.

### Response-Length Normalization

At the beginning of an update, when \(\theta=\theta_{\text{old}}\), every importance ratio equals one and the clipping is inactive. The reward-driven gradient of {{< xref eq="16-1" />}} is then

$$
\nabla_\theta L^{\text{GRPO}}
=\mathbb{E}\left[
\frac1G\sum_i\frac{\hat{A}_i}{T_i}
\sum_{t=1}^{T_i}\nabla_\theta\ln\pi_\theta(y_t^{(i)}\mid s_{i,t})
\right].
$$

In contrast, a sequence-level policy gradient uses the sum of token gradients without the factor \(1/T_i\):

$$
\nabla_\theta\ln\pi_\theta(y^{(i)}\mid x)
=\sum_{t=1}^{T_i}\nabla_\theta\ln\pi_\theta(y_t^{(i)}\mid s_{i,t}).
$$

Dividing by the realized response length gives tokens in shorter responses greater weight. For a fixed positive advantage this reinforces tokens in shorter successful responses more strongly; for a fixed negative advantage it penalizes tokens in longer unsuccessful responses less strongly.

The length is sampled, so \(1/T_i\) is not a fixed learning-rate constant.

### Reward Standardization

The standard deviation changes the relative weighting of prompts. To see this, consider binary rewards and let \(p\) denote the fraction of correct responses within a group. Using the population standard deviation,

$$
\bar{R}=p,\qquad \sigma_R=\sqrt{p(1-p)}.
$$

For \(0<p<1\), ignoring the numerical stability constant,

$$
\hat{A}_i=
\begin{cases}
\sqrt{\frac{1-p}{p}}, & R_i=1,\\
-\sqrt{\frac{p}{1-p}}, & R_i=0.
\end{cases}
$$

Thus a rare successful response receives a large positive advantage, and a rare unsuccessful response receives a large negative advantage.

{{< eg num="16-1" caption="Effect of group reward standardization." >}}
Consider two groups of 16 responses. The first contains one correct response and the second contains fifteen correct responses. A correct response has advantage \(\sqrt{15}\) in the first group but only \(1/\sqrt{15}\) in the second group.

Without standardization, the corresponding centered rewards are \(15/16\) and \(1/16\). Centering already accounts for relative performance; standardization additionally rescales the entire group by its empirical reward variation.
{{< /eg >}}

### Dr. GRPO Objective

Dr. GRPO removes standard-deviation normalization and replaces response-length normalization with a fixed constant \(L_{\max}\):

$$
\hat{A}_i=R_i-\bar{R},
$$

$$
L^{\text{Dr.GRPO}}(\theta)
=\mathbb{E}\left[
\frac{1}{G L_{\max}}\sum_{i=1}^{G}
\sum_{t=1}^{T_i}\ell(\rho_{i,t}(\theta),\hat{A}_i)
\right].
$$
{#eq-16-2 num="16-2"}

Here \(L_{\max}\) can be the maximum generation length. Its value does not depend on the sampled response.

At the start of an update, with on-policy samples and clipping inactive, the centered-reward gradient is proportional to the ordinary expected-reward gradient:

$$
\left.\nabla_\theta L^{\text{Dr.GRPO}}\right|_{\theta=\theta_{\text{old}}}
=\frac{G-1}{G L_{\max}}
\left.\nabla_\theta\mathbb{E}_{x,y\sim\pi_\theta}[R_\psi(x,y)]\right|_{\theta=\theta_{\text{old}}}.
$$

The factor \((G-1)/G\) is the self-inclusion factor from the RLOO chapter. It is constant, unlike the sampled length and reward standard deviation.

## DAPO

[Decoupled Clip and Dynamic Sampling Policy Optimization](https://arxiv.org/abs/2503.14476) (DAPO) adapts GRPO for large-scale reasoning training. The original DAPO paper uses verifiable rewards and no reference-policy KL term.

### Asymmetric Clipping

The symmetric PPO clipping interval is replaced by

$$
[1-\epsilon_{\text{low}},1+\epsilon_{\text{high}}].
$$

The surrogate becomes

$$
\ell_{\text{DAPO}}(\rho,A)
=\min\left(
\rho A,
\operatorname{clip}(\rho,1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})A
\right).
$$
{#eq-16-3 num="16-3"}

DAPO uses a larger upper clipping range than lower clipping range, for example \(0.28\) and \(0.2\), respectively.

For positive advantages, the objective stops increasing when \(\rho>1+\epsilon_{\text{high}}\). A larger upper bound gives successful low-probability actions more room to grow before clipping cuts their gradient.

For negative advantages, clipping turns on when \(\rho<1-\epsilon_{\text{low}}\).

### Dynamic Sampling

For binary outcome rewards, groups containing only correct or only incorrect responses have zero group-relative advantages.

DAPO repeatedly samples prompts and responses until the training batch contains the desired number of groups with nonconstant rewards. If the probability of success for a prompt is \(p(x)\), its probability of acceptance is

$$
w(x)=1-p(x)^G-(1-p(x))^G.
$$

Under independent sampling and rejection of all constant-reward groups, the accepted prompt distribution is

$$
\mathcal{D}_{\text{accept}}(x)
=\frac{\mathcal{D}(x)w(x)}
{\mathbb{E}_{x'\sim\mathcal{D}}[w(x')]}.
$$

So prompts with mixed outcomes get more training time. Constant-reward groups have zero gradient, so filtering them changes the effective prompt weights. Token normalization can add another layer to that weighting.

Dynamic sampling does not help if the policy never gets a correct response.

### Token-Level Loss Aggregation

Let a batch contain \(B\) prompts with \(G\) responses per prompt. Introduce indices \(b,i,t\) for prompts, responses, and tokens, respectively. DAPO aggregates the surrogate across active response tokens:

$$
L^{\text{DAPO}}(\theta)
=\frac{
\sum_{b=1}^{B}\sum_{i=1}^{G}\sum_{t=1}^{T_{b,i}}
\ell_{\text{DAPO}}(\rho_{b,i,t}(\theta),\hat{A}_{b,i})
}{
\sum_{b=1}^{B}\sum_{i=1}^{G}T_{b,i}
}.
$$
{#eq-16-4 num="16-4"}

The advantages remain standardized within each group.

Now every response token gets the same weight; there is no per-response \(1/T_i\) factor.

For a fixed batch, DAPO's aggregation and Dr. GRPO's fixed normalization differ by a constant. Across batches, DAPO's denominator changes with the total number of response tokens.

### Overlong Reward Shaping

A response that reaches the generation limit may be incomplete, even if its reasoning is useful. Automatically labeling every truncated response as an ordinary incorrect response can introduce noisy supervision.

DAPO considers filtering overlong samples and introduces a soft length penalty. Let \(L_{\max}\) be the generation limit and \(L_{\text{cache}}\) the size of a buffer near that limit. The soft penalty is

$$
R_{\text{length}}(T)=
\begin{cases}
0, & T\le L_{\max}-L_{\text{cache}},\\
\frac{L_{\max}-L_{\text{cache}}-T}{L_{\text{cache}}},
& L_{\max}-L_{\text{cache}}<T\le L_{\max},\\
-1, & T>L_{\max}.
\end{cases}
$$

It is added to the task reward before computing advantages. The penalty rises gradually near the limit instead of jumping at the truncation boundary. It changes the reward, so tune its strength and threshold for the task.

{{< eg num="16-2" caption="DAPO training procedure." >}}
1. *Initialization:* policy, group size, asymmetric clip ranges, reward function, and generation-length settings.
2. *For each iteration:*
   - *Rollout:* generate groups of responses; evaluate outcomes and apply the chosen length-handling rule.
   - *Dynamic sampling:* discard groups without learning signal and collect additional groups until the desired batch is available.
   - *Advantages:* compute standardized group-relative rewards.
   - *Optimization:* update the policy using the asymmetric surrogate {{< xref eq="16-3" />}} and token aggregation in {{< xref eq="16-4" />}}.
   - *Synchronize:* refresh the rollout policy.
{{< /eg >}}

## Group Sequence Policy Optimization (GSPO)

[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) (GSPO) changes the granularity of the importance ratio and clipping.

### Sequence-Level Importance Ratio

The exact likelihood ratio for a complete response is

$$
w_i(\theta)
=\frac{\pi_\theta(y^{(i)}\mid x)}
{\pi_{\text{old}}(y^{(i)}\mid x)}
=\prod_{t=1}^{T_i}\rho_{i,t}(\theta).
$$

For long responses, this product can get very large or very small, so the weight is unstable.

GSPO defines a length-normalized ratio

$$
\rho_i^{\text{seq}}(\theta)
=\exp\left(\frac1{T_i}\sum_{t=1}^{T_i}
\ln\rho_{i,t}(\theta)\right)
=w_i(\theta)^{1/T_i}.
$$
{#eq-16-5 num="16-5"}

This is the geometric mean of token ratios. It measures the average change in token log-probability along a sampled response.

### GSPO Objective

Using standardized group-relative advantages, GSPO maximizes

$$
L^{\text{GSPO}}(\theta)
=\mathbb{E}\left[
\frac1G\sum_{i=1}^{G}
\ell(\rho_i^{\text{seq}}(\theta),\hat{A}_i)
\right].
$$
{#eq-16-6 num="16-6"}

Both the reward and the clipping now act on the whole response.

{{< eg num="16-3" caption="Token-level versus sequence-level clipping." >}}
Suppose a response with positive advantage has token ratios \((1.4,0.8,1.1)\). With an illustrative clipping threshold of \(0.2\), GRPO clips the contribution of the first token.

The GSPO ratio is

$$
\rho_i^{\text{seq}}=(1.4\cdot0.8\cdot1.1)^{1/3}\approx1.072.
$$

The sequence ratio lies within the clipping interval, so all three tokens participate in the sequence-level gradient. In practice, GSPO commonly uses much narrower clipping intervals than token-level GRPO.
{{< /eg >}}

When unclipped,

$$
\nabla_\theta\rho_i^{\text{seq}}
=\frac{\rho_i^{\text{seq}}}{T_i}
\sum_{t=1}^{T_i}\nabla_\theta\ln\pi_\theta(y_t^{(i)}\mid s_{i,t}).
$$

Consequently, at \(\theta=\theta_{\text{old}}\), the reward-driven gradient of GSPO equals that of original GRPO for the same samples and advantages. The algorithms differ as the current policy moves away from the rollout policy.

> [!NOTE] Importance sampling
> The ratio in {{< xref eq="16-5" />}} is not the exact trajectory importance weight. The length normalization makes GSPO a practical surrogate, not an unbiased off-policy estimator. It also keeps response-length weighting in the local gradient.

## Comparison

| Method | Advantage | Aggregation | Clipping |
|---|---|---|---|
| GRPO | Standardized reward | Per-response token average | Token |
| Dr. GRPO | Centered reward | Fixed token normalizer | Token |
| DAPO | Standardized reward | Global token average | Asymmetric token |
| GSPO | Standardized reward | Sequence average | Sequence |

These methods change different parts of the objective, so they can be combined. But each combination is a new objective and needs testing.
