#import "../common/prelude.typ": *
#import "../common/colors.typ": palette
#import "@preview/cetz:0.4.2": canvas

#show: conf

= Proximal Policy Optimization

Policy-gradient methods update the policy parameters by
$
  theta_(t+1) = theta_t + alpha gradientTheta J(theta_t),
$
where the step size $alpha$ controls the change in the parameters. However, a small parameter change does not necessarily imply a small change in the policy distribution:
$
  norm(theta_(t+1) - theta_t) "small"
  arrow.not.r
  D_"KL" (pi_(theta_t)(dot given s) || pi_(theta_(t+1))(dot given s)) "small".
$
A small step in parameter space can therefore produce a large change in action probabilities. Proximal policy optimization (PPO) addresses this by controlling the change in the policy itself, rather than only the change in its parameters.

== Performance Difference Lemma

Let $rho_0$ be the distribution of the initial state and define the objective
$
  J(pi) = EE_(S_0 tilde.op rho_0) [stateValue(S_0)].
$
For a policy $pi'$, define its discounted state-visitation distribution
$
  d_(pi')(s)
  = (1 - gamma) sum_(t=0)^infinity gamma^t "Pr"(S_t = s given pi'),
$ <eq:ppo-visitation>
which is a probability distribution over states. Recall the advantage function
$
  A_pi (s, a) = actionValue(s, a) - stateValue(s).
$
The following identity is the performance difference lemma:
$
  key(J(pi') - J(pi))
  = 1 / (1 - gamma)
    EE_(S tilde.op d_(pi'), A tilde.op pi'(dot given S)) [A_pi (S, A)].
$ <eq:ppo-pdl>
It expresses the improvement of $pi'$ over $pi$ directly, without differentiating $J$.

*Proof.* Sample a trajectory $tau = (S_0, A_0, R_1, S_1, A_1, R_2, dots)$ from $pi'$. By the definition of the advantage and the Bellman equation,
$
  EE_(tau tilde.op pi') [sum_(t=0)^infinity gamma^t A_pi (S_t, A_t)]
  & = EE_(tau tilde.op pi') [sum_(t=0)^infinity gamma^t (R_(t+1) + gamma stateValue(S_(t+1)) - stateValue(S_t))] \
  & = J(pi') + EE_(tau tilde.op pi') [sum_(t=0)^infinity gamma^(t+1) stateValue(S_(t+1)) - sum_(t=0)^infinity gamma^t stateValue(S_t)] \
  & = J(pi') - EE_(S_0 tilde.op rho_0) [stateValue(S_0)] \
  & = J(pi') - J(pi).
$ <eq:ppo-pdl-proof>
The telescoping sum leaves only $-stateValue(S_0)$ because $gamma < 1$ and the values are bounded.

On the other hand, conditioning on the state at each time gives
$
  EE_(tau tilde.op pi') [sum_(t=0)^infinity gamma^t A_pi (S_t, A_t)]
  & = sum_(t=0)^infinity gamma^t EE[A_pi (S_t, A_t)] \
  & = sum_(t=0)^infinity gamma^t sum_(s in cal(S)) "Pr"(S_t = s given pi') sum_(a in cal(A)) pi'(a given s) A_pi (s, a) \
  & = 1 / (1 - gamma) sum_(s in cal(S)) d_(pi')(s) sum_(a in cal(A)) pi'(a given s) A_pi (s, a) \
  & = 1 / (1 - gamma) EE_(S tilde.op d_(pi'), A tilde.op pi'(dot given S)) [A_pi (S, A)].
$ <eq:ppo-pdl-states>
Combining @eq:ppo-pdl-proof and @eq:ppo-pdl-states proves the lemma. QED

== TRPO Surrogate Objective

The lemma still contains an expectation under $d_(pi')$ and $pi'$, which are the quantities we want to optimize. Importance sampling rewrites it as an expectation under the old policy $pi$:
$
  J(pi') - J(pi)
  = 1 / (1 - gamma)
    EE_(S tilde.op d_pi, A tilde.op pi)
    [ (d_(pi')(S)) / (d_pi (S)) (pi'(A given S)) / (pi(A given S)) A_pi (S, A) ].
$ <eq:ppo-exact-is>
The action ratio $pi'(A given S) / pi(A given S)$ is easy to compute from the two policy networks. The state ratio $d_(pi')(S) / d_pi (S)$ is difficult, since it depends on the entire state-visitation distribution of the new policy.

TRPO therefore makes the approximation
$
  d_(pi')(S) approx d_pi (S),
$
which is reasonable when $pi'$ is close to $pi$. This gives
$
  J(pi') - J(pi)
  approx 1 / (1 - gamma)
    EE_(S tilde.op d_pi, A tilde.op pi)
    [ (pi'(A given S)) / (pi(A given S)) A_pi (S, A) ].
$ <eq:ppo-surrogate-approx>
Based on this approximation, define the surrogate objective
$
  L_pi (pi')
  = J(pi) + 1 / (1 - gamma)
    EE_(S tilde.op d_pi, A tilde.op pi)
    [ (pi'(A given S)) / (pi(A given S)) A_pi (S, A) ].
$ <eq:ppo-surrogate>
Since $J(pi)$ and $gamma$ are constants, maximizing $L_pi (pi')$ is equivalent to maximizing the expected importance-weighted advantage.

In practice, the data are collected by an old policy $pi_"old"$, and the new policy is $pi_theta$. With the ratio
$
  rho_theta (S, A) = (pi_theta (A given S)) / (pi_"old" (A given S)),
$
the surrogate objective becomes
$
  L(theta)
  = EE_(S, A tilde.op pi_"old") [rho_theta (S, A) A_(pi_"old") (S, A)].
$ <eq:ppo-surrogate-theta>
The approximation is valid only while $pi_theta$ stays close to $pi_"old"$. TRPO enforces this with a trust-region constraint on the average KL divergence:
$
  max_theta & EE_(S, A tilde.op pi_"old") [rho_theta (S, A) A_(pi_"old") (S, A)] \
  "s.t." & EE_(S tilde.op d_(pi_"old")) [D_"KL" (pi_"old" (dot given S) || pi_theta (dot given S))] <= delta.
$ <eq:ppo-trpo>
TRPO solves this constrained problem using a second-order approximation of the constraint. Although effective, this makes each update more complicated than ordinary gradient ascent.

== PPO

PPO keeps the trust-region idea of TRPO but avoids solving a constrained optimization problem. It offers two main approximations of the trust region:

+ PPO-Penalty: add a KL penalty to the objective.
+ PPO-Clip: clip the importance ratio in the objective.

PPO remains an on-policy method, but it collects a batch with $pi_"old"$ and reuses it for several epochs. The ratio $rho_theta$ corrects for the policy change, while the penalty or clipping keeps this reuse within a trust region.

=== PPO-Penalty

PPO-Penalty turns the constraint in @eq:ppo-trpo into a soft penalty:
$
  L^"PEN" (theta)
  = EE_(S, A tilde.op pi_"old") [rho_theta (S, A) A_(pi_"old") (S, A)]
    - beta EE_(S tilde.op d_(pi_"old")) [D_"KL" (pi_"old" (dot given S) || pi_theta (dot given S))].
$ <eq:ppo-penalty>
The coefficient $beta$ controls the strength of the penalty. It can be adapted during training:

- If the observed KL divergence is too large, increase $beta$.
- If the observed KL divergence is too small, decrease $beta$.

This keeps the effective policy change near a target level without explicitly solving a constrained problem. The main difficulty is that $beta$ must be tuned, and its appropriate value can change during training.

=== PPO-Clip

PPO-Clip avoids both the constraint and the KL penalty by clipping the importance ratio. Its objective is
$
  L^"CLIP" (theta)
  = EE_(S, A tilde.op pi_"old")
    [ min(rho_theta (S, A) hat(A), "clip"(rho_theta (S, A), 1 - epsilon, 1 + epsilon) hat(A)) ],
$ <eq:ppo-clip>
where $hat(A) = A_(pi_"old") (S, A)$ is treated as a constant with respect to $theta$. The function $"clip"(x, a, b)$ returns $a$ for $x < a$, $b$ for $x > b$, and $x$ otherwise.

For a single sample, the expression inside the expectation is
$
  min(rho_theta hat(A), "clip"(rho_theta, 1 - epsilon, 1 + epsilon) hat(A))
  = cases(
    max(rho_theta, 1 - epsilon) hat(A)\, quad & hat(A) < 0,
    min(rho_theta, 1 + epsilon) hat(A)\, quad & hat(A) >= 0.
  )
$ <eq:ppo-clip-cases>

#let ppo-clip-fill(rho, color) = {
  import "@preview/cetz:0.4.2": draw
  import draw: *
  let eps = 0.2
  let a-max = 0.9
  let lo = 1 - eps
  let hi = 1 + eps
  let left = calc.max(rho, lo)
  let right = calc.min(rho, hi)
  if rho < lo {
    line(
      (-a-max, -rho * a-max),
      (-a-max, -left * a-max),
      (0, 0),
      close: true,
      fill: color.transparentize(85%),
      stroke: none,
    )
  }
  if rho > hi {
    line(
      (0, 0),
      (a-max, right * a-max),
      (a-max, rho * a-max),
      close: true,
      fill: color.transparentize(85%),
      stroke: none,
    )
  }
}

#let ppo-clip-curve(rho, color) = {
  import "@preview/cetz:0.4.2": draw
  import draw: *
  let eps = 0.2
  let a-max = 0.9
  let lo = 1 - eps
  let hi = 1 + eps
  let left = calc.max(rho, lo)
  let right = calc.min(rho, hi)
  line(
    (-a-max, -rho * a-max),
    (a-max, rho * a-max),
    stroke: (paint: color, thickness: 0.6pt, dash: (3pt, 2pt)),
  )
  line(
    (-a-max, -left * a-max),
    (0, 0),
    (a-max, right * a-max),
    stroke: (paint: color, thickness: 1.8pt),
  )
}

#figure(
  caption: [
    Clipped objective vs advantage $A$. Solid: clipped; dashed: unclipped $rho_theta A$;
    shaded: amount removed by clipping.
  ],
  grid(
    columns: (auto, auto),
    column-gutter: 1.5em,
    align: horizon,
    canvas(length: 1.3cm, {
      import "@preview/cetz:0.4.2": draw
      import draw: *
      set-style(stroke: (paint: palette.muted, thickness: 0.7pt))
      line((-1.0, 0), (1.0, 0), mark: (end: "stealth"))
      line((0, -1.7), (0, 1.7), mark: (end: "stealth"))
      ppo-clip-fill(0.2, palette.key)
      ppo-clip-fill(1.8, palette.warm)
      ppo-clip-curve(0.2, palette.key)
      ppo-clip-curve(1.8, palette.warm)
      content((0.92, -0.2), $A$)
      content((-0.3, 1.35), $g(A)$)
    }),
    [
      #grid(
        columns: (auto, auto),
        column-gutter: 0.5em,
        row-gutter: 0.45em,
        align: horizon,
        box(width: 1.2em, height: 1.4pt, fill: palette.key), [$rho_theta = 0.2$],
        box(width: 1.2em, height: 1.4pt, fill: palette.warm), [$rho_theta = 1.8$],
      )
    ],
  )
) <fig:ppo-clip>

Thus:

- If $hat(A) > 0$, increasing the ratio $rho_theta$ increases the objective, but only up to $rho_theta = 1 + epsilon$. Beyond that point the objective is flat, so there is no further incentive to increase the action probability.
- If $hat(A) < 0$, decreasing the ratio $rho_theta$ increases the objective, but only down to $rho_theta = 1 - epsilon$. Below that point the objective is flat, so there is no further incentive to decrease the action probability.
- When $rho_theta$ lies inside $[1 - epsilon, 1 + epsilon]$, the objective is the usual importance-weighted surrogate $rho_theta hat(A)$.

The clip range is usually small, for example $epsilon = 0.2$. The clipped regions keep each update within a trust region while retaining simple first-order optimization, which is why PPO-Clip is the variant most often used in practice.

=== PPO-Clip Algorithm

#procedure(title: "PPO-Clip (Actor-Critic)")[
  + *Initialization:* policy $pi_theta (a given s)$ with parameter $theta$; state-value function $v_w (s)$ with parameter $w$; discount factor $gamma in (0, 1)$; GAE parameter $lambda$; clip range $epsilon$; learning rates $alpha_theta, alpha_w > 0$; number of epochs $K$.
  + *For each iteration:*
    - *Rollout:* run the old policy $pi_(theta_"old")$ to collect trajectories. Store the states $s_t$, actions $a_t$, rewards $r_(t+1)$, and old log-probabilities $ln pi_(theta_"old") (a_t given s_t)$.
    - *Targets:* compute the returns $R_t$ and the advantages $hat(A)_t$, for example with GAE.
    - *Optimization:* for $K$ epochs, iterate over minibatches of the collected data:
      - Compute the ratio
        $
          rho_t (theta) = (pi_theta (a_t given s_t)) / (pi_(theta_"old") (a_t given s_t)).
        $
      - *Actor update:* update $theta$ in the direction of the gradient of $L^"CLIP" (theta)$.
      - *Critic update:* update $w$ to reduce the squared error
        $
          1 / N sum_t (v_w (s_t) - R_t)^2.
        $
    - *Synchronize:* set $theta_"old" arrow.l theta$.
]