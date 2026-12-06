#import "../common/prelude.typ": *

#show: conf

= Generalized Advantage Estimation

In Actor-Critic, we use the #key("advantage function")
$
  A_pi (s, a) = actionValue(s, a) - stateValue(s)
$
as the weight of the policy-gradient update. We write $A_pi (s, a)$ for the true advantage under policy $pi$, and $hat(A)_t$ for an estimate of the advantage at time $t$; a superscript identifies the estimator. We estimate the advantage with the TD(0) error
$
  delta_t = r_(t+1) + gamma v(s_(t+1)) - v(s_t).
$
The one-step estimate has low variance, but it relies heavily on the current value estimate $v$. At the other extreme, the Monte Carlo estimate uses the full sampled return and therefore relies much less on $v$, at the cost of much higher variance. Generalized advantage estimation (GAE) introduces a parameter $lambda in [0, 1]$ that interpolates between these two extremes.

== From One-Step to $n$-Step Advantages

For a current value estimate $v$, define the TD error
$
  key(delta_t) = r_(t+1) + gamma v(s_(t+1)) - v(s_t).
$ <eq:gae-delta>
The one-step TD advantage is simply
$
  hat(A)_t^((1)) = delta_t.
$ <eq:gae-one-step>
Expanding the definition once gives the two-step advantage:
$
  hat(A)_t^((2))
  & = r_(t+1) + gamma r_(t+2) + gamma^2 v(s_(t+2)) - v(s_t) \
  & = delta_t + gamma delta_(t+1).
$ <eq:gae-two-step>
Repeating this expansion yields the $n$-step advantage
$
  hat(A)_t^((n))
  & = sum_(k=0)^(n-1) gamma^k delta_(t+k) \
  & = sum_(k=0)^(n-1) gamma^k r_(t+k+1) + gamma^n v(s_(t+n)) - v(s_t).
$ <eq:gae-n-step>
Thus every $n$ gives a different estimate of the same advantage, with a different amount of sampling and bootstrapping. In an episodic task of length $T$ with $v(s_T) = 0$, choosing $n = T-t$ removes the bootstrap term and gives the Monte Carlo advantage
$
  hat(A)_t^((T-t)) = G_t - v(s_t),
  quad
  G_t = sum_(k=0)^(T-t-1) gamma^k r_(t+k+1).
$ <eq:gae-mc>

== Generalized Advantage Estimation

Instead of committing to a single horizon $n$, GAE averages all $n$-step advantages with geometrically decaying weights. Its definition is
$
  key(hat(A)_t^("GAE"(gamma, lambda)))
  = sum_(k=0)^infinity (gamma lambda)^k delta_(t+k),
  quad lambda in [0, 1].
$ <eq:gae-def>
For $lambda < 1$ the sum converges whenever the TD errors are bounded; at $lambda = 1$ it is finite for episodic tasks because the episode terminates. In an episode ending at time $T$, we take $delta_t = 0$ for $t >= T$, or equivalently truncate the sums at $T - 1$.

=== Exponential Weighting of $n$-Step Advantages

The definition @eq:gae-def is equivalent to
$
  hat(A)_t^("GAE"(gamma, lambda))
  = (1 - lambda) sum_(n=1)^infinity lambda^(n-1) hat(A)_t^((n)).
$ <eq:gae-weights>
The weights
$
  w_n = (1 - lambda) lambda^(n-1)
$
are nonnegative and sum to one. Hence GAE is an exponentially weighted average of the $n$-step advantages. A small $lambda$ places most of the weight on short horizons, while a large $lambda$ places more weight on long horizons. The equivalence is proved in Appendix @app:gae-weights.

The two endpoints recover the familiar estimators:
$
  hat(A)_t^("GAE"(gamma, 0)) = delta_t
  quad "and" quad
  hat(A)_t^("GAE"(gamma, 1)) = G_t - v(s_t).
$ <eq:gae-special>
The first is the TD(0) advantage used by A2C; the second is the Monte Carlo advantage. Intermediate values of $lambda$ interpolate between them.

#remark([The case $lambda = 0$])[
  The factor $1 - lambda$ normalizes the weights; it is not an extra factor that makes the whole expression vanish. At $lambda = 0$, the weights have the limiting values
  $
    w_1 = lim_(lambda arrow.r.long 0) (1 - lambda) = 1,
    quad
    w_n = lim_(lambda arrow.r.long 0) (1 - lambda) lambda^(n-1) = 0 quad (n >= 2).
  $
  Hence only the $n = 1$ term survives, and
  $
    hat(A)_t^("GAE"(gamma, 0)) = hat(A)_t^((1)) = delta_t.
  $
  The advantage is therefore the one-step TD advantage, not zero. This is exactly the advantage estimate used by A2C.
]

=== Recursive Computation

The definition @eq:gae-def also gives a backward recursion. Separating the $k=0$ term,
$
  hat(A)_t^("GAE"(gamma, lambda))
  & = delta_t + sum_(k=1)^infinity (gamma lambda)^k delta_(t+k) \
  & = delta_t + gamma lambda hat(A)_(t+1)^("GAE"(gamma, lambda)).
$ <eq:gae-recursion>
With the convention $hat(A)_T^("GAE") = 0$ at a terminal time $T$, all GAE advantages can therefore be computed in one backward pass.

#procedure(title: "Computing GAE for an Episode")[
  + Collect a trajectory $s_0, a_0, r_1, dots, s_(T-1), a_(T-1), r_T$, and compute the value estimates $v(s_0), dots, v(s_(T-1))$; set $v(s_T) = 0$.
  + Set $hat(A)_T^("GAE") arrow.l 0$.
  + For $t = T-1, T-2, dots, 0$:
    - Compute the TD error
      $
        delta_t = r_(t+1) + gamma v(s_(t+1)) - v(s_t).
      $
    - Compute the GAE advantage
      $
        hat(A)_t^("GAE") arrow.l delta_t + gamma lambda hat(A)_(t+1)^("GAE").
      $
]

== Bias-Variance Trade-off

When the value estimate is exact, $v = v_pi$, every TD error is centered on the advantage:
$
  EE[delta_t given S_t = s, A_t = a] = actionValue(s, a) - stateValue(s) = A_pi (s, a).
$
Moreover, for $k >= 1$ the future TD errors have conditional mean zero:
$
  EE[delta_(t+k) given S_t = s, A_t = a] = 0.
$
Hence
$
  EE[hat(A)_t^("GAE"(gamma, lambda)) given S_t = s, A_t = a] = A_pi (s, a)
$
for every $lambda in [0, 1]$. With an exact critic, all choices of $lambda$ are therefore unbiased; they differ only in variance. See Appendix @app:gae-unbiased for the derivation.

With an imperfect critic, the bootstrapped terms are biased, and $lambda$ controls how strongly the estimate relies on them:

- A small $lambda$ puts most of the weight on the one-step TD error. It has low variance, but it is sensitive to errors in $v$.
- A large $lambda$ puts more weight on sampled rewards and less on bootstrapping. It has higher variance, but it is less sensitive to errors in $v$.
- At $lambda = 1$, the advantage is $G_t - v(s_t)$. In the policy-gradient estimate, $G_t$ is an unbiased estimate of $actionValue(S_t, A_t)$, while $v(s_t)$ enters only as a state-dependent baseline. Thus the policy gradient remains unbiased even if the critic is imperfect, at the cost of the largest variance.

In this sense, GAE separates the horizon of the objective from the amount of bootstrapping used to estimate the advantage. The discount factor $gamma$ defines the objective; $lambda$ only controls the bias-variance trade-off of the advantage estimate.

== Relation to the $lambda$-Return

The construction above is the advantage form of the $lambda$-return. Define the $n$-step return
$
  G_t^((n))
  = sum_(k=0)^(n-1) gamma^k r_(t+k+1) + gamma^n v(s_(t+n)).
$ <eq:gae-n-step-return>
Then $hat(A)_t^((n)) = G_t^((n)) - v(s_t)$, and the $lambda$-return is
$
  G_t^lambda
  = (1 - lambda) sum_(n=1)^infinity lambda^(n-1) G_t^((n)).
$ <eq:gae-lambda-return>
Subtracting $v(s_t)$ from both sides and using @eq:gae-weights gives
$
  key(hat(A)_t^("GAE"(gamma, lambda))) = G_t^lambda - v(s_t).
$ <eq:gae-lambda-relation>
Thus GAE is the forward-view $lambda$-return expressed as an advantage, while the recursion @eq:gae-recursion is its backward-view implementation.

== GAE in Actor-Critic

GAE is used in actor-critic methods by replacing the TD error in the actor update with the GAE advantage:
$
  theta_(t+1)
  = theta_t + alpha_theta hat(A)_t^("GAE"(gamma, lambda))
    gradientTheta ln pi_(theta_t)(a_t given s_t).
$ <eq:gae-actor>
The critic is still learned as before, for example by following the TD error:
$
  w_(t+1)
  = w_t + alpha_w delta_t gradient_w v_(w_t)(s_t).
$ <eq:gae-critic>
The choice $lambda = 0$ recovers A2C exactly, since then $hat(A)_t^("GAE") = delta_t$. Larger values of $lambda$ move the method toward Monte Carlo policy gradients. In practice, $lambda$ is often chosen close to $1$ (for example, $lambda = 0.95$) to reduce the bias of an imperfect critic while keeping the variance manageable.

#context if chapter-appendix-enabled.get() {
  chapter-appendix(include "appendix/generalized-advantage-estimation.typ")
}
