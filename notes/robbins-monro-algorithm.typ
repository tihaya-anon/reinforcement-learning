#import "config.typ": conf
#import "colors.typ": key, muted, warm
#import "shortcuts.typ": given, remark

#show: conf

= Robbins–Monro Algorithm

== Problem Statement

We want to find a root of the equation
$
  g(w) = 0,
$
where $w in RR$ is the unknown and $g: RR -> RR$ is a function. In many applications $g$ is not available exactly: we can only observe noisy evaluations of it.

== Algorithm

The Robbins–Monro (RM) algorithm solves this problem iteratively:
$
  key(w_(k+1)) = key(w_k) - warm(alpha_k) warm(tilde(g)(w_k, eta_k)), quad k = 1,2,dots
$
where
- $key(w_k)$ is the $k$-th estimate of the root;
- $warm(tilde(g)(w_k, eta_k)) = g(w_k) + warm(eta_k)$ is a noisy observation of $g(w_k)$;
- $warm(alpha_k) > 0$ is the step size (learning rate).

The noise term $warm(eta_k)$ is what distinguishes RM from ordinary root finding. For example, if $g(w) = EE[X] - w$ for some random variable $X$, each iteration observes a sample of $X$ instead of the expectation.

== Convergence Properties

Suppose the following conditions hold:
+ $0 < c_1 <= nabla_w g(w) <= c_2$ for all $w$;
+ $sum_(k=1)^infinity alpha_k = infinity$ and $sum_(k=1)^infinity alpha_k^2 < infinity$;
+ $EE[eta_k given cal(H)_k] = 0$ and $EE[eta_k^2 given cal(H)_k] < infinity$, where $cal(H)_k = {w_k, w_(k-1), dots}$.

Then $key(w_k)$ converges with probability one (#muted[almost surely]) to the unique root $key(w^*)$ satisfying $g(w^*) = 0$. We now examine the three conditions in turn.

=== Monotonicity and bounded slope

The first condition,
$
  0 < c_1 <= nabla_w g(w) <= c_2 quad "for all" w,
$
means that $g$ is #key("strictly increasing") and that its slope is bounded both above and below. Hence $g(w) = 0$ has at most one root, and the sign of $g(w)$ always points toward it.

=== Step-size conditions

The second condition,
$
  sum_(k=1)^infinity alpha_k = infinity,
  quad
  sum_(k=1)^infinity alpha_k^2 < infinity,
$
is the standard Robbins–Monro step-size condition. It requires the step sizes to go to zero, but not so fast that the algorithm stops moving.

==== $sum_(k=1)^infinity alpha_k^2 < infinity$

Since $sum_(k=1)^infinity alpha_k^2 < infinity$, we must have $warm(alpha_k) -> 0$ as $k -> infinity$. From
$
  w_(k+1) - w_k = - warm(alpha_k) warm(tilde(g)(w_k, eta_k)),
$
it follows that $key(w_(k+1) - w_k) -> 0$: the iterates eventually make vanishingly small moves.

==== $sum_(k=1)^infinity alpha_k = infinity$

The condition $sum_(k=1)^infinity alpha_k = infinity$ prevents the step sizes from decaying too quickly. Summing the updates gives
$
  w_2 & = w_1 - warm(a_1) warm(tilde(g)(w_1, eta_1)), \
  w_3 & = w_2 - warm(a_2) warm(tilde(g)(w_2, eta_2)), \
      & dots.v \
  w_(k+1) & = w_k - warm(alpha_k) warm(tilde(g)(w_k, eta_k)), \
      & dots.v \
  arrow.double quad w_1 - w_(infinity) & = sum_(k=1)^infinity warm(alpha_k) warm(tilde(g)(w_k, eta_k)).
$
If $sum_(k=1)^infinity alpha_k < infinity$, the right-hand side may remain bounded, so RM may stop short of $w^*$ when the initial guess $w_1$ is far away. Divergence of the step-size sum ensures that the total movement can be arbitrarily large.

=== Zero-mean, finite-variance noise

The third condition,
$
  EE[eta_k given cal(H)_k] = 0,
  quad
  EE[eta_k^2 given cal(H)_k] < infinity,
$
says that the noise is unbiased and has finite conditional variance. Unbiasedness prevents the noise from systematically pushing the iterates away from the root, while finite variance keeps the stochastic fluctuations controllable.

#remark("A common choice of step size")[
  The choice $warm(alpha_k) = 1\/k$ satisfies both Robbins–Monro conditions, since $sum 1\/k = infinity$ and $sum 1\/k^2 < infinity$. Constant step sizes violate $sum alpha_k^2 < infinity$, but they remain useful when the root moves over time and the algorithm must track it rather than converge exactly.
]
