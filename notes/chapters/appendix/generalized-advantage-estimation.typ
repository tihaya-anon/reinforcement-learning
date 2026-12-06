#import "../../common/prelude.typ": *

== Exponential Weights of $n$-Step Advantages <app:gae-weights>

For $0 <= lambda < 1$, substitute the definition of the $n$-step advantage into the right-hand side of the weighted-average identity:
$
  (1 - lambda) sum_(n=1)^infinity lambda^(n-1) hat(A)_t^((n))
  & = (1 - lambda) sum_(n=1)^infinity lambda^(n-1) sum_(k=0)^(n-1) gamma^k delta_(t+k) \
  & = (1 - lambda) sum_(k=0)^infinity gamma^k delta_(t+k) sum_(n=k+1)^infinity lambda^(n-1) \
  & = (1 - lambda) sum_(k=0)^infinity gamma^k delta_(t+k) (lambda^k) / (1 - lambda) \
  & = sum_(k=0)^infinity (gamma lambda)^k delta_(t+k).
$
The interchange of the two sums is justified by absolute convergence when $lambda < 1$ and the TD errors are bounded. The case $lambda = 1$ follows by taking the limit, or directly from the finite episodic sum.

The weights satisfy
$
  sum_(n=1)^infinity (1 - lambda) lambda^(n-1) = 1,
$
so the weighted-average identity indeed expresses GAE as an exponentially weighted average of the $n$-step advantages.

Applying the same identity to the $n$-step returns gives
$
  G_t^lambda - v(s_t)
  & = (1 - lambda) sum_(n=1)^infinity lambda^(n-1) (G_t^((n)) - v(s_t)) \
  & = (1 - lambda) sum_(n=1)^infinity lambda^(n-1) hat(A)_t^((n)) \
  & = hat(A)_t^("GAE"(gamma, lambda)),
$
which is the claimed relation between GAE and the $lambda$-return.

== Unbiasedness with an Exact Critic <app:gae-unbiased>

Assume that the critic is exact, $v = v_pi$. For the current state–action pair,
$
  EE[delta_t given S_t = s, A_t = a]
  & = EE[R_(t+1) + gamma v_pi(S_(t+1)) - v_pi(s) given S_t = s, A_t = a] \
  & = actionValue(s, a) - stateValue(s) \
  & = A_pi (s, a).
$
For a future index $k >= 1$,
$
  EE[delta_(t+k) given S_t = s, A_t = a]
  & = EE[EE[delta_(t+k) given S_(t+k), A_(t+k)] given S_t = s, A_t = a] \
  & = EE[A_pi (S_(t+k), A_(t+k)) given S_t = s, A_t = a].
$
Conditioning further on $S_(t+k)$ and averaging over $A_(t+k) tilde.op pi$,
$
  EE[A_pi (S_(t+k), A_(t+k)) given S_(t+k)]
  = sum_(a') pi(a' given S_(t+k)) [actionValue(S_(t+k), a') - stateValue(S_(t+k))]
  = stateValue(S_(t+k)) - stateValue(S_(t+k))
  = 0.
$
Therefore
$
  EE[delta_(t+k) given S_t = s, A_t = a] = 0, quad k >= 1.
$
Taking the expectation of the GAE definition,
$
  EE[hat(A)_t^("GAE"(gamma, lambda)) given S_t = s, A_t = a]
  & = EE[delta_t given S_t = s, A_t = a]
    + sum_(k=1)^infinity (gamma lambda)^k EE[delta_(t+k) given S_t = s, A_t = a] \
  & = A_pi (s, a) + 0 \
  & = A_pi (s, a).
$
Thus, with an exact critic, GAE is unbiased for every $lambda in [0, 1]$. The parameter $lambda$ affects only the variance of the estimator.
