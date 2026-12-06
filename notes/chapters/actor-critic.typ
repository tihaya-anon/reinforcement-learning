#import "../common/prelude.typ": *

#show: conf

= Actor-Critic

In policy-gradient methods, REINFORCE estimates the action value $q_pi$ from Monte Carlo returns. TD learning, introduced after the Monte Carlo chapter, estimates values incrementally from bootstrapped targets. Replacing the Monte Carlo estimate in REINFORCE with a TD estimate gives the simplest actor-critic method, #key("Q Actor-Critic") (QAC). The policy is the #key("actor"), while the estimated value function is the #warm("critic").

== Q Actor-Critic

Let $pi_theta (a given s)$ be the policy and $q_w (s, a)$ the action-value estimate. QAC alternates between an actor update, which follows the policy gradient using $q_w (s_t, a_t)$, and a critic update, which fits $q_w$ by TD learning.

#procedure[
  + *Initialization:* policy $pi_theta (a given s)$ with parameter $theta$; action-value function $q_w (s, a)$ with parameter $w$; discount factor $gamma in (0, 1)$; learning rates $alpha_theta, alpha_w > 0$.
  + *For each episode:*
    - At state $s_t$, sample $a_t tilde.op pi_(theta_t)(a given s_t)$, observe $r_(t+1)$ and $s_(t+1)$, and sample $a_(t+1) tilde.op pi_(theta_t)(a given s_(t+1))$.
    - *Actor (policy update):*
      $
        key(theta_(t+1))
        = theta_t + alpha_theta gradientTheta ln pi_(theta_t)(a_t given s_t) q_(w_t)(s_t, a_t).
      $
    - *Critic (policy evaluation):*
      $
        warm(w_(t+1))
        = w_t + alpha_w [r_(t+1) + gamma q_(w_t)(s_(t+1), a_(t+1)) - q_(w_t)(s_t, a_t)] gradient_w q_(w_t)(s_t, a_t).
      $
]

== Advantage Actor-Critic (A2C)

The policy gradient is invariant to adding a state-dependent baseline $b(s)$:
$
  & EE_(S tilde.op eta, A tilde.op pi)[gradientTheta ln pi_theta (A given S) actionValue(S, A)] \
  & = EE_(S tilde.op eta, A tilde.op pi)[gradientTheta ln pi_theta (A given S) (actionValue(S, A) - warm(b(S)))],
$
where $b: cal(S) -> RR$ and $eta$ is a state distribution that is treated as fixed under differentiation. To see this, note that
$
  EE_(S tilde.op eta, A tilde.op pi)[gradientTheta ln pi_theta (A given S) b(S)]
  & = sum_(s in cal(S)) eta(s) sum_(a in cal(A)) pi_theta (a given s) gradientTheta ln pi_theta (a given s) b(s) \
  & = sum_(s in cal(S)) eta(s) b(s) sum_(a in cal(A)) gradientTheta pi_theta (a given s) \
  & = sum_(s in cal(S)) eta(s) b(s) gradientTheta sum_(a in cal(A)) pi_theta (a given s) \
  & = sum_(s in cal(S)) eta(s) b(s) gradientTheta 1 \
  & = 0.
$
Thus a baseline does not change the expected gradient, but it can reduce its variance.

For a random vector $X$, the trace of its variance is
$
  op("tr") var[X] = EE[X^T X] - macron(X)^T macron(X),
  quad macron(X) = EE[X].
$
Since the mean is baseline invariant, we only need to examine $EE[X^T X]$. Here
$
  X = gradientTheta ln pi_theta (A given S) (actionValue(S, A) - b(S)),
$
so
$
  EE[X^T X]
  & = EE[(gradientTheta ln pi_theta)^T (gradientTheta ln pi_theta) (actionValue(S, A) - b(S))^2] \
  & = EE[norm(gradientTheta ln pi_theta)^2 (actionValue(S, A) - b(S))^2].
$
Hence a baseline $b(S)$ close to the action value reduces the variance. Ideally, the baseline should approximate the conditional mean
$
  stateValue(S) = EE_(A tilde.op pi)[actionValue(S, A) given S],
$
which depends only on the state. The resulting quantity
$
  key(A_pi (S, A) = actionValue(S, A) - stateValue(S))
$
is called the #key("advantage function"): it measures how much better action $A$ is than the average action at state $S$.

Using TD(0) to estimate the advantage gives the TD error
$
  warm(delta_t) = r_(t+1) + gamma v_(w_t)(s_(t+1)) - v_(w_t)(s_t)
  approx q_pi (s_t, a_t) - v_pi (s_t).
$ <eq:ac-td-error>
Indeed,
$
  EE[actionValue(S, A) - stateValue(S) given S = s_t, A = a_t]
  = EE[R + gamma stateValue(S') - stateValue(S) given S = s_t, A = a_t].
$
This substitution also reduces the number of networks: we only need $v_w (s)$, rather than separate networks for $q_w (s, a)$ and $v_w (s)$. The A2C procedure is as follows.

#procedure[
  + *Initialization:* policy $pi_theta (a given s)$ with parameter $theta$; state-value function $v_w (s)$ with parameter $w$; discount factor $gamma in (0, 1)$; learning rates $alpha_theta, alpha_w > 0$.
  + *For each episode:*
    - At state $s_t$, sample $a_t tilde.op pi_(theta_t)(a given s_t)$ and observe $r_(t+1)$ and $s_(t+1)$.
    - *Advantage (TD error):*
      $
        warm(delta_t) = r_(t+1) + gamma v_(w_t)(s_(t+1)) - v_(w_t)(s_t).
      $
    - *Actor (policy update):*
      $
        key(theta_(t+1))
        = theta_t + alpha_theta warm(delta_t) gradientTheta ln pi_(theta_t)(a_t given s_t).
      $
    - *Critic (policy evaluation):*
      $
        warm(w_(t+1))
        = w_t + alpha_w warm(delta_t) gradient_w v_(w_t)(s_t).
      $
]

== Off-Policy Actor-Critic

The policy gradient is on-policy because its expectation is taken with $A tilde.op pi_theta$. Importance sampling allows samples from a behavior policy $beta$ to be used to estimate an expectation under a target policy $pi$.

=== Importance Sampling

Suppose ${x_i}$ are sampled from $p_a$, but we want to estimate $EE_(X tilde.op p_b)[X]$. Since
$
  key(EE_(X tilde.op p_b)[X])
  = sum_x p_b (x) x
  = sum_x p_a (x) warm((p_b (x)) / (p_a (x))) x
  = key(EE_(X tilde.op p_a)[f(X)]),
$
where
$
  f(x) = x (p_b (x)) / (p_a (x)),
$
we can estimate the target expectation by averaging $f(x_i)$ over samples from $p_a$:
$
  macron(f) = 1/n sum_(i=1)^n f(x_i),
  quad x_i tilde.op p_a,
$
and $macron(f) arrow EE_(X tilde.op p_a)[f(X)]$ as $n arrow infinity$. This is called #key("importance sampling"), and $p_b (x) / p_a (x)$ is called the #key("importance weight"). The construction requires $p_a (x) > 0$ whenever $p_b (x) > 0$.

=== Algorithm

Applying importance sampling to the policy gradient gives
$
  gradientTheta J(theta)
  & = EE_(S tilde.op eta, A tilde.op pi)[gradientTheta ln pi_theta (A given S) actionValue(S, A)] \
  & = EE_(S tilde.op eta, A tilde.op beta)[warm((pi_theta (A given S)) / (beta (A given S))) gradientTheta ln pi_theta (A given S) actionValue(S, A)],
$
where $pi$ is the target policy and $beta$ is the behavior policy. The identity holds provided $beta(a given s) > 0$ whenever $pi_theta (a given s) > 0$. The corresponding off-policy actor-critic algorithm is:

#procedure[
  + *Initialization:* behavior policy $beta (a given s)$; target policy $pi_theta (a given s)$ with parameter $theta$; state-value function $v_w (s)$ with parameter $w$; discount factor $gamma in (0, 1)$; learning rates $alpha_theta, alpha_w > 0$.
  + *For each episode:*
    - At state $s_t$, sample $a_t tilde.op beta (a given s_t)$ and observe $r_(t+1)$ and $s_(t+1)$.
    - *Advantage (TD error):*
      $
        warm(delta_t) = r_(t+1) + gamma v_(w_t)(s_(t+1)) - v_(w_t)(s_t).
      $
    - *Actor (policy update):*
      $
        key(theta_(t+1))
        = theta_t + alpha_theta warm((pi_(theta_t)(a_t given s_t)) / (beta(a_t given s_t))) warm(delta_t) gradientTheta ln pi_(theta_t)(a_t given s_t).
      $
    - *Critic (policy evaluation):*
      $
        warm(w_(t+1))
        = w_t + alpha_w warm((pi_(theta_t)(a_t given s_t)) / (beta(a_t given s_t))) warm(delta_t) gradient_w v_(w_t)(s_t).
      $
]
