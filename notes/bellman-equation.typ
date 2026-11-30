#import "config.typ": conf
#import "colors.typ": key, muted, warm
#import "shortcuts.typ": actionValue, given, longArrow, remark, stateValue

#show: conf

= Bellman Equation

== State–Action–Reward Chain

The agent interacts with the environment through a sequence of states, actions, and rewards:

$
  S_t longArrow(A_t) R_(t+1),
  S_(t+1) longArrow(A_(t+1)) R_(t+2),
  S_(t+2) longArrow(A_(t+2)) R_(t+3),
  dots
$

== Return $G_t$

The return is the discounted sum of future rewards:

$
  G_t & = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + dots \
      & = R_(t+1) + gamma (R_(t+2) + gamma R_(t+3) + dots) \
      & = R_(t+1) + gamma G_(t+1),
$
where $gamma in [0, 1)$ is the discount factor.

== State Value $stateValue(s)$

The state value is the expected return starting from state $s$ under policy $pi$:

$
  key(stateValue(s)) & = EE[G_t given S_t = s] \
                     & = EE[R_(t+1) + gamma G_(t+1) given S_t = s] \
                     & = warm(EE[R_(t+1) given S_t = s]) + gamma warm(EE[G_(t+1) given S_t = s]).
$

The first expectation is
$
  warm(EE[R_(t+1) given S_t = s]) & = sum_a pi(a given s) EE[R_(t+1) given S_t = s, A_t = a] \
                                  & = sum_a pi(a given s) sum_r p(r given s, a) r.
$

The second expectation is
$
  warm(EE[G_(t+1) given S_t = s]) & = sum_(s') EE[G_(t+1) given S_t = s, S_(t+1) = s'] p(s' given s) \
                                  & = sum_(s') EE[G_(t+1) given S_(t+1) = s'] p(s' given s) \
                                  & = sum_(s') stateValue(s') sum_a p(s' given s, a) pi(a given s) \
                                  & = sum_a pi(a given s) sum_(s') p(s' given s, a) stateValue(s').
$

Substituting these back into the decomposition yields
$
  key(stateValue(s))
  & = warm(underbrace(sum_a pi(a given s) sum_r p(r given s, a) r, muted("mean immediate reward")))
  + gamma warm(underbrace(sum_a pi(a given s) sum_(s') p(s' given s, a) stateValue(s'), muted("mean future reward"))) \
  & = warm(sum_a pi(a given s) [sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) key(stateValue(s'))]),
  quad forall s in cal(S).
$

== Matrix–Vector Form

Define the expected immediate reward and the state transition probability by
$
           r_pi (s) & := sum_a pi(a given s) sum_r p(r given s, a) r, \
  p_pi (s' given s) & := sum_a pi(a given s) p(s' given s, a).
$

#block(breakable: false)[
  Then the state value satisfies
  $
    stateValue(s) & = sum_a pi(a given s) sum_r p(r given s, a) r
                    + gamma sum_a pi(a given s) sum_(s') p(s' given s, a) stateValue(s') \
                  & = r_pi (s) + gamma sum_(s') p_pi (s' given s) stateValue(s').
  $
]

#block(breakable: false)[
  In elementwise form,
  $
    stateValue(s_i) = r_pi (s_i) + gamma sum_(s_j) p_pi (s_j given s_i) stateValue(s_j).
  $
]

In matrix–vector form,
$
  v_pi = r_pi + gamma P_pi v_pi,
$
where
- $v_pi = [stateValue(s_1), dots, stateValue(s_n)]^T in RR^n$,
- $r_pi = [r_pi (s_1), dots, r_pi (s_n)]^T in RR^n$,
- $P_pi in RR^(n times n)$ with $[P_pi]_(i j) = p_pi (s_j given s_i)$ is the _state transition matrix_.

== Solving for State Values

Given
$
  v_pi = r_pi + gamma P_pi v_pi,
$
the state value has the closed-form solution
$
  v_pi = (I - gamma P_pi)^(-1) r_pi.
$
To avoid computing a matrix inverse, we can iterate:
$
  v_(k+1) = r_pi + gamma P_pi v_k,
  quad
  lim_(k -> infinity) v_k = (I - gamma P_pi)^(-1) r_pi.
$

== Action Value $actionValue(s, a)$

The state value measures the average return starting from a state. The action value measures the average return starting from a state and taking an action:

- *State value:* the average return obtained by _starting from a state_.
- *Action value:* the average return obtained by _starting from a state_ and _taking an action_.

The action value is defined as
$
  actionValue(s, a) = EE[G_t given S_t = s, A_t = a].
$

By the law of total expectation, the state value decomposes into action values:
$
  underbrace(EE[G_t given S_t = s], stateValue(s))
  = sum_a underbrace(EE[G_t given S_t = s, A_t = a], actionValue(s, a)) pi(a given s).
$
Hence,
$
  key(stateValue(s)) = sum_a pi(a given s) key(actionValue(s, a)).
$ <eq:state-from-action>

Recall that
$
  key(stateValue(s))
  = sum_a pi(a given s) underbrace([sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) stateValue(s')], key(actionValue(s, a))).
$ <eq:state-expanded>

Comparing Equations @eq:state-from-action and @eq:state-expanded, we obtain
$
  key(actionValue(s, a))
  = sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) key(stateValue(s')).
$ <eq:action-from-state>

Equation @eq:state-from-action gives state values from action values; Equation @eq:action-from-state gives the converse.

#remark("Values are description tools")[
  State value and action value summarize the expected return from a state and from a state--action pair, respectively. They are *description tools*, not ends in themselves: they describe how good a situation is, but they do not prescribe what to do. Whenever a new value-like quantity appears, ask what decision it helps make.
]

= Bellman Optimality Equation (BOE)

== BOE

The Bellman optimality equation (BOE) characterizes the optimal state value $v(s)$ and the corresponding optimal action value $q(s, a)$. The optimal action value is
$
  q(s, a) = sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v(s').
$ <eq:optimal-action-value>
Taking the maximum over all policies $pi$, the BOE in elementwise form is
$
  key(v(s)) = max_pi sum_a pi(a given s) warm(q(s, a)), quad s in cal(S).
$ <eq:boe-elementwise>

In matrix–vector form,
$
  key(v) = max_pi (r_pi + gamma P_pi key(v)).
$ <eq:boe-matrix>

Since $sum_a pi(a given s) = 1$, the maximum is attained by a deterministic greedy policy:
$
  key(v(s)) & = max_(a in cal(A)(s)) warm(q(s, a)), \
  pi(a given s) & = cases(
    1 quad a = a^*,
    0 quad a eq.not a^*,
  )
$ <eq:boe-greedy>
where $a^* = arg max_(a in cal(A)(s)) q(s, a)$ and $cal(A)(s)$ is the set of actions available in state $s$.

Equivalently, the BOE is the fixed-point equation
$
  v = f(v),
  quad
  f(v) := max_pi (r_pi + gamma P_pi v).
$ <eq:boe-fixed>

== Properties of the BOE

The key properties of the BOE are that it has a unique solution and that value iteration converges to it. Both follow from the contraction mapping theorem.

=== Fixed Points and Contractions

A point $x^*$ is a *fixed point* of $f$ if $f(x^*) = x^*$. A mapping $f: X -> X$ on a metric space is a *contraction* if there is a constant $gamma in (0, 1)$ such that
$
  norm(f(x_1) - f(x_2)) <= gamma norm(x_1 - x_2), quad forall x_1, x_2 in X.
$

*Contraction Mapping Theorem.* Let $f$ be a contraction on a complete metric space. Then:
- *Existence:* $f$ has a fixed point $x^*$.
- *Uniqueness:* the fixed point is unique.
- *Algorithm:* for any $x_0$, the sequence $x_(k+1) = f(x_k)$ converges to $x^*$, and the convergence is exponentially fast.

The proof is given in the appendix.

=== Uniqueness of the BOE Solution

To apply the theorem to the BOE, it is enough to show that $f$ in Equation @eq:boe-fixed is a contraction on $RR^(abs(cal(S)))$ with the infinity norm. This is proved in the appendix. Consequently, the BOE has a unique solution $v^*$.

=== Value Iteration

The fixed-point iteration for the BOE is *value iteration*. Starting from any $v_0$, iterate
$
  key(v_(k+1)) = f(v_k) = max_pi (r_pi + gamma P_pi v_k).
$ <eq:value-iteration-boe>
Elementwise,
$
  v_(k+1)(s) = max_(a in cal(A)(s)) [sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v_k(s')], quad forall s in cal(S).
$
By the contraction mapping theorem, $v_k -> v^*$ exponentially fast for any initial $v_0$. In practice, one stops when $norm(v_(k+1) - v_k)$ is below a chosen tolerance. The greedy policy in Equation @eq:boe-greedy with respect to $v^*$ is then an optimal policy.

In summary, the BOE has a unique fixed point $v^*$, and value iteration provides a simple iterative method for computing it.

#pagebreak()
#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix

#set text(size: 9pt)
#set par(leading: 0.62em, spacing: 0.75em)

== Proof of the Contraction Mapping Theorem

Let $(x_k)_(k=0)^infinity$ be the sequence generated by $x_(k+1) = f(x_k)$.

*Step 1: The sequence is Cauchy.*
For $k >= 0$,
$
  norm(x_(k+1) - x_k) <= gamma^k norm(x_1 - x_0).
$
For $m > n$,
$
  norm(x_m - x_n)
  & <= sum_(j=n)^(m-1) norm(x_(j+1) - x_j) \
  & <= sum_(j=n)^(m-1) gamma^j norm(x_1 - x_0) \
  & <= gamma^n/(1 - gamma) norm(x_1 - x_0).
$
Hence $(x_k)$ is Cauchy and converges to some $x^*$.

*Step 2: The limit is a fixed point.*
$
  norm(f(x_k) - x_k) = norm(x_(k+1) - x_k) <= gamma^k norm(x_1 - x_0) -> 0.
$
Since a contraction is continuous, $f(x_k) -> f(x^*)$; therefore $f(x^*) = x^*$.

*Step 3: The fixed point is unique.*
If $x'$ is another fixed point, then
$
  norm(x' - x^*) = norm(f(x') - f(x^*)) <= gamma norm(x' - x^*).
$
Since $gamma < 1$, this forces $norm(x' - x^*) = 0$, so $x' = x^*$.

== Proof of the Contraction Property of $f(v)$

For any $v_1, v_2 in RR^(abs(cal(S)))$, let
$
  pi_1^* in arg max_pi (r_pi + gamma P_pi v_1),
  quad
  pi_2^* in arg max_pi (r_pi + gamma P_pi v_2).
$
Then
$
  f(v_1) = r_(pi_1^*) + gamma P_(pi_1^*) v_1 >= r_(pi_2^*) + gamma P_(pi_2^*) v_1,
$
and
$
  f(v_2) = r_(pi_2^*) + gamma P_(pi_2^*) v_2 >= r_(pi_1^*) + gamma P_(pi_1^*) v_2,
$
where the inequalities are elementwise. Therefore,
$
  f(v_1) - f(v_2)
  & <= r_(pi_1^*) + gamma P_(pi_1^*) v_1 - (r_(pi_1^*) + gamma P_(pi_1^*) v_2) \
  & = gamma P_(pi_1^*) (v_1 - v_2),
$
and similarly
$
  f(v_2) - f(v_1) <= gamma P_(pi_2^*) (v_2 - v_1).
$
Hence
$
  gamma P_(pi_2^*) (v_1 - v_2)
  <= f(v_1) - f(v_2)
  <= gamma P_(pi_1^*) (v_1 - v_2).
$
Define
$
  z := max {abs(gamma P_(pi_1^*) (v_1 - v_2)), abs(gamma P_(pi_2^*) (v_1 - v_2))} in RR^(abs(cal(S))).
$
Then $z >= 0$ and
$
  -z <= f(v_1) - f(v_2) <= z,
$
so $abs(f(v_1) - f(v_2)) <= z$ and
$
  norm(f(v_1) - f(v_2))_infinity <= norm(z)_infinity.
$
For the $i$-th component, let $p_i^T$ and $q_i^T$ be the $i$-th rows of $P_(pi_1^*)$ and $P_(pi_2^*)$. Then
$
  z_i = max {gamma abs(p_i^T (v_1 - v_2)), gamma abs(q_i^T (v_1 - v_2))}.
$
Since $p_i$ has nonnegative entries that sum to one,
$
  abs(p_i^T (v_1 - v_2)) <= p_i^T abs(v_1 - v_2) <= norm(v_1 - v_2)_infinity.
$
The same holds for $q_i$, so
$
  z_i <= gamma norm(v_1 - v_2)_infinity,
  quad "hence"
  quad
  norm(z)_infinity <= gamma norm(v_1 - v_2)_infinity.
$
Combining the two bounds gives
$
  norm(f(v_1) - f(v_2))_infinity <= gamma norm(v_1 - v_2)_infinity.
$
Thus $f$ is a contraction.
