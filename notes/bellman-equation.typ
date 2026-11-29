#import "config.typ": conf, given
#import "colors.typ": key, muted, warm

#show: conf

= Bellman Equation

== State–Action–Reward Chain

#let longArrow(label) = math.class(
  "relation",
  math.attach(sym.arrow.r.long, t: label),
)

#let stateValue(state, policy: $pi$) = $v_(#policy)(#state)$
#let actionValue(state, action, policy: $pi$) = $q_(#policy)(#state, #action)$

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
  In element-wise form,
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

Comparing @eq:state-from-action and @eq:state-expanded, we obtain
$
  key(actionValue(s, a))
  = sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) key(stateValue(s')).
$ <eq:action-from-state>

@eq:state-from-action gives state values from action values; @eq:action-from-state gives the converse.
