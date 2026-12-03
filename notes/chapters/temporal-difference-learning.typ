#import "../common/prelude.typ": *

#show: conf

= Temporal-Difference Learning

Temporal-difference (TD) learning solves equations iteratively, much like the Robbins–Monro (RM) algorithm. Although the updates look similar, TD learning is *not* a special case of RM; the resemblance is structural.

== TD Learning for State Values

=== A New Expression of the Bellman Equation

Recall the state value under policy $pi$:
$
  stateValue(s) = EE[G_t given S_t = s]
  = EE[R_(t+1) + gamma G_(t+1) given S_t = s], quad s in cal(S).
$ <eq:td-state-value>
Now expand $EE[G_(t+1) given S_t = s]$ using the law of total expectation:
$
  EE[G_(t+1) given S_t = s] & = sum_(s') EE[G_(t+1) given S_t = s, S_(t+1) = s'] p(s' given s) \
                            & = sum_(s') EE[G_(t+1) given S_(t+1) = s'] p(s' given s) \
                            & = sum_(s') stateValue(s') p(s' given s) \
                            & = EE[stateValue(S_(t+1)) given S_t = s].
$ <eq:td-expand-next-value>
Substituting @eq:td-expand-next-value into @eq:td-state-value gives
$
  stateValue(s) = EE[R_(t+1) + gamma stateValue(S_(t+1)) given S_t = s], quad s in cal(S).
$ <eq:bellman-expectation>
Equation @eq:bellman-expectation is another form of the Bellman equation, often called the #warm("Bellman expectation equation").

To remove the time index, write $S$ for the current state, $R$ for the next reward, and $S'$ for the next state. Then
$
  stateValue(s) = EE[R + gamma stateValue(S') given S = s], quad s in cal(S).
$ <eq:bellman-expectation-ss>

=== Applying the Robbins–Monro Algorithm

We now solve @eq:bellman-expectation-ss with the RM algorithm. Define
$
  g(v(s)) = v(s) - EE[R + gamma stateValue(S') given S = s].
$ <eq:td-g>
Then @eq:bellman-expectation-ss is equivalent to
$
  g(v(s)) = 0, quad s in cal(S).
$ <eq:td-root>
Since only samples $r$ and $s'$ of $R$ and $S'$ are available, the noisy observation of $g(v(s))$ is
$
  tilde(g)(v(s)) & = v(s) - [r + gamma stateValue(s')] \
                 & = underbrace(v(s) - EE[R + gamma stateValue(S') given S = s], g(v(s)))
                   + underbrace(EE[R + gamma stateValue(S') given S = s] - [r + gamma stateValue(s')], warm(eta)).
$ <eq:td-noisy-g>
Therefore, the RM update for @eq:td-root is
$
  v_(k+1) (s) & = v_k (s) - alpha_k tilde(g)(v_k (s)) \
              & = v_k (s) - alpha_k [v_k (s) - [r_k + gamma stateValue(s'_k)]], quad k = 1,2,dots
$ <eq:td-rm>
where $v_k (s)$ is the estimate of $stateValue(s)$ after $k$ updates, and $r_k, s'_k$ are the samples of $R, S'$ observed at step $k$.

The RM update @eq:td-rm looks very similar to TD learning, but there are two differences.

*Difference 1: many samples versus one trajectory.* RM fixes a state $s$ and uses many independent samples $(r_k, s'_k)$ to update $v(s)$. TD instead uses the sequential sample $(s_t, r_(t+1), s_(t+1))$ from an episode. One visit to $s_t$ provides one update, so a single trajectory can update many states without resampling from each state.

*Difference 2: true versus estimated next value.* RM requires the true value $stateValue(s'_k)$. TD replaces it with the current estimate $v_t (s_(t+1))$.

Making these two replacements in @eq:td-rm gives the TD update for state values:
$
  key(v_(t+1) (s_t))
  = key(v_t (s_t)) - alpha_t (s_t) [v_t (s_t) - [r_(t+1) + gamma v_t (s_(t+1))]].
$ <eq:td-update>

=== Properties of TD Learning

TD learning inherits the RM form, so it is also a stochastic root-finding algorithm. The following terminology is standard.

Write the TD target and TD error as
$
  key(macron(v)_t) := r_(t+1) + gamma v_t (s_(t+1)),
  quad
  key(delta_t) := v_t (s_t) - key(macron(v)_t).
$ <eq:td-target-error>
Then @eq:td-update becomes
$
  underbrace(v_(t+1) (s_t), "new estimate")
  = underbrace(v_t (s_t), "current estimate")
  - alpha_t (s_t) underbrace(delta_t, "TD error").
$ <eq:td-update-labeled>

==== TD Target

The target $macron(v)_t$ plays the role of a one-step lookahead estimate. To see how the update moves $v_t (s_t)$ toward it, subtract $macron(v)_t$ from both sides of @eq:td-update:
$
  v_(t+1) (s_t) - macron(v)_t & = v_t (s_t) - macron(v)_t - alpha_t (s_t) [v_t (s_t) - macron(v)_t] \
                              & = [1 - alpha_t (s_t)] [v_t (s_t) - macron(v)_t].
$
Taking absolute values,
$
  abs(v_(t+1) (s_t) - macron(v)_t)
  = abs(1 - alpha_t (s_t)) abs(v_t (s_t) - macron(v)_t).
$
If $0 < alpha_t (s_t) < 1$, then $0 < 1 - alpha_t (s_t) < 1$, and hence
$
  abs(v_(t+1) (s_t) - macron(v)_t)
  <= abs(v_t (s_t) - macron(v)_t).
$
Thus the update moves the estimate $v(s_t)$ toward the target $macron(v)_t$.

==== TD Error

The TD error is
$
  delta_t = v_t (s_t) - [r_(t+1) + gamma v_t (s_(t+1))] = v_t (s_t) - macron(v)_t.
$ <eq:td-error>
It measures two related gaps:

- It compares the estimate before observing the next transition with the one-step target formed after observing it.
- It is a noisy measure of the gap between the current estimate and the true value $v_pi$.

To see the second interpretation, define
$
  delta_(pi,t) = stateValue(s_t) - [r_(t+1) + gamma stateValue(s_(t+1))].
$
By the Bellman expectation equation,
$
  EE[delta_(pi,t) given S_t = s_t]
  = stateValue(s_t) - EE[R_(t+1) + gamma stateValue(S_(t+1)) given S_t = s_t]
  = key(0).
$
Hence, if $v_t = v_pi$, then $delta_t$ has mean zero: the TD error is an unbiased sample of the Bellman error. This is why TD updates can drive the estimate toward the true value.

== TD Learning for Action Values: Sarsa
Recall the action value under policy $pi$:
$
  actionValue(s, a) = EE[G_t given S_t = s, A_t = a] = EE[R_(t+1) + gamma G_(t+1) given S_t = s, A_t = a], quad s in cal(S), a in cal(A)(s).
$ <eq:td-action-value>
As we did for state values, expand $EE[G_(t+1) given S_t = s, A_t = a]$ using the law of total expectation over the next state–action pair:
$
  EE[G_(t+1) given S_t = s, A_t = a]
  & = sum_(s') sum_(a') EE[G_(t+1) given S_t = s, S_(t+1) = s', A_t = a, A_(t+1) = a'] p(s', a' given s, a) \
  & = sum_(s') sum_(a') EE[G_(t+1) given S_(t+1) = s', A_(t+1) = a'] p(s', a' given s, a) \
  & = sum_(s') sum_(a') actionValue(s', a') p(s', a' given s, a),
$ <eq:td-expand-next-action-value>
where the second equality uses the Markov property: once the next state–action pair is fixed, the future return no longer depends on the earlier state $s$ and action $a$.

It remains to factor the joint probability $p(s', a' given s, a)$. By the chain rule,
$
  p(s', a' given s, a) = p(s' given s, a) p(a' given s', s, a).
$
Conditioned on the next state $S_(t+1) = s'$, the next action $A_(t+1)$ is drawn from the policy and does not depend on the earlier state $s$ or action $a$, so
$
  p(a' given s', s, a) = p(a' given s') = pi(a' given s').
$
Hence
$
  p(s', a' given s, a) = p(s' given s, a) pi(a' given s').
$ <eq:td-action-transition-factorization>
Substituting @eq:td-action-transition-factorization into @eq:td-expand-next-action-value gives
$
  EE[G_(t+1) given S_t = s, A_t = a] & = sum_(s') sum_(a') actionValue(s', a') p(s' given s, a) pi(a' given s') \
                                     & = sum_(s') p(s' given s, a) sum_(a') pi(a' given s') actionValue(s', a') \
                                     & = EE[actionValue(S_(t+1), A_(t+1)) given S_t = s, A_t = a].
$ <eq:td-action-expanded>
Substituting @eq:td-action-expanded into @eq:td-action-value gives
$
  actionValue(s, a) = EE[R_(t+1) + gamma actionValue(S_(t+1), A_(t+1)) given S_t = s, A_t = a], quad s in cal(S), a in cal(A)(s).
$ <eq:bellman-expectation-action>
Equation @eq:bellman-expectation-action is the #warm("Bellman expectation equation") for action values.

To remove the time index, write $S, A$ for the current state–action pair, $R$ for the next reward, and $S', A'$ for the next state–action pair. Then
$
  actionValue(s, a) = EE[R + gamma actionValue(S', A') given S = s, A = a], quad s in cal(S), a in cal(A)(s).
$ <eq:bellman-expectation-action-ss>
Comparing @eq:bellman-expectation-action-ss with @eq:bellman-expectation-ss, and applying the same Robbins–Monro argument that led to @eq:td-update, we obtain the TD update for action values:
$
  key(q_(t+1) (s_t, a_t))
  = key(q_t (s_t, a_t)) - alpha_t (s_t, a_t) [q_t (s_t, a_t) - [r_(t+1) + gamma q_t (s_(t+1), a_(t+1))]].
$ <eq:td-update-action>
This gives an iterative way to estimate action values. Recall that policy iteration and Monte Carlo (MC) control both alternate policy evaluation and policy improvement; in their action-value forms, the evaluation step estimates $q_pi$. If we take an MC control procedure and replace its policy-evaluation step by @eq:td-update-action, we obtain the following episode-based procedure.

#procedure(title: "Episode-Based MC-Style Control with TD Updates")[
  + *Initialization.* Initialize $q(s, a)$ arbitrarily for all $(s, a)$, and let $pi$ be $epsilon$-greedy with respect to $q$.
  + *For each episode:*
    - Generate an episode from the environment's initial state by following the current policy $pi$:
      $
        s_0, a_0, r_1, s_1, a_1, r_2, dots, s_(T-1), a_(T-1), r_T,
      $
      where $s_T$ is terminal and $q(s_T, a) = 0$ for all $a$.
    - For $t = 0, 1, dots, T-1$:
      - *Policy evaluation.* Update $q(s_t, a_t)$:
        $
          q(s_t, a_t) arrow.l q(s_t, a_t)
          - alpha [q(s_t, a_t) - [r_(t+1) + gamma q(s_(t+1), a_(t+1))]].
        $
      - *Policy improvement.* Update the policy at the visited state:
        $
          pi(a given s_t) = cases(
            1 - (abs(cal(A)(s_t)) - 1)/abs(cal(A)(s_t)) epsilon quad & a = a^*(s_t),
            1/abs(cal(A)(s_t)) epsilon quad & a != a^*(s_t)
          ), quad a^*(s_t) = arg max_a q(s_t, a).
        $
  + *Repeat.* Begin the next episode with the updated policy.
  + *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
]

This is *not* the online TD procedure; it still waits for the episode to finish, so it inherits MC's main drawback. In MC control, the policy is updated only after an episode has finished, because MC estimates the action value as
$
  actionValue(s, a) = EE[G_t given S_t = s, A_t = a] approx 1/N sum_(i=1)^N g^((i))(s, a),
$
where each $g^((i))(s, a)$ must be a return generated by the same policy. A TD update for action values, by contrast, needs only the tuple $(s_t, a_t, r_(t+1), s_(t+1), a_(t+1))$. (This TD algorithm for action values is called *Sarsa*, after the values it uses.) At time $t$ we have $s_t$ and $a_t$; interacting with the environment gives $r_(t+1)$ and $s_(t+1)$; querying the policy gives $a_(t+1)$ from $pi(a given s_(t+1))$. The policy is therefore used only once per time step, and it can be improved immediately afterward. In MC control, by contrast, we must wait until the episode finishes.

#procedure(title: "Sarsa (Online TD Control)")[
  + *Initialization.* Initialize $q(s, a)$ arbitrarily for all $(s, a)$, and let $pi$ be $epsilon$-greedy with respect to $q$.
  + *For each episode:*
    - Observe the initial state $s_0$, and choose $a_0$ from $pi(a given s_0)$.
    - Repeat for $t = 0, 1, 2, dots$ until $s_t$ is terminal:
      - Take action $a_t$; the environment returns $r_(t+1)$ and $s_(t+1)$.
      - Choose $a_(t+1)$ from $pi(a given s_(t+1))$ (with $q(s_(t+1), a) = 0$ for all $a$ if $s_(t+1)$ is terminal).
      - *Policy evaluation.* Update $q(s_t, a_t)$:
        $
          q(s_t, a_t) arrow.l q(s_t, a_t)
          - alpha [q(s_t, a_t) - [r_(t+1) + gamma q(s_(t+1), a_(t+1))]].
        $
      - *Policy improvement.* Update the policy at $s_t$:
        $
          pi(a given s_t) = cases(
            1 - (abs(cal(A)(s_t)) - 1)/abs(cal(A)(s_t)) epsilon quad & a = a^*(s_t),
            1/abs(cal(A)(s_t)) epsilon quad & a != a^*(s_t)
          ), quad a^*(s_t) = arg max_a q(s_t, a).
        $
      - Set $s_t arrow.l s_(t+1)$ and $a_t arrow.l a_(t+1)$.
]

== $n$-Step Sarsa

$n$-step Sarsa interpolates between Sarsa and Monte Carlo (MC) learning.

Recall the action value:
$
  actionValue(s, a) = EE[G_t given S_t = s, A_t = a].
$ <eq:nstep-action-value>
The discounted return $G_t$ can be estimated by bootstrapping after $n$ steps. For $n = 1, 2, dots, infinity$, define the $n$-step return estimate
$
  text("1-step Sarsa") arrow.r.long quad G_t^((1)) & = R_(t+1) + gamma actionValue(S_(t+1), A_(t+1)), \
  text("2-step Sarsa") arrow.r.long quad G_t^((2)) & = R_(t+1) + gamma R_(t+2) + gamma^2 actionValue(S_(t+2), A_(t+2)), \
  & dots.v \
  text("n-step Sarsa") arrow.r.long quad G_t^((n)) & = R_(t+1) + gamma R_(t+2) + dots + gamma^(n-1) R_(t+n) + gamma^n actionValue(S_(t+n), A_(t+n)), \
  & dots.v \
  text("MC") arrow.r.long quad G_t^((infinity)) & = R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + dots.
$ <eq:nstep-returns>
These are different estimates of the same action value. When the bootstrapped values are the true action values $q_pi$, all of them have the same expectation:
$
  EE[G_t^((n)) given S_t = s, A_t = a] = actionValue(s, a), quad n = 1, 2, dots, infinity.
$ <eq:nstep-unbiased>
In particular, $G_t^((1))$ gives the Sarsa target, $G_t^((n))$ gives the $n$-step Sarsa target, and $G_t^((infinity)) = G_t$ gives the MC return. They are not equal pathwise; they differ in how much of the return is sampled and how much is bootstrapped.

The TD update of $n$-step Sarsa is, writing $q$ for the current estimate at the time of the update,
$
  q(s_t, a_t) arrow.l q(s_t, a_t) - alpha_t (s_t, a_t) [q(s_t, a_t) - [r_(t+1) + gamma r_(t+2) + dots + gamma^(n-1) r_(t+n) + gamma^n q(s_(t+n), a_(t+n))]].
$ <eq:nstep-sarsa-update>
Thus $n$-step Sarsa needs the tuple $(s_t, a_t, r_(t+1), s_(t+1), a_(t+1), dots, r_(t+n), s_(t+n), a_(t+n))$, so it must wait for $n$ steps (or for the episode to terminate) before updating. When $n = 1$, this is Sarsa; as $n -> infinity$, it becomes MC.

#block(breakable: false)[
  == Comparing TD/Sarsa Learning and MC Learning

  With $n$-step Sarsa as a bridge, we can compare TD/Sarsa learning and MC learning directly.
  #note-table(
    columns: (1fr, 1fr),
    table.header(
      [#hcell[TD/Sarsa learning]],
      [#hcell[MC learning]],
    ),
    // Row
    [*Online:* TD learning is online. It can update the state/action values immediately after receiving a reward.],
    [*Offline:* MC learning is offline. It must wait until an episode has been completely collected.],
    // Row
    [*Continuing tasks:* TD does not require a terminal state, so it can handle both episodic and continuing tasks.],
    [*Episodic tasks:* MC requires an episode to end, so it applies only to episodic tasks with terminal states.],
    // Row
    [*Bootstrapping:* TD bootstraps because updating a value relies on an estimate of a subsequent value. Hence, it needs initial guesses.],
    [*Non-bootstrapping:* MC does not bootstrap; it estimates values directly from complete returns, without using another estimate as a target.],
    // Row
    [*Lower variance, some bias:* The TD target $R_(t+1) + gamma q_t(S_(t+1), A_(t+1))$ involves only $R_(t+1), S_(t+1), A_(t+1)$, so its variance is lower than that of a long MC return. The bootstrapped estimate can, however, be biased.],
    [*Higher variance, unbiased:* The MC target is the full return $R_(t+1) + gamma R_(t+2) + gamma^2 R_(t+3) + dots$, a sum of many random rewards. It is unbiased for $actionValue(s_t, a_t)$, but its variance can be large. For an episode of length $L$, there are already $abs(cal(A))^L$ possible action sequences.],
  )
]

== TD Learning for Optimal Action Values: Q-learning
Sarsa only estimates the #key("action values of a given policy"). It must therefore be combined with policy improvement to find optimal policies. By contrast, Q-learning directly estimates #key("optimal action values"), from which an optimal policy can be obtained.

TD learning solves equations iteratively. The algorithms above solve the #warm("Bellman expectation equation") (BE), for either state values or action values. Since TD learning can solve equations, why not apply it directly to the #warm("Bellman optimality equation") (BOE)? Doing so gives Q-learning.

=== A New Expression of the BOE
Recall the elementwise form of the BOE:
$
  v(s) = max_pi sum_a pi(a given s) [ sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v(s') ].
$ <eq:qlearning-boe-v>
Since the maximizing policy is greedy, the maximum over $pi$ reduces to a maximum over actions:
$
  v(s) = max_(a in cal(A)(s)) [ sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v(s') ].
$ <eq:qlearning-boe-greedy>
For the optimal values, $v(s) = max_(a in cal(A)(s)) q(s, a)$. Substituting this relation into both sides gives
$
  max_(a in cal(A)(s)) q(s, a)
  = max_(a in cal(A)(s)) [ sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) max_(a' in cal(A)(s')) q(s', a') ].
$ <eq:qlearning-boe-max>
The optimal action value itself satisfies
$
  q(s, a) & = sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v(s') \
          & = sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) max_(a' in cal(A)(s')) q(s', a').
$ <eq:qlearning-boe-q>
In expectation form,
$
  key(q(s, a)) = EE[R_(t+1) + gamma max_(a' in cal(A)(S_(t+1))) q(S_(t+1), a') given S_t = s, A_t = a].
$ <eq:qlearning-boe-expectation>
Equation @eq:qlearning-boe-expectation is the BOE expressed in terms of action values.

=== Applying the TD Update
As before, we apply the TD update to @eq:qlearning-boe-expectation:
$
  q_(t+1) (s_t, a_t)
  = q_t (s_t, a_t) - alpha_t (s_t, a_t) [q_t (s_t, a_t) - [r_(t+1) + gamma max_(a' in cal(A)(s_(t+1))) q_t (s_(t+1), a')]].
$ <eq:qlearning-update>
The update needs only $(s_t, a_t, r_(t+1), s_(t+1))$; it no longer needs $a_(t+1)$ from $pi(a given s_(t+1))$. This difference is important, so let us pause and examine it.

== On-policy vs Off-policy
Before studying Q-learning further, we introduce two important concepts: #key("on-policy learning") and #key("off-policy learning").

A TD learning task involves two policies:
- The #key("behavior policy") generates experience samples.
- The #key("target policy") is the policy being learned or improved.

The relationship between them defines the two modes:
- #key("On-policy"): the behavior policy and the target policy are the same.
- #key("Off-policy"): they are different.

=== Comparing $n$-Step Sarsa and Q-learning
$n$-step Sarsa needs the trajectory $(s_t, a_t, r_(t+1), s_(t+1), a_(t+1), dots, r_(t+n), s_(t+n), a_(t+n))$. Its target uses the actions actually taken by the behavior policy, so the behavior and target policies coincide: $n$-step Sarsa is on-policy.

Q-learning needs only $(s_t, a_t, r_(t+1), s_(t+1))$. Its update does not use the next action $a_(t+1)$; it takes a maximum over next actions instead. In the off-policy version, this maximum corresponds to a greedy target policy, so the behavior policy can differ from the target policy: Q-learning is off-policy.

== Implementation of Q-learning
Since Q-learning is off-policy, it can be implemented in either an on-policy or an off-policy fashion. In the on-policy version, the behavior policy is the same as the target policy, which is the current $epsilon$-greedy policy. In the off-policy version, a separate behavior policy generates experience while the target policy is greedy. We first give the on-policy version.

#procedure(title: "Q-learning (on-policy version)")[
  + *Initialization.* Initialize $q(s, a)$ arbitrarily for all $(s, a)$, and let $pi$ be $epsilon$-greedy with respect to $q$.
  + *For each episode:*
    - Observe the initial state $s_0$, and choose $a_0$ from $pi(a given s_0)$.
    - Repeat for $t = 0, 1, 2, dots$ until $s_t$ is terminal:
      - Take action $a_t$; the environment returns $r_(t+1)$ and $s_(t+1)$.
      - *Policy evaluation.* Update $q(s_t, a_t)$:
        $
          q(s_t, a_t) arrow.l q(s_t, a_t) - alpha_t (s_t, a_t) [q(s_t, a_t) - [r_(t+1) + gamma max_(a' in cal(A)(s_(t+1))) q(s_(t+1), a')]].
        $
      - *Policy improvement.* Update the $epsilon$-greedy policy at $s_t$:
        $
          pi(a given s_t) = cases(
            1 - (abs(cal(A)(s_t)) - 1)/abs(cal(A)(s_t)) epsilon quad & a = a^*(s_t),
            1/abs(cal(A)(s_t)) epsilon quad & a != a^*(s_t)
          ), quad a^*(s_t) = arg max_a q(s_t, a).
        $
      - Choose $a_(t+1)$ from $pi(a given s_(t+1))$, and set $s_t arrow.l s_(t+1)$, $a_t arrow.l a_(t+1)$.
]
Here the behavior policy is the same as the target policy, which is the current $epsilon$-greedy policy. The $epsilon$-greedy policy maintains exploration.

#procedure(title: "Q-learning (off-policy)")[
  + *Initialization.* Initialize $q(s, a)$ arbitrarily for all $(s, a)$, and choose a behavior policy $pi_b$ (for example, $epsilon$-greedy with respect to $q$).
  + *For each episode:*
    - Observe the initial state $s_0$, and choose $a_0$ from $pi_b (a given s_0)$.
    - Repeat for $t = 0, 1, 2, dots$ until $s_t$ is terminal:
      - Take action $a_t$; the environment returns $r_(t+1)$ and $s_(t+1)$.
      - *Policy evaluation.* Update $q(s_t, a_t)$:
        $
          q(s_t, a_t) arrow.l q(s_t, a_t) - alpha_t (s_t, a_t) [q(s_t, a_t) - [r_(t+1) + gamma max_(a' in cal(A)(s_(t+1))) q(s_(t+1), a')]].
        $
      - *Policy improvement.* Update the target policy at $s_t$:
        $
          warm(pi_T) (a given s_t) = cases(
            1 quad & a = a^*(s_t),
            0 quad & a != a^*(s_t)
          ), quad a^*(s_t) = arg max_a q(s_t, a).
        $
      - Choose $a_(t+1)$ from $pi_b (a given s_(t+1))$, and set $s_t arrow.l s_(t+1)$, $a_t arrow.l a_(t+1)$.
]
Here $pi_b$ is the behavior policy and $pi_T$ is the target policy. Since they can differ, the algorithm is off-policy. In practice $pi_b$ is often $epsilon$-greedy, so it keeps exploring while $pi_T$ remains greedy.

== A Unified Point of View
For all of these algorithms, we start from the equation they aim to solve and then write the TD update for its root. The table below summarizes the comparison.

#block(breakable: false)[
  #set par(justify: false)
  #text(size: 9pt)[
    #note-table(
      columns: (auto, 1fr, 2fr),
      table.header(
        [#hcell[Algorithm]],
        [#hcell[TD target]],
        [#hcell[Equation to solve]],
      ),
      // Row
      [Sarsa],
      [#mcell($r_(t+1) + gamma q_t (s_(t+1), a_(t+1))$)],
      [#align(center)[BE:] #mcell(
          $actionValue(s, a) = EE[R_(t+1) + gamma actionValue(S_(t+1), A_(t+1)) given S_t = s, A_t = a]$,
        )],
      // Row
      [$n$-step Sarsa],
      [#mcell(
        $r_(t+1) + gamma r_(t+2) + dots \
        + gamma^(n-1) r_(t+n) + gamma^n q_t (s_(t+n), a_(t+n))$,
      )],
      [#align(center)[BE:] #mcell(
          $actionValue(s, a) = EE[R_(t+1) + gamma R_(t+2) + dots \
            + gamma^(n-1) R_(t+n) + gamma^n actionValue(S_(t+n), A_(t+n)) \
            given S_t = s, A_t = a]$,
        )],
      // Row
      [Monte Carlo],
      [#mcell($r_(t+1) + gamma r_(t+2) + dots$)],
      [#align(center)[BE:] #mcell($actionValue(s, a) = EE[R_(t+1) + gamma R_(t+2) + dots given S_t = s, A_t = a]$)],
      // Row
      [Q-learning],
      [#mcell($r_(t+1) + gamma max_(a') q_t (s_(t+1), a')$)],
      [#align(center)[BOE:] #mcell($q(s, a) = EE[R_(t+1) + gamma max_(a') q(S_(t+1), a') given S_t = s, A_t = a]$)],
    )
  ]
]
