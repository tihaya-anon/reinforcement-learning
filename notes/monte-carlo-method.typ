#import "config.typ": conf
#import "colors.typ": key, warm
#import "shortcuts.typ": actionValue, given, longArrow, procedure, remark, var

#show: conf

= Monte Carlo Method

Reinforcement learning typically assumes access to the environment model $p(s', r given s, a)$. Monte Carlo (MC) methods remove this assumption: they estimate values by averaging returns from sampled episodes.

== Law of Large Numbers

Let $X$ be a random variable and let $x_1, x_2, dots, x_N$ be i.i.d. samples of $X$. The sample mean is
$
  macron(x) = 1/N sum_(j=1)^N x_j.
$
Then
$
  EE[macron(x)] & = EE[X], \
  var[macron(x)] & = 1/N var[X].
$ <eq:lln>
Thus $macron(x)$ is an unbiased estimator of $EE[X]$, and its variance tends to zero as $N -> infinity$. Moreover, by the law of large numbers,
$
  EE[X] & approx 1/N sum_(j=1)^N x_j, \
  EE[X] & = lim_(N arrow infinity) 1/N sum_(j=1)^N x_j quad "almost surely."
$
This is why expectations can be estimated by averaging samples.

== MC Basic

MC Basic is the simplest Monte Carlo algorithm. It follows the policy iteration template:
- *Policy evaluation:* estimate the action values of the current policy $pi_k$.
- *Policy improvement:* act greedily with respect to those action values.

The policy improvement step is
$
  pi_(k+1)(s) & = arg max_pi sum_a pi(a given s) [sum_r p(r given s, a) r + gamma sum_(s') p(s' given s, a) v_(pi_k)(s')] \
              & = arg max_pi sum_a pi(a given s) key(actionValue(s, a, policy: pi_k)), quad s in cal(S).
$ <eq:mc-pim>
The key quantity is therefore $key(actionValue(s, a, policy: pi_k))$.

By definition,
$
  actionValue(s, a, policy: pi_k) = EE[G_t given S_t = s, A_t = a].
$ <eq:mc-q>
To estimate it by Monte Carlo, we sample returns. For each pair $(s, a)$, we generate episodes starting from $(s, a)$ and following $pi_k$; each episode yields a return $g(s, a)$. The procedure below expands these loops and averages the returns to obtain an estimate of $actionValue(s, a, policy: pi_k)$.

#procedure[
  + *Initialization.* Choose an arbitrary policy $pi_0$.
  + *Policy evaluation.* For each state–action pair $(s, a)$:
    - Generate $N$ independent episodes starting from $(s, a)$ and following $pi_k$:
      $
        "episode 1:" quad (s, a) & arrow.r.long s_1^((1)) arrow.r.long dots arrow.double g^((1))(s, a) \
        "episode 2:" quad (s, a) & arrow.r.long s_1^((2)) arrow.r.long dots arrow.double g^((2))(s, a) \
                          dots.v \
        "episode N:" quad (s, a) & arrow.r.long s_1^((N)) arrow.r.long dots arrow.double g^((N))(s, a)
      $
    - Let $g^((i))(s, a)$ be the return of episode $i$, and set
      $
        hat(q)_k (s, a) = 1/N sum_(i=1)^N g^((i))(s, a).
      $ <eq:mc-q-estimate>
  + *Policy improvement.* Update the policy greedily:
    $
      pi_(k+1)(a given s) = cases(
        1 quad & a = a_k^*(s),
        0 quad & a eq.not a_k^*(s)
      ), quad a_k^*(s) = arg max_a hat(q)_k (s, a).
    $
  + *Repeat.* Set $k arrow.l k+1$ and return to policy evaluation.
  + *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
]

The policy is updated every *episode*.

Write $hat(q)_k (s,a) := macron(g)(s,a)$ for this estimate. Every episode is used only for the pair at its start; the rest of its trajectory contributes to no other estimate.

Equation @eq:mc-q-estimate contains no state value. This is the key difference from PI: policy evaluation can be carried out using action values alone. State values are convenient descriptions, but they are not required. A better policy is one that chooses actions with larger action values.

== MC Exploring Starts

As the procedure above shows, MC Basic must generate a separate batch of $N$ episodes for every state–action pair, and each episode yields only one sample. Exploring starts extracts more information from the same data. Consider the episode
$
  s_1 longArrow(a_2) s_2 longArrow(a_4) s_1 longArrow(a_2) s_2 longArrow(a_3) s_5 longArrow(a_1) dots
$
MC Basic uses only the beginning of this episode to estimate $q_k (s_1, a_2)$, where $q_k (s, a) := actionValue(s, a, policy: pi_k)$. Every suffix of the episode, however, starts from some state–action pair and can provide another sample:
$
  s_1 & longArrow(a_2) & s_2 & longArrow(a_4) & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots & quad arrow.double q_k (s_1, a_2) \
  & & s_2 & longArrow(a_4) & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots & quad arrow.double q_k (s_2, a_4) \
  & & & & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots & quad arrow.double q_k (s_1, a_2) \
  & & & & & & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots & quad arrow.double q_k (s_2, a_3) \
  & & & & & & & & s_5 & longArrow(a_1) & dots & quad arrow.double q_k (s_5, a_1)
$
Each suffix contributes a sample for the pair at its start; repeated pairs simply provide additional samples.

Using only the first occurrence of each pair in an episode gives the *first-visit method*. Using every occurrence gives the *every-visit method*, which extracts more samples from the same trajectory.

#procedure[
  + *Initialization.* Choose an arbitrary policy $pi_0$; initialize $hat(q)_0 (s, a)$ arbitrarily and set $N(s, a) = 0$ for all $(s, a)$.
  + For each episode:
    - Choose an exploring start $(s_0, a_0)$ such that every pair can be selected, and generate an episode following $pi_k$:
      $
        s_0, a_0, r_1, dots, s_(T-1), a_(T-1), r_T.
      $
    - Set $g arrow.l 0$ and, for $t = T-1, T-2, dots, 0$:
      - $g arrow.l gamma g + r_(t+1)$;
      - *Policy evaluation.* Update the estimate of $hat(q)_k (s_t, a_t)$:
        $
          hat(q)_k (s_t, a_t) arrow.l (N(s_t, a_t) hat(q)_k (s_t, a_t) + g) / (N(s_t, a_t) + 1), quad N(s_t, a_t) arrow.l N(s_t, a_t) + 1.
        $
      - *Policy improvement.* Update the policy at every step of the episode:
        $
          pi_(k+1)(a given s_t) = cases(
            1 quad & a = a_k^*(s_t),
            0 quad & a eq.not a_k^*(s_t)
          ), quad a_k^*(s_t) = arg max_a hat(q)_k (s_t, a)
        $
  + *Repeat.* Set $k arrow.l k+1$ and return to policy evaluation.
  + *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
]

The policy is updated at every *step*. The procedure above is the every-visit version; updating only the first occurrence of each pair gives the first-visit version.

The name *exploring starts* refers to the assumption that every state–action pair can be used as a starting point, so that all pairs are visited often enough.

#remark("Policy Update Frequency")[
  MC Basic updates the policy once per *episode*, whereas MC Exploring Starts updates it at every *step*. The latter still has to wait for an episode to finish; it merely makes better use of the state–action pairs (experiences) collected within that episode.
]

== MC $epsilon$-Greedy

MC Exploring Starts assumes that *every* state–action pair can be used as a starting point. This assumption is needed because, under a greedy policy, some states may never be visited. If we deliberately add stochasticity to the policy, the agent can explore state–action pairs within a single episode, so exploring starts are no longer necessary.

The key difference between MC Exploring Starts and MC $epsilon$-Greedy is the policy. Instead of acting greedily, the agent sometimes chooses a non-optimal action. Let $epsilon in [0, 1]$ control how often this happens.

For a state $s$, let $a^*(s) = arg max_a q(s, a)$. The $epsilon$-greedy policy is
$
  pi_epsilon (a given s) = cases(
    1 - (abs(cal(A)(s)) - 1)/abs(cal(A)(s)) epsilon quad & a = a^*(s),
    1/abs(cal(A)(s)) epsilon quad & a eq.not a^*(s)
  ).
$
Equivalently, the agent takes the greedy action with probability $1 - epsilon$, and with probability $epsilon$ it samples an action uniformly from $cal(A)(s)$. In the limiting cases,
$
  pi_(epsilon=0) (a given s) = cases(
    1 quad & a = a^*(s),
    0 quad & a eq.not a^*(s)
  ),
  quad
  pi_(epsilon=1) (a given s) = 1/abs(cal(A)(s)).
$
Thus $epsilon = 0$ recovers the greedy policy, while $epsilon = 1$ gives a uniformly random policy.

We can now drop the exploring-starts assumption and use the $epsilon$-greedy policy in the same every-visit MC procedure: episodes may start from any initial state, and exploration is provided by the policy itself.

#procedure[
  + *Initialization.* Initialize $hat(q)_0 (s, a)$ arbitrarily, set $N(s, a) = 0$ for all $(s, a)$, and let $pi_0$ be $epsilon$-greedy with respect to $hat(q)_0$.
  + *For each episode:*
    - Generate an episode from the environment's initial state, following the current $epsilon$-greedy policy $pi_k$:
      $
        s_0, a_0, r_1, dots, s_(T-1), a_(T-1), r_T.
      $
    - Set $g arrow.l 0$ and, for $t = T-1, T-2, dots, 0$:
      - $g arrow.l gamma g + r_(t+1)$;
      - *Policy evaluation.* Update the estimate of $hat(q)_k (s_t, a_t)$:
        $
          hat(q)_k (s_t, a_t) arrow.l (N(s_t, a_t) hat(q)_k (s_t, a_t) + g) / (N(s_t, a_t) + 1), quad N(s_t, a_t) arrow.l N(s_t, a_t) + 1.
        $
      - *Policy improvement.* Update the policy at every step:
        $
          pi_(k+1)(a given s_t) = cases(
            1 - (abs(cal(A)(s_t)) - 1)/abs(cal(A)(s_t)) epsilon quad & a = a_k^*(s_t),
            1/abs(cal(A)(s_t)) epsilon quad & a eq.not a_k^*(s_t)
          ), quad a_k^*(s_t) = arg max_a hat(q)_k (s_t, a).
        $
  + *Repeat.* Set $k arrow.l k+1$ and return to policy evaluation.
  + *Termination.* Stop when the policy no longer changes, or when the action-value estimates stabilize.
]

Since $epsilon$-greedy policies are stochastic, they are not necessarily optimal; in practice, $epsilon$ is often decayed over time.
