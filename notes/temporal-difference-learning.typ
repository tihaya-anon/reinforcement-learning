#import "config.typ": conf
#import "colors.typ": key, warm
#import "shortcuts.typ": given, stateValue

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
  EE[G_(t+1) given S_t = s]
  & = sum_(s') EE[G_(t+1) given S_t = s, S_(t+1) = s'] p(s' given s) \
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
  tilde(g)(v(s))
  & = v(s) - [r + gamma stateValue(s')] \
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
  v_(t+1) (s_t) - macron(v)_t
  & = v_t (s_t) - macron(v)_t - alpha_t (s_t) [v_t (s_t) - macron(v)_t] \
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
