#import "../common/prelude.typ": *

#show: conf

= Policy Gradient Methods

In deep Q-learning, we define the loss function
$
  J(w) = EE[(R + gamma max_(a') q_w (S', a') - q_w (S, A))^2],
$ <eq:pg-loss>
and try to minimize the difference between $R + gamma max_(a') q_w (S', a')$ and $q_w (S, A)$. The goal of deep Q-learning is to approximate a function that gives us the action values. Recall the goal of RL: we want to find a policy that is good enough. With the help of action values (the q-function), a good policy chooses, in every state, the action with the highest action value. What if we define some metrics that measure how good a policy is? Then we can use machine learning to optimize that metric (or, equivalently, minimize the "loss" --- minus the metric).

== Metric 1: Average State Value

The policy $pi$ is a function of $theta$ (the weights updated in machine learning); for conciseness, we suppress this dependence in the notation.

Intuitively, a good policy should maximize the state values, so their average can serve as a metric:
$
  key(macron(v)_pi) = sum_(s in cal(S)) d(s) stateValue(s),
$ <eq:pg-avg-state-value>
where $d(s)$ is the weight of state $s$. Since $d(s) >= 0$ and $sum_(s in cal(S)) d(s) = 1$, we can interpret $d(s)$ as a probability distribution. Then
$
  macron(v)_pi = EE_(S tilde.op d) [stateValue(S)].
$ <eq:pg-avg-state-value-expectation>
We do not know the distribution $d$, so we can assume it is either the uniform distribution or the stationary distribution. We choose the latter.

$
  macron(v)_pi & = sum_(s in cal(S)) d_pi (s) stateValue(s) \
               & = sum_(s in cal(S)) d_pi (s) EE[sum_(t=0)^infinity gamma^t R_(t+1) given S_0 = s] \
               & = EE[sum_(t=0)^infinity gamma^t R_(t+1)].
$ <eq:pg-avg-state-value-stationary>
The first line is the definition of the average state value, the second expands $stateValue(s)$, and the third uses the composition of expectations. For some problems there is only one legal start state $s_0$, so it is reasonable to focus on that state value alone. Its distribution is then
$
  d_0 (s_0) = 1, quad d_0 (s eq.not s_0) = 0,
$ <eq:pg-d0>
and hence the average state value is denoted by
$
  key(macron(v)_pi^0) & = sum_(s in cal(S)) d_0 (s) stateValue(s).
$ <eq:pg-avg-state-value-start>

It is convenient for later proofs to write these values in vector-matrix form, so we introduce that notation now. Let
$
  v_pi & = [dots, stateValue(s), dots]^T in RR^(abs(cal(S)) times 1), \
  d_pi & = [dots, d_pi (s), dots]^T in RR^(abs(cal(S)) times 1),
$ <eq:pg-v-vector>
so
$
  macron(v)_pi = sum_(s in cal(S)) d_pi (s) stateValue(s) = key(d_pi^T v_pi).
$ <eq:pg-v-matrix>

== Metric 2: Average One-step Reward

Another metric is the average reward. Below we give its form in terms of the one-step (immediate) reward, and then prove that it is equivalent to the average of all rewards:
$
  key(macron(r)_pi) = sum_(s in cal(S)) d_pi (s) r_pi (s) = EE_(S tilde.op d_pi) [r_pi (S)],
$ <eq:pg-avg-reward>
where
$
  r_pi (s) = sum_(a in cal(A)) pi(a given s) r(s,a) = EE_(A tilde.op pi(s)) [r(s,A) given s],
$ <eq:pg-r-pi>
with
$
  r(s,a) = EE[R given s,a] = sum_r r p(r given s,a).
$ <eq:pg-r-sa>
Then we have the following identity:
$
  lim_(n arrow infinity) 1/n EE[sum_(t=0)^(n-1) R_(t+1)] = sum_(s in cal(S)) d_pi (s) r_pi (s) = key(macron(r)_pi).
$ <eq:pg-avg-reward-limit>
This is nontrivial; see the proof in the appendix.

Just as with state values, let
$
  r_pi = [dots, r_pi (s), dots]^T in RR^(abs(cal(S)) times 1),
$ <eq:pg-r-vector>
so
$
  macron(r)_pi = sum_(s in cal(S)) d_pi (s) r_pi (s) = key(d_pi^T r_pi).
$ <eq:pg-r-matrix>

== Comparison and Relation between $macron(v)_pi$ and $macron(r)_pi$

#note-table(
  columns: (auto, auto, auto, auto),
  table.header(
    [#hcell[Metric]],
    [#hcell[Expression 1]],
    [#hcell[Expression 2]],
    [#hcell[Expression 3]],
  ),
  // Row
  [#mcell($key(macron(v)_pi)$)],
  [#mcell($sum_(s in cal(S)) d_pi (s) stateValue(s)$)],
  [#mcell($EE_(S tilde.op d_pi) [stateValue(S)]$)],
  [#mcell($lim_(n arrow infinity) EE[sum_(t=0)^n gamma^t R_(t+1)]$)],
  // Row
  [#mcell($key(macron(r)_pi)$)],
  [#mcell($sum_(s in cal(S)) d_pi (s) r_pi (s)$)],
  [#mcell($EE_(S tilde.op d_pi) [r_pi (S)]$)],
  [#mcell($lim_(n arrow infinity) 1/n EE[sum_(t=0)^n R_(t+1)]$)],
)

#remark("Remarks")[
  - All these metrics are functions of $pi$. Since $pi$ is parameterized by $theta$, these metrics are functions of $theta$. In other words, different values of $theta$ can generate different metric values. Therefore, we can search for the optimal values of $theta$ to maximize these metrics. This is the basic idea of #key("policy gradient methods").
  - The two metrics $key(macron(v)_pi)$ and $warm(macron(r)_pi)$ are equivalent in the discounted case where $gamma < 1$. Proof:
    $
              v_pi & = r_pi + gamma P_pi v_pi quad (text("Bellman equation")) \
       d_pi^T v_pi & = d_pi^T r_pi + gamma d_pi^T P_pi v_pi \
       d_pi^T v_pi & = d_pi^T r_pi + gamma d_pi^T v_pi quad (text("stationarity of") d_pi) \
      macron(v)_pi & = macron(r)_pi + gamma macron(v)_pi \
      macron(r)_pi & = (1-gamma) macron(v)_pi
    $
]

Now it is time to derive the gradients of these metrics.

== Gradient of $stateValue(s)$

$
  key(gradientTheta stateValue(s)) &= sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
  "Pr"_pi (s' given s) &= sum_(k=0)^infinity gamma^k [P_pi^k]_(s, s') = [(I - gamma P_pi)^(-1)]_(s, s')
$ <eq:pg-gradient-state-value>
Here, $[dot]_(s, s')$ denotes the entry in the $s$th row and $s'$th column, and $[P_pi^k]_(s, s')$ is the probability of transitioning from $s$ to $s'$ using exactly $k$ steps under $pi$. The latter equality follows from the standard series expansion of $(I - gamma P_pi)^(-1) = sum_(k=0)^infinity gamma^k P_pi^k$. We now prove the first equality.

#let ptas = $pi_theta (a given s)$

$
  gradientTheta stateValue(s) & = gradientTheta [sum_(a in cal(A)) ptas actionValue(s, a)] \
                              & = sum_(a in cal(A)) [gradientTheta ptas actionValue(s, a) + ptas gradientTheta actionValue(s, a)]
$ <eq:pg-state-value-expansion>

Expand $gradientTheta actionValue(s, a)$:
$
  actionValue(s, a) &= r(s, a) + gamma sum_(s' in cal(S)) p(s' given s,a) stateValue(s') \
  gradientTheta actionValue(s, a) &= gradientTheta r(s, a) + gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')
$ <eq:pg-q-expansion>

Note that $r(s, a)$ is given by the environment, not by the policy $pi$; therefore $gradientTheta r(s, a) = 0$, and hence
$
  gradientTheta actionValue(s, a) = gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s').
$ <eq:pg-q-gradient>

Substituting this back into @eq:pg-state-value-expansion gives
$
  gradientTheta stateValue(s) & = sum_(a in cal(A)) [gradientTheta ptas actionValue(s, a) + ptas gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')] \
                              & = sum_(a in cal(A)) gradientTheta ptas actionValue(s, a) + sum_(a in cal(A)) ptas gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s').
$ <eq:pg-state-value-substituted>
Let
$
  u(s) = sum_(a in cal(A)) gradientTheta ptas actionValue(s, a)
$ <eq:pg-u>
and
$
  sum_(a in cal(A)) ptas sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')
  = sum_(s' in cal(S)) p(s' given s) gradientTheta stateValue(s') = sum_(s' in cal(S)) [P_pi]_(s, s') gradientTheta stateValue(s').
$ <eq:pg-pi-transition>
Then @eq:pg-state-value-substituted becomes
$
  gradientTheta stateValue(s) = u(s) + gamma sum_(s' in cal(S)) [P_pi]_(s, s') gradientTheta stateValue(s').
$ <eq:pg-state-value-recursion>
This is an equation for the state-indexed gradient $gradientTheta stateValue(s)$ for every $s in cal(S)$. To solve it, collect these gradients into a column vector, with one entry per state:
$
  gradientTheta v_pi := [gradientTheta stateValue(s)]_(s in cal(S)) in RR^(abs(cal(S)) times 1),
  quad
  u := [u(s)]_(s in cal(S)) in RR^(abs(cal(S)) times 1),
$ <eq:pg-gradient-vectors>
with the transition matrix $P_pi in RR^(abs(cal(S)) times abs(cal(S)))$, where $[P_pi]_(s, s') = p(s' given s)$. Then @eq:pg-state-value-recursion becomes
$
  gradientTheta v_pi &= u + gamma P_pi gradientTheta v_pi, \
  gradientTheta v_pi &= (I - gamma P_pi)^(-1) u.
$ <eq:pg-state-value-matrix>
Putting the elementwise form back,
$
  gradientTheta stateValue(s) &= sum_(s' in cal(S)) [(I - gamma P_pi)^(-1)]_(s, s') u(s')\
                              &= sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a).
$ <eq:pg-state-value-gradient-final>
QED

== Gradient of $macron(v)_pi^0$

When $gamma in (0, 1)$, the gradient of $macron(v)_pi^0$ is
$
  key(gradientTheta macron(v)_pi^0) = EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)],
$ <eq:pg-pg-theorem>
where $S tilde.op rho_pi$ and $A tilde.op pi_theta (A given S)$, with
$
  rho_pi (s) = sum_(s' in cal(S)) d_0 (s') "Pr"_pi (s given s').
$ <eq:pg-rho>
We now prove this.

Since $d_0(s)$ is independent of $pi$, we have
$
  gradientTheta macron(v)_pi^0 = gradientTheta sum_(s in cal(S)) d_0 (s) stateValue(s) = sum_(s in cal(S)) d_0 (s) gradientTheta stateValue(s).
$ <eq:pg-avg-value-gradient>
We have already obtained $gradientTheta stateValue(s)$ above, so
$
  gradientTheta macron(v)_pi^0 &= sum_(s in cal(S)) d_0 (s) sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
                               &= sum_(s' in cal(S)) (sum_(s in cal(S)) d_0 (s) "Pr"_pi (s' given s)) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
                               &= sum_(s' in cal(S)) rho_pi (s') sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
                               &= sum_(s in cal(S)) rho_pi (s) sum_(a in cal(A)) gradientTheta pi_theta (a given s) actionValue(s, a) quad (text("change") s' text("to") s) \
                               &= sum_(s in cal(S)) rho_pi (s) sum_(a in cal(A)) pi_theta (a given s) gradientTheta ln pi_theta (a given s) actionValue(s, a) \
                               &= EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)].
$ <eq:pg-pg-proof>
Note that
$
           gradientTheta ln pi_theta & = (gradientTheta pi_theta) / pi_theta \
  pi_theta gradientTheta ln pi_theta & = gradientTheta pi_theta.
$ <eq:pg-log-derivative>
This chain rule is elementary. The motivation behind it is that $A tilde.op pi_theta (A given S)$, so if we can produce $pi_theta (A given S)$, we can write the expression in expectation form.

== Gradient of $macron(r)_pi$ and $macron(v)_pi$

When $gamma in (0,1)$,
$
  gradientTheta macron(v)_pi &= gradientTheta sum_(s in cal(S)) d_pi (s) stateValue(s) \
                              &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s).
$ <eq:pg-avg-value-gradient-expanded>
We have already obtained $gradientTheta v_pi$, so
$
  sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s) & = d_pi^T gradientTheta v_pi \
                                                         & = d_pi^T (I - gamma P_pi)^(-1) u \
                                                         & = 1 / (1 - gamma) d_pi^T u.
$ <eq:pg-dpi-inverse>
We quickly prove that $d_pi^T (I - gamma P_pi)^(-1) = 1 / (1 - gamma) d_pi^T$:
$
                                    d_pi^T (I - gamma P_pi)^(-1) & = 1 / (1 - gamma) d_pi^T \
  arrow.l.r.double d_pi^T (I - gamma P_pi)^(-1) (I - gamma P_pi) & = 1 / (1 - gamma) d_pi^T (I - gamma P_pi) \
                                         arrow.l.r.double d_pi^T & = 1/(1 - gamma) ( d_pi^T - gamma d_pi^T P_pi ) \
                                         arrow.l.r.double d_pi^T & = 1/(1 - gamma) ( d_pi^T - gamma d_pi^T ) quad (d_pi^T P_pi = d_pi^T).
$ <eq:pg-dpi-inverse-proof>
Thus
$
  gradientTheta macron(v)_pi &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s) \
                              &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + 1 / (1 - gamma) d_pi^T u \
                              & approx 1 / (1 - gamma) d_pi^T u quad (text("when") gamma arrow 1).
$ <eq:pg-avg-value-gradient-approx>
#block(breakable: false)[
  So
  $
    gradientTheta macron(r)_pi = (1-gamma)gradientTheta macron(v)_pi &approx d_pi^T u \
                                                                 &= sum_(s in cal(S)) d_pi (s) sum_(a in cal(A)) gradientTheta ptas actionValue(s, a) \
                                                                 &= sum_(s in cal(S)) d_pi (s) sum_(a in cal(A)) ptas gradientTheta ln ptas actionValue(s, a) \
                                                                 &= key(EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)]).
  $ <eq:pg-avg-reward-gradient>
]
