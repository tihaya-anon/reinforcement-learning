#import "../common/prelude.typ": *

#show: conf

= Policy Gradient Methods
In deep Q-learning, we define its loss function as
$
  J(w) = EE[(R + gamma max_(a') q_w (S', a') - q_w (S, A))^2]
$
, try to minimize the difference between $R + gamma max_(a') q_w (S', a')$ and $q_w (S, A)$. The goal of deep Q-learning is to approximate a function that give us the action values. Recall the goal of RL, we want to find a policy that is good enough. Under the help of action values (q function), a good policy means to give the action with the highest action value under any states. What if we create some metrics for a policy to judge whether its good or not? Then we can use ML to optimize that metric (or say, minimize the 'loss' --- - metric)

== Metric 1: Average State Value
$pi$ is a function of $theta$ (the weight to update in ML), for consise, will ignore that in notation.
Very intuitive, a good policy should maximize the state values, so an average state value can be used.
$
  macron(v)_pi = sum_(s in cal(S)) d(s) stateValue(s)
$
where $d(s)$ is the weight for state $s$. Since $d(s)$ satisfies that $d(s) gt.eq 0$ and $sum_(s in cal(S)) d(s) = 1$, we can interpret $d(s)$ as a probability distribution. Then
$
  macron(v)_pi = EE_(S tilde.op d) [stateValue(S)]
$
We dont know the distribution $d$, so we can assume it is uniform distribution or stationary distribution. We choose the latter.

$
  macron(v)_pi & = sum_(s in cal(S)) d_pi (s) stateValue(s) \
               & = sum_(s in cal(S)) d_pi (s) EE[sum_(t=0)^infinity gamma^t R_(t+1) given S_0 = s] \
               & = EE[sum_(t=0)^infinity gamma^t R_(t+1)]
$
first line by $stateValue(s)$ definition, second line by expectation composition. for some problem, theres only 1 legal start state $s_0$, so its reasonable to only focus on that state value. which means its distribution is
$
  d_0 (s_0) = 1, d_0 (s eq.not s_0) = 0
$
and hence its average state value notated in
$
  macron(v)_pi^0 & = sum_(s in cal(S)) d_0 (s) stateValue(s)
$

Its convenient under later proofs to write those values in vector-matrix forms, so we introduce them now. let
$
  v_pi & = [dots, stateValue(s),dots]^T in RR^abs(cal(S)), \
  d_pi & = [dots, d_pi (s),dots]^T in RR^abs(cal(S)), \
$
so
$
  macron(v)_pi = sum_(s in cal(S)) d_pi (s) stateValue(s) = d_pi^T v_pi
$
== Metric 2: Average One-step Reward
Another metric can be the average reward, below will give its form in one-step reward (immediate reward), then we will prove that it is equivalent to all reward average
$
  macron(r)_pi = sum_(s in cal(S)) d_pi (s) r_pi (s) = EE_(S tilde.op d_pi) [r_pi (S)]
$
where
$
  r_pi (s) = sum_(a in cal(A)) pi(a given s) r(s,a) = EE_(A tilde.op pi(s)) [r(s,A) given s]
$
where
$
  r(s,a) = EE[R given s,a] = sum_r r p(r given s,a)
$
Then we will give the equation below
$
  lim_(n arrow infinity) 1/n EE[sum_(t=0)^(n-1) R_(t+1)] = sum_(s in cal(S)) d_pi (s) r_pi (s) = macron(r)_pi
$
its nontrivial, see the proof in appendix.
just like state values, let
$
  r_pi = [dots, r_pi (s),dots]^T in RR^abs(cal(S))
$
so
$
  macron(r)_pi = sum_(s in cal(S)) d_pi (s) r_pi (s) = d_pi^T r_pi
$

== Comparison & Relation on $macron(v)_pi$ and $macron(r)_pi$

#table(
  columns: (auto, auto, auto, auto),
  table.header([*Metric*], [*Expression 1*], [*Expression 2*], [*Expression 3*]),
  // Row
  [$macron(v)_pi$],
  [$sum_(s in cal(S)) d_pi (s) stateValue(s)$],
  [$EE_(S tilde.op d_pi) [stateValue(S)]$],
  [$lim_(n arrow infinity) EE[sum_(t=0)^n gamma^t R_(t+1)]$],
  // Row
  [$macron(r)_pi$],
  [$sum_(s in cal(S)) d_pi (s) r_pi (s)$],
  [$EE_(S tilde.op d_pi) [r_pi (S)]$],
  [$lim_(n arrow infinity) 1/n EE[sum_(t=0)^n R_(t+1)]$],
)
remarks
- All these metrics are functions of $pi$. Since $pi$ is parameterized by $theta$, these metrics are functions of $theta$. In other words, different values of $theta$ can generate different metric values. Therefore, we can search for the optimal values of $theta$ to maximize these metrics. This is the basic idea of policy gradient methods.
- The two metrics $macron(v)_pi$ and $macron(r)_pi$ are equivalent in the discounted case where $gamma < 1$. Proof:
  $
            v_pi & = r_pi + gamma P_pi v_pi quad (text("Bellman equation")) \
     d_pi^T v_pi & = d_pi^T r_pi + gamma d_pi^T P_pi v_pi \
     d_pi^T v_pi & = d_pi^T r_pi + gamma d_pi^T v_pi quad (text("the definition of") d_pi) \
    macron(v)_pi & = macron(r)_pi + gamma macron(v)_pi \
    macron(r)_pi & = (1-gamma) macron(v)_pi
  $

Now its time to derive the gradients of these metrics.

== Gradient of $stateValue(s)$
$
  gradientTheta stateValue(s) &= sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
  "Pr"_pi (s' given s) &= sum_(k=0)^infinity gamma^k [P_pi^k]_(s s') = [(I - gamma P_pi)^(-1)]_(s s')
$
Here,
$[dot]_(s s')$ denotes the entry in the $s$th row and $s'$th column, and $[P_pi^k]_(s s')$ is the probability of
transitioning from $s$ to $s'$ using exactly $k$ steps under $pi$. For the latter equation, it follows the general tylar's expansion of $(I - gamma P_pi)^(-1) = sum_(k=0)^infinity gamma^k P_pi^k$. Now prove the first one.

#let ptas = $pi_theta (a given s)$

$
  gradientTheta stateValue(s) & = gradientTheta [sum_(a in cal(A)) ptas actionValue(s, a)] \
  & = sum_(a in cal(A)) [gradientTheta ptas actionValue(s, a) + ptas gradientTheta actionValue(s, a)]
$

expand $gradientTheta actionValue(s, a)$

$
  actionValue(s, a) &= r(s, a) + gamma sum_(s' in cal(S)) p(s' given s,a) stateValue(s') \
  gradientTheta actionValue(s, a) &= gradientTheta r(s, a) + gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')
$

note that $r(s, a)$ given by environment, not policy $pi$, therefore $gradientTheta r(s, a) = 0$, therefore
$
  gradientTheta actionValue(s, a) = gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')
$

put it back to equation (.)
$
  gradientTheta stateValue(s) & = sum_(a in cal(A)) [gradientTheta ptas actionValue(s, a) + ptas gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')] \
  & = sum_(a in cal(A)) gradientTheta ptas actionValue(s, a) + sum_(a in cal(A)) ptas gamma sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s') \
$
let
$
  u(s) = sum_(a in cal(A)) gradientTheta ptas actionValue(s, a)
$
and
$
  sum_(a in cal(A)) ptas sum_(s' in cal(S)) p(s' given s,a) gradientTheta stateValue(s')
  = sum_(s' in cal(S)) p(s' given s) gradientTheta stateValue(s') = sum_(s' in cal(S)) [P_pi]_(s s') gradientTheta stateValue(s')
$
so equation (.) become
$
  gradientTheta stateValue(s) = u(s) + gamma sum_(s' in cal(S)) [P_pi]_(s s') gradientTheta stateValue(s')
$
thats an equation for $gradientTheta v_pi$ for every $s in cal(S)$. to solve it, write it in vector-matrix form.

$
  vec(dots.v, , gradientTheta stateValue(s), , dots.v)_(abs(cal(S)) times 1) &= vec(dots.v, , u(s), , dots.v)_(abs(cal(S)) times 1) + gamma P_(pi,abs(cal(S)) times abs(cal(S))) vec(dots.v, , gradientTheta stateValue(s), , dots.v)_(abs(cal(S)) times 1) \
  gradientTheta v_pi &= u + gamma P_pi gradientTheta v_pi \
  gradientTheta v_pi &= (I - gamma P_pi)^(-1) u
$

put elementwise form back
$
  gradientTheta stateValue(s) &= sum_(s' in cal(S)) [(I - gamma P_pi)^(-1)]_(s s') u(s')\
  &= sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a)
$
QED

== Gradient of $macron(v)_pi^0$
when $gamma in (0, 1)$, the gradient of $macron(v)_pi^0$ is
$
  gradientTheta macron(v)_pi^0 = EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)]
$
where $S tilde.op rho_pi (s), A tilde.op pi_theta (A given S)$ where
$
  rho_pi (s) = sum_(s' in cal(S)) d_0 (s') "Pr"_pi (s given s')
$
now prove that.
since $d_0(s)$ is independent of $pi$, we have
$
  gradientTheta macron(v)_pi^0 = gradientTheta sum_(s in cal(S)) d_0 (s) stateValue(s) = sum_(s in cal(S)) d_0 (s) gradientTheta stateValue(s)
$
weve got $gradientTheta stateValue(s)$ above, so
$
  gradientTheta macron(v)_pi^0 &= sum_(s in cal(S)) d_0 (s) sum_(s' in cal(S)) "Pr"_pi (s' given s) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
  &=sum_(s' in cal(S)) (sum_(s in cal(S)) d_0 (s) "Pr"_pi (s' given s)) sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a)\
  &=sum_(s' in cal(S)) rho_pi (s') sum_(a in cal(A)) gradientTheta pi_theta (a given s') actionValue(s', a) \
  &=sum_(s in cal(S)) rho_pi (s) sum_(a in cal(A)) gradientTheta pi_theta (a given s) actionValue(s, a) quad (text("change") s' text("to") s)\
  &=sum_(s in cal(S)) rho_pi (s) sum_(a in cal(A)) pi_theta (a given s) gradientTheta ln pi_theta (a given s) actionValue(s, a)\
  &= EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)]
$
note that
$
           gradientTheta ln pi_theta & = (gradientTheta pi_theta) / pi_theta \
  pi_theta gradientTheta ln pi_theta & = gradientTheta pi_theta
$
this law of chain in differentiate is trivial, the motivation behind that is $A tilde.op pi_theta (A given S)$, so if we can produce $pi_theta (A given S)$, we can write it in expectation form.

== Gradient of $macron(r)_pi$ and $macron(v)_pi$
when $gamma in (0,1)$
$
  gradientTheta macron(v)_pi &= gradientTheta sum_(s in cal(S)) d_pi (s) stateValue(s) \
  &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s)
$
weve got $gradientTheta v_pi$ so

$
  sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s) & = d_pi^T gradientTheta v_pi \
                                                         & = d_pi^T (I - gamma P_pi)^(-1) u \
                                                         & = 1 / (1 - gamma) d_pi^T u
$
quickly prove that $d_pi^T (I - gamma P_pi)^(-1) = 1 / (1 - gamma) d_pi^T$
$
                                    d_pi^T (I - gamma P_pi)^(-1) & = 1 / (1 - gamma) d_pi^T \
  arrow.l.r.double d_pi^T (I - gamma P_pi)^(-1) (I - gamma P_pi) & = 1 / (1 - gamma) d_pi^T (I - gamma P_pi) \
                                         arrow.l.r.double d_pi^T & = 1/(1 - gamma) ( d_pi^T - gamma d_pi^T P_pi ) \
                                         arrow.l.r.double d_pi^T & = 1/(1 - gamma) ( d_pi^T - gamma d_pi^T ) \
$
so
$
  gradientTheta macron(v)_pi &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + sum_(s in cal(S)) d_pi (s) gradientTheta stateValue(s) \
  &= sum_(s in cal(S)) gradientTheta d_pi (s) stateValue(s) + 1 / (1 - gamma) d_pi^T u \
  & approx 1 / (1 - gamma) d_pi^T u quad (text("when") gamma arrow 1)
$
so
$
  gradientTheta macron(r)_pi = (1-gamma)gradientTheta macron(v)_pi &approx d_pi^T u \
  &= sum_(s in cal(S)) d_pi (s) sum_(a in cal(A)) gradientTheta ptas actionValue(s, a)\
  &= sum_(s in cal(S)) d_pi (s) sum_(a in cal(A)) ptas gradientTheta ln ptas actionValue(s, a) \
  &= EE[gradientTheta ln pi_theta (A given S) actionValue(S, A)]
$
