#import "config.typ": conf
#import "colors.typ": key, muted, warm
#import "shortcuts.typ": actionValue, given, longArrow, stateValue, var

#show: conf

= Monte Carlo Method
Motivation: what if we dont know the model? How can we estimate something without models?

== Theorem (Law of Large Numbers)
For a random varible $X$, suppose ${x_j}_(j=1)^N$ are some iid. samples. Let $macron(x) = 1/N sum_(j=1)^N x_j$ be the average of the samples. Then,
$
   EE[macron(x)] & = EE[X] \
  var[macron(x)] & = 1/N var[X]
$
As a result, $macron(x)$ is an unbiased estimate of $EE[X]$ and its variance decreases to zero as $N$ increases to infinity.

== MC Basic
The simplest MC-based RL algorithm comes from PI:
- *Policy evaluation:* $v_pi_k = r_pi_k + gamma P_pi_k v_pi_k$
- *Policy improvement:* $pi_(k+1) = arg max_pi (r_pi + gamma P_pi v_pi_k)$
The elementwise form of the PIM step is:
$
  pi_(k+1) (s) & = arg max_pi sum_a pi (a given s) [sum_r p(r given s, a)r + gamma sum_s' p(s' given s, a) v_pi_k (s')] \
               & = arg max_pi sum_a pi (a given s) key(actionValue(s, a, policy: pi_k)), quad s in cal(S)
$
The key is to calculate #key($actionValue(s, a, policy: pi_k)$).

Recall $actionValue(s, a, policy: pi_k)$'s definition:
$
  actionValue(s, a, policy: pi_k) = EE[G_t given S_t = s, A_t = a]
$
To apply Monte Carlo method, we need samples of $G_t$.
- Starting from $(s, a)$, following policy $pi_k$, generate an episode.
- The return of this episode is $g(s, a)$, which is a sample of $G_t$.
- Suppose we have a set of episodes and hence ${g^((j))(s ,a)}$. Then,
$
  actionValue(s, a, policy: pi_k) = EE[G_t given S_t = s, A_t = a] approx 1/N sum_(i=1)^N g^((i)) (s,a)
$

== MC Exploring Starts
MC Basic algorithm can be extended to be more efficient. Consider an episode such as
$
  s_1 longArrow(a_2) s_2 longArrow(a_4) s_1 longArrow(a_2) s_2 longArrow(a_3) s_5 longArrow(a_1) dots
$
MC Basic uses this episode to calculate $actionValue(s_1, a_2)$ since it starts from that. This is called *initial-visit method(first-visit method)*. While we can treat the episode like
$
  s_1 & longArrow(a_2) & s_2 & longArrow(a_4) & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots \
      &                & s_2 & longArrow(a_4) & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots \
      &                &     &                & s_1 & longArrow(a_2) & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots \
      &                &     &                &     &                & s_2 & longArrow(a_3) & s_5 & longArrow(a_1) & dots \
      &                &     &                &     &                &     &                & s_5 & longArrow(a_1) & dots
$
which gives the samples to estimate $actionValue(s_1, a_2),actionValue(s_2, a_4),actionValue(s_2, a_3),actionValue(s_5, a_1),dots$ This is called *every-visit method*
