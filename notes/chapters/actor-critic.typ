#import "../common/prelude.typ": *

#show: conf

= Actor-critic

In policy gradient methods, we introduce the simplest gradient-ascent algorithm #key("REINFORCE"), where its action value $q_pi$ is estimated via Monte Carlo. Recall the whole class, just after Monte Carlo method, we introduce TD learning. So if we use TD learning to estimate $q_pi$, then we build the simplest actor-critic, #key("Q Actor-Critic") (QAC).

#procedure[
  + *Initialization*: policy function $pi_theta (a given s)$ with parameter $theta$; action value function $actionValue(s, a, policy: w)$ with parameter $w$; discount factor $gamma in (0,1)$; learning rate $alpha_theta, alpha_w > 0$.
  + *For each episode*:
    - Generate $a_t$ following $pi_theta_t (a given s_t)$, observe $r_(t+1), s_(t+1)$, generate $a_(t+1)$ following $pi_theta_t (a given s_(t+1))$.
      - Actor (policy update):
        $
          theta_(t+1) = theta_t + alpha_theta gradientTheta ln pi_theta_t (a_t given s_t) q_w_t (s_t, a_t)
        $
      - Critic (policy evaluation):
        $
          w_(t+1) = w_t + alpha_w [r_(t+1) + gamma q_w_t (s_(t+1), a_(t+1)) - q_w_t (s_t, a_t) ] gradient_w q_w_t (s_t, a_t)
        $
]

== Advantage Actor-critic (A2C)
Based on the property #key("baseline invariance") below
$
  EE_(S tilde.op eta, A tilde.op pi)[ gradientTheta ln pi_theta (A given S) actionValue(S, A) ] = EE_(S tilde.op eta, A tilde.op pi)[ gradientTheta ln pi_theta (A given S) (actionValue(S, A) - key(b(S)))]
$
where $b: cal(S) arrow RR$. Quickly prove that $EE_(S tilde.op eta, A tilde.op pi)[ gradientTheta ln pi_theta (A given S) b(S) ] = 0$

$
  EE_(S tilde.op eta, A tilde.op pi)[ gradientTheta ln pi_theta (A given S) b(S) ] &= sum_(s in cal(S)) eta(s) sum_(a in cal(A)) pi_theta (a given s) gradientTheta ln pi_theta (a given s) b(s) \
  &= sum_(s in cal(S)) eta(s) sum_(a in cal(A)) gradientTheta pi_theta (a given s) b(s) \
  &= sum_(s in cal(S)) eta(s) b(s) sum_(a in cal(A)) gradientTheta pi_theta (a given s) \
  &= sum_(s in cal(S)) eta(s) b(s) gradientTheta sum_(a in cal(A)) pi_theta (a given s) \
  &= sum_(s in cal(S)) eta(s) b(s) gradientTheta 1 \
  &=0
$
we know that we can add any baseline without touch the expectation. Though a baseline do nothing to $EE$, it helps to reduce $var$ for that $tr[var(X)] = EE[X^T X] - macron(x)^T macron(x)$ where $X$ can be a vector and $macron(x) = EE[X]$. Since $EE[X]$ is baseline invariant, we now analyse how baseline effects $EE[X^T X]$. Here $X = gradientTheta ln pi_theta (A given S) (actionValue(S, A) - b(S))$
$
  EE[X^T X] & = EE [(gradientTheta ln pi_theta)^T (gradientTheta ln pi_theta) (actionValue(S, A) - b(S))^2] \
            & = EE [norm(gradientTheta ln pi_theta)^2 (actionValue(S, A) - b(S))^2]
$
hence, a baseline $b(S)$ which is close to $actionValue(S, A)$ is helpful to reduce the variance, and therefore improve the performance of ML optimizers since they based on sampling. By the trade-off between the calculation of optimal $b(S)$ and simplicity, we choose $stateValue(S)$ as $b(S)$, which gives us the TD error in approximation below
$
  delta_t = q_t (s_t, a_t) - v_t (s_t) approx r_(t+1) + gamma v_t (s_(t+1)) - v_t (s_t)
$
This approximation is reasonable because
$
  EE[actionValue(S, A) - stateValue(S) given S=s_t, A=a_t] = EE[R + gamma stateValue(S') - stateValue(S) given S=s_t, A=a_t]
$
furthermore, by such substitution we only need one network to approximate $stateValue(s)$ rather than two networks for $actionValue(s, a)$ and $stateValue(s)$. This $actionValue(S, A) - stateValue(S)$ is called the #key("advantage function") because it describes what advantage the agent can gain under state $S$ if it takes action $A$. By using the TD error in (.), we have the algorithm below

#procedure[
  + *Initialization*: policy function $pi_theta (a given s)$ with parameter $theta$; state value function $stateValue(s, policy: w)$ with parameter $w$; discount factor $gamma in (0,1)$; learning rate $alpha_theta, alpha_w > 0$.
  + *For each episode*:
    - Generate $a_t$ following $pi_theta_t (a given s_t)$, observe $r_(t+1), s_(t+1)$.
      - Advantage (TD error)
        $
          delta_t = r_(t+1) + gamma v_w_t (s_(t+1)) - v_w_t (s_t)
        $
      - Actor (policy update):
        $
          theta_(t+1) = theta_t + alpha_theta delta_t gradientTheta ln pi_theta_t (a_t given s_t)
        $
      - Critic (policy evaluation):
        $
          w_(t+1) = w_t + alpha_w delta_t gradient_w v_w_t (s_t)
        $
]

== Off-policy Actor-critic
Policy gradient is on-policy for its gradient is $gradientTheta J(theta) = EE_(S tilde.op eta, A tilde.op pi) [*]$. While with the help of #key("improtance sampling"), we can convert it to off-policy.

=== Importance Sampling
Considering there are samples ${x_i}$ generated under distribution $p_a$, but we want to estimate $E_(X tilde.op p_b)[X]$ whose distribution is $p_b$, how to do?
Note that
$
  key(EE_(X tilde.op p_b)[X]) = sum_x p_b (x) x = sum_x p_a (x) (p_b (x)) / (p_a (x)) x = key(EE_(X tilde.op p_a)[f(X)])
$
where $f(x) = x p_b (x) / p_a (x)$. Thus, we can get $EE_(X tilde.op p_b)[X]$ via $EE_(X tilde.op p_a)[f(X)]$. Now how to estimate $EE_(X tilde.op p_a)[f(X)]$?
$
  macron(f) & = 1/n sum_(i=1)^n f(x_i), quad text("where") x_i tilde.op p_a \
  macron(f) & arrow EE_(X tilde.op p_a)[f(X)], quad text("as") n arrow infinity
$
This is called #key("importance sampling"), and $p_b (x) / p_a (x)$ is called the #key("importance weight").

== The Algo
Under the improtance sampling, we have the policy gradient below
$
  gradientTheta J(theta) & = EE_(S tilde.op eta, warm(A tilde.op pi)) [ gradientTheta ln pi_theta (A given S) actionValue(S, A) ] \
  & = EE_(S tilde.op eta, warm(A tilde.op beta)) [ key((pi_theta (A given S))/(beta(A given S))) gradientTheta ln pi_theta (A given S) actionValue(S, A) ]
$
where $pi$ is the target policy and $beta$ is the behavior policy. Proof is simple by repalcing $pi(A given S)$ with $beta(A given S) / pi(A given S) dot pi(A given S)$ in the procedure proving $gradientTheta J(theta) & = EE_(S tilde.op eta, A tilde.op pi) [ gradientTheta ln pi_theta (A given S) actionValue(S, A) ]$. Hence the algo is

#procedure[
  + *Initialization*: behavior policy $beta(a given s)$; target policy function $pi_theta (a given s)$ with parameter $theta$; state value function $stateValue(s, policy: w)$ with parameter $w$; discount factor $gamma in (0,1)$; learning rate $alpha_theta, alpha_w > 0$.
  + *For each episode*:
    - Generate $a_t$ following $beta (a given s_t)$, observe $r_(t+1), s_(t+1)$.
      - Advantage (TD error)
        $
          delta_t = r_(t+1) + gamma v_w_t (s_(t+1)) - v_w_t (s_t)
        $
      - Actor (policy update):
        $
          theta_(t+1) = theta_t + alpha_theta (pi_theta (a_t given s_t))/(beta(a_t given s_t)) delta_t gradientTheta ln pi_theta_t (a_t given s_t)
        $
      - Critic (policy evaluation):
        $
          w_(t+1) = w_t + alpha_w (pi_theta (a_t given s_t))/(beta(a_t given s_t)) delta_t gradient_w v_w_t (s_t)
        $
]

#context if chapter-appendix-enabled.get() {
  chapter-appendix(include "appendix/policy-gradient-methods.typ")
}
