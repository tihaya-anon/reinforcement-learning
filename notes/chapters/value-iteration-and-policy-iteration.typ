#import "../common/prelude.typ": *

#show: conf

= Value Iteration and Policy Iteration

== Value Iteration (VI)
Recall BOE
$
  key(v) = max_pi (r_pi + gamma P_pi key(v))
$
The *contraction mapping theorem* suggests an iterative algorithm:
$
  key(v_(k+1)) = f(v_k) = max_pi (r_pi + gamma P_pi v), quad k = 0,1,2 dots
$
This iteration can be decomposed into two steps. Here PIM denotes the greedy policy improvement step; the L4 slides call this operation a policy update.
- *Step 1: policy improvement (PIM).* This step solves
$ pi_(k+1) = arg max_pi (r_pi + gamma P_pi v_k) $
where $v_k$ is given.
- *Step 2: value update (VU).* This step computes
$ key(v_(k+1)) = r_pi_(k+1) + gamma P_pi_(k+1) v_k $
Initialize with a guess $v_0$.

== VI - Elementwise Form

=== Step 1: policy improvement
$
  pi_(k+1) = arg max_pi (r_pi + gamma P_pi v_k) \
  arrow.l.r.double pi_(k+1)(s) = arg max_pi sum_a pi(a given s) warm(underbrace([sum_r p(r given s, a)r + gamma sum_s' p(s' given s, a) key(v_k (s'))], warm(actionValue(s, a, policy: k)))), quad s in cal(S)
$
The optimal policy is
$
  pi_(k+1) (a given s) = cases(
    1 quad a = a_k^*(s),
    0 quad a eq.not a_k^*(s)
  )
$
where $a_k^*(s) = arg max_a q_k (a,s)$. $pi_(k+1)$ is called a *greedy policy*.

=== Step 2: value update
$
  key(v_(k+1)) = r_pi_(k+1) + gamma P_pi_(k+1) v_k \
  arrow.l.r.double key(v_(k+1)(s)) = sum_a pi_(k+1) (a given s) warm(underbrace([sum_r p(r given s, a)r + gamma sum_s' p(s' given s, a) key(v_k (s'))], warm(actionValue(s, a, policy: k)))), quad s in cal(S)
$
Because $pi_(k+1)$ is greedy, this simplifies to
$
  key(v_(k+1)(s)) = max_a warm(q_k (a,s))
$

=== Procedure Summary
$
  key(v_k (s)) longArrow("PIM") pi_(k+1) (a given s) longArrow("VU") key(v_(k+1) (s)) longArrow("PIM") dots
$

== Policy Iteration (PI)
Recall Bellman Equation
$
  key(v_pi) = r_pi + gamma P_pi v_pi
$
Given a $pi$, we can get its state value $v_pi$ by solving the Bellman Equation. Policy iteration starts here.
- *Step 1: policy evaluation (PE).* This step computes the state value of $pi_k$
$
  key(v_pi_k) = r_pi_k + gamma P_pi_k v_pi_k
$
where $pi_k$ is given.

- *Step 2: policy improvement (PIM).*
$
  pi_(k+1) = arg max_pi (r_pi + gamma P_pi v_pi_k)
$

== PI - Elementwise Form
=== Step 1: policy evaluation
$
  key(v_(pi_k)^((j+1))) = r_pi_k + gamma P_pi_k v_(pi_k)^((j)), quad j = 0,1,2 dots \
  arrow.l.r.double key(v_(pi_k)^((j+1)) (s)) = sum_a pi_k (a given s) [ sum_r p(r given s, a)r + gamma sum_s' p(s' given s, a) v_(pi_k)^((j)) (s')], quad s in cal(S)
$
Stop when $j$ is sufficiently large or $norm(v_(pi_k)^((j+1)) - v_(pi_k)^((j)))$ is sufficiently small.

=== Step 2: policy improvement
$
  pi_(k+1) = arg max_pi (r_pi + gamma P_pi v_pi_k) \
  arrow.l.r.double pi_(k+1) (s) = arg max_pi sum_a pi(a given s) warm(underbrace([sum_r p(r given s,a)r + gamma sum_s' p(s' given s,a) key(v_pi_k (s'))], warm(actionValue(s, a, policy: pi_k)))), quad s in cal(S)
$
The resulting greedy policy is
$
  pi_(k+1) (a given s) = cases(
    1 quad a = a_k^*(s),
    0 quad a eq.not a_k^*(s)
  )
$
where $a_k^*(s) = arg max_a actionValue(s, a, policy: pi_k)$.

=== Procedure Summary
$
  pi_k longArrow("PE") key(v_pi_k) longArrow("PIM") pi_(k+1) longArrow("PE") dots
$

== Truncated Policy Iteration (TPI)

=== Compare VI and PI
The two algorithms are closely related:
$
  text("PI")&: pi_0 longArrow("PE") &v_pi_0 &longArrow("PIM") &pi_1 &longArrow("PE") &v_pi_1 &longArrow("PIM") &pi_2 &longArrow("PE") &v_pi_2 &longArrow("PIM") dots\
  text("VI")&: &v_0 &longArrow("PIM") &pi'_1 &longArrow("VU") &v_1 &longArrow("PIM") &pi'_2 &longArrow("VU") &v_2 &longArrow("PIM") dots
$
More precisely:
#text(size: 9pt)[
  #note-table(
    columns: (auto, 1fr, 1fr, 1fr),
    table.header(
      [],
      [#hcell[PI]],
      [#hcell[VI]],
      [#hcell[Comments]],
    ),
    // Row
    [#mcell($1) text("Policy")$)],
    [#mcell($pi_0$)],
    [#tcell[-]],
    [],
    // Row
    [#mcell($2) text("Value")$)],
    [#mcell($v_pi_0 = r_pi_0 + gamma P_pi_0 v_pi_0$)],
    [#mcell($v_0 = v_pi_0$)],
    [],
    // Row
    [#mcell($3) text("Policy")$)],
    [#mcell($pi_1 = arg max_pi (r_pi + gamma P_pi v_pi_0)$)],
    [#mcell($pi_1 = arg max_pi (r_pi + gamma P_pi v_0)$)],
    [#tcell[The two policies are the same]],
    // Row
    [#mcell($4) text("Value")$)],
    [#mcell($key(v_pi_1 = r_pi_1 + gamma P_pi_1 v_pi_1)$)],
    [#mcell($key(v_1 = r_pi_1 + gamma P_pi_1 v_0)$)],
    [#mcell($v_pi_1 gt.eq v_1 text("since") v_pi_1 gt.eq v_pi_0$)],
    // Row
    [#mcell($5) text("Policy")$)],
    [#mcell($pi_2 = arg max_pi (r_pi + gamma P_pi v_pi_1)$)],
    [#mcell($pi_2 = arg max_pi (r_pi + gamma P_pi v_1)$)],
    [],
    // Row
    [#mcell($dots.v$)],
    [#mcell($dots.v$)],
    [#mcell($dots.v$)],
    [#mcell($dots.v$)],
  )
]
Initializing with $v_0 = v_pi_0$, VI and PI differ at step $4$. More specifically, consider the step of #key("solving") $key(v_pi_1 = r_pi_1 + gamma P_pi_1 v_pi_1)$:
$
                                                           v_(pi_1)^((0)) & = v_0 \
            text("VI") arrow.l.long warm(v_1) arrow.l.long v_(pi_1)^((1)) & = r_pi_1 + gamma P_pi_1 v_(pi_1)^((0)) \
                                                           v_(pi_1)^((2)) & = r_pi_1 + gamma P_pi_1 v_(pi_1)^((1)) \
                                                                          & dots.v \
   text("TPI") arrow.l.long warm(macron(v)_1) arrow.l.long v_(pi_1)^((j)) & = r_pi_1 + gamma P_pi_1 v_(pi_1)^((j-1)) \
                                                                          & dots.v \
  text("PI") arrow.l.long warm(v_pi_1) arrow.l.long v_(pi_1)^((infinity)) & = r_pi_1 + gamma P_pi_1 v_(pi_1)^((infinity))
$

- *VI* computes #key("once").
- *PI* computes #key("an infinite number of iterations").
- *TPI* computes #key("a finite number of iterations") (say $j$). The remaining iterations from $j$ to $infinity$ are truncated.

== Unified View

In VI, the update
$
  key(v_(k+1)) = r_pi_(k+1) + gamma P_pi_(k+1) v_k
$
was previously called a *value update*. Comparing it with the table above, however, reveals that it is actually a policy evaluation of $pi_(k+1)$: it solves the Bellman equation by iteration, but performs only *one* iteration. We therefore also call this step *policy evaluation*. It follows that VI and TPI are simply _weak_ (truncated) versions of PI: all three alternate between the same two operations.
$
  key(v_k) longArrow("PIM") pi_(k+1) longArrow("PE") key(v_(k+1)) longArrow("PIM") dots
$

Policy improvement consists of two substeps. Given the current state value $v_k$, we first compute the action value
$
  warm(q_k (s,a)) = sum_r p(r given s,a) r + gamma sum_(s') p(s' given s,a) key(v_k (s')), quad forall (s,a) in cal(S) times cal(A),
$
and then act greedily:
$
  pi_(k+1)(a given s) = cases(
    1 quad & a = a_k^*(s),
    0 quad & a eq.not a_k^*(s)
  ), quad a_k^*(s) = arg max_a warm(q_k (s,a)).
$

#procedure[
  + *Initialization.* Choose an arbitrary state value $v_0$ for every state.
  + *Policy improvement (PIM).* Form $warm(q_k)$ from $key(v_k)$, then act greedily with respect to it.
  + *Policy evaluation (PE).* Evaluate the resulting policy $pi_(k+1)$ by computing its state value:
    - *VI*: one iteration;
    - *TPI*: $warm(j)$ iterations, with the remainder truncated;
    - *PI*: infinitely many iterations.
  + *Repeat.* Set $k arrow.l k+1$ and return to policy improvement.
  + *Termination.* Stop when the iteration budget is exhausted (VI, TPI), or when the state value or the policy has converged (PI).
]

#remark("A remark on greedy policies")[
  Every policy in this note is greedy: at each state it takes the action with the largest action value. This is a convenient assumption, not a universal rule---later we will encounter policies that deliberately randomize their actions. Before then, it is worth pausing to ask why a policy *must* always choose the best $warm(q)$. The action value is only an estimate, and it is recomputed at every iteration; is the action that currently looks best really the one we should commit to?
]
