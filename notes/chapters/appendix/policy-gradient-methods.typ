== Proof of the Poisson Equation Solution <app:pg-poisson>

Assume that $P_pi$ is irreducible. By the Perron–Frobenius theorem, its
eigenvalue $1$ is simple, so
$
  ker(I - P_pi) = op("span") lr({bold(1)}),
$
and, by the rank–nullity theorem,
$
  op("rank")(I - P_pi) = abs(cal(S)) - 1.
$

Although $I - P_pi$ is singular, the matrix
$
  A := I - P_pi + bold(1) d_pi^T
$
is invertible. To see this, recall that the stationary distribution $d_pi$
satisfies
$
  d_pi^T P_pi = d_pi^T,
  quad d_pi^T bold(1) = 1.
$
It follows that
$
  d_pi^T A
  & = d_pi^T (I - P_pi + bold(1) d_pi^T) \
  & = d_pi^T - d_pi^T + d_pi^T \
  & = d_pi^T.
$ <eq:pg-fm-property>

Suppose that $A x = bold(0)$. Premultiplying both sides by $d_pi^T$ yields
$
  d_pi^T A x = d_pi^T x = 0.
$
Substituting this into $A x = bold(0)$ gives
$
  (I - P_pi) x = bold(0).
$
Since $ker(I - P_pi) = op("span") lr({bold(1)})$, there exists some $c in RR$
such that $x = c bold(1)$. However,
$
  d_pi^T x = c d_pi^T bold(1) = c = 0.
$
Therefore, $x = bold(0)$, implying that $ker(A) = lr({bold(0)})$. Thus, $A$ is
invertible.

The vector $v_pi^* = A^(-1) r_pi$ was verified in the main text to be a
particular solution of the Poisson equation. It remains to describe all
solutions. The general solution of a nonhomogeneous linear system is the sum of
a particular solution and the general solution of the corresponding homogeneous
system. Since the null space of $I - P_pi$ is $op("span") lr({bold(1)})$, the
general solution is
$
  v_pi = v_pi^* + c bold(1),
  quad c in RR.
$
Equivalently,
$
  v_pi = (I - P_pi + bold(1) d_pi^T)^(-1) r_pi
  + c bold(1),
  quad c in RR.
$
Thus, the Poisson equation admits infinitely many solutions, and the
differential value function is unique up to an additive constant.
