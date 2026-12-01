#import "../common/prelude.typ": *

#show: conf

= Deep Q-Learning

#remark("Prerequisite")[
  This chapter assumes basic machine learning, especially neural networks and gradient descent.
]

Recall from the TD learning notes that Q-learning aims to solve the Bellman optimality equation (BOE):
$
  q(s, a) = EE[R_(t+1) + gamma max_(a') q(S_(t+1), a') given S_t = s, A_t = a].
$ <eq:dqn-boe>
In the tabular case, the state–action space is finite, so $q$ can be stored as a table indexed by $(s, a)$—the $q$-table. In deep Q-learning, we instead treat $q$ as a function and approximate it with a neural network.

To do so, we parameterize the action value by weights $w$:
$
  q_w (s, a) approx q(s, a).
$ As before, write $S = S_t$, $S' = S_(t+1)$, and so on. The BOE becomes
$
  q_w (s, a) = EE[R + gamma max_(a') q_w (S', a') given S = s, A = a].
$
Equivalently, the expected TD error is zero:
$
  EE[R + gamma max_(a') q_w (S', a') - q_w (S, A)] = 0,
$
where the outer expectation is over $(S, A, R, S')$. This suggests the loss function
$
  J(w) = EE[(R + gamma max_(a') q_w (S', a') - q_w (S, A))^2].
$ <eq:dqn-loss>
Here $a' in cal(A)(S')$.

The loss contains $w$ both in $q_w (S, A)$ and in the target $max_(a') q_w (S', a')$. Differentiating through the target is expensive and unstable. To avoid it, we use two networks:
- The #key("main network") $q_w (s, a)$ is the network being trained.
- The #key("target network") $q_(w_T) (s, a)$ is a delayed copy used to form the target.

Treating $w_T$ as constant, rewrite the loss as
$
  J(w) = EE[(R + gamma max_(a') q_(w_T) (S', a') - q_w (S, A))^2].
$ <eq:dqn-loss-target>
Now the gradient is straightforward:
$
  nabla_w J(w) = -2 EE[(R + gamma max_(a') q_(w_T) (S', a') - q_w (S, A)) nabla_w q_w (S, A)].
$
Training the two networks relies on two important techniques.

== Main Update and Target Update

=== Main Update

- Draw a mini-batch of transitions ${(s, a, r, s')}$ from the replay buffer (explained below).
- For each transition, compute the target
  $
    y_T := r + gamma max_(a') q_(w_T) (s', a').
  $
  This gives a mini-batch of regression targets ${(s, a, y_T)}$.
- Train the main network on this mini-batch by minimizing $(y_T - q_w (s, a))^2$.

=== Target Update

After training the main network on the batch, copy its weights to the target network:
$
  w_T <- w.
$
The target network is then used to form the targets in later updates.

== Experience Replay

- Collect experience samples by interacting with the environment using a behavior policy (for example, an $epsilon$-greedy policy based on the main network).
- Store the transitions in a replay buffer
  $
    cal(B) := {(s, a, r, s')}.
  $
- At each training step of the main network, draw a mini-batch uniformly at random from the replay buffer.
- This uniform sampling procedure is called *experience replay*.
