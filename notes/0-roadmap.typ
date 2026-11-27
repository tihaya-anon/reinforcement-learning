#import "config.typ"

= Chapter 0 Overview

== Roadmap

- Fundamental Tools
  - Ch1: Basic Concepts
  - Ch2: Bellman Equation
  - Ch3: Bellman Optimality Equation
- Algorithms / Methods
  - Ch4: Value Iteration & Policy Iteration
  - _model-based → model-free_ Ch5: Monte Carlo Learning
  - Ch6: Stochastic Approximation
  - _non-incremental → incremental_ Ch7: Temporal-Difference Learning
  - _tabular → function approximation_ Ch8: Value Function Approximation
  - _value-based → policy-based_ Ch9: Policy Gradient Methods
  - _policy-based + value-based_ Ch10: Actor-Critic Methods

== Contents

=== Ch1: Basic Concepts

- Concepts: state, action, reward, return, episode, policy,...
- Grid-world examples
- Markov decision process (MDP)
- Fundamental concepts, widely used later

=== Ch2: Bellman Equation

- One concept: state value
  $ v_pi (s) = EE[G_t|S_t=s] $
- One tool: Bellman equation
  $ v_pi = r_pi + gamma P_pi v_pi $
- Policy evaluation, widely used later

=== Ch3: Bellman Optimality Equation

- A special Bellman equation
- Two concepts: optimal policy $pi^*$ & optimal state value
- One tool: Bellman optimality equation
  $ v = max_pi (r_pi + gamma P_pi v) = f(v) $
+ Fixed-point theorem
+ Fundamental problems
+ An algorithm solving the equation
- Optimality, widely used later

=== Ch4: Value Iteration & Policy Iteration

- First algorithms for optimal policies
- Three algorithms:
  + Value Iteration (VI)
  + Policy Iteration (PI)
  + Truncated PI
- Policy update and value update, widely used later
- Need the environment model

=== Ch5: Monte Carlo Learning

- *Gap*: how to do model-free learning?
- Mean estimation with sampling data
  $ EE[X] approx macron(x) = 1/n sum_(i=1)^n x_i $
- First model-free RL algorithms
- Algorithms:
  + MC Basic
  + MC Exploring Starts
  + MC $epsilon.alt$-greedy

=== Ch6: Stochastic Approximation

- *Gap*: from non-incremental to incremental
- Mean estimation
- Algorithms:
  + Robbins-Monro (RM) algorithm
  + Stochastic gradient descent (SGD)
  + SGD, BGD, MBGD
- Incremental manner and SGD, widely used later

=== Ch7: Temporal-Difference Learning

- Classic RL algorithms
- Algorithms:
  + TD learning of state values
  + Sarsa: TD learning of action values
  + Q-learning: TD learning of optimal action values
    - on-policy & off-policy
  + Unified point of view

=== Ch8: Value Function Approximation

- *Gap*: tabular representation to function representation
- Algorithms:
  + State value estimation with value function approximation (VFA):
    $ min_w J(w) = EE[v_pi (S) - hat(v)(S,w)] $
  + Sarsa with VFA
  + Q-learning with VFA
  + Deep Q-learning
- Neural networks come into RL

=== Ch9: Policy Gradient Methods

- *Gap*: from value-based to policy-based
- Contents:
  + Metrics to define optimal policies:
    $ J(theta) = macron(v)_pi, macron(r)_pi $
  + Policy gradient:
    $ nabla J(theta) = EE[nabla_theta ln pi(A|S, theta) q_pi (S, A)] $
  + Gradient-ascent algorithm (REINFORCE):
    $ theta_(t+1) = theta_t + alpha nabla_theta ln pi(a_t|s_t, theta_t) q_t (s_t, a_t) $

=== Ch10: Actor-Critic Methods

- *Gap*: policy-based + value-based
  $ theta_(t+1) = theta_t + alpha nabla_theta ln pi(a_t|s_t, theta_t) text(std.blue, q_t (s_t, a_t)) $
- Algorithms:
  + The simplest actor-critic (QAC)
  + Advantage actor-critic (A2C)
  + Off-policy actor-critic
    - Importance sampling
  + Deterministic actor-critic (DPG)
