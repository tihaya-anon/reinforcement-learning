---
title: Glossary
description: Key terms used throughout the book.
weight: 1700
book_kind: glossary
breadcrumbs: false
---

This glossary gives short definitions of the main terms used in the book.

### Action

A choice made by the agent in a state. In a finite MDP, an action is an element of the action set \(\mathcal{A}(s)\).

### Advantage

The advantage function is \(A_\pi(s,a)=q_\pi(s,a)-v_\pi(s)\). It measures how much better an action is than the average action at a state. See [Actor-Critic](/ch10/).

### Agent

The decision maker that observes states, selects actions, and receives rewards.

### Bellman equation

A recursive equation relating the value of a state or state–action pair to the values of successor states. See [Bellman Equation](/ch02/).

### Bellman optimality equation

The Bellman equation for optimal values, with a maximum over actions. See [Bellman Optimality Equation](/ch03/).

### Discount factor

A number \(\gamma\in[0,1)\) that down-weights future rewards in the return.

### GAE

Generalized advantage estimation, an exponentially weighted average of \(n\)-step advantage estimates controlled by \(\lambda\). See [Generalized Advantage Estimation](/ch11/).

### KL divergence

A measure of how one probability distribution differs from another. In RLHF it keeps the policy close to a reference policy.

### Markov decision process

A model of sequential decision making with states, actions, rewards, and transition probabilities. See [Reinforcement Learning Basics](/ch01/).

### Monte Carlo method

A method that estimates values by averaging returns from sampled episodes. See [Monte Carlo Method](/ch05/).

### Policy

A distribution over actions conditioned on a state, \(\pi(a\mid s)\), or a deterministic mapping from states to actions.

### Policy gradient

The gradient of an objective with respect to policy parameters, estimated with the log-derivative trick. See [Policy Gradient Methods](/ch09/).

### PPO

Proximal policy optimization, a policy-gradient method that limits policy change with a clipped importance ratio or a KL penalty. See [Proximal Policy Optimization](/ch12/).

### Q-learning

An off-policy temporal-difference method that estimates optimal action values. See [Temporal-Difference Learning](/ch07/).

### Reference policy

A frozen copy of the supervised fine-tuned model used as the KL reference in RLHF. See [PPO for Large Language Models](/ch13/).

### Return

The discounted sum of future rewards, \(G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}\).

### Reward

A scalar signal received after an action; the objective is usually to maximize expected return.

### Reward model

A model trained to score complete responses, used as the reward signal in RLHF. See [PPO for Large Language Models](/ch13/).

### RLHF

Reinforcement learning from human feedback, the pipeline that fine-tunes a language model with a reward model and PPO.

### Sarsa

An on-policy temporal-difference method for action values. See [Temporal-Difference Learning](/ch07/).

### State

The information available to the agent at a decision point.

### State value

The expected return starting from a state under a policy, \(v_\pi(s)\).

### Temporal-difference learning

A bootstrapping method that updates value estimates from one-step targets. See [Temporal-Difference Learning](/ch07/).

### Value iteration

A dynamic-programming method that combines policy improvement and truncated policy evaluation. See [Value Iteration and Policy Iteration](/ch04/).
