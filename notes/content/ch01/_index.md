---
title: Reinforcement Learning Basics
linkTitle: Reinforcement Learning Basics
book_number: 1
weight: 100
description: States, actions, rewards, environment dynamics, policies, and the objective of reinforcement learning.
---

## Agent and Environment

Reinforcement learning studies how an agent should interact with an environment. At each step \(t = 0,1,2,\dots\), the agent observes a state \(S_t\), chooses an action \(A_t\), and receives a reward \(R_{t+1}\) together with the next state \(S_{t+1}\):

$$
S_t \xrightarrow{A_t} R_{t+1}, \quad
S_{t+1} \xrightarrow{A_{t+1}} R_{t+2}, \quad
S_{t+2} \xrightarrow{A_{t+2}} R_{t+3}, \quad
\dots
$$

The resulting sequence of states, actions, and rewards is called a *trajectory*.

## State, Action, and Reward

- *State* \(s \in \mathcal{S}\): the information available to the agent when it makes a decision.
- *Action* \(a \in \mathcal{A}(s)\): a choice available to the agent in state \(s\).
- *Reward* \(r \in \mathbb{R}\): a scalar signal describing the immediate outcome of an action.

The environment is the source of rewards and state transitions: it determines what happens after the agent takes an action.

## Environment Dynamics

An environment is described by its transition dynamics, namely the probability of receiving reward \(r\) and moving to state \(s'\) after taking action \(a\) in state \(s\):

$$
p(s', r \mid s, a)
= \mathbb{P}(S_{t+1} = s', R_{t+1} = r \mid S_t = s, A_t = a).
$$

These notes assume the *Markov property*: the next state and reward depend on the past only through the current state and action. The tuple \((\mathcal{S}, \mathcal{A}, p)\) then defines a *Markov decision process* (MDP).

## Policy

A *policy* specifies the agent's behavior. It answers one question: given the current state, which action should be taken? A deterministic policy is a mapping

$$
\pi: \mathcal{S} \to \mathcal{A}, \quad \pi(s) = a.
$$

A stochastic policy assigns a probability to each action:

$$
\pi(a \mid s) = \mathbb{P}(A_t = a \mid S_t = s), \quad
\sum_{a \in \mathcal{A}(s)} \pi(a \mid s) = 1.
$$

The deterministic form is the special case in which one action has probability one.

## Objective

The agent seeks a policy that performs well over the long run. For a discounted return

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots,
$$

the objective is to maximize the expected return \(\mathbb{E}_\pi [G_t]\). The rest of these notes develops tools for evaluating and improving policies.

> [!IMPORTANT] The policy is the final goal
> The final goal is a *policy*: a rule that tells the agent what to do in every state. Everything introduced in the following notes is machinery for constructing, evaluating, or improving such a rule. It is easy to lose sight of this while working with intermediate quantities, so keep the policy in mind as the object we ultimately want.
