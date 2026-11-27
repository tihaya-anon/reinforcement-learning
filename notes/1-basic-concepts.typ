#import "config.typ"

= Lecture 1: Basic Concepts in Reinforcement Learning

== A grid-world example

// pic
// s 0 0
// 0 0 f
// f 0 t

An illustrative example used throughout this course:
- Grid of cells: Accessible/forbidden/target cells, boundary.
- Given any starting area, find a 'good' way to the target.
- How to define 'good' ? Avoid forbidden cells, detours, or boundary.

== State

/ State: The status of the agent with respect to the environment 