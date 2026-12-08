#import "common/prelude.typ": *

#show: conf

#chapter-appendix-enabled.update(false)

#set document(title: "Reinforcement Learning Notes")

#align(center)[
  #v(4cm)
  #text(size: 24pt, weight: "bold")[Reinforcement Learning Notes]
]

#pagebreak()
#outline(title: "Contents", indent: auto)
#pagebreak()

#include "chapters/reinforcement-learning-basics.typ"
#include "chapters/bellman-equation.typ"
#include "chapters/value-iteration-and-policy-iteration.typ"
#include "chapters/monte-carlo-method.typ"
#include "chapters/robbins-monro-algorithm.typ"
#include "chapters/temporal-difference-learning.typ"
#include "chapters/deep-q-learning.typ"
#include "chapters/policy-gradient-methods.typ"
#include "chapters/actor-critic.typ"
#include "chapters/generalized-advantage-estimation.typ"
#include "chapters/proximal-policy-optimization.typ"
#include "chapters/ppo-for-llm.typ"

#pagebreak()
#include "chapters/appendix.typ"
