#import "common/prelude.typ": *

#show: conf

#set document(title: "Reinforcement Learning Notes")

#align(center)[
  #v(4cm)
  #text(size: 24pt, weight: "bold")[Reinforcement Learning Notes]
  #v(1em)
  #text(size: 12pt)[
    From Bellman equations to deep Q-learning
  ]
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

#pagebreak()
#include "chapters/appendix.typ"
