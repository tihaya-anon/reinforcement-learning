#import "../common/prelude.typ": *

#show: conf

#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix

#set text(size: 9pt)
#set par(leading: 0.62em, spacing: 0.75em)

#include "appendix/bellman-equation.typ"
#include "appendix/policy-gradient-methods.typ"
#include "appendix/generalized-advantage-estimation.typ"
