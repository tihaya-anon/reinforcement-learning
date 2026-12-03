// Whether chapters should render their own appendix when compiled standalone.
// main.typ sets this to false and includes the combined appendix instead.
#let chapter-appendix-enabled = state("chapter-appendix-enabled", true)

#let chapter-appendix(body) = [
  #pagebreak()
  #set heading(numbering: "A.1")
  #counter(heading).update(0)
  = Appendix
  #set text(size: 9pt)
  #set par(leading: 0.62em, spacing: 0.75em)
  #body
]
