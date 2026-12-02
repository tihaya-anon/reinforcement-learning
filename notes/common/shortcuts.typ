// Shared math shortcuts and callouts for notes.

#import "colors.typ": palette

// Conditional-probability bar with relation spacing.
#let given = math.class("opening", "|")

// Long transition arrow with an action label above it.
#let longArrow(label) = math.class(
  "relation",
  math.attach(sym.arrow.r.long, t: label),
)

// State value v_pi(s) and action value q_pi(s, a).
#let stateValue(state, policy: $pi$) = $v_(#policy)(#state)$
#let actionValue(state, action, policy: $pi$) = $q_(#policy)(#state, #action)$

#let var = text("Var")

// Highlighted aside with a title and a colored left rule.
#let remark(title, body) = block(
  breakable: false,
  stroke: (left: 3pt + palette.warm),
  inset: (left: 1em, y: 0.7em),
  above: 1em,
  below: 1em,
)[
  #block(below: 0.6em)[
    #text(weight: "bold")[#title]
  ]
  #body
]

// Boxed procedure with a title, kept together on one page.
#let procedure(title: "Procedure", body) = block(
  breakable: false,
  stroke: (left: 2pt + palette.rule),
  inset: (left: 1em, y: 0.6em),
  above: 1em,
  below: 1em,
)[
  #block(below: 0.4em)[
    #text(weight: "bold")[#title]
  ]
  #body
]

#let gradientTheta = $gradient_theta$

// Display-math cell for tables: block equation, no number, centered.
#let mcell(body) = align(center, math.equation(block: true, numbering: none, body))

// Header cell: bold and centered.
#let hcell(body) = align(center, strong(body))

// Text cell: left-aligned; the table handles vertical centering.
#let tcell(body) = align(left, body)

// Shared table wrapper: consistent rules, padding, and vertical centering.
#let note-table(..args) = table(
  stroke: palette.rule,
  inset: (x: 0.55em, y: 0.5em),
  align: horizon,
  ..args,
)
