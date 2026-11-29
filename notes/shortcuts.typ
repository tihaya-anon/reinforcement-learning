// Shared math shortcuts for notes.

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
