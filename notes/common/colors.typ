// Shared palette for notes.
#let palette = (
  key: rgb("#2563eb"),    // vivid blue: main quantities and results
  warm: rgb("#b45309"),   // amber: intermediate terms
  muted: rgb("#64748b"),  // slate: annotations
  rule: rgb("#cbd5e1"),   // light rules and borders
)

// Semantic helpers
#let key(body) = text(fill: palette.key, body)
#let warm(body) = text(fill: palette.warm, body)
#let muted(body) = text(fill: palette.muted, body)
