// Shared palette for notes.
//
// Typst has no CSS media queries. Tinymist exposes the preview theme through
// sys.inputs["x-preview"], so the palette follows that theme during preview.
#let preview-args = json(bytes(sys.inputs.at("x-preview", default: "{}")))
#let preview-theme = preview-args.at("theme", default: "light")

// Light theme: off-white paper and near-black ink instead of pure #fff/#000.
#let light-palette = (
  bg: rgb("#fafafa"),
  fg: rgb("#212121"),
  key: rgb("#2563eb"),    // vivid blue: main quantities and results
  warm: rgb("#b45309"),   // amber: intermediate terms
  muted: rgb("#64748b"),  // slate: annotations
  rule: rgb("#cbd5e1"),   // light rules and borders
)

// Dark theme: Material's #121212 base with softened, lightened accents.
#let dark-palette = (
  bg: rgb("#121212"),
  fg: rgb("#e6e6e6"),
  key: rgb("#8ab4f8"),    // light blue: main quantities and results
  warm: rgb("#e3b341"),   // warm yellow: intermediate terms
  muted: rgb("#a0a0a0"),  // grey: annotations
  rule: rgb("#5b6470"),   // visible borders on dark surfaces (>= 3:1)
)

#let palette = if preview-theme == "dark" { dark-palette } else { light-palette }

// Page and text colors used by config.typ.
#let page-fill = palette.bg
#let text-fill = palette.fg

// Semantic helpers
#let key(body) = text(fill: palette.key, body)
#let warm(body) = text(fill: palette.warm, body)
#let muted(body) = text(fill: palette.muted, body)
