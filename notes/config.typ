// 统一笔记样式。用法：
//   #import "config.typ": conf
//   #show: conf
//
// 条件概率竖线：作为关系符，两侧有标准数学间距。
// 用法：$ p(r given s, a) $
#let given = math.class("relation", "|")

#let conf(body) = {
  set page(margin: 18mm, numbering: "1")

  set text(
    font: ("STIX Two Text", "Liberation Serif"),
    size: 10pt,
    lang: "en",
    hyphenate: true,
  )

  set par(justify: true, leading: 0.66em, spacing: 0.9em)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")

  show math.equation: set text(font: "STIX Two Math")

  body
}
