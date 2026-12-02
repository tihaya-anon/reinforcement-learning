#import "colors.typ": palette, page-fill, text-fill

// 统一笔记样式。用法：
//   #import "config.typ": conf
//   #show: conf
#let conf(body) = {
  set page(margin: 18mm, numbering: "1")

  set text(
    font: ("STIX Two Text", "Liberation Serif"),
    size: 14pt,
    lang: "en",
    hyphenate: true,
  )
  set page(fill: page-fill)
  set text(fill: text-fill)

  set par(justify: true, leading: 0.66em, spacing: 0.9em)
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")
  set math.vec(delim: "[")
  set table(stroke: palette.rule)

  show math.equation: set text(font: "STIX Two Math")

  // 方程引用显示为带颜色的 (12)，并保持可点击
  show ref: it => {
    if it.element.func() == math.equation and it.element.numbering != none {
      let nums = counter(math.equation).at(it.element.location())
      link(
        it.element.location(),
        text(fill: palette.key, numbering(it.element.numbering, ..nums)),
      )
    } else {
      it
    }
  }

  body
}
