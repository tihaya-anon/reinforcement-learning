#import "colors.typ": page-fill, palette, text-fill

// 统一笔记样式。用法：
//   #import "config.typ": conf
//   #show: conf
#let conf(body) = {
  set page(
    margin: 18mm,
    numbering: "1",
    fill: page-fill,
  )

  set text(
    font: "Noto Sans",
    size: 10pt,
    lang: "en",
    hyphenate: true,
    fill: text-fill,
  )

  set par(
    justify: true,
    leading: 0.66em,
    spacing: 0.9em,
  )
  set heading(numbering: "1.1")
  set math.equation(numbering: "(1)")
  set math.vec(delim: "[")
  set table(stroke: palette.rule)

  // 仅行内公式使用横排分式 a/b；独立公式保持堆叠分式。
  show math.equation.where(block: false): set math.frac(style: "horizontal")

  show math.equation: set text(
    font: "STIX Two Math",
    size: 1.15em,
  )

  // 方程引用显示为带颜色的 (12)；附录章节引用显示为带颜色的 A.3。
  show ref: it => {
    let elem = it.element
    // 增量编译/语言服务器可能暂时拿不到引用目标，此时 elem 为 none。
    if elem == none {
      it
    } else if elem.func() == math.equation and elem.numbering != none {
      let nums = counter(math.equation).at(elem.location())
      link(
        elem.location(),
        text(fill: palette.key, numbering(elem.numbering, ..nums)),
      )
    } else if elem.func() == heading and str(it.target).starts-with("app:") and elem.numbering != none {
      let nums = counter(heading).at(elem.location())
      link(
        elem.location(),
        text(
          fill: palette.warm,
          weight: "semibold",
          numbering(elem.numbering, ..nums),
        ),
      )
    } else {
      it
    }
  }

  body
}
