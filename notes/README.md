# Reinforcement Learning Notes

The notes are organized into shared styling code and individual chapters.

```text
notes/
├── main.typ                  # full document: title page, contents, all chapters
├── common/                   # shared theme, palette, and math shortcuts
│   ├── config.typ
│   ├── colors.typ
│   ├── shortcuts.typ
│   └── prelude.typ           # imports the shared helpers for chapters
└── chapters/                 # individual notes
    ├── reinforcement-learning-basics.typ
    ├── bellman-equation.typ
    ├── value-iteration-and-policy-iteration.typ
    ├── monte-carlo-method.typ
    ├── robbins-monro-algorithm.typ
    ├── temporal-difference-learning.typ
    ├── deep-q-learning.typ
    └── appendix.typ
```

## Compile the full document

From this directory:

```bash
typst compile main.typ
```

Or from the repository root:

```bash
typst compile notes/main.typ
```

`main.typ` applies the shared theme once, adds a title page and table of contents, and includes the chapters in order. The appendix is included last so its `A` numbering does not affect the chapter numbering.

## Compile one chapter

Each chapter imports `../common/prelude.typ` and applies `#show: conf`, so it can be compiled on its own. Because the import points to a sibling directory, set the Typst root to `notes/`:

```bash
# From notes/
typst compile --root . chapters/bellman-equation.typ

# From the repository root
typst compile --root notes notes/chapters/bellman-equation.typ
```

The appendix is compiled the same way:

```bash
typst compile --root notes notes/chapters/appendix.typ
```

## Shared code

- `common/colors.typ` — palette and semantic helpers (`key`, `warm`, `muted`).
- `common/config.typ` — page, text, heading, equation, and reference styling.
- `common/shortcuts.typ` — math shortcuts and callout blocks (`given`, `longArrow`, `stateValue`, `actionValue`, `remark`, `procedure`, `var`).
- `common/prelude.typ` — imports all shared helpers so each chapter starts with one import.
