# Site-specific code

- `layouts/_partials/shell/sidebar-root.html` — roots the HTML book sidebar at
  the site home so every chapter appears in the left navigation. For print
  output it falls back to the theme's per-section root, which keeps per-chapter
  print cross-references scoped correctly.
