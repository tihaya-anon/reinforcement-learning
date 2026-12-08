# Site-specific code

- `layouts/_partials/shell/sidebar-root.html` — roots the HTML book sidebar at
  the site home so every chapter appears in the left navigation. For print
  output it falls back to the theme's per-section root, which keeps per-chapter
  print cross-references scoped correctly.
- `assets/css/project.css` — hides the ECharts option source in print. The PPO
  clip figure is an interactive ECharts chart on screen and uses
  `static/images/ppo-clip.svg` as its print fallback.
