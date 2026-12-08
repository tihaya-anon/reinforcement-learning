# Reinforcement Learning Notes

This directory is an [OINK](https://oink.pgsty.com) Hugo book site, published at
<https://tihaya-anon.github.io/reinforcement-learning/>.

## Preview

```bash
cd notes
hugo server
```

Open <http://localhost:1313/>.

## Production build

```bash
cd notes
hugo --cleanDestinationDir --gc --minify --environment production --printPathWarnings
```

The whole-book print view is at `/_print/`.

## Structure

- `content/` — book chapters, preface, contents, appendix, glossary
- `data/home/en.yaml` — home page
- `data/footer/en.yaml` — footer links
- `static/images/` — figures
- `themes/oink/` — pinned OINK theme source

The GitHub Actions workflow at the repository root builds this site and publishes
`notes/public` to GitHub Pages.

The previous Typst manuscript is preserved in Git under the
`typst-notes-archive` tag.
