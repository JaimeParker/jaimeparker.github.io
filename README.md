# Zhaohong Liu — Personal Academic Homepage

A lightweight, English-only personal academic homepage built for **GitHub Pages (legacy Jekyll build)** with `theme: minima` and `plugins: [jekyll-feed]`. The layout is data-driven and intentionally minimal: hero bio, one publication, and the open-source project cards.

## Structure

- `_config.yml` — site metadata, social handles, URL, and Jekyll/minima/feed settings.
- `_data/publications.yml` — publications rendered through `_includes/publication_block.html`.
- `_data/authors.yml` — author records and links (used by the publication block).
- `_data/projects.yml` — open-source repositories rendered through `_includes/project_block.html`.
- `index.html` / `_layouts/homepage.html` / `_includes/` — homepage layout, sticky nav, theme initializer, and content blocks.
- `_sass/` + `css/index.scss` — compact SCSS compiled by Jekyll, plus vendored Bulma, Academicons, fonts, and a minimal icon mask sheet.
- `css/`, `fonts/`, `js/index.js`, `images/` — self-hosted assets, theme toggle, scroll spy, and optional click-to-play preview support.
- `images/` — optimized portrait (`portrait.webp`/`portrait.jpg`), favicon (`icon.png`), and the RESC teaser figure (`resc_fig.webp`).

To update content, edit the YAML files in `_data/` or the fields in `_config.yml`. For example, set `google_scholar` in `_config.yml` to the numeric Google Scholar user ID to enable the Scholar button and footer icon.

## Legacy site backup

The original Minimal Mistakes homepage (including its posts, pages, assets, and complete Git history) is preserved locally on the `backup/minimal-mistakes` branch, created from the original `master` HEAD (`2eb89774e16865fe78e64cfc5a4e3cb76f600dcd`). It is not merged into the lightweight site.

## Local preview

```sh
bundle install
bundle exec jekyll serve
```

The `Gemfile` targets the GitHub Pages-compatible Jekyll 3.9 toolchain in this repository.

## Template Attribution / Credits

The homepage layout and visual styling are adapted from:

- [Jindou Jia (`JIAjindou/jiajindou.github.io`)](https://github.com/JIAjindou/jiajindou.github.io)
- [Keunhong Park (`keunhong/keunhong.github.io`)](https://github.com/keunhong/keunhong.github.io)

Both template projects are licensed under the Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0). Attribution is provided here, in `LICENSE`, and in the site footer.

## License

[![Creative Commons License](https://i.creativecommons.org/l/by-sa/4.0/88x31.png)](https://creativecommons.org/licenses/by-sa/4.0/)

Except where otherwise noted, this work is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-sa/4.0/).
