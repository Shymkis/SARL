# AAMAS 2026 Remote Presentation Decks

Five beamer decks + matching scripts for Joe Shymanski's remote AAMAS 2026 talks (May 25–29, Paphos).

## Quick reference

| Folder | Talk | Length | Slides | Joe's role |
|--------|------|--------|--------|------------|
| `aamas_main_sadrl/` | AAMAS main track — SAD-RL | 10–12 min | 12 | first author |
| `radai_elevator_sadrl/` | RaD-AI elevator pitch for SAD-RL | 3 min | 4 | first author |
| `radai_workshop/` | RaD-AI workshop — Controllable Opacity | 8–10 min | 9 | first author |
| `ala/` | ALA — Unified Signed SARL | 5–15 min (modular) | 12 | first author |
| `masspace/` | MASSpace — Lookahead & Communication | 10–15 min | 12 | **second author** (Timothy Flavin leads) |

Each deck folder contains:

- `slides.tex` — the deck source
- `script.md` — talking-points script with per-slide target times, opening lines, anticipated Q&A
- `beamerthemetulsa_modern.sty` — the theme (copied in for portability — Overleaf-friendly)
- `logo.png` — U Tulsa logo used by the theme header
- `images/` — paper-specific figures + `aamas2026logo.jpg`

## Theme

`beamerthemetulsa_modern.sty` is the modernized 16:9 sibling of `dissertation/defense/beamerthemetulsa.sty` (untouched, still authoritative for the defense deck). Design choices:

- 16:9 aspect ratio (set by `\documentclass[aspectratio=169]{beamer}`)
- TU Blue / Old Gold / TU Slate palette retained, with a brighter accent blue
- Sans-serif body (Helvetica via `helvet`), math in Latin Modern
- Slim ~0.7 cm header with logo + frame title + Old Gold underline
- Soft gradient title slide; three-column footer (short title / venue / N of total)
- Compiles with pdfLaTeX (no XeLaTeX, no fontspec, no shell-escape)

To set the footer metadata, each deck's `slides.tex` declares:

```latex
\usetheme{tulsa_modern}
\talkshorttitle{...short title shown bottom-left...}
\talkvenue{...venue + date shown bottom-center...}
```

Note: theme is invoked as `tulsa_modern` (matches filename `beamerthemetulsa_modern.sty`). The title page anchors content from the top-left corner with a generous text width so long titles wrap rather than spill off the slide. Block templates use beamer's flat default to avoid `\ifbeamercolorempty` parser issues.

## Compiling

**Local (pdfLaTeX or latexmk):** from the deck folder,

```
pdflatex slides.tex
pdflatex slides.tex
```

Two passes — beamer's frame counter settles on the second.

**Overleaf:** create a new project per deck and upload the contents of one deck folder (the `.tex`, the `.sty`, `logo.png`, and the `images/` subdirectory). Set the compiler to *pdfLaTeX*. No additional packages needed.

> **Note:** This bundle was produced on a machine without a local LaTeX install, so the decks have not been compiled here. The packages used (`amsmath`, `amssymb`, `graphicx`, `booktabs`, `subcaption`, `tikz`, `helvet`) are all in the standard TeX Live / MiKTeX / Overleaf distributions, and the theme avoids exotic constructs. If any deck fails to build, the most likely cause is a missing image file in the `images/` folder — verify with `ls` first.

## Editing tips

- All emphasis colors are provided as commands: `\emphblue{...}`, `\emphaccent{...}`, `\emphgold{...}`, `\emphslate{...}`. Use these instead of raw `\textcolor{}` so the deck stays consistent.
- The `block` environment uses a clean white-on-blue title bar with a soft tinted body. Don't add `[rounded][shadow=true]` — the modern theme intentionally avoids the shadowed boxes from the defense deck.
- To insert a figure, drop the file into `images/` and reference it directly (`\includegraphics{...}`). The `\graphicspath{{./}{images/}}` line in each `slides.tex` handles both locations.
- The footer says `1 / 12` on every frame — use `[plain]` on the title frame if you want to remove the footer there (already done in every deck).

## What's not here

- A precompiled PDF for any deck — compile locally or on Overleaf.
- The MASSpace deck is intentionally standalone and does not tie back to SARL. Joe is presenting on behalf of the team (Timothy Flavin is first author); see `masspace/script.md` for honest framing and safe-harbor Q&A phrasings.
