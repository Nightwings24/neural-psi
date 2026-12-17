# Paper

**Distribution-Matched Codes for Fuzzy-PSI Fingerprint Authentication**, SPACE 2026 (LNCS, to appear).

| File | Contents |
|---|---|
| `paper.pdf` | Camera-ready version, 20 pages (author-built, not the publisher's typeset PDF) |
| `paper.tex` | Single-file LaTeX source |
| `references.bib` | Bibliography |

## Build

The Springer LNCS class files are not redistributed here. Download `llncs.cls` and `splncs04.bst`
from Springer's [LNCS author guidelines](https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines)
and put them in this folder. Then run:

```bash
pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

The source also uses `newtx`, `booktabs`, `hyperref` and `xcolor`, which are in TeX Live.
