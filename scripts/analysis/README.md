# Analysis scripts

Supplementary analysis of trained ReLATE models — the study of the *learned
anchors* (paper §V-G), **not** the main-benchmark evaluation. The main
quantitative results (Tables I–V, the scaling/encoder figures) come from
`src/evaluation/` via `src.eval` and the segmentation/grounding CLIs.

These scripts are standalone: they `import` from `src/` but are never imported
back by the pipeline, so they live under `scripts/` rather than in the package.

- `anchor_overlap.py` — cross-modal anchor consistency: hard/soft Dice (and
  Jaccard) over the top-k anchor support shared by the image- and text-side PAL
  profiles of a sample, vs mismatched pairs (paper **Fig. 8 / Appendix F**).
- `anchor_specialization_dump.py` — per-pair anchor specialization & reuse data
  package (paper **Fig. 7**).

Run from the repo root, e.g. `python scripts/analysis/anchor_overlap.py`.

> NOTE: checkpoint / feature-cache paths are currently hardcoded near the top of
> each file (author machine). Edit those constants — or argparse-ify them — before
> reuse. Figure *rendering* (the actual heatmap/panel images) is kept separately.
