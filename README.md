# HPGC-CBHIR

Interpretable cellular community representation for re-ranking content-based
histopathological image retrieval.

This repository contains the implementation and the per-query results of the
experiments reported in the manuscript submitted to *Signal, Image and Video
Processing* (Springer).

**Authors.** R. Jaafar, H. Yazid, F. Rossant, N. Essoukri Ben Amara
(LATIS, ENISo, University of Sousse, Tunisia; LISITE, ISEP, Paris, France)

---

## What the method does

A nuclei segmentation network produces, for every nucleus of a patch, an instance
mask, a centroid and a class probability vector over the five PanNuke classes.
From these cells the pipeline builds a probabilistic cell graph, derives cellular
communities, and describes the patch by the cell-type composition of those
communities. That composition similarity is then used to re-rank the first results
of an image retrieval model.

Pipeline stages:

1. **Segmentation** (SBC-UNet3+, single model for all 19 tissue types)
2. **Probabilistic cell graph** (bilateral affinity: geodesic distance on the
   hematoxylin channel, Mahalanobis distance on morphology and class, Bernoulli
   edge sampling)
3. **CRF and belief propagation** (pairwise posterior that two cells share a class)
4. **Edge reduction** guided by the belief-propagation score
5. **Communities** (Louvain, free number of communities)
6. **Composition descriptor** (dominance, entropy, mean class probability)
7. **Re-ranking** of the top 50 results of an image model

---

## Repository layout

```
code/             pipeline, evaluation and figure scripts (see code/README.md)
results/
  patch_level/    PanNuke fold 3, per-query results of every reported experiment
  wsi_level/      DLBCL-Morph, slide-level exploratory results
references.bib    bibliography of the manuscript
requirements.txt  package versions
```

`results/` contains one file per experiment, with one row per query wherever possible,
so that every number reported in the manuscript can be recomputed without re-running
the pipeline. `results/README.md` describes each file.

---

## Data

The experiments use **PanNuke**, which is publicly available and is not
redistributed here.

- Gamper et al., *PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance
  Segmentation and Classification*, ECDP 2019, LNCS 11435, pp. 11-19.
  doi:10.1007/978-3-030-23937-4_2
- Gamper et al., *PanNuke Dataset Extension, Insights and Baselines*,
  arXiv:2003.10778.

A single segmentation model is trained on the **official folds 1 and 2**
(4 661 training patches, 518 validation patches) and tested on the **whole of
fold 3** (2 722 patches). Graphs are always built from the predictions, never from
the annotation masks.

---

## Evaluation protocol

Every patch is used in turn as a query against all the others. Three relevance
protocols are reported:

| Protocol | A candidate is relevant if |
|---|---|
| P1 | it comes from the same organ |
| P2 | the cosine of the annotated cell-class histograms is at least the third quartile of all pair similarities |
| P3 | within the organ of the query, it has the same dominant annotated class |

P2 and P3 use the annotation masks, never the graphs.

Query counts: 2 505 under P1, 2 504 under P2, 2 499 under P3.
Random P@5 levels: 0.140, 0.256, 0.375.

**Metric.** P@5 averaged over queries, with 95 % confidence intervals obtained by
bootstrap over queries (2 000 draws). Differences between configurations are paired
on the same queries. The 18 re-ranking tests of the main result (six image models,
three protocols) use paired sign-flip permutation tests (20 000 draws) corrected
with the Holm procedure.

All compared methods use the same pool, the same queries, the same relevance
definition and the same re-ranking setting, fixed in advance.

---

## Global parameters

All parameters are global and identical for every patch. None is learned, and none
is selected on the evaluation data.

| Parameter | Value |
|---|---|
| Affinity bandwidths | per-patch medians of the two distances |
| Geodesic cost factor | 10 |
| Sigmoid slope | 10 |
| Edge-keeping fraction | 0.5, then removal below the 25th percentile |
| Belief propagation | 30 iterations max, damping 0.85, tolerance 1e-4 |
| Edge score weight | 0.7 belief, 0.3 class cosine |
| Louvain resolution | 1.5, seed 42 |
| Fuzzy membership | 0.40 |
| Composition weights | 0.4 dominance, 0.3 entropy, 0.3 mean probability |
| Choquet densities | 0.30, 0.50, 0.40 (Sugeno lambda = -0.4516) |
| Re-ranking | top 50, 0.5 image and 0.5 composition, min-max normalized |

Sensitivity is reported in the manuscript: results vary by less than 0.035 over the
tested ranges of the sigmoid slope and the reduction rate, and the fuzzy threshold
has no measurable effect.

---

## Reproducing the results

```bash
pip install -r requirements.txt
```

The scripts in `code/` are numbered in the order in which they were run; see
`code/README.md`. They expect PanNuke in its official fold structure and write to the
paths set in their configuration block. Random seeds are fixed throughout: re-running
the pipeline without added noise reproduces the reported run exactly.

---

## Known limitations

These are stated in the manuscript and repeated here so that users of this code know
what it does and does not establish.

- Retrieval depends on the quality of the segmentation (mPQ 0.165).
- PanNuke provides no slide identifiers, so overlap between patches of the same
  slide cannot be measured, and a single official split is used.
- The probabilistic components (CRF affinity, belief propagation, Choquet fusion,
  fuzzy memberships) bring no measurable gain on retrieval at the patch level.
- A plain class histogram of the graph re-ranks as well as the community
  composition descriptor.
- Relevance is defined by the organ or by the annotated composition, not by
  pathologists, so the results describe retrieval consistency and not clinical
  accuracy.
- Only the patch level is evaluated here.

---

## Citation

The citation will be added once the manuscript is accepted.

## License

MIT for the code (see `LICENSE`). The result files are released under CC BY 4.0.
