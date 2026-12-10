# Code

Scripts are numbered in the order in which they were run.

| Script | Role |
|---|---|
| `1_cellule_5ter_protocole_revision.py` | evaluation protocol, relevance definitions |
| `2_cellule_export_images_folds.py` | export of the fold images used by the image models |
| `3_cellule_DLBCL_extraction_folds.py` | DLBCL tiles and manifest |
| `4_cellule_PanNuke_finale_Hedi.py` | main patch-level run: graphs, descriptors, retrieval |
| `5_cellule_PanNuke_complements_Hedi.py` | graph statistics, edge-removal analysis |
| `6_cellule_DLBCL_UNI_CONCH.py` | UNI and CONCH embeddings, slide level |
| `7_cellule_PanNuke_UNI_CONCH.py` | UNI and CONCH embeddings, patch level |
| `8_cellule_PanNuke_ecarts_types_chapitre6.py` | per-organ dispersion |
| `9_cellule_DLBCL_export_WSI_png.py` | export of the slide previews |
| `10_cellule_PanNuke_fold3_complet_config.py` | configuration for the whole of fold 3 |
| `11_cellule_DLBCL_embeddings_fold3_complet.py` | embeddings of the six image models |
| `12_cellule_PanNuke_revue2_Hedi_v2.py` | Holm correction, alternative graph scores, reduction comparison, per-organ results, 20 balanced draws |
| `15_cellule_DLBCL_hovernext_fold3.py` | independent segmentation of fold 3 with public weights |

`12_cellule_PanNuke_revue2_Hedi.py` is the first version of the same cell and is kept
for traceability; `_v2` is the one that produced the reported results.
