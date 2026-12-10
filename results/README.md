# Results

One row per query wherever possible, so that every figure of the manuscript can be
recomputed without re-running the pipeline.

## patch_level

PanNuke, whole of official fold 3. Segmentation model trained on folds 1 and 2.
2 722 patches, 2 505 queries under P1, 2 504 under P2, 2 499 under P3.
Metric: P@5. Confidence intervals: bootstrap over queries, 2 000 draws.

| File | Content |
|---|---|
| `30_resultats_par_requete_FM.csv` | P@5 per query, every method and protocol |
| `31_resume_FM_IC95.csv` | P@5 with 95 % CI per method and protocol |
| `32_differences_appariees_FM.csv` | paired differences between configurations |
| `33_tableau_article_patch.csv` | the table reported in the manuscript |
| `50_reranking_IC95.csv` | re-ranking of the six image models, with CI |
| `51_reranking_differences.csv` | paired gains of re-ranking |
| `52_appartenances_IC95.csv` | the three community membership definitions |
| `53_appartenances_differences.csv` | paired differences between memberships |
| `54_graphes_cellules_communautes_IC95.csv` | cell graph, community graph, both |
| `55_graphes_cellules_communautes_differences.csv` | paired differences |
| `56_robustesse_segmentation_IC95.csv` | simulated segmentation errors |
| `57_robustesse_segmentation_differences.csv` | paired differences under perturbation |
| `58_tous_les_patchs_IC95.csv` | all annotated patches, degenerate graphs included |
| `59_tous_les_patchs_differences.csv` | paired differences on that set |
| `60_exemples_qualitatifs.csv` | the queries of the qualitative figure |
| `70_effectifs.csv` | reconciliation of the counts at every filtering step |
| `71_reranking_Holm_18_tests.csv` | the 18 re-ranking tests, Holm-corrected |
| `71a_reranking_6_modeles_IC95.csv` | the six models, with CI |
| `71b_reranking_par_requete.csv` | re-ranking result per query |
| `72_reranking_scores_graphe_IC95.csv` | alternative graph scores, including the class histogram |
| `73_reranking_scores_graphe_differences.csv` | paired differences between graph scores |
| `74_reductions_par_patch.csv` | edges removed per patch, by class pair and length |
| `75_reductions_IC95.csv` | the four reduction strategies, with CI |
| `76_reductions_differences.csv` | paired differences between reduction strategies |
| `77_par_organe_P5.csv` | P@5 per organ |
| `78_par_organe_gains_reranking.csv` | re-ranking gain per organ |
| `79_modularite_gamma.csv` | modularity at gamma = 1 and gamma = 1.5 |
| `80_tirages_repetes_detail.csv` | the 20 balanced draws, per draw |
| `81_tirages_repetes_resume.csv` | summary over the 20 draws |

## wsi_level

DLBCL-Morph, 26 sub-slides, 8 patients. Relevance: same patient. Two evaluations,
all sub-slides and other region only. Metrics: P@1, P@5, MAP, MRR, with 95 % CI
obtained by bootstrap over patients. These results are exploratory: with 26 queries
the intervals are wide and no difference between methods is established.

| File | Content |
|---|---|
| `40_WSI_FM_IC95_patient.csv` | every method, both evaluations, four metrics with CI |
| `24_ablation_chapitre6_WSI.csv` | ablation of the graph construction at slide level |
