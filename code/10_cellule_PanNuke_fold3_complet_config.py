# =====================================================================================================
# CELLULE 10 (machine PanNuke) : TOUT LE FOLD 3 au lieu de 50 patchs par organe (revue 2 de Hedi)
# OÙ : notebook HPGC_CBHIR_PanNuke_COMPLET.ipynb, juste APRÈS la cellule 5 ter (protocole de la révision)
#      et AVANT la cellule « if RUN_HPGC: run_tout() ». Noyau redémarré, cellules exécutées dans l'ordre habituel.
# Ce qu'elle change, sans toucher au reste :
#   1. tous les patchs du fold 3 (2 722) au lieu de 50 par organe ;
#   2. nouveaux dossiers (les résultats à 908 patchs ne sont pas écrasés) :
#        Bureau ... \CBHIR_SBC_FOLD3_COMPLET  et  \graphs_SBC_fold3_complet ;
#   3. pas d'analyse de sensibilité (déjà faite, et la plus longue) ;
#   4. export des 2 722 images pour l'extraction des embeddings sur la machine DLBCL :
#        Bureau\PanNuke_FM_fold3_complet.zip
# DURÉE : 5 à 10 minutes pour cette cellule (export des images). La suite (run_tout) dure plusieurs heures :
#         à lancer le soir.
# =====================================================================================================
import os, zipfile, numpy as np, pandas as pd
from PIL import Image

N_TEST_PAR_ORGANE = 10 ** 6                      # tous les patchs du fold 3
RUN_SENSITIVITY = False
OUT_DIR = SAVE_DIR = BASE + "/CBHIR_SBC_FOLD3_COMPLET"
SBC_GRAPH_DIR = GRAPH_DIR = SRC_GRAPH_DIR = BASE + "/graphs_SBC_fold3_complet"
FM_DIR = os.path.join(OUT_DIR, 'FM')
for d in (OUT_DIR, GRAPH_DIR, os.path.join(FM_DIR, 'embeddings')): os.makedirs(d, exist_ok=True)

TEST_PIDS = [f'{o}_img{int(k)}_graph' for o in ORGANS for k in test_sample(o)]
n_split = int((SPLIT.split == 'test').sum())
print(f'[FOLD 3 COMPLET] {len(TEST_PIDS)} patchs (fold 3 dans split_folds.csv : {n_split})')
if len(TEST_PIDS) != n_split: print('  ATTENTION : le nombre de patchs ne correspond pas au fold 3 du fichier de découpage')
print(pd.Series([p.rsplit('_img', 1)[0] for p in TEST_PIDS]).value_counts().sort_index().to_string())

# ---- export des images pour la machine DLBCL (même format que la cellule d'export précédente)
EXP = os.path.join(os.path.expanduser('~'), 'Desktop', 'PanNuke_FM_fold3_complet'); os.makedirs(os.path.join(EXP, 'images'), exist_ok=True)
rows = []
for pid in TEST_PIDS:
    im = patch_image(pid)
    if im is None: raise FileNotFoundError(f'image introuvable pour {pid}')
    p = os.path.join(EXP, 'images', pid + '.png')
    if not os.path.exists(p): Image.fromarray(im).save(p)
    rows.append(dict(id=pid, image='images/' + pid + '.png'))
pd.DataFrame(rows).to_csv(os.path.join(EXP, 'manifest_pannuke.csv'), index=False, encoding='utf-8-sig')
ZIP = EXP + '.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for r in rows: z.write(os.path.join(EXP, r['image']), os.path.join('PanNuke_FM_fold3_complet', r['image']))
    z.write(os.path.join(EXP, 'manifest_pannuke.csv'), os.path.join('PanNuke_FM_fold3_complet', 'manifest_pannuke.csv'))
print(f'[OK] {len(rows)} images exportées : copier {ZIP} sur la machine DLBCL et l extraire sur son Bureau.')
print(f'[OK] Résultats dans {OUT_DIR}. Tu peux maintenant lancer run_tout() (plusieurs heures).')
