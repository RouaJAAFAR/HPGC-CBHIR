# =====================================================================================================
# CELLULE 5 ter (PanNuke) : PROTOCOLE DE LA RÉVISION (remarques de Hedi, points 3, 4 et 6)
# OÙ : notebook HPGC_CBHIR_PanNuke_COMPLET.ipynb, juste APRÈS la cellule 5 bis (approche complète) et AVANT
#      la cellule « if RUN_HPGC: run_tout() ».
# Ce qu'elle change, sans toucher au reste du code :
#   1. un seul modèle SBC-UNet3+ pour les 19 organes (entraîné sur les folds officiels 1 et 2) ;
#   2. les patchs évalués sont ceux du fold 3 (jamais vus à l'entraînement), 50 par organe tirés au hasard
#      (graine fixe ; tous les patchs pour les organes qui en ont moins de 50) ;
#   3. paramètres globaux pour tous les patchs (plus d'optimisation patch par patch) ;
#   4. bloc sémantique : distance L1 sur le descripteur au lieu du Wasserstein sur coefficients triés ;
#   5. nouveaux dossiers de résultats : les anciens ne sont pas écrasés.
# =====================================================================================================
import os, zlib, numpy as np, pandas as pd

SPLIT_CSV = "C:/Users/user/Desktop/MultiBranch_UNET3+_final_npy/SBC_multiorgane_folds/split_folds.csv"
MODEL_TEMPLATE = "C:/Users/user/Desktop/MultiBranch_UNET3+_final_npy/SBC_multiorgane_folds/SBC_UNet3plus_multiorgane_folds12_seg0.7_bound2.0_class1.0.pth"
N_TEST_PAR_ORGANE = 50
ALPHA_GLOBAL, SMERGE_GLOBAL, THETA_GLOBAL = 10.0, 0.5, 0.40

ORGANS[:] = ['Adrenal_gland', 'Bile-duct', 'Bladder', 'Breast', 'Cervix', 'Colon', 'Esophagus', 'HeadNeck', 'Kidney', 'Liver',
             'Lung', 'Ovarian', 'Pancreatic', 'Prostate', 'Skin', 'Stomach', 'Testis', 'Thyroid', 'Uterus']
OUT_DIR = SAVE_DIR = BASE + "/CBHIR_SBC_FOLDS"
SBC_GRAPH_DIR = GRAPH_DIR = SRC_GRAPH_DIR = BASE + "/graphs_SBC_folds"
os.makedirs(OUT_DIR, exist_ok=True)
BUILD_GRAPHS = RUN_HPGC = True; RUN_SENSITIVITY = True; USE_TEST_SPLIT = True; N_PER_ORGAN = None
if not os.path.exists(MODEL_TEMPLATE): raise FileNotFoundError(f'modèle multi-organes introuvable : {MODEL_TEMPLATE}')

# ---- 2. patchs du fold 3, échantillon fixe par organe (même tirage dans toutes les cellules)
SPLIT = pd.read_csv(SPLIT_CSV, encoding='utf-8-sig')
def test_sample(organ):
    s = np.sort(SPLIT[(SPLIT.organe == organ) & (SPLIT.split == 'test')].indice_organe.to_numpy())
    if len(s) > N_TEST_PAR_ORGANE:
        s = np.sort(np.random.default_rng(42 + zlib.crc32(organ.encode()) % 1000).choice(s, N_TEST_PAR_ORGANE, replace=False))
    return s
TEST_PIDS = [f'{o}_img{int(k)}_graph' for o in ORGANS for k in test_sample(o)]
_CUR_ORGAN = [None]
if '_organ_arrays_avant_revision' not in globals(): _organ_arrays_avant_revision = organ_arrays
def organ_arrays(organ):
    _CUR_ORGAN[0] = organ; I, M, n = _organ_arrays_avant_revision(organ)
    n_split = int((SPLIT.organe == organ).sum())
    if n != n_split: raise RuntimeError(f'{organ} : {n} patchs dans PANNUKE_DIRS, {n_split} dans split_folds.csv')
    return I, M, n
def test_indices(n): return test_sample(_CUR_ORGAN[0])

# ---- 3. paramètres globaux (remplacent l'optimisation par patch)
def _alpha_global(*a, **k): return ALPHA_GLOBAL
def _hp_global(*a, **k): return SMERGE_GLOBAL, THETA_GLOBAL
# ---- 4. distance L1 sur le descripteur sémantique (même dimension pour tous les patchs)
def _l1_descripteur(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); L = max(len(a), len(b))
    a, b = np.pad(a, (0, L - len(a))), np.pad(b, (0, L - len(b)))
    return float(np.mean(np.abs(a - b)))
for nm, f in (('optimize_alpha_semantic', _alpha_global), ('optimize_hyperparameters_semantic', _hp_global), ('_wasserstein_1d', _l1_descripteur)):
    setattr(H, nm, f); globals()[nm] = f

print(f'[RÉVISION] modèle unique : {os.path.basename(MODEL_TEMPLATE)}')
print(f'[RÉVISION] {len(TEST_PIDS)} patchs du fold 3 ({N_TEST_PAR_ORGANE} par organe au maximum) ; résultats dans {OUT_DIR}')
print(f'[RÉVISION] paramètres globaux : alpha = {ALPHA_GLOBAL}, s_merge = {SMERGE_GLOBAL}, theta_fuzzy = {THETA_GLOBAL} ; bloc sémantique en distance L1')
