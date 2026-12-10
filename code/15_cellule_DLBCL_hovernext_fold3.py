# =====================================================================================================
# CELLULE 15 (machine DLBCL) : segmentation indépendante du pli 3 avec HoVer-NeXt
# BUT : répondre à la remarque « modèle de segmentation réentraîné sur les plis officiels ».
#       Les poids pannuke_convnextv2_tiny_1 et _2 sont entraînés sur des découpages officiels dont
#       le pli 3 est le pli de test : ils n'ont donc jamais vu nos patchs d'évaluation.
# AVANT : dans un terminal Anaconda de la machine DLBCL, avec l'environnement fm (torch >= 2.0) :
#       cd %USERPROFILE%\Desktop
#       git clone https://github.com/digitalpathologybern/hover_next_inference
#       cd hover_next_inference
#       pip install -r requirements.txt
# ÉTAPE 1 (cette cellule) : inférence sur les 2 722 patchs du pli 3, puis inspection du format de sortie.
#       Ne convertit encore rien : elle sert à voir ce que le modèle écrit, pour écrire le convertisseur.
# DURÉE : 20 à 60 minutes selon la carte graphique.
# =====================================================================================================
import os, sys, glob, json, subprocess, numpy as np

HN_DIR = os.path.join(HOME, 'Desktop', 'hover_next_inference')
PN_FM = [p for p in glob.glob(os.path.join(HOME, 'Desktop', '**', 'manifest_pannuke.csv'), recursive=True)
         if 'fold3_complet' in p.replace('\\', '/')]
assert PN_FM, 'dossier PanNuke_FM_fold3_complet introuvable'
IMG_DIR = os.path.join(os.path.dirname(PN_FM[0]), 'images')
OUT_HN = os.path.join(HOME, 'Desktop', 'PanNuke_fold3_hovernext')
CP = 'pannuke_convnextv2_tiny_1'      # entraîné sur un découpage dont le pli 3 est le test : à vérifier sur le dépôt
os.makedirs(OUT_HN, exist_ok=True)
assert os.path.isdir(HN_DIR), f'{HN_DIR} introuvable : cloner le dépôt hover_next_inference'
print(f'[INFO] {len(os.listdir(IMG_DIR))} images dans {IMG_DIR}')

# ---- 1. inférence (mode image / npy du dépôt ; voir son README si l'argument diffère)
cmd = [FM_PYTHON or sys.executable, 'main.py', '--input', IMG_DIR, '--output_root', OUT_HN, '--cp', CP, '--tta', '1']
print('[CMD]', ' '.join(cmd))
p = subprocess.run(cmd, cwd=HN_DIR, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                   capture_output=True, text=True, encoding='utf-8', errors='replace')
print(p.stdout[-4000:]); print(p.stderr[-4000:] if p.returncode else '')

# ---- 2. inspection du format de sortie : à m'envoyer tel quel
print('\n========== ARBORESCENCE DE SORTIE ==========')
n = 0
for root, dirs, files in os.walk(OUT_HN):
    print(root.replace(OUT_HN, '.'), '->', files[:6], f'({len(files)} fichiers)' if len(files) > 6 else '')
    n += 1
    if n > 25: print('...'); break
for f in sorted(glob.glob(os.path.join(OUT_HN, '**', '*.*'), recursive=True))[:6]:
    print('\n----', f, os.path.getsize(f), 'octets')
    try:
        if f.endswith('.npy'):
            a = np.load(f, allow_pickle=True); print('   npy', a.shape, a.dtype, 'min', a.min(), 'max', a.max())
        elif f.endswith('.npz'):
            z = np.load(f, allow_pickle=True); print('   npz clés :', list(z.keys()))
            for k in list(z.keys())[:4]: print('     ', k, z[k].shape, z[k].dtype)
        elif f.endswith('.json') or f.endswith('.geojson'):
            d = json.load(open(f, encoding='utf-8'))
            print('   json type', type(d).__name__, (list(d)[:8] if isinstance(d, dict) else len(d)))
        else: print('   (fichier non inspecté)')
    except Exception as e: print('   lecture impossible :', type(e).__name__, e)
print('\n[OK] Envoie-moi cette sortie : j écrirai le convertisseur vers les graphes.')
