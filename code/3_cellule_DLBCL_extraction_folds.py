# =====================================================================================================
# CELLULE MACHINE DLBCL (rjaafar) : embeddings des 4 modèles d'image pour les patchs PanNuke du fold 3
# OÙ : notebook de la machine DLBCL qui contient la section 5 (extraction PanNuke). Exécuter d'abord les cellules
#      de configuration de ce notebook (celles qui définissent HOME, FM_PYTHON, EXTRACT_PY et env), puis CETTE cellule
#      à la place de l'ancienne cellule PanNuke de la section 5.
# AVANT : copier PanNuke_FM_folds.zip sur le Bureau, clic droit > Extraire tout > Bureau.
# Durée : environ 10 à 20 minutes. Crée sur le Bureau : PanNuke_folds_embeddings_a_copier.zip
# =====================================================================================================
import os, sys, glob, zipfile, subprocess, pandas as pd
PN_FM = os.path.join(HOME, 'Desktop', 'PanNuke_FM_folds')
if not os.path.exists(os.path.join(PN_FM, 'manifest_pannuke.csv')):
    raise FileNotFoundError(f"{PN_FM}\\manifest_pannuke.csv introuvable : extraire PanNuke_FM_folds.zip sur le Bureau")
M = pd.read_csv(os.path.join(PN_FM, 'manifest_pannuke.csv'), encoding='utf-8-sig')
M['image'] = [os.path.join(PN_FM, 'images', os.path.basename(str(p).replace('\\', '/'))) for p in M.image]
manq = [p for p in M.image if not os.path.exists(p)]
print(f'{len(M)} images PanNuke, {len(manq)} introuvables', manq[:3])
M.to_csv(os.path.join(PN_FM, 'manifest_local.csv'), index=False, encoding='utf-8-sig')
EMB_PN = os.path.join(PN_FM, 'embeddings'); os.makedirs(EMB_PN, exist_ok=True)
MODELES = ['resnet50', 'yottixel_like', 'dinov2', 'plip']
cmd = [FM_PYTHON or sys.executable, EXTRACT_PY, '--manifest', os.path.join(PN_FM, 'manifest_local.csv'), '--out', EMB_PN, '--models', *MODELES]
p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
print(p.stdout[-6000:]); print(p.stderr[-3000:] if p.returncode else '')
ZIP = os.path.join(HOME, 'Desktop', 'PanNuke_folds_embeddings_a_copier.zip')
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(EMB_PN, '*')):
        if f.endswith(('.npy', '.txt', '.csv')): z.write(f, os.path.basename(f))
print(f'[OK] {ZIP} créé : à copier sur la machine PanNuke, dans CBHIR_SBC_FOLDS\\FM\\embeddings')
