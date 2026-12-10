# =====================================================================================================
# CELLULE 11 (machine DLBCL, rjaafar) : embeddings des 6 modèles d'image sur TOUT le fold 3 de PanNuke
# AVANT : extraire PanNuke_FM_fold3_complet.zip sur le Bureau (on obtient Bureau\PanNuke_FM_fold3_complet\images
#         et manifest_pannuke.csv).
# OÙ : notebook HPGC_CBHIR_DLBCL_COMPLET.ipynb. Exécuter d'abord la cellule 3 (configuration, RUN_FM = False)
#      et la cellule 20 (EXTRACT_PY, env), puis CETTE cellule dans une nouvelle cellule.
# DURÉE : 1 à 2 heures (UNI est le plus long). Un modèle déjà extrait n'est pas recalculé.
# SORTIE : Bureau\PanNuke_fold3_complet_embeddings.zip  (à copier sur la machine PanNuke, voir la fin)
# =====================================================================================================
import os, sys, glob, zipfile, subprocess, pandas as pd
HF_TOKEN = 'hf_COLLE_TON_JETON_ICI'      # nouveau jeton (type Read) : huggingface.co > Settings > Access Tokens
MODELES = ['resnet50', 'yottixel_like', 'dinov2', 'plip', 'uni', 'conch']

PY = FM_PYTHON or sys.executable
env2 = dict(env); env2['HF_TOKEN'] = HF_TOKEN; env2['HUGGING_FACE_HUB_TOKEN'] = HF_TOKEN
PN_FM = os.path.join(HOME, 'Desktop', 'PanNuke_FM_fold3_complet')
if not os.path.exists(os.path.join(PN_FM, 'manifest_pannuke.csv')):
    raise FileNotFoundError(f'{PN_FM}\\manifest_pannuke.csv introuvable : extraire PanNuke_FM_fold3_complet.zip sur le Bureau')
M = pd.read_csv(os.path.join(PN_FM, 'manifest_pannuke.csv'), encoding='utf-8-sig')
M['image'] = [os.path.join(PN_FM, 'images', os.path.basename(str(p).replace('\\', '/'))) for p in M.image]
manq = [p for p in M.image if not os.path.exists(p)]
print(f'{len(M)} images, {len(manq)} introuvables', manq[:3])
if manq: raise FileNotFoundError('images manquantes : vérifier l extraction du zip')
MAN = os.path.join(PN_FM, 'manifest_local.csv'); M.to_csv(MAN, index=False, encoding='utf-8-sig')
EMB = os.path.join(PN_FM, 'embeddings'); os.makedirs(EMB, exist_ok=True)

for mod in MODELES:          # un modèle à la fois : un échec n'empêche pas les autres
    p = subprocess.run([PY, EXTRACT_PY, '--manifest', MAN, '--out', EMB, '--models', mod], env=env2,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(f'===== {mod} =====\n', p.stdout[-1500:], '\n', p.stderr[-1500:] if p.returncode else '')

ok = []
for mod in MODELES:
    fe, fi = os.path.join(EMB, f'emb_{mod}.npy'), os.path.join(EMB, f'ids_{mod}.txt')
    if os.path.exists(fe) and os.path.exists(fi):
        n = len([l for l in open(fi, encoding='utf-8').read().split('\n') if l])
        print(f'[{mod}] {n} embeddings' + ('' if n == len(M) else f'  ATTENTION : {len(M)} attendus')); ok.append(mod)
    else: print(f'[{mod}] ABSENT')
ZIP = os.path.join(HOME, 'Desktop', 'PanNuke_fold3_complet_embeddings.zip')
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for mod in ok:
        for f in (f'emb_{mod}.npy', f'ids_{mod}.txt'): z.write(os.path.join(EMB, f), f)
print(f'[OK] {ZIP} : copier son contenu sur la machine PanNuke dans CBHIR_SBC_FOLD3_COMPLET\\FM\\embeddings')
