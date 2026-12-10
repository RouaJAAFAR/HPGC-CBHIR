# =====================================================================================================
# CELLULE MACHINE DLBCL (rjaafar) : embeddings UNI et CONCH des 908 patchs PanNuke du pli 3
# À LANCER SEULEMENT quand Hugging Face a accepté tes demandes d'accès à MahmoodLab/UNI et MahmoodLab/conch
# (pages https://huggingface.co/MahmoodLab/UNI et https://huggingface.co/MahmoodLab/conch : bouton « Agree and access »).
# OÙ : notebook HPGC_CBHIR_DLBCL_COMPLET.ipynb. Exécuter d'abord la cellule 3 (configuration, RUN_FM = False)
#      et la cellule 13 (EXTRACT_PY, env), puis CETTE cellule dans une nouvelle cellule.
# PRÉREQUIS : le dossier Bureau\PanNuke_FM_folds existe déjà (extraction du 28/11).
# DURÉE : 20 à 40 minutes (téléchargement des poids, environ 1,5 Go, puis extraction).
# SORTIE : Bureau\PanNuke_UNI_CONCH_a_copier.zip
# =====================================================================================================
import os, sys, glob, zipfile, subprocess
HF_TOKEN = 'hf_COLLE_TON_JETON_ICI'          # huggingface.co > Settings > Access Tokens > New token (type Read)

PY = FM_PYTHON or sys.executable
env2 = dict(env); env2['HF_TOKEN'] = HF_TOKEN; env2['HUGGING_FACE_HUB_TOKEN'] = HF_TOKEN
# 1. paquets nécessaires (timm récent pour UNI, paquet CONCH)
for pk in (['timm>=0.9.8', 'huggingface_hub'], ['git+https://github.com/Mahmoodlab/CONCH.git']):
    r = subprocess.run([PY, '-m', 'pip', 'install', '-q', *pk], capture_output=True, text=True, encoding='utf-8', errors='replace')
    print('[pip]', ' '.join(pk), 'OK' if r.returncode == 0 else 'ÉCHEC\n' + r.stderr[-1500:])
# 2. vérification de l'accès (sans rien télécharger de lourd)
chk = ("from huggingface_hub import HfApi; import os\n"
       "for r in ('MahmoodLab/UNI', 'MahmoodLab/conch'):\n"
       "    try: HfApi().auth_check(r, token=os.environ['HF_TOKEN']); print('ACCES OK', r)\n"
       "    except Exception as e: print('ACCES REFUSE', r, type(e).__name__)\n")
print(subprocess.run([PY, '-c', chk], env=env2, capture_output=True, text=True, encoding='utf-8', errors='replace').stdout)
# 3. extraction, un modèle à la fois (un échec n'empêche pas l'autre)
PN_FM = os.path.join(HOME, 'Desktop', 'PanNuke_FM_folds'); EMB_PN = os.path.join(PN_FM, 'embeddings')
MAN = os.path.join(PN_FM, 'manifest_local.csv')
for mod in ('uni', 'conch'):
    p = subprocess.run([PY, EXTRACT_PY, '--manifest', MAN, '--out', EMB_PN, '--models', mod], env=env2, capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(f'===== {mod} =====\n', p.stdout[-2500:], '\n', p.stderr[-2500:] if p.returncode else '')
ZIP = os.path.join(HOME, 'Desktop', 'PanNuke_UNI_CONCH_a_copier.zip')
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(EMB_PN, '*uni*')) + glob.glob(os.path.join(EMB_PN, '*conch*')): z.write(f, os.path.basename(f))
    print('[ZIP] contenu :', z.namelist())
print(f'[OK] {ZIP} : à copier sur la machine PanNuke, dans CBHIR_SBC_FOLDS\\FM\\embeddings')
