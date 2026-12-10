# =====================================================================================================
# CELLULE 9 (machine DLBCL) : export en PNG/JPG des lames TMA H&E de DLBCL-Morph et des carottes par patient
# OÙ : n'importe où dans le notebook DLBCL (seuls openslide, pandas et PIL sont nécessaires).
# SORTIE : Bureau\DLBCL_WSI_apercus  +  Bureau\DLBCL_WSI_apercus.zip (à m'envoyer)
#   lames\<TMA>_apercu.jpg          : aperçu de chaque lame TMA entière (côté max 4000 px)
#   carottes\<patient>_<TMA>_<k>.jpg : chaque carotte H&E d'un patient (côté max 2000 px)
# =====================================================================================================
import os, glob, zipfile, pandas as pd
from PIL import Image
import openslide
Image.MAX_IMAGE_PIXELS = None
HOME = os.path.expanduser('~')
DLBCL_MORPH = os.path.join(HOME, 'Desktop', 'Serveur ISEP', 'DLBCL-Morphology_DATASET', 'DLBCL-Morph')
HE = os.path.join(DLBCL_MORPH, 'TMA', 'HE')
OUT = os.path.join(HOME, 'Desktop', 'DLBCL_WSI_apercus'); os.makedirs(os.path.join(OUT, 'lames'), exist_ok=True); os.makedirs(os.path.join(OUT, 'carottes'), exist_ok=True)
N_PATIENTS = 10          # nombre de patients exportés (mettre None pour toute la cohorte)
COTE_LAME, COTE_CAROTTE = 4000, 2000

assert os.path.isdir(HE), f'Dossier introuvable : {HE}'
print('Fichiers dans TMA\\HE :', sorted(os.listdir(HE))[:20])

def rgb(im):
    im = im.convert('RGB'); im.info.pop('icc_profile', None); return im

def lire(chemin, box=None, cote=2000):
    """Lit une lame (ou une région xs, ys, xe, ye au niveau 0) au niveau de résolution le plus adapté."""
    sl = openslide.OpenSlide(chemin)
    x0, y0, x1, y1 = box if box is not None else (0, 0, *sl.dimensions)
    w, h = x1 - x0, y1 - y0
    lvl = sl.get_best_level_for_downsample(max(w, h) / cote)
    d = sl.level_downsamples[lvl]
    im = sl.read_region((int(x0), int(y0)), lvl, (max(1, int(w / d)), max(1, int(h / d))))
    sl.close(); im = rgb(im); im.thumbnail((cote, cote)); return im

def fichier_tma(tma):
    for c in [os.path.join(HE, tma)] + glob.glob(os.path.join(HE, tma + '.*')):
        if os.path.isfile(c): return c
    return None

# 1. aperçu de chaque lame TMA entière
for f in sorted(os.listdir(HE)):
    p = os.path.join(HE, f)
    try:
        im = lire(p, cote=COTE_LAME); dst = os.path.join(OUT, 'lames', os.path.splitext(f)[0] + '_apercu.jpg')
        im.save(dst, quality=90); print('[LAME]', f, im.size)
    except Exception as e:
        print('[IGNORÉ]', f, type(e).__name__, e)

# 2. carottes H&E par patient
ann = pd.read_csv(os.path.join(DLBCL_MORPH, 'TMA', 'annotations.csv'))
ann = ann[ann.stain.astype(str).str.upper() == 'HE']
pids = sorted(ann.patient_id.unique())
if N_PATIENTS: pids = pids[:N_PATIENTS]
for pid in pids:
    for k, r in enumerate(ann[ann.patient_id == pid].itertuples()):
        p = fichier_tma(str(r.tma_id))
        if p is None: print('[MANQUE] lame', r.tma_id); continue
        try:
            im = lire(p, (r.xs, r.ys, r.xe, r.ye), COTE_CAROTTE)
            im.save(os.path.join(OUT, 'carottes', f'{pid}_{os.path.splitext(str(r.tma_id))[0]}_{k}.jpg'), quality=92)
            print('[CAROTTE]', pid, r.tma_id, im.size)
        except Exception as e:
            print('[ERREUR]', pid, r.tma_id, e)

ZIP = OUT + '.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_STORED) as z:
    for f in glob.glob(os.path.join(OUT, '*', '*.jpg')): z.write(f, os.path.relpath(f, OUT))
print(f'\n[OK] Images dans {OUT}. Envoie-moi {ZIP} ({os.path.getsize(ZIP) / 1e6:.1f} Mo).')
