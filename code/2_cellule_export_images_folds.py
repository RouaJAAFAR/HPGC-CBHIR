# =====================================================================================================
# CELLULE EXPORT (PanNuke) : images des patchs du fold 3 pour l'extraction des embeddings sur la machine DLBCL
# OÙ : juste après la cellule 5 ter, AVANT run_tout(). Durée : 1 à 2 minutes.
# Crée sur le Bureau : PanNuke_FM_folds.zip (à copier sur la machine DLBCL et à extraire sur son Bureau).
# =====================================================================================================
import zipfile
from PIL import Image
EXP = os.path.join(os.path.expanduser('~'), 'Desktop', 'PanNuke_FM_folds'); os.makedirs(os.path.join(EXP, 'images'), exist_ok=True)
rows = []
for pid in TEST_PIDS:
    im = patch_image(pid)
    if im is None: raise FileNotFoundError(f'image introuvable pour {pid}')
    p = os.path.join(EXP, 'images', pid + '.png'); Image.fromarray(im).save(p); rows.append(dict(id=pid, image='images/' + pid + '.png'))
pd.DataFrame(rows).to_csv(os.path.join(EXP, 'manifest_pannuke.csv'), index=False, encoding='utf-8-sig')
ZIP = EXP + '.zip'
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for r in rows: z.write(os.path.join(EXP, r['image']), os.path.join('PanNuke_FM_folds', r['image']))
    z.write(os.path.join(EXP, 'manifest_pannuke.csv'), os.path.join('PanNuke_FM_folds', 'manifest_pannuke.csv'))
print(f'[OK] {len(rows)} images exportées ; à copier sur la machine DLBCL : {ZIP}')
