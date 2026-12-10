# =====================================================================================================
# CELLULE MACHINE PANNUKE : UNI et CONCH seuls, puis reclassés par le bloc de composition (même protocole)
# OÙ : tout à la fin du notebook PanNuke, dans le noyau où la CELLULE FINALE et les compléments ont tourné.
# AVANT : copier le contenu de PanNuke_UNI_CONCH_a_copier.zip dans CBHIR_SBC_FOLDS\FM\embeddings
#         (fichiers emb_uni.npy, ids_uni.txt, emb_conch.npy, ids_conch.txt).
# LANCEMENT (pas de copier-coller) : enregistrer ce fichier sur le Bureau, puis dans une nouvelle cellule :
#   exec(open(r'C:/Users/user/Desktop/7_cellule_PanNuke_UNI_CONCH.py', encoding='utf-8').read())
# DURÉE : 2 à 5 minutes. SORTIES : FINAL\68_UNI_CONCH_IC95.csv et 69_UNI_CONCH_differences.csv
# =====================================================================================================
import os, numpy as np, pandas as pd
EMB = os.path.join(FM_DIR, 'embeddings')
NEW = {'uni': 'UNI (ViT-L/16)', 'conch': 'CONCH (ViT-B/16)'}
methU, pairsU = {}, []
for mn, nm in NEW.items():
    fe, fi = os.path.join(EMB, f'emb_{mn}.npy'), os.path.join(EMB, f'ids_{mn}.txt')
    if not os.path.exists(fe): print(f'[ABSENT] {fe}'); continue
    E = np.load(fe); pos = {p: k for k, p in enumerate(open(fi, encoding='utf-8').read().split('\n')) if p}
    manq = [p for p in FM_PIDS if p not in pos]
    if manq: print(f'[ATTENTION] {nm} : {len(manq)} patchs sans embedding, modèle ignoré', manq[:3]); continue
    S = cos_matrix(E[[pos[p] for p in FM_PIDS]])
    rr = f'{nm} re-classé (top 50, 0,5 image + 0,5 composition)'
    methU[f'Image : {nm}'] = S; methU[rr] = rerank(S, S_COMP, 50, 'mixte'); pairsU.append((f'Image : {nm}', rr))
if not methU: raise RuntimeError('Aucun embedding UNI ou CONCH trouvé dans ' + EMB)
methU[f'Image : {PLIP}'] = FM[PLIP]; methU[f'{PLIP} re-classé (top 50, 0,5 image + 0,5 composition)'] = rerank(FM[PLIP], S_COMP, 50, 'mixte')
pairsU += [(f'Image : {PLIP}', m) for m in methU if m.startswith('Image : ') and PLIP not in m]
PQU, SUMU, _, _ = evaluate_common(methU, FM_PIDS, ORG, REF, 'vérité terrain')
DIFU = paired(PQU, pairsU, metrics=('P5', 'MAP'))
save(SUMU, '68_UNI_CONCH_IC95.csv'); save(DIFU, '69_UNI_CONCH_differences.csv')
print(f'\n[UNI / CONCH] {len(FM_PIDS)} requêtes'); table(SUMU, DIFU, 'reclassé moins image seule ; modèle moins PLIP')
print('[OK] Envoie-moi les fichiers 68 et 69 et cette sortie.')
