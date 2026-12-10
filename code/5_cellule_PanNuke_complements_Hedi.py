# =====================================================================================================
# CELLULE COMPLÉMENTS (PanNuke) : dernières analyses pour l'article (remarques de Hedi, points 4 et 6)
#   G. valeurs de tous les paramètres fixés du pipeline, dont tau_CRF               -> 61_parametres_pipeline.csv
#   H. retour à l'image : quelles arêtes la réduction supprime (nouveau protocole)   -> 62, 63
#   I. qualité de segmentation sur TOUT le pli 3 : F1, précision de classe, PQ binaire, mPQ, par organe -> 64
#   J. robustesse au bruit de position des noyaux (graphes reconstruits)             -> 65, 66
#   K. temps de calcul par étape                                                      -> 67
# OÙ : tout à la fin du notebook PanNuke, juste après la CELLULE FINALE (même noyau, ne pas le redémarrer).
# DURÉE : environ 1 h 30 (J est la partie la plus longue). SORTIES : CBHIR_SBC_FOLDS\FM\resultats\FINAL
# Pour aller plus vite : NIVEAUX_BRUIT = (0, 4) divise le temps de J par deux environ.
# =====================================================================================================
import os, time, pickle, shutil, zlib, numpy as np, pandas as pd, networkx as nx
from scipy.stats import wasserstein_distance
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops
NIVEAUX_BRUIT = (0, 3, 6)          # écart-type du bruit de position en pixels ; 0 = contrôle (reconstruction sans bruit)
FD = os.path.join(RES_DIR, 'FINAL'); os.makedirs(FD, exist_ok=True)
T = {}                              # chronomètres (section K)

# ---------------------------------------------------------------------------------------------------
# G. Paramètres fixés du pipeline (pour la section méthode de l'article)
# ---------------------------------------------------------------------------------------------------
W1 = []
cs = [CASE[p] for p in FM_PIDS]
for i in range(len(cs)):
    for j in range(i + 1, len(cs)): W1.append(wasserstein_distance(cs[i]['conf'], cs[j]['conf']))
TAU_CRF = float(np.median(W1))
par = [('alpha (pente de la sigmoïde)', ALPHA_GLOBAL), ('s_merge (part des arêtes gardées)', SMERGE_GLOBAL), ('theta_fuzzy', THETA_GLOBAL),
       ('sigma_s, sigma_f (affinité bilatérale)', 'médianes du patch'), ('kappa (carte de coût géodésique)', GEO_KAPPA),
       ('BP : poids de Potts', BP_POTTS), ('BP : lambda (amortissement 1 - lambda)', BP_LAMBDA), ('BP : itérations max', BP_ITERS), ('BP : tolérance', BP_TOL),
       ('beta de la réduction (BP / cosinus)', 0.70), ('Louvain : résolution', 1.5), ('seuil de contour SBC', BOUNDARY_THR),
       ('aire minimale d un noyau (pixels)', 10), ('tau_CRF (médiane des distances de Wasserstein des confiances)', round(TAU_CRF, 4)),
       ('tau_sem', '1 (S_sem = exp(-L1), sans mise à l échelle)'), ('eta (bloc sémantique / CRF)', ETA_SEM_CRF), ('itérations WL', WL_ITER),
       ('densités de Choquet (sem, str, comp)', f'{G_SEM}, {G_STR}, {G_FUZ}'), ('poids du bloc de composition (dom, ent, p moyen)', '0.40, 0.30, 0.30'),
       ('re-ranking : profondeur k', 50), ('re-ranking : poids image / composition', '0.5 / 0.5'), ('bootstrap : tirages', N_BOOT), ('graine', SEED)]
save(pd.DataFrame(par, columns=['parametre', 'valeur']), '61_parametres_pipeline.csv')
print(f'[G] tau_CRF = {TAU_CRF:.4f}')

# ---------------------------------------------------------------------------------------------------
# H. Retour à l'image : arêtes du graphe échantillonné supprimées par la réduction guidée par BP
# ---------------------------------------------------------------------------------------------------
rowsH = []
for p in FM_PIDS:
    f = CASE[p]['fpg']; Gs, Gr = f.G_sampled, f.G_reduced; G0 = load_graph(p)
    lab = {n: int(np.argmax(node_class_probs(Gs, n))) for n in Gs.nodes()}
    for u, v in Gs.edges():
        pu, pv = np.asarray(Gs.nodes[u].get('pos', (0, 0)), float), np.asarray(Gs.nodes[v].get('pos', (0, 0)), float)
        de = float(np.linalg.norm(pu - pv)); dg = G0[u][v].get('d_geo', np.nan) if G0.has_edge(u, v) else np.nan
        rowsH.append(dict(patch=p, organe=H.parse_patch_label(p), meme_classe=lab[u] == lab[v], longueur_px=de,
                          detour_geodesique=dg / (de + 1e-9) if de > 0 else np.nan, supprimee=not Gr.has_edge(u, v)))
EH = pd.DataFrame(rowsH)
EH['quartile_longueur'] = pd.qcut(EH.longueur_px, 4, labels=['Q1 courtes', 'Q2', 'Q3', 'Q4 longues'])
EH['quartile_detour'] = pd.qcut(EH.detour_geodesique.rank(method='first'), 4, labels=['Q1 dans le noyau / épithélium', 'Q2', 'Q3', 'Q4 traverse stroma ou fond'])
resH = []
for col in ('meme_classe', 'quartile_longueur', 'quartile_detour'):
    for k, g in EH.groupby(col): resH.append(dict(critere=col, groupe=str(k), n_aretes=len(g), part_supprimee=round(g.supprimee.mean(), 3)))
resH.append(dict(critere='toutes', groupe='toutes', n_aretes=len(EH), part_supprimee=round(EH.supprimee.mean(), 3)))
save(EH, '62_aretes_supprimees_detail.csv'); save(pd.DataFrame(resH), '63_retour_image_resume.csv')
print('[H] RETOUR À L IMAGE'); print(pd.DataFrame(resH).to_string(index=False))

# ---------------------------------------------------------------------------------------------------
# I. Segmentation sur tout le pli 3 : F1 de détection, précision de classe, PQ binaire, mPQ (5 classes)
# ---------------------------------------------------------------------------------------------------
def pq(t, p):
    """PQ de Kirillov (appariement IoU > 0,5) entre deux cartes d'instances ; nan si les deux sont vides."""
    ti, pi = [i for i in np.unique(t) if i], [i for i in np.unique(p) if i]
    if not ti and not pi: return np.nan
    if not ti or not pi: return 0.0
    tp, ious, used = 0, [], set()
    for a in ti:
        m = t == a; cand = np.unique(p[m]); best, bi = 0.0, None
        for b in cand:
            if b == 0 or b in used: continue
            pb = p == b; iou = (m & pb).sum() / (m | pb).sum()
            if iou > best: best, bi = iou, b
        if best > 0.5: tp += 1; ious.append(best); used.add(bi)
    fp, fn = len(pi) - tp, len(ti) - tp
    return (sum(ious) / tp if tp else 0.0) * (tp / (tp + 0.5 * fp + 0.5 * fn))
def filt(inst, amin=10):
    out = inst.copy()
    for r in regionprops(inst):
        if r.area < amin: out[inst == r.label] = 0
    return out
model = load_sbc('multi'); rowsI = []; NUC = {}; T['segmentation'] = 0.0; n_seg = 0
for org in ORGANS:
    I_, M_ = pannuke(org); idx = SPLIT[(SPLIT.organe == org) & (SPLIT.split == 'test')].indice_organe.to_numpy()
    for k in idx:
        img, msk = _take(I_, int(k)), _take(M_, int(k)); pid = f'{org}_img{int(k)}_graph'
        t0 = time.time(); prob, bnd = sbc_predict(model, img); T['segmentation'] += time.time() - t0; n_seg += 1
        ip = filt(instances_from_prediction(prob, bnd)); ig, Pg = instances_from_gt(msk)
        cp = np.zeros_like(ip); cg = np.zeros_like(ig)
        for r in regionprops(ip): cp[ip == r.label] = int(prob[:5][:, r.coords[:, 0], r.coords[:, 1]].mean(1).argmax()) + 1
        for r in regionprops(ig): cg[ig == r.label] = int(Pg[:, r.coords[:, 0], r.coords[:, 1]].mean(1).argmax()) + 1
        nuc_p = nuclei_from_instances(ip, prob[:5]); nuc_g = nuclei_from_instances(ig, Pg)
        row = dict(patch=pid, organe=org, PQ_binaire=pq(ig, ip), **detection_quality(nuc_p, nuc_g))
        for c in range(5): row[f'PQ_{CLS[c]}'] = pq(ig * (cg == c + 1), ip * (cp == c + 1))
        rowsI.append(row)
        if pid in TEST_PIDS: NUC[pid] = nuc_p
    print(f'[I] {org} : {len(idx)} patchs')
EI = pd.DataFrame(rowsI); pcl = [f'PQ_{c}' for c in CLS]; EI['mPQ'] = EI[pcl].mean(1, skipna=True)
def resume(g):
    d = dict(n_patchs=len(g), F1=g.F1.mean(), precision_classe=g.acc_classe.mean(), PQ_binaire=g.PQ_binaire.mean(), mPQ=np.nanmean(g[pcl].mean(0, skipna=True)))
    d.update({c: g[c].mean(skipna=True) for c in pcl}); return pd.Series(d)
SI = pd.concat([EI.groupby('organe').apply(resume), resume(EI).to_frame('Tous (pli 3)').T]).round(3)
save(EI, '64a_segmentation_pli3_par_patch.csv'); save(SI.reset_index().rename(columns={'index': 'organe'}), '64_segmentation_pli3_par_organe.csv')
print('[I] SEGMENTATION PLI 3'); print(SI[['n_patchs', 'F1', 'precision_classe', 'PQ_binaire', 'mPQ']].to_string())
T['segmentation'] /= max(n_seg, 1)

# ---------------------------------------------------------------------------------------------------
# J. Bruit de position : centroïdes déplacés (gaussienne, sigma en pixels), graphes CRF reconstruits,
#    pipeline HPGC complet relancé (mêmes paramètres, même graine). Le niveau 0 est le contrôle.
# ---------------------------------------------------------------------------------------------------
def build_noisy(sig, out):
    if os.path.isdir(out): shutil.rmtree(out)
    os.makedirs(out); t_g = 0.0
    for pid in TEST_PIDS:
        org, k = split_pid(pid); _CUR_IMG[0] = np.asarray(_take(pannuke(org)[0], k))
        nuc = [dict(x, features=np.array(x['features'], np.float32)) for x in NUC[pid]]
        if sig > 0:
            r = np.random.default_rng(1000 + int(sig * 10) + zlib.crc32(pid.encode()) % 100000)
            for x in nuc:
                cy, cx = np.clip(np.asarray(x['centroid']) + r.normal(0, sig, 2), 0, 255)
                x['centroid'] = (float(cy), float(cx)); x['features'][0], x['features'][1] = cy, cx
        t0 = time.time(); G = crf_graph(nuc); t_g += time.time() - t0
        with open(os.path.join(out, pid + '.pkl'), 'wb') as fh: pickle.dump(G, fh)
    return t_g / len(TEST_PIDS)
def comp_from_cases(cases, pids):
    by = {c['pid']: c for c in cases}; D = []
    for p in pids:
        f = by[p]['fpg']; G, part = f.G_reduced, f.partition; nodes = list(G.nodes())
        P = np.array([node_class_probs(G, n) for n in nodes], float)
        D.append(descr_from(P, nodes, memberships(G, part, 'dures', nodes)))
    return compo_sim(D)
RUNS = {}
for sig in NIVEAUX_BRUIT:
    d = os.path.join(OUT_DIR, f'g_bruit_position_{sig}px'); tg = build_noisy(sig, d)
    t0 = time.time()
    with patched(**pipeline_fns('corrige')): RUNS[sig] = run_hpgc(f'bruit_position_{sig}px', d)
    if sig == 0: T['graphe CRF (affinité bilatérale)'] = tg; T['pipeline HPGC (échantillonnage, BP, réduction, Louvain, descripteur)'] = (time.time() - t0) / max(len(RUNS[0]['pids']), 1)
    print(f'[J] bruit {sig} px : {len(RUNS[sig]["pids"])} graphes valides')
COM = [p for p in FM_PIDS if all(p in r['pids'] for r in RUNS.values())]; ix = [FM_PIDS.index(p) for p in COM]
ORGc, REFc = [ORG[i] for i in ix], REF[ix]; Simg = FM[PLIP][np.ix_(ix, ix)]
methJ = {'Exécution principale : bloc de composition': S_COMP[np.ix_(ix, ix)],
         f'Exécution principale : {PLIP} re-classé': rerank(Simg, S_COMP[np.ix_(ix, ix)], 50, 'mixte'), f'Image seule : {PLIP}': Simg}
for sig, r in RUNS.items():
    Sc = comp_from_cases(r['cases'], COM); lab = 'contrôle sans bruit' if sig == 0 else f'bruit {sig} px'
    methJ[f'{lab} : bloc de composition'] = Sc; methJ[f'{lab} : {PLIP} re-classé'] = rerank(Simg, Sc, 50, 'mixte')
PQJ, SUMJ, _, _ = evaluate_common(methJ, COM, ORGc, REFc, 'vérité terrain')
pairsJ = [(f'contrôle sans bruit : {b}', f'bruit {s} px : {b}') for s in NIVEAUX_BRUIT if s > 0 for b in ('bloc de composition', f'{PLIP} re-classé')]
pairsJ += [('Exécution principale : bloc de composition', 'contrôle sans bruit : bloc de composition'), (f'Image seule : {PLIP}', f'contrôle sans bruit : {PLIP} re-classé')]
pairsJ += [(f'Image seule : {PLIP}', f'bruit {s} px : {PLIP} re-classé') for s in NIVEAUX_BRUIT if s > 0]
DIFJ = paired(PQJ, pairsJ, metrics=('P5',)); save(SUMJ, '65_bruit_position_IC95.csv'); save(DIFJ, '66_bruit_position_differences.csv')
print(f'\n[J] BRUIT DE POSITION ({len(COM)} requêtes communes)'); table(SUMJ, DIFJ, 'bruité moins contrôle')

# ---------------------------------------------------------------------------------------------------
# K. Temps de calcul (secondes par patch ou par requête, matériel de cette machine)
# ---------------------------------------------------------------------------------------------------
t0 = time.time(); _ = compo_sim([case_descr(p) for p in FM_PIDS]); t_desc = time.time() - t0
t0 = time.time(); _ = rerank(FM[PLIP], S_COMP, 50, 'mixte'); t_rr = (time.time() - t0) / len(FM_PIDS)
import torch, platform
hw = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()
TK = [dict(etape='segmentation SBC-UNet3+ (par patch 256 x 256)', secondes=T['segmentation']),
      dict(etape='graphe CRF, affinité bilatérale (par patch)', secondes=T.get('graphe CRF (affinité bilatérale)', np.nan)),
      dict(etape='pipeline HPGC : échantillonnage, BP, réduction, Louvain, descripteur (par patch)', secondes=T.get('pipeline HPGC (échantillonnage, BP, réduction, Louvain, descripteur)', np.nan)),
      dict(etape=f'matrice du bloc de composition ({len(FM_PIDS)} x {len(FM_PIDS)}, par requête)', secondes=t_desc / len(FM_PIDS)),
      dict(etape='re-ranking du top 50 (par requête)', secondes=t_rr)]
TK = pd.DataFrame(TK); TK['materiel'] = hw; TK['secondes'] = TK.secondes.round(4)
save(TK, '67_temps_de_calcul.csv'); print('[K] TEMPS DE CALCUL'); print(TK.to_string(index=False))
print(f'\n[OK] Compléments terminés. Envoie-moi en zip le dossier {FD} et la sortie de cette cellule.')
