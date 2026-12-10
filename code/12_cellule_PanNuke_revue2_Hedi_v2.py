# =====================================================================================================
# CELLULE 12 (machine PanNuke) : analyses demandées par la revue 2 de Hedi
#   R0. effectifs : patchs, graphes valides, graphes dégénérés, requêtes par protocole      -> 70
#   R1. correction de Holm sur les 18 tests du re-ranking (6 modèles x P1, P2, P3)          -> 71
#   R2. re-ranking avec d'autres scores du graphe : p moyen seul, dom + ent, histogramme
#       de classes, histogramme + morphologie (6 modèles)                                    -> 72, 73
#   R3. comparaison des réductions : sans réduction, similarité de classes, seuil
#       d'affinité, réduction guidée par BP (même règle de réduction, même Louvain)          -> 74, 75, 76
#   R4. résultats par organe (P@5 sous P1, P2, P3 ; gains du re-ranking par organe)          -> 77, 78
#   R5. modularité avec gamma = 1 et gamma = 1.5 (gamma de Louvain)                          -> 79
#   R6. tirages répétés de 50 patchs par organe (seulement si tout le fold 3 a été calculé) -> 80, 81
# OÙ : tout à la fin du notebook PanNuke, dans le noyau où CELLULE 2, la CELLULE FINALE (4) et la cellule
#      UNI / CONCH (7) viennent de tourner. Fonctionne sur 908 patchs comme sur tout le fold 3.
# LANCEMENT : enregistrer ce fichier sur le Bureau, puis dans une nouvelle cellule :
#   exec(open(r'C:/Users/user/Desktop/12_cellule_PanNuke_revue2_Hedi.py', encoding='utf-8').read())
# DURÉE : 20 à 40 min sur 908 patchs ; 2 à 4 h sur tout le fold 3. SORTIES : FM\resultats\REVUE2
# =====================================================================================================
import os, gc, time, zlib, numpy as np, pandas as pd, networkx as nx
import community.community_louvain as community_louvain
FR = os.path.join(RES_DIR, 'REVUE2'); os.makedirs(FR, exist_ok=True)
def save2(df, name): df.to_csv(os.path.join(FR, name), index=False, encoding='utf-8-sig'); print('[SAVED]', name)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
RNG = np.random.default_rng(SEED)
N = len(FM_PIDS); iu = np.triu_indices(N, 1)
RR = 'top 50, 0,5 image + 0,5 composition'
PROT = ['P1', 'P2', 'P3']
def pshort(s): return s[:2]
def boot_ci(d, B=2000, rng=None):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    if len(d) == 0: return np.nan, np.nan
    rng = rng or np.random.default_rng(SEED); m = np.array([rng.choice(d, len(d)).mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

# ---- 6 modèles d'image : les 4 de CELLULE 2 + UNI et CONCH (embeddings du dossier FM\embeddings)
IMG = dict(FM)
for mn, nm in (('uni', 'UNI (ViT-L/16)'), ('conch', 'CONCH (ViT-B/16)')):
    fe, fi = os.path.join(FM_DIR, 'embeddings', f'emb_{mn}.npy'), os.path.join(FM_DIR, 'embeddings', f'ids_{mn}.txt')
    if os.path.exists(fe):
        E = np.load(fe); pos = {p: k for k, p in enumerate(open(fi, encoding='utf-8').read().split('\n')) if p}
        if all(p in pos for p in FM_PIDS): IMG[nm] = cos_matrix(E[[pos[p] for p in FM_PIDS]])
        else: print(f'[ATTENTION] {nm} : embeddings incomplets, modèle ignoré')
    else: print(f'[ATTENTION] {nm} : {fe} absent, modèle ignoré')
# dédoublonnage (UNI et CONCH peuvent déjà être dans FM) et passage en float32 pour la mémoire
def _norm(n): return n.split(' (')[0].strip()
_seen, _IMG = set(), {}
for _k, _v in IMG.items():
    if _norm(_k) in _seen: continue
    _seen.add(_norm(_k)); _IMG[_norm(_k)] = np.asarray(_v, np.float32)
IMG = _IMG; S_COMP = np.asarray(S_COMP, np.float32)
# sections R2 et R3 : sur tout le fold 3, limiter les modèles évités en mémoire (R1 et R4 gardent les 6)
MODELES_LOURD = list(IMG) if N < 1500 else [m for m in ('ResNet-50 ImageNet', 'UNI', 'CONCH') if m in IMG]
print(f'[INFO] {N} requêtes candidates ; modèles d image : {list(IMG)}')
print(f'[INFO] sections R2 et R3 sur : {MODELES_LOURD}')

# =====================================================================================================
# R0. Effectifs
# =====================================================================================================
annot = {p: (lambda h: h is not None and h.sum() > 0)(gt_histogram(p)) for p in TEST_PIDS}
n_test, n_annot = len(TEST_PIDS), sum(annot.values())
valid = set(CASE); deg_annot = [p for p in TEST_PIDS if annot[p] and p not in valid]
valid_no_annot = [p for p in valid if not annot.get(p, False)]
_, s0, _, _ = evaluate_common({'Bloc de composition': S_COMP}, FM_PIDS, ORG, REF, 'vérité terrain')
rows0 = [('patchs du fold 3 tirés (TEST_PIDS)', n_test), ('dont patchs avec au moins un noyau annoté', n_annot),
         ('graphes valides (au moins 2 noeuds et une arête après réduction)', len(valid)),
         ('graphes valides sans noyau annoté (exclus de l évaluation)', len(valid_no_annot)),
         ('patchs annotés à graphe dégénéré (repli de la section E)', len(deg_annot)),
         ('cas évalués (graphe valide et noyau annoté) = FM_PIDS', N)]
rows0 += [('cas valides et annotés (= cas évalués + requêtes écartées)', len(valid) - len(valid_no_annot))]
rows0 += [(f'requêtes évaluées sous {r.protocole}', int(r.n_requetes)) for r in s0.itertuples()]
R0 = pd.DataFrame(rows0, columns=['effectif', 'valeur']); save2(R0, '70_effectifs.csv')
print('\n[R0] EFFECTIFS'); print(R0.to_string(index=False))
print(f'  contrôle : {n_annot} patchs annotés = {N} cas évalués + {len(deg_annot)} dégénérés ? '
      f'{"oui" if n_annot == len(valid) - len(valid_no_annot) + len(deg_annot) else "NON, voir 70_effectifs.csv"}')

# =====================================================================================================
# R1. Re-ranking des 6 modèles + correction de Holm (test de permutation apparié par inversion de signe)
# =====================================================================================================
methR = {'Bloc de composition seul': S_COMP, C_KEY: CFG[C_KEY]}
for nm, S in IMG.items():
    methR[f'Image : {nm}'] = S; methR[f'{nm} re-classé ({RR})'] = rerank(S, S_COMP, 50, 'mixte')
PQR, SUMR, _, _ = evaluate_common(methR, FM_PIDS, ORG, REF, 'vérité terrain')
pairsR = [(f'Image : {nm}', f'{nm} re-classé ({RR})') for nm in IMG]
DIFR = paired(PQR, pairsR, metrics=('P5',))
save2(SUMR, '71a_reranking_6_modeles_IC95.csv'); save2(PQR, '71b_reranking_par_requete.csv')
def signflip_p(d, B=20000, rng=None):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; obs = abs(d.mean()); rng = rng or np.random.default_rng(SEED); cnt = 0
    for b0 in range(0, B, 1000):
        s = rng.choice((-1.0, 1.0), size=(min(1000, B - b0), len(d))); cnt += int((np.abs((s * d).mean(1)) >= obs - 1e-12).sum())
    return (cnt + 1) / (B + 1)
rows1 = []
for pn, sub in PQR.groupby('protocole', sort=False):
    piv = sub.pivot_table(index='requete', columns='methode', values='P5')
    for a, b in pairsR:
        d = (piv[b] - piv[a]).dropna().values; lo, hi = boot_ci(d)
        rows1.append(dict(protocole=pshort(pn), modele=a.replace('Image : ', ''), n_requetes=len(d), difference=d.mean(),
                          IC95_bas=lo, IC95_haut=hi, p_permutation=signflip_p(d)))
H1 = pd.DataFrame(rows1); m = len(H1); order = np.argsort(H1.p_permutation.values); adj = np.empty(m); run = 0.0
for k, i in enumerate(order): run = max(run, min(1.0, (m - k) * H1.p_permutation.values[i])); adj[i] = run
H1['p_Holm'] = adj; H1['significatif_IC95'] = (H1.IC95_bas > 0) | (H1.IC95_haut < 0); H1['significatif_Holm_5pc'] = H1.p_Holm < 0.05
save2(H1, '71_reranking_Holm_18_tests.csv')
gc.collect()
print(f'\n[R1] RE-RANKING ET CORRECTION DE HOLM ({m} tests, permutation par inversion de signe, 20 000 tirages)')
print(H1.round(4).to_string(index=False))

# =====================================================================================================
# R2. Re-ranking avec d'autres scores du graphe
# =====================================================================================================
DSC = [case_descr(p) for p in FM_PIDS]                         # (dom, ent, p moyen), appartenances dures
S_PBAR = fj_mat([d[2] for d in DSC]); np.fill_diagonal(S_PBAR, 1.0)
S_DOMENT = (0.40 * fj_mat([d[0] for d in DSC]) + 0.30 * fj_mat([d[1] for d in DSC])) / 0.70; np.fill_diagonal(S_DOMENT, 1.0)
G_ = {p: load_graph(p) for p in FM_PIDS}
P_ = {p: np.array([node_class_probs(G_[p], n) for n in G_[p].nodes()], float).reshape(-1, 5) for p in FM_PIDS}
S_HIST = cos_matrix([P_[p].sum(0) for p in FM_PIDS])
Mv = np.array([morph_vector(G_[p], P_[p], node_xy(G_[p])) for p in FM_PIDS], float); Mv = (Mv - Mv.mean(0)) / (Mv.std(0) + 1e-9)
S_HMORPH = cos_matrix(Mv)
SCORES = {'composition (dom 0.4, ent 0.3, p moyen 0.3)': S_COMP, 'p moyen seul': S_PBAR, 'dom + ent (sans p moyen)': S_DOMENT,
          'histogramme de classes': S_HIST, 'histogramme + morphologie': S_HMORPH}
methS, pairsS = {}, []
for sn, Sg in SCORES.items(): methS[f'Score seul : {sn}'] = Sg
for nm in MODELES_LOURD:
    S = IMG[nm]; methS[f'Image : {nm}'] = S
    for sn, Sg in SCORES.items():
        mm = f'{nm} re-classé par {sn}'; methS[mm] = rerank(S, Sg, 50, 'mixte'); pairsS.append((f'Image : {nm}', mm))
        if not sn.startswith('composition'): pairsS.append((f'{nm} re-classé par {list(SCORES)[0]}', mm))
for _k in list(methS): methS[_k] = np.asarray(methS[_k], np.float32)
PQS, SUMS, _, _ = evaluate_common(methS, FM_PIDS, ORG, REF, 'vérité terrain')
DIFS = paired(PQS, pairsS, metrics=('P5',)); save2(SUMS, '72_reranking_scores_graphe_IC95.csv'); save2(DIFS, '73_reranking_scores_graphe_differences.csv')
print('\n[R2] RE-RANKING PAR DIFFÉRENTS SCORES DU GRAPHE (P@5 ; gain par rapport à l image seule)')
tS = SUMS.assign(prot=SUMS.protocole.str[:2]).pivot_table(index='methode', columns='prot', values='P5', aggfunc='first').round(3)
print(tS.to_string())
dS = DIFS[DIFS.de.str.startswith('Image : ')].assign(prot=lambda x: x.protocole.str[:2])
dS['val'] = dS.apply(lambda r: f'{r.difference:+.3f}' + ('*' if r.significatif else ''), axis=1)
print(dS.pivot_table(index='vers', columns='prot', values='val', aggfunc='first').to_string())
dS2 = DIFS[~DIFS.de.str.startswith('Image : ')].assign(prot=lambda x: x.protocole.str[:2])
dS2['val'] = dS2.apply(lambda r: f'{r.difference:+.3f}' + ('*' if r.significatif else ''), axis=1)
print('  différence avec le re-ranking par le bloc de composition :')
print(dS2.pivot_table(index='vers', columns='prot', values='val', aggfunc='first').to_string())
del methS, SCORES, S_PBAR, S_DOMENT, S_HIST, S_HMORPH; gc.collect()

# =====================================================================================================
# R3. Comparaison des réductions (même graphe échantillonné, même règle de réduction, même Louvain)
#     règle : arêtes triées par score, on garde les floor(0,5 |E_s|) meilleures (au moins une), puis on retire
#     celles sous le 25e centile des scores ; cellules isolées retirées ; Louvain gamma = 1,5, graine 42, poids = score.
# =====================================================================================================
def aff(G0, Gs, u, v):
    if G0.has_edge(u, v) and 'weight' in G0[u][v]: return float(G0[u][v]['weight'])
    d = Gs[u][v]; return float(d.get('weight', d.get('prob', 0.5)))
def cosv(a, b): return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
def reduce_by(Gs, score):
    E = sorted(((score[(u, v)], u, v) for u, v in Gs.edges()), key=lambda t: -t[0])
    if not E: return Gs.copy()
    thr = float(np.percentile([e[0] for e in E], 25)); keep = max(1, int(SMERGE_GLOBAL * len(E)))
    R = nx.Graph(); R.add_nodes_from(Gs.nodes(data=True))
    for s, u, v in E[:keep]:
        if s >= thr: R.add_edge(u, v, weight=s)
    iso = list(nx.isolates(R))
    if iso and R.number_of_nodes() > len(iso): R.remove_nodes_from(iso)
    return R if R.number_of_edges() > 0 else Gs.copy()
def louvain(G):
    if G.number_of_edges() == 0: return {n: k for k, n in enumerate(G.nodes())}
    return community_louvain.best_partition(G, weight='weight', resolution=1.5, random_state=42)
def modularity_g(G, part, gamma):
    m = G.size(weight='weight')
    if m <= 0: return np.nan
    lc, dc = {}, {}
    for u, v, d in G.edges(data=True):
        if part[u] == part[v]: lc[part[u]] = lc.get(part[u], 0.0) + d.get('weight', 1.0)
    for n, k in G.degree(weight='weight'): dc[part[n]] = dc.get(part[n], 0.0) + k
    return float(sum(lc.get(c, 0.0) / m - gamma * (dc[c] / (2 * m)) ** 2 for c in dc))
VAR = ['Sans réduction (graphe échantillonné)', 'Réduction par similarité de classes', 'Réduction par seuil d affinité', 'Réduction guidée par BP (méthode)']
DV = {v: [] for v in VAR}; ST = []
for p in FM_PIDS:
    f = CASE[p]['fpg']; Gs, Gr, G0 = f.G_sampled, f.G_reduced, G_[p]
    Pn = {n: np.asarray(node_class_probs(Gs, n), float) for n in Gs.nodes()}
    for v in VAR:
        t0 = time.perf_counter()
        if v.startswith('Sans'):
            R = nx.Graph(); R.add_nodes_from(Gs.nodes(data=True))
            for a, b in Gs.edges(): R.add_edge(a, b, weight=aff(G0, Gs, a, b))
            part = louvain(R)
        elif v.endswith('(méthode)'): R, part = Gr, f.partition
        else:
            sc = {(a, b): (cosv(Pn[a], Pn[b]) if 'classes' in v else aff(G0, Gs, a, b)) for a, b in Gs.edges()}
            R = reduce_by(Gs, sc); part = louvain(R)
        part = {n: part.get(n, ('isolé', n)) for n in R.nodes()}
        nodes = list(R.nodes()); P = np.array([Pn[n] if n in Pn else node_class_probs(R, n) for n in nodes], float).reshape(-1, 5)
        comms = sorted(set(part[n] for n in nodes)); ci = {c: k for k, c in enumerate(comms)}
        U = np.zeros((len(nodes), len(comms))); U[np.arange(len(nodes)), [ci[part[n]] for n in nodes]] = 1.0
        DV[v].append(descr_from(P, nodes, U)); dt = time.perf_counter() - t0
        ST.append(dict(patch=p, variante=v, noeuds=R.number_of_nodes(), aretes=R.number_of_edges(), K=len(comms),
                       part_noeuds=R.number_of_nodes() / max(Gs.number_of_nodes(), 1), part_aretes=R.number_of_edges() / max(Gs.number_of_edges(), 1),
                       Q_gamma1=modularity_g(R, part, 1.0), temps_s=dt if not v.endswith('(méthode)') else np.nan))
ST = pd.DataFrame(ST); save2(ST, '74_reductions_par_patch.csv')
STm = ST.groupby('variante', sort=False)[['noeuds', 'aretes', 'K', 'part_noeuds', 'part_aretes', 'Q_gamma1', 'temps_s']].mean().round(4)
print('\n[R3] COMPARAISON DES RÉDUCTIONS : statistiques moyennes des graphes'); print(STm.to_string())
SV = {v: np.asarray(compo_sim(DV[v]), np.float32) for v in VAR}
print(f'  contrôle : écart maximal entre la variante BP recalculée et le bloc de composition = {np.abs(SV[VAR[3]] - S_COMP).max():.4f} (attendu 0)')
methV, pairsV = {}, []
for v in VAR: methV[f'{v} : bloc de composition seul'] = SV[v]
for nm in MODELES_LOURD:
    for v in VAR: methV[f'{v} : {nm} re-classé'] = np.asarray(rerank(IMG[nm], SV[v], 50, 'mixte'), np.float32)
for v in VAR[:3]:
    pairsV.append((f'{VAR[3]} : bloc de composition seul', f'{v} : bloc de composition seul'))
    pairsV += [(f'{VAR[3]} : {nm} re-classé', f'{v} : {nm} re-classé') for nm in MODELES_LOURD]
PQV, SUMV, _, _ = evaluate_common(methV, FM_PIDS, ORG, REF, 'vérité terrain')
DIFV = paired(PQV, pairsV, metrics=('P5',)); save2(SUMV, '75_reductions_IC95.csv'); save2(DIFV, '76_reductions_differences.csv')
print('[R3] P@5 (P1 / P2 / P3)')
print(SUMV.assign(prot=SUMV.protocole.str[:2]).pivot_table(index='methode', columns='prot', values='P5', aggfunc='first').round(3).to_string())
dV = DIFV.assign(prot=DIFV.protocole.str[:2]); dV['val'] = dV.apply(lambda r: f'{r.difference:+.3f}' + ('*' if r.significatif else ''), axis=1)
print('[R3] différence avec la réduction guidée par BP (* : IC 95 % sans 0)')
print(dV.pivot_table(index='vers', columns='prot', values='val', aggfunc='first').to_string())
del methV, SV, DV, G_, P_; gc.collect()

# =====================================================================================================
# R4. Résultats par organe
# =====================================================================================================
rows4 = []
for (pn, mn, org), s in PQR.groupby(['protocole', 'methode', 'organe'], sort=False):
    lo, hi = boot_ci(s.P5.values, B=1000); rows4.append(dict(protocole=pshort(pn), methode=mn, organe=org, n_requetes=len(s), P5=s.P5.mean(), IC95_bas=lo, IC95_haut=hi))
R4 = pd.DataFrame(rows4); save2(R4, '77_par_organe_P5.csv')
rows4b = []
for pn, sub in PQR.groupby('protocole', sort=False):
    for org, so in sub.groupby('organe'):
        piv = so.pivot_table(index='requete', columns='methode', values='P5')
        for a, b in pairsR:
            d = (piv[b] - piv[a]).dropna().values; lo, hi = boot_ci(d, B=1000)
            rows4b.append(dict(protocole=pshort(pn), organe=org, modele=a.replace('Image : ', ''), n_requetes=len(d), gain=d.mean(),
                               IC95_bas=lo, IC95_haut=hi, significatif=bool(lo > 0 or hi < 0)))
R4b = pd.DataFrame(rows4b); save2(R4b, '78_par_organe_gains_reranking.csv')
print('\n[R4] P@5 PAR ORGANE (bloc de composition, HPGC complet, images seules)')
keep = ['Bloc de composition seul', C_KEY] + [f'Image : {nm}' for nm in IMG]
print(R4[R4.methode.isin(keep)].pivot_table(index='organe', columns=['protocole', 'methode'], values='P5').round(3).to_string())
print('[R4] gain du re-ranking par organe (nombre d organes avec un gain significatif, sur 19)')
print(R4b.groupby(['protocole', 'modele']).agg(gain_moyen=('gain', 'mean'), organes_gain_sig=('significatif', lambda x: int((x & (R4b.loc[x.index, 'gain'] > 0)).sum())),
                                               organes_perte_sig=('significatif', lambda x: int((x & (R4b.loc[x.index, 'gain'] < 0)).sum()))).round(3).to_string())

# =====================================================================================================
# R5. Modularité avec gamma = 1 (valeur rapportée) et gamma = 1,5 (valeur optimisée par Louvain)
# =====================================================================================================
rows5 = []
for p in FM_PIDS:
    f = CASE[p]['fpg']; pt = {n: f.partition.get(n, ('isolé', n)) for n in f.G_reduced.nodes()}; rows5.append(dict(patch=p, organe=H.parse_patch_label(p), K=CASE[p]['K'], Q_gamma1=modularity_g(f.G_reduced, pt, 1.0),
                                          Q_gamma1_5=modularity_g(f.G_reduced, pt, 1.5)))
R5 = pd.DataFrame(rows5); save2(R5, '79_modularite_gamma.csv')
print(f'\n[R5] MODULARITÉ : gamma = 1 : {R5.Q_gamma1.mean():.3f} (écart-type {R5.Q_gamma1.std():.3f}) ; gamma = 1,5 : {R5.Q_gamma1_5.mean():.3f} '
      f'(écart-type {R5.Q_gamma1_5.std():.3f}) ; graphes avec Q(gamma=1) < 0 : {(R5.Q_gamma1 < 0).sum()}')

# =====================================================================================================
# R6. Tirages répétés de 50 patchs par organe (seulement si tout le fold 3 est disponible)
# =====================================================================================================
def fast_p5(S, org, ref, idx):
    """P@5 par requête sous P1, P2, P3, mêmes règles que evaluate_common (requêtes sans candidat pertinent retirées)."""
    n = len(idx); Ss = S[np.ix_(idx, idx)]; o = np.asarray(org)[idx]; R_ = ref[idx]
    Rn = cos_matrix(R_); q3 = float(np.quantile(Rn[np.triu_indices(n, 1)], 0.75)); dom = R_.argmax(1)
    same = o[:, None] == o[None]; out = {}
    for pr, pool, rel in (('P1', np.ones((n, n), bool), same), ('P2', np.ones((n, n), bool), Rn >= q3), ('P3', same, dom[:, None] == dom[None])):
        v = np.full(n, np.nan)
        for i in range(n):
            od = np.argsort(-Ss[i], kind='stable'); od = od[(od != i) & pool[i, od]]
            if len(od) < 2: continue
            r = rel[i, od]
            if r.sum() == 0: continue
            v[i] = r[:5].mean()
        out[pr] = v
    return out
if N < 1500:
    print(f'\n[R6] ignoré : {N} cas seulement. Les tirages répétés demandent tout le fold 3 (cellule 10).')
else:
    NDRAW = 20; org_arr = np.array(ORG); rows6 = []
    for dd in range(NDRAW):
        rng = np.random.default_rng(1000 + dd); idx = []
        for o in sorted(set(ORG)):
            ii = np.where(org_arr == o)[0]; idx += list(np.sort(rng.choice(ii, 50, replace=False)) if len(ii) > 50 else ii)
        idx = np.array(sorted(idx)); sub = np.ix_(idx, idx)
        res = {'Bloc de composition seul': fast_p5(S_COMP, ORG, REF, idx), 'HPGC complet': fast_p5(CFG[C_KEY], ORG, REF, idx)}
        for nm, S in IMG.items():
            Si = S[sub]; Sr = rerank(Si, S_COMP[sub], 50, 'mixte'); ar = np.arange(len(idx))
            res[f'Image : {nm}'] = fast_p5(Si, org_arr[idx], REF[idx], ar); res[f'{nm} re-classé'] = fast_p5(Sr, org_arr[idx], REF[idx], ar)
        for pr in PROT:
            for mn, v in res.items(): rows6.append(dict(tirage=dd, n_cas=len(idx), protocole=pr, methode=mn, P5=np.nanmean(v[pr]), n_requetes=int(np.sum(~np.isnan(v[pr]))), gain=np.nan))
            for nm in IMG:
                d = res[f'{nm} re-classé'][pr] - res[f'Image : {nm}'][pr]; lo, hi = boot_ci(d, B=1000, rng=np.random.default_rng(dd))
                rows6.append(dict(tirage=dd, n_cas=len(idx), protocole=pr, methode=f'gain du re-ranking : {nm}', P5=np.nan, n_requetes=int(np.sum(~np.isnan(d))),
                                  gain=np.nanmean(d), IC95_bas=lo, IC95_haut=hi, significatif=bool(lo > 0 or hi < 0)))
        print(f'  tirage {dd + 1}/{NDRAW} terminé ({len(idx)} cas)')
    R6 = pd.DataFrame(rows6); save2(R6, '80_tirages_repetes_detail.csv')
    a = R6[R6.gain.isna()].groupby(['protocole', 'methode']).P5.agg(['mean', 'std', 'min', 'max']).round(3)
    g = R6[R6.gain.notna()].groupby(['protocole', 'methode']).agg(gain_moyen=('gain', 'mean'), ecart_type=('gain', 'std'), gain_min=('gain', 'min'),
                                                                 gain_max=('gain', 'max'), tirages_significatifs=('significatif', 'sum')).round(3)
    save2(pd.concat([a.reset_index(), g.reset_index()], ignore_index=True), '81_tirages_repetes_resume.csv')
    print(f'\n[R6] {NDRAW} TIRAGES DE 50 PATCHS PAR ORGANE : P@5 (moyenne, écart-type, min, max)'); print(a.to_string())
    print('[R6] gain du re-ranking sur les tirages (nombre de tirages où l IC 95 % exclut 0)'); print(g.to_string())
print(f'\n[OK] Revue 2 terminée. Envoie-moi en zip le dossier {FR} et la sortie de cette cellule.')
