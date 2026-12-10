# =====================================================================================================
# CELLULE FINALE (PanNuke) : toutes les analyses demandées par Hedi sur le nouveau protocole
#   A. re-ranking des 4 modèles d'image, réglage fixé à l'avance (top 50, 0,5 image + 0,5 bloc de composition),
#      plus les réglages complémentaires (matériel supplémentaire)                              (point 2)
#   B. appartenances dures, appartenances de la thèse, appartenances pondérées par les voisins   (point 3)
#   C. graphe cellulaire seul, graphe de communautés seul, combinaison ; rappel de l'ablation    (point 2)
#   D. robustesse à des erreurs de segmentation simulées                                         (point 4)
#   E. tous les patchs, y compris les graphes dégénérés, avec un descripteur de repli            (point 4)
#   F. exemples qualitatifs                                                                      (point 2)
# OÙ : tout à la fin du notebook PanNuke, après CELLULE 2. PRÉREQUIS : CELLULE 2 vient d'être exécutée.
# DURÉE : environ 30 à 45 minutes. SORTIES : CBHIR_SBC_FOLDS\FM\resultats\FINAL
# =====================================================================================================
import os, zlib, numpy as np, pandas as pd, matplotlib, pickle
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
FD = os.path.join(RES_DIR, 'FINAL'); os.makedirs(FD, exist_ok=True)
CLS = list(globals().get('CLASSES', ['neoplastic', 'inflammatory', 'connective', 'dead', 'epithelial']))
CASE = {c['pid']: c for c in base['cases']}
N = len(FM_PIDS); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 75)
def save(df, name): df.to_csv(os.path.join(FD, name), index=False, encoding='utf-8-sig'); print('[SAVED]', name)

def fj_mat(X):
    X = np.asarray(X, float)
    return np.minimum(X[:, None], X[None]).sum(-1) / (np.maximum(X[:, None], X[None]).sum(-1) + 1e-8)
def compo_sim(D):
    S = 0.40 * fj_mat([d[0] for d in D]) + 0.30 * fj_mat([d[1] for d in D]) + 0.30 * fj_mat([d[2] for d in D])
    np.fill_diagonal(S, 1.0); return S
def descr_from(P, part_nodes, U=None):
    """Descripteurs du bloc de composition : P (n x 5) probabilités des cellules, U (n x K) appartenances."""
    P = np.asarray(P, float)
    if len(P) == 0: return np.zeros(5), np.zeros(5), np.zeros(5)
    Pk = (U.T @ P) / (U.sum(0)[:, None] + 1e-12); K = Pk.shape[0]
    dom = np.bincount(Pk.argmax(1), minlength=5).astype(float) / (K + 1e-8)
    ent = np.zeros(5)
    for c in range(5):
        v = Pk[:, c] / (Pk[:, c].sum() + 1e-8); ent[c] = float(-np.sum(v * np.log(v + 1e-8)))
    gp = P.mean(0); gp = gp / gp.sum() if gp.sum() > 1e-8 else gp
    return dom, ent, gp
def memberships(G, part, kind, nodes, theta=0.40):
    comms = sorted(set(part.get(n, 0) for n in nodes)); ci = {c: t for t, c in enumerate(comms)}; U = np.zeros((len(nodes), len(comms)))
    for a, n in enumerate(nodes):
        own = ci[part.get(n, 0)]
        if kind == 'dures': U[a, own] = 1.0
        elif kind == 'thèse': U[a, :] = theta; U[a, own] = 1.0
        else:
            U[a, own] = 1.0
            for v in G.neighbors(n):
                c = part.get(v)
                if c in ci: U[a, ci[c]] += float(G[n][v].get('weight', 1.0))
        U[a] /= U[a].sum()
    return U
def case_descr(pid, kind='dures', drop=0.0, flip=0.0, seed=0):
    f = CASE[pid]['fpg']; G, part = f.G_reduced, f.partition; nodes = list(G.nodes())
    P = np.array([node_class_probs(G, n) for n in nodes], float)
    if drop > 0 or flip > 0:
        r = np.random.default_rng(seed + zlib.crc32(pid.encode()) % 100000)
        if flip > 0:
            fl = r.random(len(nodes)) < flip
            for a in np.where(fl)[0]: P[a] = np.eye(5)[r.integers(5)]
        if drop > 0:
            keep = r.random(len(nodes)) >= drop
            if keep.sum() == 0: keep[r.integers(len(nodes))] = True
            nodes = [n for n, k in zip(nodes, keep) if k]; P = P[keep]
    return descr_from(P, nodes, memberships(G, part, kind, nodes))
def rerank(S_img, S_gr, k=50, mode='mixte'):
    n = len(S_img); R = minmax(S_img).copy()
    for i in range(n):
        order = [j for j in np.argsort(-S_img[i], kind='stable') if j != i][:k]
        g = S_gr[i, order]; im = S_img[i, order]
        g = (g - g.min()) / (g.max() - g.min() + 1e-12); im = (im - im.min()) / (im.max() - im.min() + 1e-12)
        R[i, order] = 2.0 + (g if mode == 'graphe' else 0.5 * im + 0.5 * g)
    return R
def table(SUM, DIF=None, ref=None):
    s = SUM.copy(); s['prot'] = s.protocole.str[:2]
    s['P@5 [IC95]'] = s.apply(lambda r: f'{r.P5:.3f} [{r.P5_IC95_bas:.3f}, {r.P5_IC95_haut:.3f}]', axis=1)
    t = s.pivot_table(index='methode', columns='prot', values='P@5 [IC95]', aggfunc='first')
    print(t.to_string())
    if DIF is not None:
        d = DIF[DIF.metrique == 'P5'].copy(); d['prot'] = d.protocole.str[:2]
        d['val'] = d.apply(lambda r: f'{r.difference:+.3f} [{r.IC95_bas:+.3f}, {r.IC95_haut:+.3f}]' + ('*' if r.significatif else ''), axis=1)
        print(f'Différences appariées ({ref}) :'); print(d.pivot_table(index='vers', columns='prot', values='val', aggfunc='first').to_string())

S_COMP = compo_sim([case_descr(p) for p in FM_PIDS])
print(f'[CONTRÔLE] écart maximal bloc de composition recalculé / bloc du pipeline : {np.abs(S_COMP - BL["S_fuz"]).max():.4f} (attendu : proche de 0)')

# ---------------------------------------------------------------------------------------------------
# A. Re-ranking : réglage principal fixé à l'avance + réglages complémentaires
# ---------------------------------------------------------------------------------------------------
methA, pairsA, pairsA_main = {}, [], []
for nm, S in FM.items():
    b = f'Image : {nm}'; methA[b] = S
    m = f'{nm} re-classé (top 50, 0,5 image + 0,5 composition)'; methA[m] = rerank(S, S_COMP, 50, 'mixte'); pairsA.append((b, m)); pairsA_main.append((b, m))
    for k, g, mode, lab in ((20, S_COMP, 'mixte', 'top 20, 0,5 image + 0,5 composition'), (50, S_COMP, 'graphe', 'top 50, composition seule'),
                            (50, CFG[C_KEY], 'mixte', 'top 50, 0,5 image + 0,5 HPGC complet')):
        mm = f'{nm} re-classé ({lab})'; methA[mm] = rerank(S, g, k, mode); pairsA.append((b, mm))
methA['Bloc de composition seul'] = S_COMP; methA[C_KEY] = CFG[C_KEY]
print(f'\n[A] {len(methA)} méthodes'); PQA, SUMA, _, _ = evaluate_common(methA, FM_PIDS, ORG, REF, 'vérité terrain')
DIFA = paired(PQA, pairsA, metrics=('P5', 'MAP')); save(SUMA, '50_reranking_IC95.csv'); save(DIFA, '51_reranking_differences.csv')
print('[A] RÉSULTAT PRINCIPAL'); table(SUMA[SUMA.methode.isin([x for p in pairsA_main for x in p] + ['Bloc de composition seul', C_KEY])],
                                       DIFA[DIFA.vers.isin([p[1] for p in pairsA_main])], 'reclassé moins image seule')

# ---------------------------------------------------------------------------------------------------
# B. Appartenances
# ---------------------------------------------------------------------------------------------------
methB = {}
for kind in ('dures', 'thèse', 'voisins'):
    Sk = compo_sim([case_descr(p, kind) for p in FM_PIDS]); methB[f'Bloc de composition, appartenances {kind}'] = Sk
    methB[f'HPGC (Choquet), appartenances {kind}'] = choquet_n([BL['S_sem_prob'], BL['S_struct'], Sk], (G_SEM, G_STR, G_FUZ))
PQB, SUMB, _, _ = evaluate_common(methB, FM_PIDS, ORG, REF, 'vérité terrain')
pairsB = [(f'{b}, appartenances dures', f'{b}, appartenances {k}') for b in ('Bloc de composition', 'HPGC (Choquet)') for k in ('thèse', 'voisins')]
DIFB = paired(PQB, pairsB, metrics=('P5', 'MAP')); save(SUMB, '52_appartenances_IC95.csv'); save(DIFB, '53_appartenances_differences.csv')
print('\n[B] APPARTENANCES'); table(SUMB, DIFB, 'par rapport aux appartenances dures')

# ---------------------------------------------------------------------------------------------------
# C. Graphe cellulaire, graphe de communautés, combinaison (+ rappel de l'ablation avec et sans CRF/BP)
# ---------------------------------------------------------------------------------------------------
methC = {'Graphe cellulaire seul (noyau WL sur les cellules)': BL['S_WL_cellules'],
         'Graphe de communautés seul (noyau WL sur les communautés)': BL['S_WL_communautes'],
         'Combinaison des deux graphes (moyenne)': 0.5 * (BL['S_WL_cellules'] + BL['S_WL_communautes']),
         'Niveau cellulaire : bloc sémantique-probabiliste': BL['S_sem_prob'],
         'Niveau communautés : bloc de composition': S_COMP,
         'Combinaison cellules + communautés (moyenne des deux blocs)': 0.5 * (minmax(BL['S_sem_prob']) + minmax(S_COMP)),
         C_KEY: CFG[C_KEY]}
PQC, SUMC, _, _ = evaluate_common(methC, FM_PIDS, ORG, REF, 'vérité terrain')
DIFC = paired(PQC, [(C_KEY, m) for m in methC if m != C_KEY], metrics=('P5', 'MAP'))
save(SUMC, '54_graphes_cellules_communautes_IC95.csv'); save(DIFC, '55_graphes_cellules_communautes_differences.csv')
print('\n[C] GRAPHE CELLULAIRE / GRAPHE DE COMMUNAUTÉS'); table(SUMC, DIFC, 'variante moins HPGC complet')
ab = pd.read_csv(os.path.join(OUT_DIR, 'SBC', '10_ablation_et_baselines_IC95.csv'), encoding='utf-8-sig')
ab = ab[ab.methode.str.startswith(('A ', 'B ', 'B2', 'C', 'HPGC'))]; ab['prot'] = ab.protocole.str[:2]
print('[C] Rappel de l ablation de l exécution principale (avec et sans CRF, avec et sans BP) :')
print(ab.pivot_table(index='methode', columns='prot', values='P5', aggfunc='first').round(3).to_string())

# ---------------------------------------------------------------------------------------------------
# D. Erreurs de segmentation simulées (appliquées aux cellules du graphe : suppression, classe erronée)
# ---------------------------------------------------------------------------------------------------
PLIP = next((nm for nm in FM if 'PLIP' in nm), list(FM)[0])
methD = {'Sans perturbation : bloc de composition': S_COMP, f'Sans perturbation : {PLIP} re-classé': methA[f'{PLIP} re-classé (top 50, 0,5 image + 0,5 composition)']}
for lab, dr, fl in (('10 % de cellules supprimées', 0.1, 0), ('20 % de cellules supprimées', 0.2, 0), ('30 % de cellules supprimées', 0.3, 0),
                    ('10 % de classes erronées', 0, 0.1), ('20 % de classes erronées', 0, 0.2), ('20 % supprimées + 10 % erronées', 0.2, 0.1)):
    Sp = compo_sim([case_descr(p, 'dures', dr, fl, seed=7) for p in FM_PIDS])
    methD[f'{lab} : bloc de composition'] = Sp; methD[f'{lab} : {PLIP} re-classé'] = rerank(FM[PLIP], Sp, 50, 'mixte')
PQD, SUMD, _, _ = evaluate_common(methD, FM_PIDS, ORG, REF, 'vérité terrain')
pairsD = [('Sans perturbation : ' + m.split(' : ', 1)[1], m) for m in methD if not m.startswith('Sans')]
DIFD = paired(PQD, pairsD, metrics=('P5',)); save(SUMD, '56_robustesse_segmentation_IC95.csv'); save(DIFD, '57_robustesse_segmentation_differences.csv')
print('\n[D] ROBUSTESSE AUX ERREURS DE SEGMENTATION SIMULÉES'); table(SUMD, DIFD, 'perturbé moins non perturbé')
print(f'[D] Référence image seule ({PLIP}) :'); print(SUMA[SUMA.methode == f'Image : {PLIP}'][['protocole', 'P5']].round(3).to_string(index=False))

# ---------------------------------------------------------------------------------------------------
# E. Tous les patchs, y compris les graphes dégénérés (un seul nœud ou aucune arête après réduction) :
#    repli = toutes les cellules détectées forment une seule communauté (mêmes descripteurs de composition)
# ---------------------------------------------------------------------------------------------------
ALL = [p for p in TEST_PIDS if (lambda h: h is not None and h.sum() > 0)(gt_histogram(p))]
EMB_DIR_ = os.path.join(FM_DIR, 'embeddings'); NM = {'resnet50': 'ResNet-50 ImageNet', 'yottixel_like': 'Yottixel-like (approximation)', 'dinov2': 'DINOv2 ViT-B/14', 'plip': 'PLIP'}
FMall = {}
for mn, nm in NM.items():
    fe, fi = os.path.join(EMB_DIR_, f'emb_{mn}.npy'), os.path.join(EMB_DIR_, f'ids_{mn}.txt')
    if os.path.exists(fe):
        E = np.load(fe); pos = {p: k for k, p in enumerate(open(fi, encoding='utf-8').read().split('\n'))}
        if all(p in pos for p in ALL): FMall[nm] = cos_matrix(E[[pos[p] for p in ALL]])
D_all, n_rep = [], 0
for p in ALL:
    if p in CASE: D_all.append(case_descr(p))
    else:
        n_rep += 1; G0 = load_graph(p); nodes = list(G0.nodes())
        P0 = np.array([node_class_probs(G0, n) for n in nodes], float).reshape(-1, 5)
        D_all.append(descr_from(P0, nodes, np.ones((len(nodes), 1))))
S_ALL = compo_sim(D_all); ORG_ALL = [H.parse_patch_label(p) for p in ALL]; REF_ALL = np.array([gt_histogram(p) for p in ALL])
methE = {'Bloc de composition (repli pour les graphes dégénérés)': S_ALL}
for nm, S in FMall.items():
    methE[f'Image : {nm}'] = S; methE[f'{nm} re-classé (top 50, 0,5 image + 0,5 composition)'] = rerank(S, S_ALL, 50, 'mixte')
PQE, SUME, _, _ = evaluate_common(methE, ALL, ORG_ALL, REF_ALL, 'vérité terrain')
DIFE = paired(PQE, [(f'Image : {nm}', f'{nm} re-classé (top 50, 0,5 image + 0,5 composition)') for nm in FMall], metrics=('P5', 'MAP'))
save(SUME, '58_tous_les_patchs_IC95.csv'); save(DIFE, '59_tous_les_patchs_differences.csv')
print(f'\n[E] TOUS LES PATCHS : {len(ALL)} patchs avec noyaux annotés, dont {n_rep} graphes dégénérés traités par le repli'); table(SUME, DIFE, 'reclassé moins image seule')

# ---------------------------------------------------------------------------------------------------
# F. Exemples qualitatifs (requêtes contenant au moins 2 classes ; arêtes allégées)
# ---------------------------------------------------------------------------------------------------
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif'], 'font.size': 7, 'pdf.fonttype': 42})
COLC = ['#e0453a', '#2a78d6', '#1baf7a', '#9aa0a6', '#eb6834']
iu = np.triu_indices(N, 1); Rn = cos_matrix(REF); q3 = float(np.quantile(Rn[iu], 0.75)); Sq = methA[f'{PLIP} re-classé (top 50, 0,5 image + 0,5 composition)']
def top(i, k=3): return [j for j in np.argsort(-Sq[i], kind='stable') if j != i][:k]
def ncls(pid): f = CASE[pid]['fpg']; return len({int(np.argmax(node_class_probs(f.G_reduced, n))) for n in f.G_reduced.nodes()})
score = np.array([np.mean([Rn[i, j] for j in top(i)]) for i in range(N)])
succ, fail, used = [], [], set()
for i in np.argsort(-score):
    if ORG[i] in used or CASE[FM_PIDS[i]]['K'] < 3 or ncls(FM_PIDS[i]) < 2: continue
    if all(Rn[i, j] >= q3 for j in top(i)) and len(succ) < 2: succ.append(i); used.add(ORG[i])
for i in np.argsort(score):
    if ORG[i] not in used and CASE[FM_PIDS[i]]['K'] >= 3 and all(Rn[i, j] < q3 for j in top(i)): fail.append(i); break
SEL = [(i, 'success') for i in succ] + [(i, 'failure') for i in fail]
def draw(ax, pid):
    f = CASE[pid]['fpg']; G, part = f.G_reduced, f.partition
    ax.imshow(patch_image(pid)); ax.set_xticks([]); ax.set_yticks([])
    comms = sorted(set(part.values())); P = {n: node_class_probs(G, n) for n in G.nodes()}
    domc = {k: int(np.mean([P[n] for n in G.nodes() if part.get(n) == k], 0).argmax()) for k in comms}
    xy = {n: np.asarray(G.nodes[n].get('features', G.nodes[n].get('pos', (0, 0))))[:2] for n in G.nodes()}
    for u, v in G.edges(): ax.plot([xy[u][1], xy[v][1]], [xy[u][0], xy[v][0]], color='white', lw=0.35, alpha=0.45)
    mk = 'osD^vP*Xh8'
    for n in G.nodes():
        k = part.get(n, 0); ax.scatter(xy[n][1], xy[n][0], s=16, marker=mk[comms.index(k) % len(mk)], c=COLC[domc[k]], edgecolors='white', linewidths=0.5)
    return domc
rows_c = []; fig, axs = plt.subplots(len(SEL), 4, figsize=(7.2, 1.95 * len(SEL)), squeeze=False)
for r, (i, kind) in enumerate(SEL):
    q = FM_PIDS[i]; dq = draw(axs[r, 0], q); axs[r, 0].set_title(f'Query ({ORG[i]}), {kind}\nK = {CASE[q]["K"]}', fontsize=7)
    for c_, j in enumerate(top(i)):
        d_ = FM_PIDS[j]; dd = draw(axs[r, c_ + 1], d_); rel = 'relevant' if Rn[i, j] >= q3 else 'not relevant'
        axs[r, c_ + 1].set_title(f'Rank {c_ + 1} ({ORG[j]}), {rel} under P2\ncomposition block {S_COMP[i, j]:.2f}', fontsize=7)
        rows_c.append(dict(requete=q, organe_requete=ORG[i], cas=kind, rang=c_ + 1, resultat=d_, organe_resultat=ORG[j], pertinent_P2=Rn[i, j] >= q3,
                           cos_composition_annotee=round(float(Rn[i, j]), 3), S_composition=round(float(S_COMP[i, j]), 3),
                           S_image=round(float(FM[PLIP][i, j]), 3), classes_requete=', '.join(CLS[v] for v in sorted(set(dq.values()))),
                           classes_resultat=', '.join(CLS[v] for v in sorted(set(dd.values()))), classes_partagees=', '.join(CLS[v] for v in sorted(set(dq.values()) & set(dd.values())))))
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc=COLC[k], mec='white', ms=6, label=f'community dominated by {CLS[k]} cells') for k in range(5)],
           loc='lower center', ncol=3, frameon=False, fontsize=7)
plt.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(FD, 'fig_qualitative_retrieval.pdf')); fig.savefig(os.path.join(FD, 'fig_qualitative_retrieval.png'), dpi=300)
save(pd.DataFrame(rows_c), '60_exemples_qualitatifs.csv')
print(f'\n[OK] Analyses finales terminées. Envoie-moi en zip le dossier {OUT_DIR} (sans les dossiers d images ni les .pth) et la sortie de cette cellule.')
