# =====================================================================================================
# CELLULE 8 (PanNuke) : écarts-types par organe pour les Tableaux 2 et 3 du chapitre 6 (remarque de Florence)
# OÙ : à la fin du notebook PanNuke, après CELLULE 2 (comme les cellules 4 et 5). PRÉREQUIS : base, H, RES_DIR.
# DURÉE : moins d'une minute. SORTIE : CBHIR_SBC_FOLDS\FM\resultats\FINAL\68_graphes_par_organe_moyenne_ecart_type.csv
# =====================================================================================================
import os, numpy as np, pandas as pd, networkx as nx
FD = os.path.join(RES_DIR, 'FINAL'); os.makedirs(FD, exist_ok=True)
rows = []
for c in base['cases']:
    f = c['fpg']; Gs, Gr = f.G_sampled, f.G_reduced; part = f.partition
    nV, nEs, nEr = Gs.number_of_nodes(), Gs.number_of_edges(), Gr.number_of_edges()
    nV_ret = sum(1 for n in Gr.nodes() if Gr.degree(n) > 0)
    comms = {}
    for n, k in part.items():
        if n in Gr: comms.setdefault(k, set()).add(n)
    K = len(comms)
    Q = c.get('Q', None)
    if Q is None:
        w = 'weight' if any('weight' in d for _, _, d in Gr.edges(data=True)) else None
        try: Q = nx.algorithms.community.modularity(Gr, list(comms.values()), weight=w) if nEr > 0 else np.nan
        except Exception: Q = np.nan
    rows.append(dict(patch=c['pid'], organe=H.parse_patch_label(c['pid']), V=nV, E_s=nEs, E_red=nEr,
                     rho_E=nEr / nEs if nEs else np.nan, rho_V=nV_ret / nV if nV else np.nan,
                     K=K, K_sur_Vret=K / nV_ret if nV_ret else np.nan, Q=Q))
D = pd.DataFrame(rows)
cols = ['V', 'E_s', 'E_red', 'rho_E', 'rho_V', 'K', 'K_sur_Vret', 'Q']
g = D.groupby('organe')[cols].agg(['mean', 'std'])
tot = D[cols].agg(['mean', 'std']).T.stack(); tot.name = 'All'
out = pd.concat([g, tot.to_frame().T]).round(3)
out.columns = [f'{a}_{b}' for a, b in out.columns]
out = out.reset_index().rename(columns={'index': 'organe'})
out.insert(1, 'n_graphes', [int((D.organe == o).sum()) if o != 'All' else len(D) for o in out.organe])
out.to_csv(os.path.join(FD, '68_graphes_par_organe_moyenne_ecart_type.csv'), index=False, encoding='utf-8-sig')
D.to_csv(os.path.join(FD, '68a_graphes_par_patch.csv'), index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250)
print(f'{len(D)} graphes (attendu : 850)')
print('CONTRÔLE, moyennes attendues : V 25.5, E_s 124.7, rho_E 0.497, rho_V 0.733, K 4.82, Q 0.266')
print(D[cols].mean().round(3).to_string())
print('\nMOYENNE ± ÉCART-TYPE PAR ORGANE'); print(out.to_string(index=False))
print('\n[OK] Envoie-moi la sortie de cette cellule et le fichier 68_graphes_par_organe_moyenne_ecart_type.csv')
