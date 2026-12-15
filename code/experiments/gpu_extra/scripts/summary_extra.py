# Summary of the arxiv curve runs and the link IG runs (mean +- s.d., win/tie/loss).

import glob, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(RE, 'gpu_extra')

def ms(x, f='%.3f'):
    x = pd.Series(x, dtype=float).dropna()
    return '' if not len(x) else (f + ' ± ' + f) % (x.mean(), x.std(ddof=1)) if len(x) > 1 else f % x.mean()

def vk(v):
    v = str(v).upper()
    return 'PHC-BCos' if v.startswith('PHC-BCOS') else 'PHC' if v.startswith('PHC') else 'B-cos' if v.startswith('BCOS') else 'Baseline'

def mdt(df):
    c = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(map(str, c)) + ' |', '|' + '---|' * len(c)] + ['| ' + ' | '.join((str(v) for v in r)) + ' |' for r in df.itertuples(index=False)])
md = ['# gpu_extra -- summary', '', 'GPU; same checkpoints / items / seeds as diag_large_runs; Ours = frozen read-out.  mean ± s.d. over seeds (ddof = 1);', 'W/T/L = paired t-test over seeds (p < 0.05), Fid+ higher better, Fid- lower better.', '']
chk = []
fs = [f for f in glob.glob(os.path.join(O, 'E1', 'e1_arxiv_*_s*.csv'))]
if fs:
    E = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    E['model'] = E.variant.map(vk)
    chk.append(dict(part='E1', jobs=len(E), check_ok=int(E.check_ok.sum()), area_check_ok=int(E.area_check_ok.sum()), area_maxdiff=E.area_check_maxdiff.max(), compl_max=E.compl_frozen_max.max(), acc_match=int(E.acc_match.sum())))
    LV = range(10)
    rows = []
    for ((bb, mo), q) in E.groupby(['backbone', 'model']):
        for ex in ('ours', 'random', 'saliency'):
            col = 'fid_plus_%s_s00' % ex
            if col not in q or q[col].isna().all():
                continue
            r = dict(backbone=bb, model=mo, explainer=ex, seeds=q.seed.nunique(), all_edges_removed=ms(q.ceiling_mean))
            for s in LV:
                r['Fid+@%.1f' % (s / 10)] = ms(q['fid_plus_%s_s%02d' % (ex, s)])
            for s in LV:
                r['Fid-@%.1f' % (s / 10)] = ms(q['fid_minus_%s_s%02d' % (ex, s)])
            r['area_fid_plus'] = ms(q['area_fid_plus_' + ex])
            rows.append(r)
    T1 = pd.DataFrame(rows)
    T1.to_csv(os.path.join(O, 'E1_table.csv'), index=False)
    md += ['## E1 -- ogbn-arxiv Fid+ per sparsity (100 nodes, 10 seeds), next to the all-edges-removed value', '', "Fid+@s = removing the top (1-s) of the candidate edges by the explainer's ranking; s = 0 removes all candidates (= the all-edges value).  Area over [0.2, 0.8] reproduces the stored frozen_variants Fid (check below).", '', mdt(T1[['backbone', 'model', 'explainer', 'seeds', 'all_edges_removed'] + ['Fid+@%.1f' % (s / 10) for s in LV] + ['area_fid_plus']]), '', 'Fid- per sparsity: E1_table.csv; per node and level (p0, p without all candidates, edges removed): E1/items_e1_*.csv.', '']
fs = [f for f in glob.glob(os.path.join(O, 'E2', '*', 'ig_*_s*.csv'))]
if fs:
    G = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    G['ds'] = G.dataset.map(lambda d: d.split('-')[1])
    G['model'] = G.variant.map(vk)
    r1 = []
    for (_, g) in G.iterrows():
        p = os.path.join(RE, 'diag_large_runs', 'R1', g.ds, 'subset_%s_%s_%s_s%d.csv' % (g.ds, g.backbone, g.variant, g.seed))
        q = pd.read_csv(p).iloc[0]
        r1.append(dict(ds=g.ds, backbone=g.backbone, model=g.model, seed=g.seed, d_plus=abs(g.fid_plus_edge - q.fid_plus_edge), d_minus=abs(g.fid_minus_edge - q.fid_minus_edge), r1_fid_plus=q.fid_plus_edge, r1_fid_minus=q.fid_minus_edge, r1_rand_plus=q.fid_plus_edge_rand, r1_rand_minus=q.fid_minus_edge_rand))
    R = pd.DataFrame(r1)
    G = G.merge(R, on=['ds', 'backbone', 'model', 'seed'])
    L = pd.read_csv(os.path.join(RE, 'diag_large', 'long_per_seed.csv'))
    gx = L[(L.explainer == 'gnnexp') & (L.scope == 'sub10')][['dataset', 'backbone', 'model', 'seed', 'fid_plus', 'fid_minus']]
    gx = gx.rename(columns={'dataset': 'ds', 'fid_plus': 'gnn_plus', 'fid_minus': 'gnn_minus'})
    G = G.merge(gx, on=['ds', 'backbone', 'model', 'seed'], how='left')
    chk.append(dict(part='E2', jobs=len(G), check_ok=int(G.check_ok.astype(bool).sum()), ours_vs_R1_maxdiff=max(G.d_plus.max(), G.d_minus.max()), ours_vs_R1_2seeds_maxdiff=max(G[G.seed.isin([0, 1])].d_plus.max(), G[G.seed.isin([0, 1])].d_minus.max()), compl_max=G.compl_frozen_max.max(), gate_ok=int(G.gate_ok.astype(bool).sum())))
    G.to_csv(os.path.join(O, 'E2_per_seed.csv'), index=False)
    (rows, W) = ([], [])
    for ((ds, bb, mo), q) in G.groupby(['ds', 'backbone', 'model']):
        rows.append(dict(dataset=ds, backbone=bb, model=mo, seeds=q.seed.nunique(), ours_fid_plus=ms(q.r1_fid_plus), ours_fid_minus=ms(q.r1_fid_minus), ig_fid_plus=ms(q.fid_plus_ig), ig_fid_minus=ms(q.fid_minus_ig), gnnexp_fid_plus=ms(q.gnn_plus), gnnexp_fid_minus=ms(q.gnn_minus), random_fid_plus=ms(q.r1_rand_plus), random_fid_minus=ms(q.r1_rand_minus), pgexplainer='not run (no link version in our code)'))
        for (m, a, b, hi) in (('Fid+', 'r1_fid_plus', 'fid_plus_ig', True), ('Fid-', 'r1_fid_minus', 'fid_minus_ig', False)):
            j = q[[a, b]].dropna()
            p = float(ttest_rel(j[a], j[b]).pvalue) if len(j) > 1 and (not np.allclose(j[a], j[b])) else 1.0
            res = 'T' if not p < 0.05 else 'W' if (j[a].mean() > j[b].mean()) == hi else 'L'
            W.append(dict(dataset=ds, backbone=bb, model=mo, metric=m, ours=j[a].mean(), ig=j[b].mean(), p=p, result=res, seeds=len(j)))
    (T2, W) = (pd.DataFrame(rows), pd.DataFrame(W))
    T2.to_csv(os.path.join(O, 'E2_table.csv'), index=False)
    W.to_csv(os.path.join(O, 'E2_wtl.csv'), index=False)
    T2 = T2.merge(W.pivot_table(index=['dataset', 'backbone', 'model'], columns='metric', values='result', aggfunc='first').reset_index().rename(columns={'Fid+': 'W/T/L Fid+ (Ours vs IG)', 'Fid-': 'W/T/L Fid- (Ours vs IG)'}), on=['dataset', 'backbone', 'model'])
    md += ['## E2 -- links, the same 10 pairs per seed as R1: Ours (R1) vs IG (new) / GNNExplainer (R1) / Random (R1)', '', 'PGExplainer: not run -- no link version exists in our code (step96 / step97 / step105 / step106 / step111 have none).', '', mdt(T2.drop(columns=['pgexplainer'])), '', 'W/T/L totals (Ours vs IG on the same model):', '', '```', W.groupby(['dataset', 'metric']).result.value_counts().unstack(fill_value=0).to_string(), '```', '']
C = pd.DataFrame(chk)
C.to_csv(os.path.join(O, 'checks.csv'), index=False)
md += ['## Checks', '', mdt(C) if len(C) else '(none)', '']
mc = os.path.join(O, 'manifest_check.txt')
if os.path.isfile(mc):
    md += ['## Existing results', '', open(mc).read().splitlines()[0], '']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('summary written')
