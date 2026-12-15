# Tables III, S7, S8: edge reliance, ranked vs random Fid and win/tie/loss counts (paired t-test, p < 0.05).

import glob, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
R = os.path.join(RE, 'diag_large_runs')
LONG = pd.read_csv(os.path.join(RE, 'diag_large', 'long_per_seed.csv'))

def vk(v):
    v = str(v).upper()
    return 'PHC-BCos' if v.startswith('PHC-BCOS') else 'PHC' if v.startswith('PHC') else 'B-cos' if v.startswith('BCOS') else 'Baseline'

def dsk(d):
    return {'ogbl-ddi': 'ddi', 'ogbl-collab': 'collab', 'ogbn-arxiv': 'arxiv', 'Flickr': 'flickr'}.get(d, d)

def ms(x):
    x = pd.Series(x, dtype=float).dropna()
    return '' if not len(x) else '%.3f ± %.3f' % (x.mean(), x.std(ddof=1)) if len(x) > 1 else '%.3f' % x.mean()

# Win / tie / loss from a paired t-test (p < 0.05).
def wtl(a, b, hi=True):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    if len(j) < 2:
        return ('n/a', float('nan'), len(j))
    if np.allclose(j.a, j.b):
        return ('T', 1.0, len(j))
    p = float(ttest_rel(j.a, j.b).pvalue)
    return ('T' if not p < 0.05 else 'W' if (j.a.mean() > j.b.mean()) == hi else 'L', p, len(j))

def load(run):
    fs = [f for f in glob.glob(os.path.join(R, run, '*', '%s_*.csv' % {'R1': 'subset', 'R2': 'ceiling', 'R3': 'bab'}[run]))]
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if len(D):
        D['ds'] = D.dataset.map(dsk)
        D['model'] = D.variant.map(vk)
    return D
md = ['# diag_large_runs -- summary', '', 'CPU only; same checkpoints, items, seeds and sparsity grid as frozen_variants; Ours = frozen read-out.', 'mean ± s.d. over seeds (ddof = 1); W/T/L = paired t-test over seeds (p < 0.05), Fid+ higher better, Fid- lower better.', '']
chk = []
R1 = load('R1')
if len(R1):
    chk.append(('R1', len(R1), int(R1.check_ok.astype(bool).sum()), R1.compl_frozen_max.max()))
    R1 = R1[R1.check_ok.astype(bool)]
    sub = pd.concat([R1.assign(explainer='ours', scope=np.where(R1.ds == 'arxiv', 'sub30', 'sub10'), fid_plus=R1.fid_plus_edge, fid_minus=R1.fid_minus_edge)[['ds', 'backbone', 'model', 'seed', 'explainer', 'scope', 'fid_plus', 'fid_minus']], R1.assign(explainer='random', scope=np.where(R1.ds == 'arxiv', 'sub30', 'sub10'), fid_plus=R1.fid_plus_edge_rand, fid_minus=R1.fid_minus_edge_rand)[['ds', 'backbone', 'model', 'seed', 'explainer', 'scope', 'fid_plus', 'fid_minus']]])
    L = LONG.rename(columns={'dataset': 'ds'})
    old = L[L.scope.isin(['sub10', 'sub30']) & L.explainer.isin(['ig', 'gnnexp', 'pgexp', 'ours_frozen_step98'])].copy()
    old.loc[old.explainer == 'ours_frozen_step98', 'explainer'] = 'ours'
    S = pd.concat([sub, old[['ds', 'backbone', 'model', 'seed', 'explainer', 'scope', 'fid_plus', 'fid_minus']]], ignore_index=True)
    S = S.drop_duplicates(['ds', 'backbone', 'model', 'seed', 'explainer', 'scope'], keep='first')
    S.to_csv(os.path.join(R, 'r1_long.csv'), index=False)
    T = S.groupby(['ds', 'backbone', 'scope', 'model', 'explainer']).agg(seeds=('seed', 'nunique'), fid_plus=('fid_plus', ms), fid_minus=('fid_minus', ms)).reset_index()
    T.to_csv(os.path.join(R, 'r1_table.csv'), index=False)
    W = []
    for ((ds, bb, sc), g) in S.groupby(['ds', 'backbone', 'scope']):
        P = g.pivot_table(index='seed', columns=['model', 'explainer'], values=['fid_plus', 'fid_minus'])
        if ('fid_plus', 'PHC-BCos', 'ours') not in P:
            continue
        for (mo, e) in sorted({c[1:] for c in P.columns}):
            if e not in ('ig', 'gnnexp', 'pgexp'):
                continue
            for (m, hi) in (('fid_plus', True), ('fid_minus', False)):
                (res, p, n) = wtl(P[m, 'PHC-BCos', 'ours'], P[m, mo, e], hi)
                W.append(dict(dataset=ds, backbone=bb, scope=sc, row_model=mo, row_explainer=e, metric=m, view='a: same model' if mo == 'PHC-BCos' else 'b: Baseline' if mo == 'Baseline' else 'other model', ours=P[m, 'PHC-BCos', 'ours'].mean(), row=P[m, mo, e].mean(), p=p, result=res, seeds=n))
            if e in ('ig', 'gnnexp', 'pgexp') and ('fid_plus', mo, 'ours') in P:
                for (m, hi) in (('fid_plus', True), ('fid_minus', False)):
                    (res, p, n) = wtl(P[m, mo, 'ours'], P[m, mo, e], hi)
                    W.append(dict(dataset=ds, backbone=bb, scope=sc, row_model=mo, row_explainer=e, metric=m, view='same-model (Ours on %s)' % mo, ours=P[m, mo, 'ours'].mean(), row=P[m, mo, e].mean(), p=p, result=res, seeds=n))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(R, 'r1_wtl.csv'), index=False)
    md += ['## R1 -- Ours (frozen) on the slow-explainer subsets', '', 'ddi / collab: first 10 pairs (GNNExplainer subset); arxiv: first 30 of the sorted 100 nodes (IG / GNNExplainer / PGExplainer subset).', '']
    for ds in ('ddi', 'collab', 'arxiv'):
        t = T[T.ds == ds]
        if not len(t):
            continue
        md += ['### %s' % ds, '', '| backbone | model | explainer | seeds | Fid+ | Fid- |', '|---|---|---|---|---|---|']
        for (_, r) in t.sort_values(['backbone', 'explainer', 'model']).iterrows():
            md.append('| %s | %s | %s | %d | %s | %s |' % (r.backbone, r.model, r.explainer, r.seeds, r.fid_plus, r.fid_minus))
        w = W[(W.dataset == ds) & W.view.isin(['a: same model', 'b: Baseline', 'other model'])]
        if len(w):
            tot = w[w.result.isin(['W', 'T', 'L'])].groupby(['backbone', 'row_explainer', 'metric']).result.value_counts().unstack(fill_value=0)
            md += ['', 'W/T/L of Ours on PHC-BCos vs the explainer on every model (%s):' % ds, '', '```', tot.to_string(), '```', '']
            w2 = W[(W.dataset == ds) & (W.view == 'a: same model')][['backbone', 'row_explainer', 'metric', 'ours', 'row', 'p', 'result']]
            md += ['Same model (PHC-BCos): Ours vs explainer', '', '```', w2.round(4).to_string(index=False), '```', '']
R2 = load('R2')
if len(R2):
    chk.append(('R2', len(R2), int(R2.check_ok.astype(bool).sum()), R2.compl_frozen_max.max()))
    R2 = R2[R2.check_ok.astype(bool)]
    sub_ceil = {}
    for f in glob.glob(os.path.join(R, 'R2', '*', 'items_ceiling_*.csv')):
        b = os.path.basename(f)[len('items_ceiling_'):-4]
        if b.endswith('_smoke'):
            continue
        (ds, bb, rest) = b.split('_', 2)
        (var, sd) = rest.rsplit('_s', 1)
        I = pd.read_csv(f)
        k = 10 if ds in ('ddi', 'collab') else 30
        sub_ceil[ds, bb, vk(var), int(sd)] = float(I.ceiling.iloc[:k].mean())
    R2['ceiling_sub'] = [sub_ceil.get((r.ds, r.backbone, r.model, int(r.seed)), np.nan) for r in R2.itertuples()]
    L = LONG.rename(columns={'dataset': 'ds'})
    M = L.merge(R2[['ds', 'backbone', 'model', 'seed', 'ceiling_mean', 'ceiling_sub', 'frac_ceiling_lt_0p05']], on=['ds', 'backbone', 'model', 'seed'])
    M['ceiling_used'] = np.where(M.scope == 'all', M.ceiling_mean, M.ceiling_sub)
    M['fid_plus_norm'] = M.fid_plus / M.ceiling_used
    M = M[~M.explainer.isin(['ours_plain_sub10_NOT_USED', 'ours_feat', 'random_feat'])]
    if len(R1):
        s1 = sub.merge(R2[['ds', 'backbone', 'model', 'seed', 'ceiling_sub']], on=['ds', 'backbone', 'model', 'seed'])
        s1['fid_plus_norm'] = s1.fid_plus / s1.ceiling_sub
        s1['ceiling_used'] = s1.ceiling_sub
        M = pd.concat([M, s1.assign(source='R1')], ignore_index=True)
    M.to_csv(os.path.join(R, 'r2_normalised_long.csv'), index=False)
    C = R2.groupby(['ds', 'backbone', 'model']).agg(seeds=('seed', 'nunique'), ceiling=('ceiling_mean', ms), frac_lt_0p05=('frac_ceiling_lt_0p05', ms), test_metric=('gate_ok', 'size')).reset_index().drop(columns='test_metric')
    N = M.groupby(['ds', 'backbone', 'model', 'explainer', 'scope']).agg(fid_plus=('fid_plus', ms), fid_plus_norm=('fid_plus_norm', ms)).reset_index()
    C.to_csv(os.path.join(R, 'r2_ceiling.csv'), index=False)
    N.to_csv(os.path.join(R, 'r2_normalised.csv'), index=False)
    md += ['## R2 -- edge-reliance ceiling (p - p(all candidate edges removed)) and normalised Fid+', '']
    for ds in ('flickr', 'arxiv', 'ddi', 'collab'):
        c = C[C.ds == ds]
        if not len(c):
            continue
        md += ['### %s' % ds, '', '| backbone | model | seeds | ceiling | frac ceiling < 0.05 | Ours Fid+ | Ours Fid+_norm | random Fid+_norm |', '|---|---|---|---|---|---|---|---|']
        for (_, r) in c.iterrows():
            q = N[(N.ds == ds) & (N.backbone == r.backbone) & (N.model == r.model) & (N.scope == 'all')]
            g = lambda e, col: q[q.explainer == e][col].iloc[0] if len(q[q.explainer == e]) else ''
            md.append('| %s | %s | %d | %s | %s | %s | %s | %s |' % (r.backbone, r.model, r.seeds, r.ceiling, r.frac_lt_0p05, g('ours', 'fid_plus'), g('ours', 'fid_plus_norm'), g('random', 'fid_plus_norm')))
        md.append('')
    md += ['Normalised Fid+ for every explainer and scope: r2_normalised.csv.', '']
R3 = load('R3')
reuse = pd.read_csv(os.path.join(R, 'r3_reuse.csv')) if os.path.isfile(os.path.join(R, 'r3_reuse.csv')) else pd.DataFrame()
if len(R3) or len(reuse):
    if len(R3):
        chk.append(('R3', len(R3), int(R3.check_ok.astype(bool).sum()), R3.compl_frozen_max.max()))
    tmcol = lambda D: D['test_hits50_recomputed'] if 'test_hits50_recomputed' in D and D.ds.iloc[0] == 'collab' else D.get('test_acc')
    rows = []
    for (_, r) in R3[R3.check_ok.astype(bool)].iterrows() if len(R3) else []:
        rows.append(dict(ds=r.ds, backbone=r.backbone, model=r.model, B=r.B, seed=r.seed, source='R3 run', test_metric=r.get('test_hits50_recomputed') if r.ds == 'collab' else r.get('test_acc'), fid_plus=r.fid_plus_edge, fid_minus=r.fid_minus_edge, rand_fid_plus=r.fid_plus_edge_rand, sal_fid_plus=r.fid_plus_saliency, sal_fid_minus=r.fid_minus_saliency))
    L = LONG
    for (_, u) in reuse[reuse.md5_identical].iterrows():
        (ds, mo, s) = (u.dataset, vk(u.variant), int(u.seed))
        q = L[(L.dataset == ds) & (L.backbone == u.backbone) & (L.model == mo) & (L.seed == s) & (L.scope == 'all')]
        g = lambda e, c: q[q.explainer == e][c].iloc[0] if len(q[q.explainer == e]) else np.nan
        rows.append(dict(ds=ds, backbone=u.backbone, model=mo, B=u.B, seed=s, source='reused (md5 identical)', test_metric=g('ours', 'test_metric'), fid_plus=g('ours', 'fid_plus'), fid_minus=g('ours', 'fid_minus'), rand_fid_plus=g('random', 'fid_plus'), sal_fid_plus=g('saliency', 'fid_plus'), sal_fid_minus=g('saliency', 'fid_minus')))
    B3 = pd.DataFrame(rows)
    B3.to_csv(os.path.join(R, 'r3_long.csv'), index=False)
    T3 = B3.groupby(['ds', 'backbone', 'model', 'B']).agg(seeds=('seed', 'nunique'), test_metric=('test_metric', ms), ours_fid_plus=('fid_plus', ms), ours_fid_minus=('fid_minus', ms), random_fid_plus=('rand_fid_plus', ms), saliency_fid_plus=('sal_fid_plus', ms), saliency_fid_minus=('sal_fid_minus', ms), source=('source', 'first')).reset_index()
    T3.to_csv(os.path.join(R, 'r3_table.csv'), index=False)
    md += ['## R3 -- B ablation on the existing sweep checkpoints (selected n, 3 sweep seeds)', '', 'Selected-B rows reuse frozen_variants (checkpoint md5-identical) and the saved Saliency on the same items.', '', '| dataset | backbone | model | B | seeds | test metric | Ours Fid+ | Ours Fid- | random Fid+ | Saliency Fid+ | Saliency Fid- |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for (_, r) in T3.iterrows():
        md.append('| %s | %s | %s | %g | %d | %s | %s | %s | %s | %s | %s |' % (r.ds, r.backbone, r.model, r.B, r.seeds, r.test_metric, r.ours_fid_plus, r.ours_fid_minus, r.random_fid_plus, r.saliency_fid_plus, r.saliency_fid_minus))
    md.append('')
md += ['## Checks', '', '| run | jobs | check ok | max completeness |', '|---|---|---|---|'] + ['| %s | %d | %d | %.1e |' % c for c in chk] + ['']
mc = os.path.join(R, 'manifest_check.txt')
if os.path.isfile(mc):
    md += ['## Existing results', '', open(mc).read().splitlines()[0], '']
open(os.path.join(R, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:6]))
print(chk)
