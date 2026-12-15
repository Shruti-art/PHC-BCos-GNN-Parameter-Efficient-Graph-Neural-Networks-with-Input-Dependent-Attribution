# Table I: per-seed results and mean +- s.d. of the large-dataset variant runs.

import glob
import os
import pandas as pd
from scipy.stats import ttest_rel
D0 = os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/frozen_variants')
O = os.path.join(D0, 'summary')

def vk(v):
    v = v.upper()
    return 'PHC-BCos' if v.startswith('PHC-BCOS') else 'PHC' if v.startswith('PHC') else 'B-cos' if v.startswith('BCOS') else 'Baseline'

# Command-line entry point.
def main():
    os.makedirs(O, exist_ok=True)
    fs = [f for d in ('flickr', 'arxiv', 'ddi', 'collab') for f in glob.glob(os.path.join(D0, d, 'frozen_%s_*_s*.csv' % d)) if not f.endswith('_smoke.csv')]
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D['model'] = D.variant.map(vk)
    D.to_csv(os.path.join(O, 'per_seed.csv'), index=False)
    bad = ~D.check_ok.astype(bool)
    D[bad].to_csv(os.path.join(O, 'excluded.csv'), index=False)
    C = D.groupby(['dataset', 'backbone', 'model']).agg(runs=('seed', 'size'), compl_max=('compl_frozen_max', 'max'), compl_f32_max=('compl_frozen_f32_max', 'max'))
    C.to_csv(os.path.join(O, 'completeness.csv'))
    D = D[~bad]
    met = [c for c in ('test_acc', 'test_hits20_recomputed', 'test_hits50_recomputed', 'fid_plus_edge', 'fid_minus_edge', 'fid_plus_edge_rand', 'fid_minus_edge_rand', 'fid_plus_feat', 'fid_minus_feat', 'fid_plus_feat_rand', 'fid_minus_feat_rand') if c in D]
    g = D.groupby(['dataset', 'backbone', 'model'])[met]
    T = g.mean().round(3).astype(str) + ' ± ' + g.std(ddof=1).round(3).astype(str)
    T = T.replace('nan ± nan', '')
    T['seeds'] = D.groupby(['dataset', 'backbone', 'model']).seed.nunique()
    T.to_csv(os.path.join(O, 'summary.csv'))
    W = []
    for ((ds, bb), q) in D.groupby(['dataset', 'backbone']):
        for (m, hi) in (('fid_plus_edge', 1), ('fid_minus_edge', -1), ('fid_plus_feat', 1), ('fid_minus_feat', -1)):
            if m not in q or q[m].isna().all():
                continue
            P = q.pivot_table(index='seed', columns='model', values=m)
            for o in ('Baseline', 'PHC', 'B-cos'):
                if 'PHC-BCos' not in P or o not in P:
                    continue
                j = P[['PHC-BCos', o]].dropna()
                if len(j) < 2:
                    continue
                d = j['PHC-BCos'].mean() - j[o].mean()
                p = ttest_rel(j['PHC-BCos'], j[o]).pvalue
                W.append(dict(kind='model', dataset=ds, backbone=bb, metric=m, a='PHC-BCos', b=o, mean_a=j['PHC-BCos'].mean(), mean_b=j[o].mean(), p=p, result='T' if not p < 0.05 else 'W' if d * hi > 0 else 'L', seeds=len(j)))
        for (mo, qq) in q.groupby('model'):
            for (m, r) in (('fid_plus_edge', 'fid_plus_edge_rand'), ('fid_plus_feat', 'fid_plus_feat_rand')):
                if m not in qq or qq[m].isna().all() or len(qq) < 2:
                    continue
                d = qq[m].mean() - qq[r].mean()
                p = ttest_rel(qq[m], qq[r]).pvalue
                W.append(dict(kind='ours vs random', dataset=ds, backbone=bb, metric=m, a=mo, b='random', mean_a=qq[m].mean(), mean_b=qq[r].mean(), p=p, result='T' if not p < 0.05 else 'W' if d > 0 else 'L', seeds=len(qq)))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(O, 'wtl.csv'), index=False)
    pd.set_option('display.width', 250)
    print('runs %d, excluded %d, datasets %s' % (len(D) + int(bad.sum()), int(bad.sum()), sorted(D.dataset.unique())))
    print(C.to_string())
    print(T.to_string())
    if len(W):
        print(W[W.kind == 'model'].pivot_table(index=['dataset', 'backbone', 'metric'], columns='b', values='result', aggfunc='first').to_string())
if __name__ == '__main__':
    main()
