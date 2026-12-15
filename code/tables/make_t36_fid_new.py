# Tables S4 and S9: per-seed Fid+, Fid-, Fid of every small-dataset run and their mean +- s.d.

import os, pandas as pd, numpy as np
R = 'frozen_tables3to6'
OUT = 't36_fid_new'
os.makedirs(OUT, exist_ok=True)

# Fid: harmonic mean of Fid+ and 1 - Fid-.
def fid(p, m):
    return 2 * p * (1 - m) / (p + 1 - m)

def sd(x):
    return x.std(ddof=1)
rows = []
for (dp, dn, fn) in os.walk(R):
    for f in sorted(fn):
        if not f.endswith('.csv') or any((s in f for s in ['partial', 'smoke', '_acc', 'completeness'])):
            continue
        p = os.path.join(dp, f)
        d = pd.read_csv(p)
        if not {'dataset', 'variant', 'seed'} <= set(d.columns):
            continue
        pairs = [(c, c.replace('fid_plus', 'fid_minus')) for c in d.columns if 'fid_plus' in c and 'random' not in c and (c.replace('fid_plus', 'fid_minus') in d.columns)]
        if not pairs:
            continue
        print('FILE', p, 'rows', len(d), 'measures', [a for (a, _) in pairs])
        for (a, b) in pairs:
            e = d.copy()
            e['fp'] = e[a]
            e['fm'] = e[b]
            e['fid'] = fid(e.fp, e.fm)
            e['file'] = p
            e['measure'] = a
            rows.append(e)
D = pd.concat(rows, ignore_index=True)
D.to_csv(f'{OUT}/per_seed.csv', index=False)
mc = [c for c in ['test_acc', 'test_auc', 'test_ap'] if c in D]
pc = [c for c in ['paper_acc', 'paper_sd', 'paper_auc', 'paper_auc_sd', 'paper_ap', 'paper_params_K'] if c in D]
agg = dict(rows=('seed', 'size'), seeds=('seed', 'nunique'), n=('n', 'first'), n_u=('n', 'nunique'), B=('B', 'first'), B_u=('B', 'nunique'), params=('params', 'first'), fp=('fp', 'mean'), fp_sd=('fp', sd), fm=('fm', 'mean'), fm_sd=('fm', sd), fid=('fid', 'mean'), fid_sd=('fid', sd))
for c in mc:
    agg[c] = (c, 'mean')
    agg[c + '_sd'] = (c, sd)
for c in pc:
    agg[c] = (c, 'first')
S = D.groupby(['file', 'measure', 'dataset', 'backbone', 'variant']).agg(**agg).reset_index()
S.to_csv(f'{OUT}/summary.csv', index=False)
print('\nsummary rows:', len(S), '| seeds per row:', sorted(S.seeds.unique()), '| rows>seeds:', int((S.rows > S.seeds).sum()), '| configs not unique:', int(((S.n_u > 1) | (S.B_u > 1)).sum()))
