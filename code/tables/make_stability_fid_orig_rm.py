# Table II, Fid columns of ogbn-arxiv and ogbl-ddi: Fid on the original graph and after removing 10% of the edges.

import os, glob, pandas as pd, numpy as np
os.makedirs('stability_fid_combined', exist_ok=True)

# Fid: harmonic mean of Fid+ and 1 - Fid-.
def fid(p, m):
    return 2 * p * (1 - m) / (p + 1 - m)

def ms(x):
    return f'{np.mean(x):.3f}±{np.std(x, ddof=1):.3f}'

def tb(s):
    return s.astype(str).str.lower().isin(['true', '1', '1.0'])

def load(p):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(p)) if 'partial' not in f and 'probe' not in f])
    d['flipb'] = tb(d.flip)
    d['subb'] = tb(d['sub'])
    return d
K = ['seed', 'explainer', 'unit']
G = ['seed', 'explainer']

def run(name, d, out):
    cl = d[d.condition.eq('clean')]
    rm = d[d.condition.eq('remove') & np.isclose(d.level.astype(float), 0.1) & ~d.flipb]
    o = cl.merge(rm[K].drop_duplicates(), on=K).groupby(G)[['fid_plus', 'fid_minus']].mean().add_suffix('_orig')
    a = rm.groupby(G)[['fid_plus', 'fid_minus']].mean().add_suffix('_rm')
    m = o.join(a).reset_index()
    m['fid_orig'] = fid(m.fid_plus_orig, m.fid_minus_orig)
    m['fid_rm'] = fid(m.fid_plus_rm, m.fid_minus_rm)
    m.to_csv(out, index=False)
    print(f'\n== {name}  (saved {out})')
    for (ex, g) in m.groupby('explainer'):
        print(f'{ex:13s} n={len(g):2d} Fp0={ms(g.fid_plus_orig)} Fp1={ms(g.fid_plus_rm)} Fm0={ms(g.fid_minus_orig)} Fm1={ms(g.fid_minus_rm)} Fid0={ms(g.fid_orig)} Fid1={ms(g.fid_rm)}')
a = load('arxiv_stab/expl_arxiv_GCN_PHC-BCOS_s*.csv')
run('arxiv (30 fixed nodes)', a[a.subb], 'stability_fid_combined/arxiv_fid_orig_rm_per_seed.csv')
d = load('ddi_expl/expl_ddi_GCN_PHC*BCOS_s*.csv')
print('\nddi links per explainer (clean rows, seed 0):', d[d.condition.eq('clean') & d.seed.eq(0)].groupby('explainer').size().to_dict())
run('ddi (all links)', d, 'stability_fid_combined/ddi_fid_orig_rm_per_seed.csv')
