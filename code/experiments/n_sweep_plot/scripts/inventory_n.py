# Helper code for inventory_n.py.

import glob, os
import numpy as np, pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
O = os.path.join(RE, 'n_sweep_plot')
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
BBN = {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}
KEY = {'flickr': 'flickr', 'ogbn_arxiv': 'arxiv', 'ogbl_collab': 'collab', 'ogbl_ddi': 'ddi'}
MET = {'flickr': 'test_acc', 'ogbn_arxiv': 'test_acc', 'ogbl_collab': 'test_hits50', 'ogbl_ddi': 'test_hits20'}

def nmatch(col, n):
    c = col.astype(float)
    return c.isna() if n != n else np.isclose(c.fillna(-99), n)
inv = []
for (d, k) in KEY.items():
    sel = pd.read_csv(os.path.join(RE, d, 'selected_configs.csv'))
    for (bb, bn) in BBN.items():
        F = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RE, d, bb, 'final*.csv'))], ignore_index=True)
        S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RE, d, bb, 'sweep*.csv'))], ignore_index=True)
        seeds = sorted(F.seed.unique())
        for m in ('PHC-BCOS', 'BCOS'):
            v = '%s-%s' % (m, bn)
            s0 = sel[sel.variant == v].iloc[0]
            n_main = float(s0.n) if float(s0.n) > 0 else np.nan
            B_main = float(s0.B)
            ngrid = NGRID if m == 'PHC-BCOS' else [n_main]
            for n in ngrid:
                for sd in seeds:
                    r = dict(dataset=d, key=k, backbone=bb, model=m, n=n, B=B_main, main_n=n_main, is_main=bool(n == n_main or (n != n and n_main != n_main)), seed=sd, ckpt_exists=False, checkpoint='', stored_test=np.nan, sweep_test=np.nan)
                    if r['is_main']:
                        q = F[(F.variant == v) & nmatch(F.n, n_main) & np.isclose(F.B.astype(float), B_main) & (F.seed == sd)]
                        if len(q):
                            ck = os.path.join(RE, d, bb, 'checkpoints', q.checkpoint.iloc[0])
                            r.update(checkpoint=ck, stored_test=float(q[MET[d]].iloc[0]), ckpt_exists=os.path.isfile(ck))
                    if m == 'PHC-BCOS':
                        q = S[(S.variant == v) & nmatch(S.n, float(n)) & np.isclose(S.B.astype(float), B_main) & (S.seed == sd)]
                        if len(q):
                            r['sweep_test'] = float(q[MET[d]].iloc[0])
                    inv.append(r)
I = pd.DataFrame(inv)
I['status'] = np.where(I.ckpt_exists, 'exists', 'train')
I.to_csv(os.path.join(O, 'inventory_n.csv'), index=False)
pd.set_option('display.width', 220)
print(I[I.model == 'PHC-BCOS'].pivot_table(index=['key', 'backbone', 'B', 'main_n'], columns='n', values='ckpt_exists', aggfunc='sum').to_string())
print(I.groupby(['key', 'model', 'status']).size().unstack(fill_value=0).to_string())
bad = I[I.is_main & ~I.ckpt_exists]
print('main-table checkpoints missing (will be trained):', len(bad))
