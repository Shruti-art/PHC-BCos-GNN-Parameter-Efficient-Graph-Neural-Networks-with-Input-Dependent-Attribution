# Helper code for inventory_mol.py.

import os
import numpy as np, pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
O = os.path.join(RE, 'n_sweep_molhiv')
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
NB = os.path.join(RE, 'ogbg_nobudget', 'ogbg-level')
SW = os.path.join(H, 'additional-eval', 'ogbg-level')
fin = pd.read_csv(os.path.join(NB, 'final_all.csv')).assign(kind='0final', ckdir=os.path.join(NB, 'checkpoints'))
swp = pd.read_csv(os.path.join(SW, 'sweep_GCN.csv')).assign(kind='1sweep', ckdir=os.path.join(SW, 'checkpoints'))
A = pd.concat([fin[fin.backbone == 'GCN'], swp], ignore_index=True)
inv = []
for m in ('PHC-BCOS', 'BCOS'):
    f0 = fin[(fin.backbone == 'GCN') & (fin.variant == m)]
    (n_main, B_main) = (int(f0.n.iloc[0]), float(f0.B.iloc[0]))
    for n in NGRID if m == 'PHC-BCOS' else [n_main]:
        for s in range(10):
            q = A[(A.variant == m) & (A.n.astype(int) == n) & np.isclose(A.B.astype(float), B_main) & (A.seed == s)].sort_values('kind')
            r = dict(dataset='molhiv', backbone='GCN', model=m, n=n, B=B_main, main_n=n_main, is_main=n == n_main, seed=s, kind='', checkpoint='', stored_test=np.nan, params_model=-1, ckpt_exists=False)
            for x in q.itertuples():
                ck = os.path.join(x.ckdir, x.checkpoint)
                if os.path.isfile(ck):
                    r.update(kind=x.kind[1:], checkpoint=ck, stored_test=float(x.test_auc), params_model=int(x.params_model), ckpt_exists=True)
                    break
            inv.append(r)
I = pd.DataFrame(inv)
I['status'] = np.where(I.ckpt_exists, 'exists', 'train')
I.to_csv(os.path.join(O, 'inventory_mol.csv'), index=False)
pd.set_option('display.width', 200)
print(I.pivot_table(index=['model', 'B'], columns='n', values='ckpt_exists', aggfunc='sum').to_string())
print(I.groupby(['model', 'kind', 'status']).size().to_string())
