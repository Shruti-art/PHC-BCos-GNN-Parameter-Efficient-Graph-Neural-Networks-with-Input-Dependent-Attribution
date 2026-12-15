# Writes the job lists of the Table III / S7 / S8 runs.

import hashlib, os
import pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
R = os.path.join(RE, 'diag_large_runs')
PY = 'python3'
S = 'experiments/diag_large_runs/scripts'
O = 'experiments/diag_large_runs'
NS = [7, 11, 13, 17, 19, 42, 123, 999, 2024, 3407]
LV = {'GCN': ['PHC-BCOS-GCN', 'BCOS-GCN', 'GCN', 'PHC-GCN'], 'SAGE': ['PHC-BCOS-GraphSAGE', 'BCOS-GraphSAGE', 'GraphSAGE', 'PHC-GraphSAGE'], 'GAT': ['PHC-BCOS-GAT', 'BCOS-GAT', 'GAT', 'PHC-GAT']}
NV = ['PHC-BCOS', 'BCOS', 'PHC', 'Baseline']
J = {'R1': [], 'R2': [], 'R3': []}
for ds in ('ddi', 'collab'):
    for s in range(10):
        for bb in ('GCN', 'SAGE', 'GAT'):
            for v in LV[bb]:
                J['R1'].append('R1_%s_%s_%s_s%d|%s -u %s/step111_link.py --mode subset --dataset %s --backbone %s --variant %s --seed %d --pairs 10 --out %s/R1/%s' % (ds, bb, v, s, PY, S, ds, bb, v, s, O, ds))
for s in NS:
    for bb in ('GCN', 'SAGE', 'GAT'):
        for v in ('Baseline', 'PHC'):
            J['R1'].append('R1_arxiv_%s_%s_s%d|%s -u %s/step111_node.py --mode subset --dataset arxiv --backbone %s --variant %s --seed %d --nodes 30 --out %s/R1/arxiv' % (bb, v, s, PY, S, bb, v, s, O))
for s_i in range(10):
    for bb in ('GCN', 'SAGE', 'GAT'):
        for ds in ('flickr', 'arxiv'):
            for v in NV:
                J['R2'].append('R2_%s_%s_%s_s%d|%s -u %s/step111_node.py --mode ceiling --dataset %s --backbone %s --variant %s --seed %d --out %s/R2/%s' % (ds, bb, v, NS[s_i], PY, S, ds, bb, v, NS[s_i], O, ds))
        for ds in ('ddi', 'collab'):
            for v in LV[bb]:
                J['R2'].append('R2_%s_%s_%s_s%d|%s -u %s/step111_link.py --mode ceiling --dataset %s --backbone %s --variant %s --seed %d --out %s/R2/%s' % (ds, bb, v, s_i, PY, S, ds, bb, v, s_i, O, ds))
I = pd.read_csv(os.path.join(RE, 'diag_large', 'sweep_inventory.csv'))
Sel = pd.read_csv(os.path.join(RE, 'diag_large', 'sweep_B_at_selected_n.csv'))[['dataset', 'backbone', 'variant', 'n_selected', 'B_selected']].drop_duplicates()
q = I[((I.dataset == 'ogbl_collab') | (I.dataset == 'ogbn_arxiv') & (I.backbone == 'GAT')) & I.variant.str.contains('BCOS') & (I.source == 'sweep')]
q = q.merge(Sel, on=['dataset', 'backbone', 'variant'])
q = q[(q.n == q.n_selected) & q.B.isin([1.0, 1.5, 2.0, 2.5])]

# md5 checksum of a file.
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for b in iter(lambda : fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
reuse = []
for (_, r) in q.iterrows():
    ds = 'collab' if r.dataset == 'ogbl_collab' else 'arxiv'
    ck = os.path.basename(r.checkpoint)
    if abs(r.B - r.B_selected) < 1e-09:
        fin = pd.read_csv(os.path.join(RE, r.dataset, 'final_all.csv'))
        f = fin[(fin.backbone == r.backbone) & (fin.variant == r.variant) & (fin.seed == r.seed)].iloc[0]
        p_fv = os.path.join(RE, r.dataset, r.backbone, 'checkpoints', f.checkpoint)
        p_sw = os.path.join(RE, r.checkpoint)
        same = md5(p_fv) == md5(p_sw)
        reuse.append(dict(dataset=ds, backbone=r.backbone, variant=r.variant, n=r.n, B=r.B, seed=int(r.seed), sweep_ckpt=ck, frozen_variants_ckpt=f.checkpoint, md5_identical=same))
        if same:
            continue
    if ds == 'collab':
        v = r.variant
        J['R3'].append('R3_collab_%s_%s_B%g_s%d|%s -u %s/step111_link.py --mode bab --dataset collab --backbone %s --variant %s --seed %d --checkpoint %s --n %g --B %g --stored %r --out %s/R3/collab' % (r.backbone, v, r.B, r.seed, PY, S, r.backbone, v, r.seed, ck, r.n, r.B, float(r.test_metric), O))
    else:
        v = {'BCOS-GAT': 'BCOS', 'PHC-BCOS-GAT': 'PHC-BCOS'}[r.variant]
        J['R3'].append('R3_arxiv_GAT_%s_B%g_s%d|%s -u %s/step111_node.py --mode bab --dataset arxiv --backbone GAT --variant %s --seed %d --checkpoint %s --n %g --B %g --stored %r --out %s/R3/arxiv' % (v, r.B, r.seed, PY, S, v, r.seed, ck, r.n, r.B, float(r.test_metric), O))
pd.DataFrame(reuse).to_csv(os.path.join(R, 'r3_reuse.csv'), index=False)
for (k, L) in J.items():
    open(os.path.join(R, 'logs', 'jobs_%s.txt' % k), 'w').write('\n'.join(L) + '\n')
    print(k, len(L), 'jobs; unique names', len({l.split('|')[0] for l in L}))
print(pd.DataFrame(reuse).groupby('dataset').md5_identical.agg(['count', 'sum']).to_string())
