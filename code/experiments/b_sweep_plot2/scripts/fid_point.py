# B sweep (Fig. S2): edge Fid of one trained point.

import argparse, glob, os, subprocess, sys
import numpy as np, pandas as pd
H = os.environ['PHC_ROOT']
W = os.path.join(H, 'experiments', 'b_sweep_plot2')
S = os.path.join(H, 'experiments', 'b_sweep_plot', 'scripts')
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['molhiv', 'flickr', 'collab', 'arxiv', 'ddi'])
ap.add_argument('--backbone', default='GCN')
ap.add_argument('--model', required=True, choices=['BCOS', 'PHC-BCOS'])
ap.add_argument('--B', type=float, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--device', default='cuda')
a = ap.parse_args()
dk = {'molhiv': 'molhiv', 'flickr': 'flickr', 'collab': 'ogbl_collab', 'arxiv': 'ogbn_arxiv', 'ddi': 'ogbl_ddi'}[a.dataset]
I = pd.read_csv(os.path.join(W, 'inventory3.csv'))
q = I[(I.dataset == dk) & (I.backbone == a.backbone) & (I.model == a.model) & np.isclose(I.B, a.B) & (I.seed == a.seed)].iloc[0]
n = q.n
if q.ckpt_exists:
    (ck, stored) = (q.checkpoint, float(q.stored_test))
else:
    rows = [pd.read_csv(f).iloc[0] for f in glob.glob(os.path.join(W, 'train', a.dataset, a.backbone, 'rows', '*.csv'))]
    r = [x for x in rows if x.model == a.model and np.isclose(float(x.B), a.B) and (int(x.seed) == a.seed)]
    if not r:
        raise SystemExit('no trained checkpoint yet for %s' % vars(a))
    (ck, stored) = (r[0].checkpoint_path, float(r[0].stored_test))
btag = 'B' + str(float(a.B)).replace('.', 'p')
out = os.path.join(W, 'fid', a.dataset, a.backbone, btag)
os.makedirs(out, exist_ok=True)
common = ['--seed', str(a.seed), '--ckpt', ck, '--B', str(a.B), '--stored', repr(stored), '--out', out]
if a.dataset == 'molhiv':
    params = -1
    for f in (os.path.join(H, 'experiments', 'ogbg_nobudget', 'ogbg-level', 'final_all.csv'), os.path.join(H, 'additional-eval', 'ogbg-level', 'sweep_GCN.csv')):
        d = pd.read_csv(f)
        d = d[d.checkpoint == os.path.basename(ck)]
        if len(d):
            params = int(d.params_model.iloc[0])
            break
    if params < 0:
        r_ = [pd.read_csv(f).iloc[0] for f in glob.glob(os.path.join(W, 'train', 'molhiv', 'GCN', 'rows', os.path.basename(ck).replace('.pt', '.csv')))]
        params = int(r_[0].params_model) if r_ else -1
    cmd = [PY, '-u', os.path.join(S, 'fid_mol.py'), '--dataset', 'molhiv', '--model', a.model, '--device', a.device, '--threads', '2', '--methods', 'ours_frozen,random', '--tag', btag, '--n', str(n), '--params', str(params)] + common
elif a.dataset in ('flickr', 'arxiv'):
    cmd = [PY, '-u', os.path.join(S, 'fid_node.py'), '--dataset', a.dataset, '--backbone', a.backbone, '--variant', a.model, '--device', a.device, '--threads', '2', '--n', str(n)] + common
else:
    cmd = [PY, '-u', os.path.join(S, 'fid_link.py'), '--dataset', a.dataset, '--backbone', a.backbone, '--variant', '%s-%s' % (a.model, {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}[a.backbone]), '--device', a.device, '--n', str(n)] + common
print('fid_point:', ' '.join(cmd), flush=True)
sys.exit(subprocess.call(cmd, cwd=H))
