# Helper code for fid_point_n.py.

import argparse, glob, os, subprocess, sys
import numpy as np, pandas as pd
H = os.environ['PHC_ROOT']
W = os.path.join(H, 'experiments', 'n_sweep_plot')
S = os.path.join(H, 'experiments', 'b_sweep_plot', 'scripts')
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['flickr', 'arxiv', 'collab', 'ddi'])
ap.add_argument('--backbone', required=True, choices=['GCN', 'GAT', 'SAGE'])
ap.add_argument('--model', required=True, choices=['BCOS', 'PHC-BCOS'])
ap.add_argument('--n', type=float, required=True)
ap.add_argument('--B', type=float, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--device', default='cuda')
ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
ntag = 'ref' if a.n != a.n else 'n%d' % int(a.n)
I = pd.read_csv(os.path.join(W, 'inventory_n.csv'))
nm = I.n.astype(float)
q = I[(I.key == a.dataset) & (I.backbone == a.backbone) & (I.model == a.model) & (nm.isna() if a.n != a.n else np.isclose(nm.fillna(-9), a.n)) & np.isclose(I.B, a.B) & (I.seed == a.seed)].iloc[0]
root = os.path.join(W, 'smoke') if a.smoke else W
if q.ckpt_exists and (not a.smoke):
    (ck, stored) = (q.checkpoint, float(q.stored_test))
else:
    rows = [pd.read_csv(f).iloc[0] for f in glob.glob(os.path.join(root, 'train', ntag, a.dataset, a.backbone, 'rows', '*.csv'))]
    r = [x for x in rows if x.model == a.model and np.isclose(float(x.B), a.B) and (int(x.seed) == a.seed)]
    if not r:
        raise SystemExit('no trained checkpoint yet for %s' % vars(a))
    (ck, stored) = (r[0].checkpoint_path, float(r[0].stored_test))
out = os.path.join(root, 'fid', a.dataset, a.backbone, ntag)
os.makedirs(out, exist_ok=True)
common = ['--seed', str(a.seed), '--ckpt', ck, '--B', str(a.B), '--stored', repr(stored), '--out', out, '--n', str(a.n)]
if a.dataset in ('flickr', 'arxiv'):
    cmd = [sys.executable, '-u', os.path.join(S, 'fid_node.py'), '--dataset', a.dataset, '--backbone', a.backbone, '--variant', a.model, '--device', a.device, '--threads', '2'] + (['--nodes', '3'] if a.smoke else []) + common
else:
    cmd = [sys.executable, '-u', os.path.join(S, 'fid_link.py'), '--dataset', a.dataset, '--backbone', a.backbone, '--variant', '%s-%s' % (a.model, {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}[a.backbone]), '--device', a.device] + (['--pairs', '3'] if a.smoke else []) + common
print('fid_point_n:', ' '.join(cmd), flush=True)
sys.exit(subprocess.call(cmd, cwd=H))
