# Helper code for fid_point_mol.py.

import argparse, glob, os, subprocess, sys
import numpy as np, pandas as pd
H = os.environ['PHC_ROOT']
W = os.path.join(H, 'experiments', 'n_sweep_molhiv')
S = os.path.join(H, 'experiments', 'b_sweep_plot', 'scripts')
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=['BCOS', 'PHC-BCOS'])
ap.add_argument('--n', type=int, required=True)
ap.add_argument('--B', type=float, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
tag = 'n%d' % a.n if a.model == 'PHC-BCOS' else 'ref'
I = pd.read_csv(os.path.join(W, 'inventory_mol.csv'))
q = I[(I.model == a.model) & (I.n == a.n) & np.isclose(I.B, a.B) & (I.seed == a.seed)].iloc[0]
root = os.path.join(W, 'smoke') if a.smoke else W
if q.ckpt_exists and (not a.smoke):
    (ck, stored, params) = (q.checkpoint, float(q.stored_test), int(q.params_model))
else:
    rows = [pd.read_csv(f).iloc[0] for f in glob.glob(os.path.join(root, 'train', tag, 'molhiv', 'GCN', 'rows', '*.csv'))]
    r = [x for x in rows if x.model == a.model and np.isclose(float(x.B), a.B) and (int(x.seed) == a.seed)]
    if not r:
        raise SystemExit('no trained checkpoint yet for %s' % vars(a))
    (ck, stored, params) = (r[0].checkpoint_path, float(r[0].stored_test), int(r[0].params_model))
out = os.path.join(root, 'fid', tag)
os.makedirs(out, exist_ok=True)
btag = 'B' + str(float(a.B)).replace('.', 'p')
cmd = [sys.executable, '-u', os.path.join(S, 'fid_mol.py'), '--dataset', 'molhiv', '--model', a.model, '--device', 'cpu', '--threads', '2', '--methods', 'ours_frozen,random', '--tag', btag, '--n', str(a.n), '--params', str(params), '--seed', str(a.seed), '--ckpt', ck, '--B', str(a.B), '--stored', repr(stored), '--out', out]
print('fid_point_mol:', ' '.join(cmd), flush=True)
sys.exit(subprocess.call(cmd, cwd=H))
