# MUTAG 10-seed runs: checkpoint paths, seeds and stored accuracies of the retrained models.

import glob
import os
import pandas as pd
H = os.environ['PHC_ROOT']
D = os.path.join(H, 'experiments', 'mutag10_cpu')
NOREF = os.path.join(D, 'no_reference_dumps')
SEEDS = [7, 42, 123, 999, 2024, 11, 13, 17, 19, 3407]

def ckpt(v, seed, n, B):
    return os.path.join(D, 'checkpoints', 'MUTAG_%s_seed%d_n%d_B%s.pt' % (v, seed, n, str(float(B)).replace('.', 'p')))

def seedwise():
    rows = [pd.read_csv(f) for f in glob.glob(os.path.join(D, 'train_*_seed*.csv'))]
    S = pd.concat(rows, ignore_index=True).rename(columns={'test_acc': 'acc'})
    return S[['dataset', 'model', 'seed', 'n', 'B', 'acc']]
