# PROTEINS 10-seed runs: checkpoint paths, seeds and stored accuracies of the retrained models.

import glob
import os
import pandas as pd
H = os.environ['PHC_ROOT']
D = os.path.join(H, 'experiments', 'proteins_seeds10')
SEEDS = [42, 123, 2024, 7, 999, 11, 13, 17, 19, 3407]
TABLEV = [42, 7, 123, 999, 2024]
OLD = []

def ckpt(v, seed, n, B):
    import step59_graph_fid as S59
    p = S59.ckpt_path('GCN', 'PROTEINS', v, seed, n, B)
    return p if seed in OLD else os.path.join(D, 'checkpoints', os.path.basename(p))

def seedwise():
    import step59_graph_fid as S59
    sw = pd.read_csv(os.path.join(S59.G, S59.RES['GCN'], 'seedwise_results.csv'))
    sw = sw[(sw.dataset == 'PROTEINS') & sw.seed.isin(OLD)][['dataset', 'model', 'seed', 'n', 'B', 'acc']]
    new = [pd.read_csv(f) for f in glob.glob(os.path.join(D, 'train_*_seed*.csv'))]
    if new:
        N = pd.concat(new, ignore_index=True).rename(columns={'test_acc': 'acc'})
        sw = pd.concat([sw, N[['dataset', 'model', 'seed', 'n', 'B', 'acc']]], ignore_index=True)
    return sw
