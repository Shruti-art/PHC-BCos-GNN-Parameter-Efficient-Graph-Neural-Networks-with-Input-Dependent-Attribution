# Fig. S1: parameter count and test metric against n on the large datasets.

import os, sys, glob, time
import numpy as np, pandas as pd
if os.getloadavg()[0] >= 30:
    raise SystemExit('STOP: 1-min load %.1f >= 30, try later' % os.getloadavg()[0])
H = os.environ['PHC_ROOT']
SRC = os.path.join(H, 'experiments', 'n_sweep_plot', 'per_seed.csv')
RUNS = sorted(glob.glob(os.path.join(H, 'experiments', 'n_sweep_params', 'run_*', 'params_per_checkpoint.csv')))
if len(sys.argv) == 4:
    (SRC, PPC, O) = (sys.argv[1], sys.argv[2], sys.argv[3])
else:
    if not RUNS:
        raise SystemExit('STOP: no params_per_checkpoint.csv under experiments/n_sweep_params/run_*')
    PPC = RUNS[-1]
    O = os.path.join(os.path.join(os.environ['PHC_ROOT'], 'outputs'), time.strftime('figS1_regen_%Y%m%d_%H%M'))
if os.path.exists(O):
    raise SystemExit('STOP: %s exists' % O)
os.makedirs(O)
print('metric :', SRC)
print('params :', PPC)
print('output :', O)
P = pd.read_csv(SRC)
F = pd.read_csv(PPC)
F = F[F.found]
M = P.merge(F[['dataset', 'backbone', 'model', 'n', 'seed', 'params_model']], on=['dataset', 'backbone', 'model', 'n', 'seed'], how='left')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
X = np.log2(NGRID)
DS = [d for d in ['flickr', 'arxiv', 'collab', 'ddi'] if d in set(M.dataset)]
DSN = {'flickr': 'Flickr', 'arxiv': 'ogbn-arxiv', 'collab': 'ogbl-collab', 'ddi': 'ogbl-ddi'}
MET = {'flickr': 'Test accuracy', 'arxiv': 'Test accuracy', 'collab': 'Hits@50', 'ddi': 'Hits@20'}
BBS = ['GCN', 'GAT', 'SAGE']
BBL = {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}
(CP, CM) = ('#2c7a3f', '#d62728')
log = []

def panel(ax, ds, bb):
    q = M[(M.dataset == ds) & (M.backbone == bb)]
    ax2 = ax.twinx()
    ph = q[q.model == 'PHC-BCOS']
    if len(ph):
        pk = (ph.groupby('n').params_model.first() / 1000.0).reindex(NGRID)
        ok = pk.notna().values
        ax.plot(X[ok], pk.values[ok], color=CP, marker='o', ms=4, lw=1.5)
        s = ph.groupby('n').metric.agg(['mean', 'std']).reindex(NGRID)
        ok = s['mean'].notna().values
        ax2.plot(X[ok], s['mean'].values[ok], color=CM, marker='s', ms=4, lw=1.5)
        ax2.fill_between(X[ok], (s['mean'] - s['std'].fillna(0)).values[ok], (s['mean'] + s['std'].fillna(0)).values[ok], color=CM, alpha=0.12, lw=0)
        mn = ph[ph.is_main_n].n
        if len(mn):
            ax.axvline(np.log2(mn.iloc[0]), color='0.6', ls=':', lw=1)
    rf = q[q.model == 'BCOS']
    if len(rf) and rf.params_model.notna().any():
        v = rf.metric.mean()
        ax.axhline(rf.params_model.dropna().iloc[0] / 1000.0, color=CP, ls='--', lw=1.2)
        ax2.axhline(v, color=CM, ls='--', lw=1.2)
        (lo, hi) = ax2.get_ylim()
        pad = 0.05 * (hi - lo)
        if v - pad < lo or v + pad > hi:
            ax2.set_ylim(min(lo, v - pad), max(hi, v + pad))
            log.append('%s %s: right axis widened to include B-cos %.3f (was %.3f-%.3f)' % (ds, bb, v, lo, hi))
    ax.set_ylim(bottom=0)
    ax.set_xticks(X)
    ax.set_xticklabels([str(n) for n in NGRID])
    ax.set_xlabel('n')
    ax.set_ylabel('Parameters (K)', color=CP)
    ax2.set_ylabel(MET[ds], color=CM)
    ax.tick_params(axis='y', colors=CP)
    ax2.tick_params(axis='y', colors=CM)
    ax.set_title('%s, %s' % (DSN[ds], BBL[bb]), fontsize=10)

def legend(fig, ncol=5, fs=9):
    h = [Line2D([], [], color='k', ls='-', label='PHC-BCos'), Line2D([], [], color='k', ls='--', label='B-cos'), Line2D([], [], color='0.6', ls=':', label='selected n'), Line2D([], [], color=CP, marker='o', label='parameters'), Line2D([], [], color=CM, marker='s', label='test metric')]
    fig.legend(handles=h, loc='lower center', ncol=ncol, frameon=False, fontsize=fs)
(fig, axs) = plt.subplots(len(DS), 3, figsize=(13.8, 3.6 * len(DS) + 0.5), squeeze=False)
for (i, ds) in enumerate(DS):
    for (k, bb) in enumerate(BBS):
        panel(axs[i, k], ds, bb)
legend(fig)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(O, 'nsweep_params_all.%s' % ext), dpi=300, bbox_inches='tight')
plt.close(fig)
log.append('datasets: %s' % DS)
open(os.path.join(O, 'log.txt'), 'w').write('\n'.join(log) + '\n')
print('\n'.join(log))
print('done ->', os.path.join(O, 'nsweep_params_all.pdf'))
