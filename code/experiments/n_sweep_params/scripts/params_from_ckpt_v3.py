# Figs. 2 and S1: parameter count from every checkpoint and test metric against n.

import os, sys
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
H = os.environ['PHC_ROOT']
SRC = os.path.join(H, 'experiments', 'n_sweep_plot')
import time
O = os.path.join(H, 'experiments', 'n_sweep_params', time.strftime('run_%Y%m%d_%H%M'))
if os.path.exists(O):
    raise SystemExit('STOP: %s exists' % O)
os.makedirs(os.path.join(O, 'plots'), exist_ok=True)
P = pd.read_csv(os.path.join(SRC, 'per_seed.csv'))
MOL = os.path.join(H, 'experiments', 'n_sweep_molhiv')
if os.path.isfile(os.path.join(MOL, 'per_seed.csv')):
    import glob
    Q = pd.read_csv(os.path.join(MOL, 'per_seed.csv'))
    INV = pd.read_csv(os.path.join(MOL, 'inventory_mol.csv'))
    ckmap = {(r.model, int(r.n), int(r.seed)): r.checkpoint for r in INV.itertuples() if r.ckpt_exists}
    for f in glob.glob(os.path.join(MOL, 'train', '*', 'molhiv', 'GCN', 'rows', '*.csv')):
        x = pd.read_csv(f).iloc[0]
        ckmap[x.model, int(x.n), int(x.seed)] = x.checkpoint_path
    n_main = int(INV[INV.model == 'PHC-BCOS'].main_n.iloc[0])
    Q = Q.assign(dataset='molhiv', backbone='GCN', n=[float(n) if m == 'PHC-BCOS' else np.nan for (m, n) in zip(Q.model, Q.n)], is_main_n=[m == 'BCOS' or int(n) == n_main for (m, n) in zip(Q.model, Q.n)], checkpoint=[ckmap.get((m, int(n), int(sd)), '') for (m, n, sd) in zip(Q.model, Q.n, Q.seed)])
    P = pd.concat([P, Q[['dataset', 'backbone', 'model', 'n', 'B', 'seed', 'params', 'metric', 'fid_plus', 'fid_minus', 'fid', 'is_main_n', 'checkpoint']]], ignore_index=True)

def tensors(obj, pre=''):
    if torch.is_tensor(obj):
        yield (pre, obj)
    elif isinstance(obj, dict):
        for (k, v) in obj.items():
            if str(k).startswith('optim'):
                continue
            yield from tensors(v, pre + str(k) + '.')
rows = []
for r in P.itertuples():
    ck = r.checkpoint if os.path.isabs(str(r.checkpoint)) else os.path.join(H, str(r.checkpoint))
    row = dict(dataset=r.dataset, backbone=r.backbone, model=r.model, n=r.n, seed=r.seed, checkpoint=ck, params_csv=int(r.params))
    if not os.path.isfile(ck):
        row.update(found=False)
        rows.append(row)
        continue
    sd = torch.load(ck, map_location='cpu', weights_only=False)
    T = [(k, t) for (k, t) in tensors(sd) if t.is_floating_point() and 'running_' not in k and ('num_batches' not in k)]
    tot = int(sum((t.numel() for (_, t) in T)))
    emb = int(sum((t.numel() for (k, t) in T if 'emb' in k.lower())))
    row.update(found=True, params_ckpt=tot, emb_ckpt=emb, params_model=tot - emb if r.dataset in ('ddi', 'molhiv') else tot)
    rows.append(row)
C = pd.DataFrame(rows)
C.to_csv(os.path.join(O, 'params_per_checkpoint.csv'), index=False)
F = C[C.found]
same = np.where(F.dataset == 'molhiv', F.params_ckpt - F.emb_ckpt, F.params_ckpt) == F.params_csv
lines = ['checkpoints in per_seed.csv: %d, found on disk: %d' % (len(C), len(F)), 'parameter count from checkpoint = count in per_seed.csv: %d / %d (molhiv: checkpoint minus atom encoder)' % (same.sum(), len(F)), 'embedding left out: ddi %s, molhiv %s (one size per dataset = same in every checkpoint)' % (sorted(set(F[F.dataset == 'ddi'].emb_ckpt)), sorted(set(F[F.dataset == 'molhiv'].emb_ckpt))), 'parameter count identical across seeds of each (dataset, backbone, model, n): %s' % bool((F.groupby(['dataset', 'backbone', 'model', 'n'], dropna=False).params_ckpt.nunique() == 1).all())]
if (~same).any():
    lines.append('MISMATCHES (first 10):\n' + F[~same].head(10).to_string(index=False))
open(os.path.join(O, 'check.txt'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
M = P.merge(F[['dataset', 'backbone', 'model', 'n', 'seed', 'params_model']], on=['dataset', 'backbone', 'model', 'n', 'seed'], how='left')
G = M.groupby(['dataset', 'backbone', 'model', 'n'], dropna=False).agg(params_K=('params_model', lambda s: s.iloc[0] / 1000.0), seeds=('seed', 'nunique'), metric_mean=('metric', 'mean'), metric_sd=('metric', lambda s: s.std(ddof=1))).reset_index()
G.to_csv(os.path.join(O, 'params_by_n.csv'), index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
X = np.log2(NGRID)
DS = [d for d in ['flickr', 'arxiv', 'collab', 'ddi'] if d in set(M.dataset)]
DSM = 'molhiv' in set(M.dataset)
DSN = {'flickr': 'Flickr', 'arxiv': 'ogbn-arxiv', 'collab': 'ogbl-collab', 'ddi': 'ogbl-ddi', 'molhiv': 'ogbg-molhiv'}
MET = {'flickr': 'Test accuracy', 'arxiv': 'Test accuracy', 'collab': 'Hits@50', 'ddi': 'Hits@20', 'molhiv': 'Test ROC-AUC'}
BBS = ['GCN', 'GAT', 'SAGE']
BBL = {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}
(CP, CM) = ('#2c7a3f', '#d62728')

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
        ax.axhline(rf.params_model.dropna().iloc[0] / 1000.0, color=CP, ls='--', lw=1.2)
        ax2.axhline(rf.metric.mean(), color=CM, ls='--', lw=1.2)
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
    h = [Line2D([], [], color='k', ls='-', label='PHC-BCos'), Line2D([], [], color='k', ls='--', label='B-cos (main model)'), Line2D([], [], color='0.6', ls=':', label='selected n'), Line2D([], [], color=CP, marker='o', label='parameters'), Line2D([], [], color=CM, marker='s', label='test metric')]
    fig.legend(handles=h, loc='lower center', ncol=ncol, frameon=False, fontsize=fs)
for ds in DS:
    (fig, axs) = plt.subplots(1, 3, figsize=(13.8, 3.9))
    for (k, bb) in enumerate(BBS):
        panel(axs[k], ds, bb)
    legend(fig)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(O, 'plots', 'nsweep_params_%s.%s' % (ds, ext)), dpi=300)
    plt.close(fig)
(fig, axs) = plt.subplots(len(DS), 3, figsize=(13.8, 3.6 * len(DS) + 0.5), squeeze=False)
for (i, ds) in enumerate(DS):
    for (k, bb) in enumerate(BBS):
        panel(axs[i, k], ds, bb)
legend(fig)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(O, 'plots', 'nsweep_params_all.%s' % ext), dpi=300)
print('plots written for', DS, '->', os.path.join(O, 'plots'))
if DSM:
    (fig, ax) = plt.subplots(figsize=(4.8, 4.0))
    panel(ax, 'molhiv', 'GCN')
    legend(fig, ncol=3, fs=8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(O, 'plots', 'nsweep_params_molhiv.%s' % ext), dpi=300)
    plt.close(fig)
    print('plot written for molhiv (CPU run)')
REF = {('arxiv', 'GCN'): (44.8, 0.696, 0.693, 0.303, 0.384), ('arxiv', 'GAT'): (25.9, 0.687, 0.692, 0.511, 0.441), ('arxiv', 'SAGE'): (154.7, 0.695, 0.704, 0.56, 0.539), ('flickr', 'GCN'): (35.8, 0.514, 0.509, 0.24, 0.235), ('flickr', 'GAT'): (35.1, 0.516, 0.517, 0.373, 0.367), ('flickr', 'SAGE'): (54.3, 0.518, 0.518, 0.614, 0.411), ('collab', 'GCN'): (26.6, 0.36, 0.05, 0.411, 0.378), ('collab', 'GAT'): (16.6, 0.33, 0.227, 0.377, 0.387), ('collab', 'SAGE'): (43.0, 0.416, 0.335, 0.339, 0.891), ('ddi', 'GCN'): (30.7, 0.342, 0.075, 0.684, 0.98), ('ddi', 'GAT'): (30.7, 0.349, 0.202, 0.992, 0.984), ('ddi', 'SAGE'): (38.9, 0.405, 0.172, 0.926, 0.985)}
REF_MOL = (0.495, 0.529)
REF_MOL_P = (25313, 49861)
(out, bad) = ([], 0)
for ((ds, bb), (pk, mp, mb, fp, fb)) in REF.items():
    q = M[(M.dataset == ds) & (M.backbone == bb)]
    if not len(q):
        out.append('%-7s %-5s not in the results yet' % (ds, bb))
        continue
    a = q[(q.model == 'PHC-BCOS') & q.is_main_n]
    b = q[q.model == 'BCOS']
    got = tuple((float(v) for v in (round(a.params_model.iloc[0] / 1000.0, 1), round(a.metric.mean(), 3), round(b.metric.mean(), 3), round(a.fid.mean(), 3), round(b.fid.mean(), 3))))
    ok = all((abs(x - y) < 1e-09 for (x, y) in zip(got, (pk, mp, mb, fp, fb))))
    bad += not ok
    out.append('%-7s %-5s %s  run %s  Table I %s' % (ds, bb, 'OK      ' if ok else 'MISMATCH', got, (pk, mp, mb, fp, fb)))
if DSM:
    q = M[M.dataset == 'molhiv']
    got = (float(round(q[(q.model == 'PHC-BCOS') & q.is_main_n].fid.mean(), 3)), float(round(q[q.model == 'BCOS'].fid.mean(), 3)))
    ok = got == REF_MOL
    bad += not ok
    out.append('molhiv  GCN   %s  run Fid %s  Table III %s' % ('OK      ' if ok else 'MISMATCH', got, REF_MOL))
    gp = (int(q[(q.model == 'PHC-BCOS') & q.is_main_n].params_model.iloc[0]), int(q[q.model == 'BCOS'].params_model.iloc[0]))
    ok = gp == REF_MOL_P
    bad += not ok
    out.append('molhiv  GCN   %s  run params %s  main-table models %s' % ('OK      ' if ok else 'MISMATCH', gp, REF_MOL_P))
out.append('mismatches: %d' % bad)
open(os.path.join(O, 'paper_check.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
