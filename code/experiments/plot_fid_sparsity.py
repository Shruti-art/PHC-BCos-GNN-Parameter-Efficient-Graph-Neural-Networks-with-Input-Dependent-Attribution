# Fig. S3: Fid+, Fid- and Fid against sparsity on Flickr with a random ranking.

import glob
import os
import re
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
NS = os.path.join(RE, 'n_sweep_plot')
OUT = os.path.join(os.path.join(os.environ.get('PHC_ROOT', '.'), 'outputs'), 'fid_sparsity_' + time.strftime('%Y%m%d_%H%M%S'))
os.makedirs(OUT)
LOG = open(os.path.join(OUT, 'report.txt'), 'w')

def p(*a):
    s = ' '.join((str(x) for x in a))
    print(s, flush=True)
    LOG.write(s + '\n')
SP = [0.0, 0.2, 0.4, 0.6, 0.8]
DS = {'flickr': 'Flickr', 'arxiv': 'ogbn-arxiv', 'collab': 'ogbl-collab', 'ddi': 'ogbl-ddi'}
BBS = ['GCN', 'GAT', 'SAGE']
BBNAME = {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}
TAB = {('flickr', 'GCN'): (0.332, 0.323, 0.235, 0.24), ('flickr', 'GAT'): (0.344, 0.303, 0.367, 0.373), ('flickr', 'SAGE'): (0.345, 0.457, 0.411, 0.614), ('arxiv', 'GCN'): (0.312, 0.254, 0.384, 0.303), ('arxiv', 'GAT'): (0.496, 0.513, 0.441, 0.511), ('arxiv', 'SAGE'): (0.512, 0.524, 0.539, 0.56), ('collab', 'GCN'): (0.478, 0.543, 0.378, 0.411), ('collab', 'GAT'): (0.72, 0.683, 0.387, 0.377), ('collab', 'SAGE'): (0.852, 0.685, 0.891, 0.339), ('ddi', 'GCN'): (0.987, 0.067, 0.98, 0.684), ('ddi', 'GAT'): (0.994, 0.989, 0.984, 0.992), ('ddi', 'SAGE'): (0.909, 0.135, 0.985, 0.926)}
VIDX = {'Baseline': 0, 'PHC': 1, 'B-cos': 2, 'PHC-BCos': 3}
STYLE = {'PHC-BCos': dict(color='#1f5fa8', ls='-', marker='o'), 'B-cos': dict(color='#c0392b', ls='--', marker='s'), 'Baseline': dict(color='#555555', ls='-.', marker='^'), 'PHC': dict(color='#2e8b57', ls=':', marker='D'), 'Random': dict(color='#9a9a9a', ls=(0, (1, 1.5)), marker='x')}
plt.rcParams.update({'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})

# Fid: harmonic mean of Fid+ and 1 - Fid-.
def fid(a, m):
    return 2 * a * (1 - m) / (a + 1 - m)

# Normalised area under a curve over sparsity 0.2-0.8.
def area(y):
    return getattr(np, 'trapezoid', getattr(np, 'trapz', None))(y[1:], SP[1:]) / 0.6

# Per-seed mean over items at each sparsity -> dict(plus=[...], minus=[...]).
def seed_curves(items, kind):
    return {k: np.array([items['%s_%s_s%.1f' % (kind, k, s)].mean() for s in SP]) for k in ('plus', 'minus')}
P = pd.read_csv(os.path.join(NS, 'per_seed.csv'))
P = P[P.is_main_n]
(rows, bad, warn) = ([], 0, [])
for r in P.itertuples():
    f = os.path.join(NS, r.file).replace('.csv', '_items.csv')
    if not os.path.isfile(f):
        warn.append('no per-item curves: ' + f)
        continue
    it = pd.read_csv(f)
    model = 'PHC-BCos' if str(r.model).upper().startswith('PHC') else 'B-cos'
    c = seed_curves(it, 'edge')
    (d1, d2) = (abs(area(c['plus']) - r.fid_plus), abs(area(c['minus']) - r.fid_minus))
    if max(d1, d2) > 1e-09:
        warn.append('area != stored Fid (%.1e) %s' % (max(d1, d2), f))
        bad += 1
    rows.append(dict(ds=r.dataset, bb=r.backbone, model=model, seed=r.seed, items=len(it), **{'plus_%.1f' % s: v for (s, v) in zip(SP, c['plus'])}, **{'minus_%.1f' % s: v for (s, v) in zip(SP, c['minus'])}))
    if model == 'PHC-BCos':
        c = seed_curves(it, 'edge_rand')
        rows.append(dict(ds=r.dataset, bb=r.backbone, model='Random', seed=r.seed, items=len(it), **{'plus_%.1f' % s: v for (s, v) in zip(SP, c['plus'])}, **{'minus_%.1f' % s: v for (s, v) in zip(SP, c['minus'])}))
pat = re.compile('frozen_(flickr|arxiv|collab|ddi)_(GCN|GAT|SAGE)_(Baseline|PHC)(?:-(?:GCN|GAT|GraphSAGE))?_B[\\dp]+_s(\\d+)_items\\.csv$')
found = {}
for f in glob.glob(os.path.join(RE, '**', 'frozen_*_items.csv'), recursive=True):
    m = pat.search(os.path.basename(f))
    if m and 'smoke' not in f:
        found.setdefault((m.group(1), m.group(2), m.group(3)), {})[int(m.group(4))] = f
p('Baseline / PHC per-item files found: %s' % ({k: len(v) for (k, v) in found.items()} or 'none'))
for ((ds, bb, v), fs) in found.items():
    for (s, f) in fs.items():
        c = seed_curves(pd.read_csv(f), 'edge')
        rows.append(dict(ds=ds, bb=bb, model=v, seed=s, items=len(pd.read_csv(f)), **{'plus_%.1f' % x: y for (x, y) in zip(SP, c['plus'])}, **{'minus_%.1f' % x: y for (x, y) in zip(SP, c['minus'])}))
R = pd.DataFrame(rows)
for s in SP:
    R['fid_%.1f' % s] = fid(R['plus_%.1f' % s], R['minus_%.1f' % s])
R['fid_plus_auc'] = [area(np.array([r['plus_%.1f' % s] for s in SP])) for (_, r) in R.iterrows()]
R['fid_minus_auc'] = [area(np.array([r['minus_%.1f' % s] for s in SP])) for (_, r) in R.iterrows()]
R['fid_auc'] = fid(R.fid_plus_auc, R.fid_minus_auc)
p('\n== Fid (area over 0.2-0.8) vs Table I')
keep = []
for ((ds, bb, m), g) in R.groupby(['ds', 'bb', 'model']):
    if m == 'Random':
        keep.append(g)
        continue
    t = TAB[ds, bb][VIDX[m]]
    v = g.fid_auc.mean()
    ok = abs(round(v, 3) - t) < 1e-09 and g.seed.nunique() == 10
    p('%-6s %-4s %-8s seeds %2d  Fid %.4f  Table I %.3f  %s' % (ds, bb, m, g.seed.nunique(), v, t, 'OK' if ok else 'DIFF'))
    if ok:
        keep.append(g)
    elif m in ('PHC-BCos', 'B-cos'):
        bad += 1
    else:
        warn.append('%s %s %s left out: does not reproduce Table I' % (ds, bb, m))
R = pd.concat(keep, ignore_index=True)
C = []
for ds in DS:
    g0 = R[R.ds == ds]
    if not len(g0):
        warn.append('no curves for ' + ds)
        continue
    bbs = [b for b in BBS if len(g0[g0.bb == b])]
    (fig, ax) = plt.subplots(3, len(bbs), figsize=(2.4 * len(bbs), 4.3), sharex=True, squeeze=False)
    for (j, bb) in enumerate(bbs):
        for m in ('Baseline', 'PHC', 'B-cos', 'PHC-BCos', 'Random'):
            g = g0[(g0.bb == bb) & (g0.model == m)]
            if not len(g):
                continue
            for (i, (pre, lab)) in enumerate((('plus', 'Fid$^{+}$'), ('minus', 'Fid$^{-}$'), ('fid', 'Fid'))):
                y = np.array([[r['%s_%.1f' % (pre, s)] for s in SP] for (_, r) in g.iterrows()])
                (mu, sd) = (y.mean(0), y.std(0, ddof=1))
                ax[i, j].plot(SP, mu, lw=1.1, ms=2.8, **STYLE[m])
                ax[i, j].fill_between(SP, mu - sd, mu + sd, color=STYLE[m]['color'], alpha=0.12, lw=0)
                if j == 0:
                    ax[i, j].set_ylabel(lab)
                for (s, a_, b_) in zip(SP, mu, sd):
                    C.append(dict(dataset=DS[ds], backbone=BBNAME[bb], model=m, measure=pre, sparsity=s, mean=a_, sd=b_, seeds=len(g)))
        ax[0, j].set_title(BBNAME[bb])
        ax[2, j].set_xlabel('Sparsity')
        for i in range(3):
            ax[i, j].axvspan(0.2, 0.8, color='0.95', zorder=0, lw=0)
            ax[i, j].grid(alpha=0.25, lw=0.4)
            ax[i, j].set_xticks(SP)
    ms = [m for m in ('Baseline', 'PHC', 'B-cos', 'PHC-BCos', 'Random') if m in set(g0.model)]
    h = [Line2D([], [], lw=1.1, ms=3, label='Random ranking (PHC-BCos)' if m == 'Random' else m, **STYLE[m]) for m in ms]
    fig.suptitle(DS[ds], fontsize=8, y=0.995)
    fig.legend(handles=h, loc='lower center', ncol=len(h), frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97), h_pad=0.4, w_pad=0.8)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, 'fid_sparsity_%s.%s' % (ds, ext)), dpi=300, bbox_inches='tight')
    plt.close(fig)
    p('wrote fid_sparsity_%s.{pdf,png}  (%s; models: %s)' % (ds, ', '.join((BBNAME[b] for b in bbs)), ', '.join(ms)))
pd.DataFrame(C).to_csv(os.path.join(OUT, 'curves.csv'), index=False)
R.to_csv(os.path.join(OUT, 'per_seed_curves.csv'), index=False)
p('\nitems per seed:', dict(R.groupby('ds')['items'].agg(lambda x: sorted(set(x)))))
p('\n%s' % ('ALL CHECKS OK' if bad == 0 else '%d check(s) FAILED' % bad))
p('warnings:' if warn else 'warnings: none')
for w in warn:
    p('  ' + w)
LOG.close()
print('\nwrote', OUT)
