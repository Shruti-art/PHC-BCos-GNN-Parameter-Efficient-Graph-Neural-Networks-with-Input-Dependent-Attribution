# Fig. 3: Fid and test ROC-AUC against B on ogbg-molhiv (mean +- s.d., paired t-tests).

import glob, os, sys
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
W = os.environ.get('BSP_ROOT', os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/b_sweep_plot'))
GRID = [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
DSN = {'molhiv': 'ogbg-molhiv', 'flickr': 'Flickr', 'collab': 'ogbl-collab'}
MET = {'molhiv': 'Test ROC-AUC', 'flickr': 'Test accuracy', 'collab': 'Hits@50'}
BBS = {'molhiv': ['GCN'], 'flickr': ['GCN', 'GAT', 'SAGE'], 'collab': ['GCN', 'GAT', 'SAGE']}
ML = {'BCOS': 'B-cos', 'PHC-BCOS': 'PHC-BCos'}
(rows, items) = ([], [])
for f in glob.glob(os.path.join(W, 'fid', 'flickr', '*', 'B*', 'frozen_flickr_*_s*.csv')):
    if f.endswith('_items.csv') or '_smoke' in f:
        continue
    r = pd.read_csv(f).iloc[0]
    m = 'PHC-BCOS' if r.variant.startswith('PHC-BCOS') else 'BCOS'
    rows.append(dict(dataset='flickr', backbone=r.backbone, model=m, B=float(r.B), seed=int(r.seed), metric=float(r.test_acc), metric_stored=float(r.test_acc_ckpt), gate_ok=bool(r.acc_match), fid_plus=float(r.fid_plus_edge), fid_minus=float(r.fid_minus_edge), random_fid_plus=float(r.fid_plus_edge_rand), compl_max=float(r.compl_frozen_max), check_ok=bool(r.check_ok), items=int(r.nodes), code_md5=r.code_md5, file=os.path.relpath(f, W)))
    it = f.replace('.csv', '_items.csv')
    if os.path.isfile(it):
        items.append(pd.read_csv(it).assign(dataset='flickr', model=m))
for f in glob.glob(os.path.join(W, 'fid', 'collab', '*', 'B*', 'frozen_collab_*_s*.csv')):
    if f.endswith('_items.csv') or '_smoke' in f:
        continue
    r = pd.read_csv(f).iloc[0]
    m = 'PHC-BCOS' if r.variant.startswith('PHC-BCOS') else 'BCOS'
    rows.append(dict(dataset='collab', backbone=r.backbone, model=m, B=float(r.B), seed=int(r.seed), metric=float(r.test_hits50_recomputed), metric_stored=float(r.test_hits50_stored), gate_ok=bool(r.gate_ok), fid_plus=float(r.fid_plus_edge), fid_minus=float(r.fid_minus_edge), random_fid_plus=float(r.fid_plus_edge_rand), compl_max=float(r.compl_frozen_max), check_ok=bool(r.check_ok), items=int(r.pairs), code_md5=r.code_md5, file=os.path.relpath(f, W)))
    it = f.replace('.csv', '_items.csv')
    if os.path.isfile(it):
        items.append(pd.read_csv(it).assign(dataset='collab', model=m))
for f in glob.glob(os.path.join(W, 'fid', 'molhiv', 'GCN', 'B*', 'job_molhiv_seed*_B*.csv')):
    if '_smoke' in f:
        continue
    d = pd.read_csv(f)
    fz = d[d.method == 'ours_frozen']
    rd = d[d.method == 'random']
    if not len(fz):
        continue
    r = fz.iloc[0]
    rows.append(dict(dataset='molhiv', backbone='GCN', model=r.model, B=float(r.B), seed=int(r.seed), metric=float(r.auc), metric_stored=np.nan, gate_ok=bool(r.gate_ok), fid_plus=float(r.fid_plus), fid_minus=float(r.fid_minus), random_fid_plus=float(rd.fid_plus.iloc[0]) if len(rd) else np.nan, compl_max=float(r.compl_frozen_abs_max), check_ok=bool(r.check_ok), items=int(r['items']), code_md5=r.code_md5, file=os.path.relpath(f, W)))
try:
    import torch
    sys.path.insert(0, os.environ['PHC_ROOT'])
    import phc_eval.metrics as MT
    for f in glob.glob(os.path.join(W, 'fid', 'molhiv', 'GCN', 'B*', 'per_seed', 'molhiv', '*', 'seed*_B*.pt')):
        dd = torch.load(f, weights_only=False)
        me = dd['meta']
        Bv = float(os.path.basename(f).split('_B')[1][:-3].replace('p', '.'))
        for (e, R) in dd['items'].items():
            for (i, r) in R.items():
                ag = MT.aggregate_curves([{'sparsity': list(me['sparsity']), 'fid_plus': r['plus'], 'fid_minus': r['minus'], 'fid_delta': [u - v for (u, v) in zip(r['plus'], r['minus'])]}])
                x = dict(dataset='molhiv', backbone='GCN', model=me['model'], B=Bv, seed=me['seed'], method=e, item=i, ms=r['ms'], fid_plus=MT.fid_auc(ag, 'fid_plus', lo=0.2), fid_minus=MT.fid_auc(ag, 'fid_minus', lo=0.2))
                x.update({k: r[k] for k in ('cfz_abs', 'cfz_rel', 'cfz_replay') if k in r})
                items.append(pd.DataFrame([x]))
except Exception as ex:
    print('molhiv per-item export failed:', ex)
P = pd.DataFrame(rows)
if len(P):
    P['fid'] = 2 * P.fid_plus * (1 - P.fid_minus) / (P.fid_plus + 1 - P.fid_minus)
P.to_csv(os.path.join(W, 'per_seed.csv'), index=False)
if items:
    IT = pd.concat(items, ignore_index=True)
    for (ds, q) in IT.groupby('dataset'):
        q.to_csv(os.path.join(W, 'per_item_%s.csv' % ds), index=False)

def ms(x, f='%.4f'):
    x = pd.Series(x, dtype=float).dropna()
    return '' if not len(x) else (f + ' ± ' + f) % (x.mean(), x.std(ddof=1)) if len(x) > 1 else f % x.mean()

def mdt(df):
    c = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(map(str, c)) + ' |', '|' + '---|' * len(c)] + ['| ' + ' | '.join((str(v) for v in r)) + ' |' for r in df.itertuples(index=False)])
md = ['# b_sweep_plot — Fid+ / Fid and test metric vs the B-cos exponent B', '', 'molhiv GCN (Fid on CPU, 200 test molecules), Flickr GCN/GAT/SAGE (GPU, 100 test nodes), ogbl-collab GCN/GAT/SAGE (GPU, 50', 'positive test links).  Models B-cos and PHC-BCos at their main-table n; only B changes.  Ours = exact (frozen) read-out.', 'Fid = 2·Fid+·(1−Fid−)/(Fid+ + 1−Fid−).  mean ± s.d. over seeds (ddof = 1); paired t-test B = 1 vs each B (p < 0.05).', '']
TT = []
if len(P):
    for ds in DSN:
        for bb in BBS[ds]:
            q = P[(P.dataset == ds) & (P.backbone == bb)]
            if not len(q):
                continue
            T = []
            for m in ML:
                for B in GRID:
                    z = q[(q.model == m) & np.isclose(q.B, B)]
                    T.append({'model': ML[m], 'B': B, 'seeds': z.seed.nunique(), MET[ds]: ms(z.metric), 'Fid+': ms(z.fid_plus), 'Fid−': ms(z.fid_minus), 'Fid': ms(z.fid), 'random Fid+': ms(z.random_fid_plus)})
                b1 = q[(q.model == m) & np.isclose(q.B, 1.0)].set_index('seed')
                for B in GRID[1:]:
                    bx = q[(q.model == m) & np.isclose(q.B, B)].set_index('seed')
                    for (c, lab) in (('metric', MET[ds]), ('fid_plus', 'Fid+'), ('fid', 'Fid')):
                        j = pd.concat([b1[c], bx[c]], axis=1, keys=['b1', 'bx']).dropna() if len(b1) and len(bx) else pd.DataFrame()
                        p = float(ttest_rel(j.bx, j.b1).pvalue) if len(j) > 1 and (not np.allclose(j.bx, j.b1)) else np.nan
                        TT.append(dict(dataset=ds, backbone=bb, model=ML[m], B=B, metric=lab, mean_B1=j.b1.mean() if len(j) else np.nan, mean_B=j.bx.mean() if len(j) else np.nan, p=p, sig=bool(p < 0.05) if p == p else False, seeds=len(j)))
            md += ['## %s, %s' % (DSN[ds], bb), '', mdt(pd.DataFrame(T)), '']
TT = pd.DataFrame(TT)
TT.to_csv(os.path.join(W, 'ttests.csv'), index=False)
if len(TT):
    md += ['## Paired t-tests, B = 1 vs each other B (sig = p < 0.05; full table: ttests.csv)', '', mdt(TT.assign(mean_B1=TT.mean_B1.map('%.4g'.__mod__), mean_B=TT.mean_B.map('%.4g'.__mod__), p=TT.p.map('%.3g'.__mod__))), '']
C = []
if len(P):
    for (ds, q) in P.groupby('dataset'):
        C.append(dict(check='%s gate ok (recomputed test metric = stored)' % DSN[ds], value='%d / %d' % (int(q.gate_ok.sum()), len(q)), ok=bool(q.gate_ok.all())))
        C.append(dict(check='%s exact read-out < 1e-5 (max)' % DSN[ds], value='%.2e' % q.compl_max.max(), ok=bool(q.compl_max.max() < 1e-05)))
        C.append(dict(check='%s Fid points done (of %d)' % (DSN[ds], 140 if ds == 'molhiv' else 420), value=str(len(q)), ok=len(q) == (140 if ds == 'molhiv' else 420)))
        C.append(dict(check='%s code md5 in Fid rows' % DSN[ds], value=', '.join(sorted(set(q.code_md5.astype(str)))), ok=bool(q.code_md5.notna().all())))
tr = [pd.read_csv(f) for f in glob.glob(os.path.join(W, 'train', '*', '*', 'rows', '*.csv'))]
if tr:
    TR = pd.concat(tr, ignore_index=True)
    TR.to_csv(os.path.join(W, 'train_rows_all.csv'), index=False)
    C.append(dict(check='new training runs (code md5)', value='%d (%s)' % (len(TR), ', '.join(sorted(set(TR.code_md5.astype(str))))), ok=True))
(mb, ma) = (os.path.join(W, 'logs', 'manifest_before.md5'), os.path.join(W, 'logs', 'manifest_after.md5'))
if os.path.isfile(mb) and os.path.isfile(ma):
    rb = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(mb)))
    ra = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(ma)))
    ch = [k for k in rb if k in ra and rb[k] != ra[k]]
    mi = [k for k in rb if k not in ra]
    line = 'manifest (experiments *.csv *.tex *.pt *.json outside b_sweep_plot/): %d files, %d changed, %d missing' % (len(rb), len(ch), len(mi))
    open(os.path.join(W, 'logs', 'manifest_check.txt'), 'w').write(line + '\n' + ''.join(('changed %s\n' % k for k in ch)) + ''.join(('missing %s\n' % k for k in mi)))
    C.append(dict(check='existing results untouched', value=line.split(': ')[1], ok=not ch and (not mi)))
C = pd.DataFrame(C)
C.to_csv(os.path.join(W, 'checks.csv'), index=False)
md += ['## Checks', '', mdt(C) if len(C) else '(no results)', '']
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    os.makedirs(os.path.join(W, 'plots'), exist_ok=True)
    (CF, CM) = ('#1f77b4', '#d62728')

    def panel(ax, ds, bb, key):
        q = P[(P.dataset == ds) & (P.backbone == bb)] if len(P) else P
        ax2 = ax.twinx()
        for (m, ls) in (('PHC-BCOS', '-'), ('BCOS', '--')):
            g = q[q.model == m].groupby('B') if len(q) else None
            if g is None or not len(q[q.model == m]):
                continue
            for (a_, col, c_, mk) in ((ax, key, CF, 'o'), (ax2, 'metric', CM, 's')):
                s = g[col].agg(['mean', 'std']).reindex(GRID)
                a_.plot(GRID, s['mean'], ls=ls, color=c_, marker=mk, ms=4, lw=1.5)
                a_.fill_between(GRID, s['mean'] - s['std'].fillna(0), s['mean'] + s['std'].fillna(0), color=c_, alpha=0.12, lw=0)
        ax.set_xticks(GRID)
        ax.set_xticklabels(['1', '1.25', '1.5', '1.75', '2', '2.5', '3'])
        ax.set_xlabel('B')
        ax.set_ylabel('Fid+' if key == 'fid_plus' else 'Fid', color=CF)
        ax2.set_ylabel(MET[ds].replace('Test ROC-AUC', 'Test ROC-AUC'), color=CM)
        ax.tick_params(axis='y', colors=CF)
        ax2.tick_params(axis='y', colors=CM)
        ax.set_title('%s, %s' % (DSN[ds], bb), fontsize=10)

    def legend(fig, key):
        h = [Line2D([], [], color='k', ls='-', label='PHC-BCos'), Line2D([], [], color='k', ls='--', label='B-cos'), Line2D([], [], color=CF, marker='o', label='Fid+' if key == 'fid_plus' else 'Fid'), Line2D([], [], color=CM, marker='s', label='test metric')]
        fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=9)
    for (key, tag) in (('fid_plus', 'fidplus'), ('fid', 'fid')):
        for ds in DSN:
            nb = len(BBS[ds])
            (fig, axs) = plt.subplots(1, nb, figsize=(4.6 * nb, 3.6), squeeze=False)
            for (k, bb) in enumerate(BBS[ds]):
                panel(axs[0, k], ds, bb, key)
            legend(fig, key)
            fig.tight_layout(rect=(0, 0.08, 1, 1))
            for ext in ('pdf', 'png'):
                fig.savefig(os.path.join(W, 'plots', 'bsweep_%s_%s.%s' % (tag, ds, ext)), dpi=300)
            plt.close(fig)
        (fig, axs) = plt.subplots(1, 3, figsize=(13.8, 3.6), squeeze=False)
        for (k, ds) in enumerate(DSN):
            panel(axs[0, k], ds, 'GCN', key)
        legend(fig, key)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(W, 'plots', 'bsweep_%s_summary_GCN.%s' % (tag, ext)), dpi=300)
        plt.close(fig)
    md += ['## Plots', '', 'plots/bsweep_{fidplus,fid}_{molhiv,flickr,collab}.{pdf,png} and plots/bsweep_{fidplus,fid}_summary_GCN.{pdf,png}', '']
except Exception as ex:
    md += ['## Plots', '', 'plotting failed: %s' % ex, '']
open(os.path.join(W, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('summary written:', len(P), 'points')
