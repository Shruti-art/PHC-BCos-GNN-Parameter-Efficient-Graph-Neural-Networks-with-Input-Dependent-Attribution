# Helper code for summary_plots_n.py.

import glob, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
W = os.environ.get('NSP_ROOT', os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/n_sweep_plot'))
RE = os.path.dirname(W)
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
DS = ['flickr', 'arxiv', 'collab', 'ddi']
DSN = {'flickr': 'Flickr', 'arxiv': 'ogbn-arxiv', 'collab': 'ogbl-collab', 'ddi': 'ogbl-ddi'}
MET = {'flickr': 'Test accuracy', 'arxiv': 'Test accuracy', 'collab': 'Hits@50', 'ddi': 'Hits@20'}
BBS = ['GCN', 'GAT', 'SAGE']
BBL = {'GCN': 'GCN', 'GAT': 'GAT', 'SAGE': 'GraphSAGE'}
ML = {'BCOS': 'B-cos', 'PHC-BCOS': 'PHC-BCos'}
INV = pd.read_csv(os.path.join(W, 'inventory_n.csv'))
(rows, items) = ([], [])
for ds in DS:
    for f in glob.glob(os.path.join(W, 'fid', ds, '*', '*', 'frozen_%s_*_s*.csv' % ds)):
        if f.endswith('_items.csv') or '_smoke' in f:
            continue
        r = pd.read_csv(f).iloc[0]
        tag = os.path.basename(os.path.dirname(f))
        m = 'PHC-BCOS' if str(r.variant).startswith('PHC-BCOS') else 'BCOS'
        if ds in ('flickr', 'arxiv'):
            (met, mst, gate, nit) = (float(r.test_acc), float(r.test_acc_ckpt), bool(r.acc_match), int(r.nodes))
        else:
            k = 'hits50' if ds == 'collab' else 'hits20'
            (met, mst, gate, nit) = (float(r['test_%s_recomputed' % k]), float(r['test_%s_stored' % k]), bool(r.gate_ok), int(r.pairs))
        rows.append(dict(dataset=ds, backbone=r.backbone, model=m, n=np.nan if tag == 'ref' else int(tag[1:]), B=float(r.B), seed=int(r.seed), params=int(r.params), metric=met, metric_stored=mst, gate_ok=gate, fid_plus=float(r.fid_plus_edge), fid_minus=float(r.fid_minus_edge), random_fid_plus=float(r.fid_plus_edge_rand), compl_max=float(r.compl_frozen_max), check_ok=bool(r.check_ok), items=nit, code_md5=r.code_md5, checkpoint=r.checkpoint, file=os.path.relpath(f, W)))
        it = f.replace('.csv', '_items.csv')
        if os.path.isfile(it):
            items.append(pd.read_csv(it).assign(dataset=ds, model=m, n=np.nan if tag == 'ref' else int(tag[1:])))
P = pd.DataFrame(rows)
if len(P):
    P['fid'] = 2 * P.fid_plus * (1 - P.fid_minus) / (P.fid_plus + 1 - P.fid_minus)
    mn = INV.drop_duplicates(['key', 'backbone', 'model']).set_index(['key', 'backbone', 'model']).main_n
    P['is_main_n'] = [bool(m == 'BCOS' or n == mn[d, b, m]) for (d, b, m, n) in zip(P.dataset, P.backbone, P.model, P.n)]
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

# Paired t-test over seeds.
def ptest(a, b):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    p = float(ttest_rel(j.b, j.a).pvalue) if len(j) > 1 and (not np.allclose(j.a, j.b)) else np.nan
    return (j, p)
md = ['# n_sweep_plot — test metric, Fid+ and Fid vs the PHM factor n', '', 'Flickr, ogbn-arxiv (100 test nodes) and ogbl-collab, ogbl-ddi (50 positive test links); GCN, GAT, GraphSAGE.', 'PHC-BCos at its main-table B; only n changes (n in %s; widths padded to a multiple of n by the training code).' % NGRID, 'B-cos = main-table model (reference).  Ours = exact (frozen) read-out.  Fid = 2·Fid+·(1−Fid−)/(Fid+ + 1−Fid−).', 'mean ± s.d. over seeds (ddof = 1); paired t-tests over common seeds, sig = p < 0.05.', '']
TT = []
if len(P):
    for ds in DS:
        for bb in BBS:
            q = P[(P.dataset == ds) & (P.backbone == bb)]
            if not len(q):
                continue
            T = []
            ref = q[q.model == 'BCOS'].set_index('seed')
            if len(ref):
                T.append({'model': 'B-cos (ref)', 'n': '-', 'B': ref.B.iloc[0], 'params': int(ref.params.iloc[0]), 'seeds': len(ref), MET[ds]: ms(ref.metric), 'Fid+': ms(ref.fid_plus), 'Fid−': ms(ref.fid_minus), 'Fid': ms(ref.fid), 'random Fid+': ms(ref.random_fid_plus)})
            ph = q[q.model == 'PHC-BCOS']
            main = ph[ph.is_main_n].set_index('seed')
            for n in NGRID:
                z = ph[ph.n == n]
                if not len(z):
                    continue
                T.append({'model': 'PHC-BCos' + (' (main n)' if z.is_main_n.iloc[0] else ''), 'n': n, 'B': z.B.iloc[0], 'params': int(z.params.iloc[0]), 'seeds': z.seed.nunique(), MET[ds]: ms(z.metric), 'Fid+': ms(z.fid_plus), 'Fid−': ms(z.fid_minus), 'Fid': ms(z.fid), 'random Fid+': ms(z.random_fid_plus)})
                zx = z.set_index('seed')
                for (c, lab) in (('metric', MET[ds]), ('fid_plus', 'Fid+'), ('fid', 'Fid')):
                    if len(main) and (not z.is_main_n.iloc[0]):
                        (j, p) = ptest(main[c], zx[c])
                        TT.append(dict(dataset=ds, backbone=bb, compare='main n=%d vs n=%d' % (int(main.n.iloc[0]), n), metric=lab, mean_a=j.a.mean(), mean_b=j.b.mean(), p=p, sig=bool(p < 0.05) if p == p else False, seeds=len(j)))
                    if len(ref):
                        (j, p) = ptest(ref[c], zx[c])
                        TT.append(dict(dataset=ds, backbone=bb, compare='B-cos vs PHC-BCos n=%d' % n, metric=lab, mean_a=j.a.mean(), mean_b=j.b.mean(), p=p, sig=bool(p < 0.05) if p == p else False, seeds=len(j)))
            md += ['## %s, %s' % (DSN[ds], BBL[bb]), '', mdt(pd.DataFrame(T)), '']
TT = pd.DataFrame(TT)
TT.to_csv(os.path.join(W, 'ttests.csv'), index=False)
if len(TT):
    md += ['## Paired t-tests (full table: ttests.csv; mean_a = first model, mean_b = second)', '', mdt(TT.assign(mean_a=TT.mean_a.map('%.4g'.__mod__), mean_b=TT.mean_b.map('%.4g'.__mod__), p=TT.p.map('%.3g'.__mod__))), '']
C = []
exp = INV.groupby('key').size()
exl = os.path.join(W, 'logs', 'excluded.txt')
excl = [l.split()[:4] for l in open(exl)] if os.path.isfile(exl) else []
if len(P):
    for (ds, q) in P.groupby('dataset'):
        C.append(dict(check='%s gate ok (recomputed test metric = stored)' % DSN[ds], value='%d / %d' % (int(q.gate_ok.sum()), len(q)), ok=bool(q.gate_ok.all())))
        C.append(dict(check='%s exact read-out < 1e-5 (max)' % DSN[ds], value='%.2e' % q.compl_max.max(), ok=bool(q.compl_max.max() < 1e-05)))
        ex_ = exp[ds] - sum((1 for e in excl if e[0] == ds)) * INV[INV.key == ds].seed.nunique()
        C.append(dict(check='%s Fid points done (of %d)' % (DSN[ds], ex_), value=str(len(q)), ok=len(q) == ex_))
        C.append(dict(check='%s Fid code md5' % DSN[ds], value=', '.join(sorted(set(q.code_md5.astype(str)))), ok=bool(q.code_md5.notna().all())))
    old = []
    for f in (os.path.join(RE, 'b_sweep_plot', 'per_seed.csv'), os.path.join(RE, 'b_sweep_plot2', 'per_seed.csv')):
        if os.path.isfile(f):
            old.append(pd.read_csv(f))
    if old:
        O = pd.concat(old, ignore_index=True)
        mq = P[P.is_main_n].merge(O, on=['dataset', 'backbone', 'model', 'B', 'seed'], suffixes=('', '_b'))
        if len(mq):
            dmax = float(np.nanmax(np.abs(np.r_[mq.fid_plus - mq.fid_plus_b, mq.fid_minus - mq.fid_minus_b, mq.metric - mq.metric_b])))
            C.append(dict(check='main-table points = B-sweep values (max |diff| of Fid+, Fid−, metric)', value='%.2e over %d points' % (dmax, len(mq)), ok=dmax < 1e-06))
    sw = INV[INV.sweep_test.notna() & ~INV.is_main][['key', 'backbone', 'model', 'n', 'seed', 'sweep_test']].rename(columns={'key': 'dataset'})
    sq = P.merge(sw, on=['dataset', 'backbone', 'model', 'n', 'seed'])
    if len(sq):
        d = (sq.metric - sq.sweep_test).abs()
        C.append(dict(check='retrained vs selection-sweep test metric (same n, B, seed)', value='max |diff| %.4f, mean %.4f over %d points' % (d.max(), d.mean(), len(sq)), ok=True))
C.append(dict(check='excluded (dataset, backbone, model, n) after smoke', value='; '.join((' '.join(e) for e in excl)) or 'none', ok=not excl))
tr = [pd.read_csv(f) for f in glob.glob(os.path.join(W, 'train', '*', '*', '*', 'rows', '*.csv'))]
if tr:
    TR = pd.concat(tr, ignore_index=True)
    TR.to_csv(os.path.join(W, 'train_rows_all.csv'), index=False)
    C.append(dict(check='new training runs (train_point code md5)', value='%d (%s)' % (len(TR), ', '.join(sorted(set(TR.code_md5.astype(str))))), ok=True))
(mb, ma) = (os.path.join(W, 'logs', 'manifest_before.md5'), os.path.join(W, 'logs', 'manifest_after.md5'))
if os.path.isfile(mb) and os.path.isfile(ma):
    rb = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(mb)))
    ra = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(ma)))
    ch = [k for k in rb if k in ra and rb[k] != ra[k]]
    mi = [k for k in rb if k not in ra]
    line = '%d files, %d changed, %d missing' % (len(rb), len(ch), len(mi))
    open(os.path.join(W, 'logs', 'manifest_check.txt'), 'w').write(line + '\n' + ''.join(('changed %s\n' % k for k in ch)) + ''.join(('missing %s\n' % k for k in mi)))
    C.append(dict(check='existing results untouched (experiments outside n_sweep_plot)', value=line, ok=not ch and (not mi)))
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
    X = np.log2(NGRID)

    def panel(ax, ds, bb, key, params=False):
        q = P[(P.dataset == ds) & (P.backbone == bb)] if len(P) else P
        ax2 = ax.twinx()
        ph = q[q.model == 'PHC-BCOS'] if len(q) else q
        if len(ph):
            g = ph.groupby('n')
            for (a_, col, c_, mk) in ((ax, key, CF, 'o'), (ax2, 'metric', CM, 's')):
                s = g[col].agg(['mean', 'std']).reindex(NGRID)
                ok = s['mean'].notna().values
                a_.plot(X[ok], s['mean'].values[ok], ls='-', color=c_, marker=mk, ms=4, lw=1.5)
                a_.fill_between(X[ok], (s['mean'] - s['std'].fillna(0)).values[ok], (s['mean'] + s['std'].fillna(0)).values[ok], color=c_, alpha=0.12, lw=0)
            mn = ph[ph.is_main_n].n
            if len(mn):
                ax.axvline(np.log2(mn.iloc[0]), color='0.6', ls=':', lw=1)
        rf = q[q.model == 'BCOS'] if len(q) else q
        if len(rf):
            ax.axhline(rf[key].mean(), color=CF, ls='--', lw=1.2)
            ax2.axhline(rf.metric.mean(), color=CM, ls='--', lw=1.2)
        ax.set_xticks(X)
        lab = [str(n) for n in NGRID]
        if params and len(ph):
            pk = ph.groupby('n').params.first()
            lab = ['%d\n%.0fK' % (n, pk[n] / 1000.0) if n in pk.index else str(n) for n in NGRID]
        ax.set_xticklabels(lab, fontsize=7)
        ax.set_xlabel('n (parameters)' if params else 'n', fontsize=9)
        ax.set_ylabel('Fid+' if key == 'fid_plus' else 'Fid', color=CF)
        ax2.set_ylabel(MET[ds], color=CM)
        ax.tick_params(axis='y', colors=CF)
        ax2.tick_params(axis='y', colors=CM)
        ax.set_title('%s, %s' % (DSN[ds], BBL[bb]), fontsize=10)

    def legend(fig, key):
        h = [Line2D([], [], color='k', ls='-', label='PHC-BCos'), Line2D([], [], color='k', ls='--', label='B-cos (main model)'), Line2D([], [], color='0.6', ls=':', label='selected n'), Line2D([], [], color=CF, marker='o', label='Fid+' if key == 'fid_plus' else 'Fid'), Line2D([], [], color=CM, marker='s', label='test metric')]
        fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=9)
    for (key, tag) in (('fid_plus', 'fidplus'), ('fid', 'fid')):
        for ds in DS:
            (fig, axs) = plt.subplots(1, 3, figsize=(13.8, 3.9), squeeze=False)
            for (k, bb) in enumerate(BBS):
                panel(axs[0, k], ds, bb, key)
            legend(fig, key)
            fig.tight_layout(rect=(0, 0.08, 1, 1))
            for ext in ('pdf', 'png'):
                fig.savefig(os.path.join(W, 'plots', 'nsweep_%s_%s.%s' % (tag, ds, ext)), dpi=300)
            plt.close(fig)
        (fig, axs) = plt.subplots(1, 4, figsize=(18.4, 3.9), squeeze=False)
        for (k, ds) in enumerate(DS):
            panel(axs[0, k], ds, 'GCN', key)
        legend(fig, key)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(W, 'plots', 'nsweep_%s_summary_GCN.%s' % (tag, ext)), dpi=300)
        plt.close(fig)
        (fig, axs) = plt.subplots(4, 3, figsize=(13.8, 14.5), squeeze=False)
        for (i, ds) in enumerate(DS):
            for (k, bb) in enumerate(BBS):
                panel(axs[i, k], ds, bb, key)
        legend(fig, key)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(W, 'plots', 'nsweep_%s_all.%s' % (tag, ext)), dpi=300)
        plt.close(fig)
    md += ['## Plots', '', 'plots/nsweep_{fidplus,fid}_{flickr,arxiv,collab,ddi}.{pdf,png}, nsweep_{fidplus,fid}_summary_GCN, nsweep_{fidplus,fid}_all', '']
except Exception as ex:
    md += ['## Plots', '', 'plotting failed: %s' % ex, '']
open(os.path.join(W, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('summary written:', len(P), 'points')
