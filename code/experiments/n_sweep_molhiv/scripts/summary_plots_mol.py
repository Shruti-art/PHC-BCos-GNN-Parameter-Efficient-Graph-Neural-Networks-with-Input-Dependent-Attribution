# Fig. 2 data: Fid and test ROC-AUC against n on ogbg-molhiv.

import glob, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
W = os.environ.get('NSM_ROOT', os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/n_sweep_molhiv'))
RE = os.path.dirname(W)
NGRID = [1, 2, 3, 4, 5, 6, 8, 10, 16]
INV = pd.read_csv(os.path.join(W, 'inventory_mol.csv'))
N_MAIN = int(INV[INV.model == 'PHC-BCOS'].main_n.iloc[0])
rows = []
for f in glob.glob(os.path.join(W, 'fid', '*', 'job_molhiv_seed*.csv')):
    d = pd.read_csv(f)
    fz = d[d.method == 'ours_frozen']
    rd = d[d.method == 'random']
    if not len(fz):
        continue
    r = fz.iloc[0]
    tag = os.path.basename(os.path.dirname(f))
    rows.append(dict(model=r.model, n=int(r.n), B=float(r.B), seed=int(r.seed), tag=tag, params=int(r.params), metric=float(r.auc), gate_ok=bool(r.gate_ok), fid_plus=float(r.fid_plus), fid_minus=float(r.fid_minus), random_fid_plus=float(rd.fid_plus.iloc[0]) if len(rd) else np.nan, compl_max=float(r.compl_frozen_abs_max), check_ok=bool(r.check_ok) if 'check_ok' in r else np.nan, items=int(r['items']), code_md5=r.get('code_md5', ''), file=os.path.relpath(f, W)))
P = pd.DataFrame(rows)
if len(P):
    P['fid'] = 2 * P.fid_plus * (1 - P.fid_minus) / (P.fid_plus + 1 - P.fid_minus)
P.to_csv(os.path.join(W, 'per_seed.csv'), index=False)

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
md = ['# n_sweep_molhiv — test ROC-AUC, Fid+ and Fid vs the PHM factor n (ogbg-molhiv, GCN)', '', 'PHC-BCos GCN at its main-table B; only n changes (n in %s; widths padded to a multiple of n by the training code).' % NGRID, 'B-cos GCN = main-table model (reference).  200 test molecules, CPU, Ours = exact (frozen) read-out, as the molhiv B sweep.', 'Fid = 2·Fid+·(1−Fid−)/(Fid+ + 1−Fid−).  mean ± s.d. over seeds (ddof = 1); paired t-tests, sig = p < 0.05.', '']
(T, TT) = ([], [])
if len(P):
    ref = P[P.model == 'BCOS'].set_index('seed')
    ph = P[P.model == 'PHC-BCOS']
    main = ph[ph.n == N_MAIN].set_index('seed')
    if len(ref):
        T.append({'model': 'B-cos (ref)', 'n': '-', 'B': ref.B.iloc[0], 'params': int(ref.params.iloc[0]), 'seeds': len(ref), 'Test ROC-AUC': ms(ref.metric), 'Fid+': ms(ref.fid_plus), 'Fid−': ms(ref.fid_minus), 'Fid': ms(ref.fid), 'random Fid+': ms(ref.random_fid_plus)})
    for n in NGRID:
        z = ph[ph.n == n]
        if not len(z):
            continue
        T.append({'model': 'PHC-BCos' + (' (main n)' if n == N_MAIN else ''), 'n': n, 'B': z.B.iloc[0], 'params': int(z.params.iloc[0]), 'seeds': z.seed.nunique(), 'Test ROC-AUC': ms(z.metric), 'Fid+': ms(z.fid_plus), 'Fid−': ms(z.fid_minus), 'Fid': ms(z.fid), 'random Fid+': ms(z.random_fid_plus)})
        zx = z.set_index('seed')
        for (c, lab) in (('metric', 'Test ROC-AUC'), ('fid_plus', 'Fid+'), ('fid', 'Fid')):
            for (nm_, A_) in (('main n=%d vs n=%d' % (N_MAIN, n), main if n != N_MAIN else None), ('B-cos vs PHC-BCos n=%d' % n, ref)):
                if A_ is None or not len(A_):
                    continue
                (j, p) = ptest(A_[c], zx[c])
                TT.append(dict(compare=nm_, metric=lab, mean_a=j.a.mean(), mean_b=j.b.mean(), p=p, sig=bool(p < 0.05) if p == p else False, seeds=len(j)))
md += ['## ogbg-molhiv, GCN', '', mdt(pd.DataFrame(T)) if T else '(no results)', '']
TT = pd.DataFrame(TT)
TT.to_csv(os.path.join(W, 'ttests.csv'), index=False)
if len(TT):
    md += ['## Paired t-tests (mean_a = first model, mean_b = second)', '', mdt(TT.assign(mean_a=TT.mean_a.map('%.4g'.__mod__), mean_b=TT.mean_b.map('%.4g'.__mod__), p=TT.p.map('%.3g'.__mod__))), '']
C = []
exl = os.path.join(W, 'logs', 'excluded.txt')
excl = [l.split()[3] for l in open(exl)] if os.path.isfile(exl) else []
expn = len(INV) - 10 * len(excl)
if len(P):
    C.append(dict(check='gate ok (recomputed test ROC-AUC = stored)', value='%d / %d' % (int(P.gate_ok.sum()), len(P)), ok=bool(P.gate_ok.all())))
    C.append(dict(check='exact read-out (max |completeness error|)', value='%.2e' % P.compl_max.max(), ok=bool(P.compl_max.max() < 0.0001)))
    C.append(dict(check='Fid points done (of %d)' % expn, value=str(len(P)), ok=len(P) == expn))
    f = os.path.join(RE, 'b_sweep_plot', 'per_seed.csv')
    if os.path.isfile(f):
        O = pd.read_csv(f)
        O = O[O.dataset == 'molhiv']
        mq = P[(P.model == 'BCOS') | (P.n == N_MAIN)].merge(O, on=['model', 'B', 'seed'], suffixes=('', '_b'))
        if len(mq):
            dmax = float(np.nanmax(np.abs(np.r_[mq.fid_plus - mq.fid_plus_b, mq.fid_minus - mq.fid_minus_b, mq.metric - mq.metric_b])))
            C.append(dict(check='main-table points = molhiv B-sweep values (max |diff|)', value='%.2e over %d points' % (dmax, len(mq)), ok=dmax < 1e-06))
C.append(dict(check='excluded n after smoke', value=', '.join(excl) or 'none', ok=not excl))
tr = [pd.read_csv(f) for f in glob.glob(os.path.join(W, 'train', '*', 'molhiv', 'GCN', 'rows', '*.csv'))]
if tr:
    TR = pd.concat(tr, ignore_index=True)
    TR.to_csv(os.path.join(W, 'train_rows_all.csv'), index=False)
    C.append(dict(check='new training runs (train_point code md5)', value='%d (%s)' % (len(TR), ', '.join(sorted(set(TR.code_md5.astype(str))))), ok=True))
C.append(dict(check='reused checkpoints (main table / September sweep)', value=str(INV.groupby('kind').size().to_dict()), ok=True))
(mb, ma) = (os.path.join(W, 'logs', 'manifest_before.md5'), os.path.join(W, 'logs', 'manifest_after.md5'))
if os.path.isfile(mb) and os.path.isfile(ma):
    rb = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(mb)))
    ra = dict((l.rstrip('\n').split('  ', 1)[::-1] for l in open(ma)))
    ch = [k for k in rb if k in ra and rb[k] != ra[k]]
    mi = [k for k in rb if k not in ra]
    line = '%d files, %d changed, %d missing' % (len(rb), len(ch), len(mi))
    open(os.path.join(W, 'logs', 'manifest_check.txt'), 'w').write(line + '\n' + ''.join(('changed %s\n' % k for k in ch)) + ''.join(('missing %s\n' % k for k in mi)))
    C.append(dict(check='existing results untouched', value=line, ok=not ch and (not mi)))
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

    def panel(ax, key):
        ax2 = ax.twinx()
        ph = P[P.model == 'PHC-BCOS'] if len(P) else P
        if len(ph):
            g = ph.groupby('n')
            for (a_, col, c_, mk) in ((ax, key, CF, 'o'), (ax2, 'metric', CM, 's')):
                s = g[col].agg(['mean', 'std']).reindex(NGRID)
                ok = s['mean'].notna().values
                a_.plot(X[ok], s['mean'].values[ok], ls='-', color=c_, marker=mk, ms=4, lw=1.5)
                a_.fill_between(X[ok], (s['mean'] - s['std'].fillna(0)).values[ok], (s['mean'] + s['std'].fillna(0)).values[ok], color=c_, alpha=0.12, lw=0)
            ax.axvline(np.log2(N_MAIN), color='0.6', ls=':', lw=1)
        rf = P[P.model == 'BCOS'] if len(P) else P
        if len(rf):
            ax.axhline(rf[key].mean(), color=CF, ls='--', lw=1.2)
            ax2.axhline(rf.metric.mean(), color=CM, ls='--', lw=1.2)
        ax.set_xticks(X)
        ax.set_xticklabels([str(n) for n in NGRID])
        ax.set_xlabel('n')
        ax.set_ylabel('Fid+' if key == 'fid_plus' else 'Fid', color=CF)
        ax2.set_ylabel('Test ROC-AUC', color=CM)
        ax.tick_params(axis='y', colors=CF)
        ax2.tick_params(axis='y', colors=CM)
        ax.set_title('ogbg-molhiv, GCN', fontsize=10)

    def legend(fig, keys):
        h = [Line2D([], [], color='k', ls='-', label='PHC-BCos'), Line2D([], [], color='k', ls='--', label='B-cos (main model)'), Line2D([], [], color='0.6', ls=':', label='selected n')]
        h += [Line2D([], [], color=CF, marker='o', label='/'.join(('Fid+' if k == 'fid_plus' else 'Fid' for k in keys))), Line2D([], [], color=CM, marker='s', label='test ROC-AUC')]
        fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=8)
    for (key, tag) in (('fid_plus', 'fidplus'), ('fid', 'fid')):
        (fig, ax) = plt.subplots(figsize=(4.6, 4.0))
        panel(ax, key)
        legend(fig, [key])
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(W, 'plots', 'nsweep_%s_molhiv.%s' % (tag, ext)), dpi=300)
        plt.close(fig)
    (fig, axs) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    panel(axs[0], 'fid_plus')
    panel(axs[1], 'fid')
    legend(fig, ['fid_plus', 'fid'])
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(W, 'plots', 'nsweep_both_molhiv.%s' % ext), dpi=300)
    plt.close(fig)
    md += ['## Plots', '', 'plots/nsweep_{fidplus,fid,both}_molhiv.{pdf,png}', '']
except Exception as ex:
    md += ['## Plots', '', 'plotting failed: %s' % ex, '']
open(os.path.join(W, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('summary written:', len(P), 'points')
