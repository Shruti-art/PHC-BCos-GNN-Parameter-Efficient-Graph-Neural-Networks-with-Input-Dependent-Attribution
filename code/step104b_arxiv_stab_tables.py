# Table II, ogbn-arxiv: per-seed values and mean +- s.d.

import argparse
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
H = os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/arxiv_stab')
ROWS = [('ours_frozen', 'Ours (frozen)'), ('ours_plain', 'Ours (plain)'), ('saliency', 'Saliency'), ('ig', 'IG'), ('gnnexp', 'GNNExplainer'), ('pgexp', 'PGExplainer')]
SLOW = {'ig', 'gnnexp', 'pgexp'}
CONDS = [('remove', 0.05), ('remove', 0.1), ('remove', 0.2), ('add', 0.05), ('add', 0.1), ('add', 0.2), ('noise', 0.05), ('noise', 0.1), ('noise', 0.2)]

def test(a, b, hi=True):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    if len(j) < 2:
        return dict(ours_mean=np.nan, row_mean=np.nan, p=np.nan, result='n/a', n_seeds=len(j))
    d = j.a.mean() - j.b.mean()
    p = 1.0 if np.allclose(j.a, j.b) else float(ttest_rel(j.a, j.b).pvalue)
    res = 'T' if not p < 0.05 else 'W' if (d > 0) == hi else 'L'
    return dict(ours_mean=j.a.mean(), row_mean=j.b.mean(), p=p, result=res, n_seeds=len(j))

def ms(x, f='%.3f'):
    x = pd.Series(x).dropna()
    if not len(x):
        return '--'
    if x.abs().max() < 0.001 and x.abs().max() > 0:
        f = '%.1e'
    return (f + ' $\\pm$ ' + f) % (x.mean(), x.std(ddof=1)) if len(x) > 1 else f % x.mean()

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=H)
    a = ap.parse_args()
    O = os.path.join(a.dir, 'tables')
    os.makedirs(O, exist_ok=True)
    (parts, excl) = ([], [])
    for f in sorted(glob.glob(os.path.join(a.dir, 'expl_arxiv_GCN_PHC-BCOS_s*.csv'))):
        if not re.search('_s\\d+\\.csv$', f):
            continue
        R = pd.read_csv(f)
        (parts if bool(R.check_ok.iloc[0]) else excl).append(R if bool(R.check_ok.iloc[0]) else dict(file=os.path.basename(f), gate_ok=R.gate_ok.iloc[0], identity_max=R.identity_max.iloc[0]))
    pd.DataFrame(excl).to_csv(os.path.join(O, 'excluded.csv'), index=False)
    R = pd.concat(parts, ignore_index=True)
    R['flip'] = R.flip.astype(str).str.lower().eq('true')
    R['sub'] = R['sub'].astype(str).str.lower().eq('true')
    rows = []
    for (s, gs) in R.groupby('seed'):
        for (e, _lab) in ROWS:
            for scope in ('all', 'sub'):
                if e in SLOW and scope == 'all':
                    continue
                g = gs[(gs.explainer == e) & (gs['sub'] if scope == 'sub' else True)]
                if not len(g):
                    continue
                cl = g[g.condition == 'clean'].set_index('unit')
                r = dict(seed=s, explainer=e, scope=scope, n_items=cl.index.nunique())
                for (k, l) in CONDS:
                    q = g[(g.condition == k) & np.isclose(g.level, l)]
                    ok = q[~q.flip]
                    tag = '%s_%g' % (k, l)
                    (r['spearman_' + tag], r['jaccard_' + tag]) = (ok.spearman.mean(), ok.jaccard.mean())
                    (r['fidp_' + tag], r['flip_' + tag]) = (ok.fid_plus.mean(), q.flip.mean())
                    if k == 'remove' and l == 0.1:
                        r['fidp_clean'] = cl.loc[cl.index.intersection(ok.unit), 'fid_plus'].mean()
                    if e == 'ours_frozen' and 'compl_frozen_pert' in ok:
                        r['compl_pert_max_' + tag] = ok.compl_frozen_pert.max()
                pc = g[g.condition.isin(['remove', 'add', 'noise']) & ~g.flip]
                for b in ('low', 'mid', 'high'):
                    r['spearman_' + b] = pc[pc.degree_bin == b].groupby(['condition', 'level']).spearman.mean().mean()
                if e == 'ours_frozen':
                    r['compl_clean_max'] = cl.compl_frozen.max() if 'compl_frozen' in cl else np.nan
                    cp = g[g.condition != 'clean']
                    if 'compl_frozen_pert' in cp:
                        (r['compl_pert_max'], r['compl_pert_median']) = (cp.compl_frozen_pert.max(), cp.compl_frozen_pert.median())
                rows.append(r)
    PS = pd.DataFrame(rows)
    PS.to_csv(os.path.join(O, 'per_seed.csv'), index=False)
    num = [c for c in PS.columns if c not in ('seed', 'explainer', 'scope')]
    S = PS.groupby(['explainer', 'scope'])[num].agg(['mean', lambda x: x.std(ddof=1)])
    S.columns = ['%s_%s' % (c, 'mean' if k == 'mean' else 'sd') for (c, k) in S.columns]
    S = S.reset_index()
    S['seeds'] = PS.groupby(['explainer', 'scope']).seed.nunique().values
    S.to_csv(os.path.join(O, 'summary.csv'), index=False)
    cols = [('spearman_remove_0.1', 'Edge removal'), ('spearman_add_0.1', 'Edge addition'), ('spearman_noise_0.1', 'Feature noise'), ('spearman_low', 'Low'), ('spearman_mid', 'Medium'), ('spearman_high', 'High'), ('fidp_clean', 'Fid+ clean'), ('fidp_remove_0.1', 'Fid+ after removal')]
    (W, L) = ([], [])
    for (ri, (e, lab)) in enumerate(ROWS, 1):
        sc = 'sub' if e in SLOW else 'all'
        q = PS[(PS.explainer == e) & (PS.scope == sc)].set_index('seed')
        rf = PS[(PS.explainer == 'ours_frozen') & (PS.scope == sc)].set_index('seed')
        cells = []
        for (ci, (c, clab)) in enumerate(cols, 1):
            if e == 'ours_frozen':
                W.append(dict(row=ri, row_explainer=lab, col=ci, column=clab, scope=sc, result='ref'))
                cells.append(ms(q[c]) if c in q else '--')
                continue
            t = test(rf[c], q[c]) if c in q else dict(result='n/a')
            W.append(dict(row=ri, row_explainer=lab, col=ci, column=clab, scope=sc, **t))
            cells.append(ms(q[c]) + ('$^{\\mathrm{%s}}$' % t['result'] if t['result'] in ('W', 'T', 'L') else '') if c in q else '--')
        L.append('%s & %s \\\\' % ('\\textbf{%s}' % lab if e == 'ours_frozen' else lab, ' & '.join(cells)))
    Wd = pd.DataFrame(W)
    Wd.to_csv(os.path.join(O, 'wtl_template_order.csv'), index=False)
    WA = []
    for (e, lab) in ROWS[1:]:
        sc = 'sub' if e in SLOW else 'all'
        q = PS[(PS.explainer == e) & (PS.scope == sc)].set_index('seed')
        rf = PS[(PS.explainer == 'ours_frozen') & (PS.scope == sc)].set_index('seed')
        for (k, l) in CONDS:
            for m in ('spearman', 'jaccard', 'fidp'):
                c = '%s_%s_%g' % (m, k, l)
                WA.append(dict(explainer=lab, scope=sc, metric=c, **test(rf[c], q[c])))
    pd.DataFrame(WA).to_csv(os.path.join(O, 'wtl_all_conditions.csv'), index=False)
    T = ['% generated by step104b_arxiv_stab_tables.py -- ogbn-arxiv, PHC-BCos GCN, mean $\\pm$ s.d. over seeds;', '% superscript: paired t-test of Ours (frozen) vs the row (p<0.05); IG / GNNExplainer / PGExplainer on the 30-node subset', '\\begin{tabular}{l ccc ccc cc}\\toprule', ' & \\multicolumn{3}{c}{\\textbf{Stability under perturbation} $\\uparrow$} & \\multicolumn{3}{c}{\\textbf{Stability by degree} $\\uparrow$} & \\multicolumn{2}{c}{\\textbf{Fid}$^{+}\\uparrow$} \\\\', 'Explainer & Edge removal & Edge addition & Feature noise & Low & Medium & High & Clean & After removal \\\\\\midrule'] + L + ['\\bottomrule\\end{tabular}']
    open(os.path.join(O, 'tab_point7_arxiv.tex'), 'w').write('\n'.join(T) + '\n')
    tot = Wd[Wd.result.isin(['W', 'T', 'L'])].groupby('row_explainer').result.value_counts().unstack(fill_value=0)
    pd.set_option('display.width', 220)
    print('seeds reported: %d; excluded: %d' % (PS.seed.nunique(), len(excl)))
    fz = PS[(PS.explainer == 'ours_frozen') & (PS.scope == 'all')]
    if 'compl_pert_max' in fz:
        print('frozen completeness: clean max %.1e, under perturbation max %.1e' % (fz.compl_clean_max.max(), fz.compl_pert_max.max()))
    print(tot.to_string())
    print('\n'.join(T))
if __name__ == '__main__':
    main()
