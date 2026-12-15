# Paired t-tests (p < 0.05) of every explainer against the exact split, in table row order.

"""Paired t-tests (p < 0.05) of every explainer against the exact split, in table row order."""
import glob
import os
import sys
import numpy as np
import pandas as pd
H = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(H, 'significance_v2')
sys.path.insert(0, os.path.dirname(H))
from step99_significance import test
PH = [('saliency', 'Saliency'), ('ig', 'IG'), ('gnnexp', 'GNNExplainer'), ('pg', 'PGExplainer'), ('idea', 'IDEA'), ('gsiq', 'GraphSHAP-IQ'), ('sgx', 'SubgraphX')]

# Loads two ds.
def load_two_ds(ds):
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'two_ds', 'combined', 'two_ds_%s_seed*.csv' % ds))])
    D = D.drop_duplicates(['model', 'method', 'seed'], keep='last').reset_index(drop=True)
    if ds == 'molhiv':
        import step80_two_ds as S80
        D = S80.backfill_10(D, os.path.join(H, 'two_ds'))
    return D.rename(columns={})

# (reference series, row series) on the same items, indexed by seed.
def series_pair(D, ds, mo, me, col, ref_me, sub):
    q = D[(D.model == mo) & (D.method == me)].set_index('seed')
    r = D[(D.model == 'PHC-BCOS') & (D.method == ref_me)].set_index('seed')
    if sub == 'molhiv_sgx':
        use = {s: col + '_10' if pd.notna(q.at[s, col + '_10']) else col + '_20' for s in q.index}
        return (pd.Series({s: r.at[s, k] for (s, k) in use.items() if s in r.index}), pd.Series({s: q.at[s, k] for (s, k) in use.items()}), '/'.join(sorted(set(use.values()))))
    if sub in ('_20',):
        return (r[col + '_20'], q[col], col + ' (row) vs ' + col + '_20 (ref)' if col in q else None)
    if sub == 'molhiv_20':
        return (r[col + '_20'], q[col + '_20'], col + '_20')
    return (r[col], q[col], col)

def add(out, table, ds, ri, mo, lab, ci, clab, res, src=''):
    out.append(dict(table=table, dataset=ds, row=ri, row_model=mo, row_explainer=lab, col=ci, column=clab, source_column=src, **res))

def expl_graph(out, table, ds, D, rows, cols, ref_me, sub_rule):
    for (ri, (mo, me, lab)) in enumerate(rows, 1):
        for (ci, (c, d, clab)) in enumerate(cols, 1):
            if mo == 'PHC-BCOS' and me == ref_me:
                add(out, table, ds, ri, mo, lab, ci, clab, dict(result='ref'))
                continue
            if c is None:
                add(out, table, ds, ri, mo, lab, ci, clab, dict(result='--'))
                continue
            sub = sub_rule(me, c)
            try:
                (rs, qs, src) = series_pair(D, ds, mo, me, c, ref_me, sub)
            except KeyError:
                add(out, table, ds, ri, mo, lab, ci, clab, dict(result='n/a'))
                continue
            add(out, table, ds, ri, mo, lab, ci, clab, test(rs, qs, d), src)

# Command-line entry point.
def main():
    os.makedirs(O, exist_ok=True)
    out = []
    D = {ds: load_two_ds(ds) for ds in ('molhiv', 'MUTAG')}

    def rule_graph(ds):

        def f(me, c):
            if c in ('auc', 'acc') or ds != 'molhiv':
                return ''
            return 'molhiv_sgx' if me == 'sgx' else 'molhiv_20' if me == 'gsiq' else ''
        return f
    rows = [('Baseline', e, l) for (e, l) in PH] + [('BCOS', 'ours', 'Ours (frozen)'), ('PHC-BCOS', 'ours', 'Ours (frozen)'), ('BCOS', 'ours_plain', 'Ours (plain)'), ('PHC-BCOS', 'ours_plain', 'Ours (plain)')]
    for (ds, mc) in (('molhiv', 'auc'), ('MUTAG', 'acc')):
        cols = [(mc, +1, 'Model (test metric)'), (None, 0, 'Params (K)'), ('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('rho', +1, 'rho'), ('jac', +1, 'Jaccard')]
        expl_graph(out, 'tab_expl_single', ds, D[ds], rows, cols, 'ours', rule_graph(ds))
    rows = [('Baseline', e, l) for (e, l) in PH] + [('BCOS', 'ours_plain', 'Ours'), ('PHC-BCOS', 'ours_plain', 'Ours')]
    for ds in ('molhiv', 'MUTAG'):
        cols = [('auc', +1, 'AUC'), (None, 0, 'Params (K)'), ('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('compl', -1, 'Compl.'), ('rho', +1, 'rho'), ('jac', +1, 'Jacc.')]
        expl_graph(out, 'tab_expl_two_ds', ds, D[ds], rows, cols, 'ours', rule_graph(ds))
    M = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'two_ds_mutag', 'two_ds_mutag_seed*.csv'))])
    M = M.drop_duplicates(['model', 'method', 'seed'], keep='last')
    rows = [('Baseline', e, l + ('*' if e in ('gsiq', 'sgx') else '')) for (e, l) in PH] + [('BCOS', 'ours_frozen', 'Ours (frozen)'), ('PHC-BCOS', 'ours_frozen', 'Ours (frozen)'), ('BCOS', 'ours', 'Ours (plain)'), ('PHC-BCOS', 'ours', 'Ours (plain)')]
    cols = [('acc', +1, 'Model (accuracy)'), (None, 0, 'Params (K)'), ('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('rho', +1, 'rho'), ('jac', +1, 'Jaccard'), ('expl_auc', +1, 'Expl. AUC')]
    expl_graph(out, 'tab_expl_mutagenicity', 'Mutagenicity', M, rows, cols, 'ours_frozen', lambda me, c: '_20' if me in ('gsiq', 'sgx') and c != 'acc' else '')
    F = pd.read_csv(os.path.join(H, 'flickr_expl', 'tables', 'expl_per_seed.csv'))
    rows = [('Baseline', 'saliency', 'Saliency'), ('Baseline', 'ig', 'IG'), ('Baseline', 'gnnexp', 'GNNExplainer'), ('BCOS', 'ours_frozen', 'Ours (frozen)'), ('PHC-BCOS', 'ours_frozen', 'Ours (frozen)'), ('BCOS', 'ours_plain', 'Ours (plain)'), ('PHC-BCOS', 'ours_plain', 'Ours (plain)')]
    cols = [('acc', +1, 'Model (accuracy)'), (None, 0, 'Params (K)'), ('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('rob_spearman', +1, 'rho'), ('rob_jaccard', +1, 'Jaccard')]
    for (ri, (mo, me, lab)) in enumerate(rows, 1):
        sc = 'sub' if me == 'gnnexp' else 'all'
        q = F[(F.variant == mo) & (F.explainer == me) & (F.scope == sc)].set_index('seed')
        r = F[(F.variant == 'PHC-BCOS') & (F.explainer == 'ours_frozen') & (F.scope == sc)].set_index('seed')
        for (ci, (c, d, clab)) in enumerate(cols, 1):
            if mo == 'PHC-BCOS' and me == 'ours_frozen':
                add(out, 'tab_expl_flickr', 'Flickr', ri, mo, lab, ci, clab, dict(result='ref'))
            elif c is None:
                add(out, 'tab_expl_flickr', 'Flickr', ri, mo, lab, ci, clab, dict(result='--'))
            else:
                add(out, 'tab_expl_flickr', 'Flickr', ri, mo, lab, ci, clab, test(r[c], q[c], d), '%s (%s)' % (c, sc))
    P = pd.read_csv(os.path.join(H, 'stability_v3', 'combined', 'per_seed_values.csv'))
    P10 = pd.read_csv(os.path.join(H, 'stability_v3', 'combined', 'per_seed_values_molhiv_first10.csv'))
    erows = [('ours', 'Ours (frozen)'), ('ours_plain', 'Ours (plain)')] + PH
    lev = [('remove', '0.05', '5%'), ('remove', '0.1', '10%'), ('remove', '0.2', '20%'), ('add', '0.05', '5%'), ('add', '0.1', '10%'), ('add', '0.2', '20%'), ('noise', '0.05', '0.05s'), ('noise', '0.1', '0.1s'), ('noise', '0.2', '0.2s')]
    specs = {'tab_point7_single': [('rho_remove_0.1', +1, 'Edge removal'), ('rho_add_0.1', +1, 'Edge addition'), ('rho_noise_0.1', +1, 'Feature noise'), ('rho_low', +1, 'Low'), ('rho_mid', +1, 'Medium'), ('rho_high', +1, 'High'), ('fidp_clean', +1, 'Fid+ clean'), ('fidp_remove_0.1', +1, 'Fid+ after removal')], 'tab_point7_A_stability': [('rho_%s_%s' % (k, l), +1, '%s %s' % ({'remove': 'Edge removal', 'add': 'Edge addition', 'noise': 'Feature noise'}[k], lb)) for (k, l, lb) in lev] + [('rho_low', +1, 'low'), ('rho_mid', +1, 'mid'), ('rho_high', +1, 'high'), ('r_deg', 0, 'r')], 'tab_point7_B_faithfulness': [('fidp_clean', +1, 'Fid+ clean'), ('fidp_remove_0.1', +1, 'Fid+ removal 10%'), ('fidp_add_0.1', +1, 'Fid+ addition 10%'), ('fidp_noise_0.1', +1, 'Fid+ noise 0.1s'), ('compl_clean', -1, 'Completeness clean'), ('compl_pert', -1, 'Completeness perturbed'), ('flips', -1, 'Flips (%)')]}
    nocompl = {'saliency', 'gnnexp', 'pg', 'idea', 'gsiq', 'sgx'}
    for (table, cols) in specs.items():
        for ds in ('molhiv', 'MUTAG'):
            for (ri, (me, lab)) in enumerate(erows, 1):
                src = P10 if ds == 'molhiv' and me == 'sgx' else P
                q = src[(src.dataset == ds) & (src.model == 'PHC-BCOS') & (src.explainer == me)].set_index('seed')
                r = src[(src.dataset == ds) & (src.model == 'PHC-BCOS') & (src.explainer == 'ours')].set_index('seed')
                for (ci, (c, d, clab)) in enumerate(cols, 1):
                    if me == 'ours':
                        res = dict(result='ref')
                    elif c.startswith('compl') and me in nocompl:
                        res = dict(result='--')
                    elif c not in q or q[c].isna().all():
                        res = dict(result='n/a')
                    else:
                        res = test(r[c], q[c], d)
                    add(out, table, ds, ri, 'PHC-BCOS', lab, ci, clab, res, c + (' (first 10 graphs)' if src is P10 else ''))
    colsC = [('rho_remove_0.1', +1, 'Removal'), ('rho_add_0.1', +1, 'Addition'), ('rho_noise_0.1', +1, 'Noise'), ('r_deg', 0, 'r'), ('flips', -1, 'Flips (%)')]
    for ds in ('molhiv', 'MUTAG'):
        r = P[(P.dataset == ds) & (P.model == 'PHC-BCOS') & (P.explainer == 'ours')].set_index('seed')
        for (ri, (mo, me, lab)) in enumerate([('Baseline', 'ours_plain', 'Baseline'), ('PHC', 'ours_plain', 'PHC'), ('BCOS', 'ours', 'B-cos'), ('PHC-BCOS', 'ours', 'PHC-BCos')], 1):
            q = P[(P.dataset == ds) & (P.model == mo) & (P.explainer == me)].set_index('seed')
            for (ci, (c, d, clab)) in enumerate(colsC, 1):
                res = dict(result='ref') if mo == 'PHC-BCOS' else test(r[c], q[c], d) if len(q) else dict(result='n/a')
                add(out, 'tab_point7_C_variants', ds, ri, mo, lab, ci, clab, res, '%s (%s)' % (c, me))
    S7 = pd.read_csv(os.path.join(H, 'flickr_expl', 'tables', 'stability_per_seed.csv'))
    S7 = S7[S7.variant == 'PHC-BCOS']
    lab7 = {'ours_frozen': 'Ours (frozen)', 'ours_plain': 'Ours (plain)', 'saliency': 'Saliency', 'ig': 'IG', 'gnnexp': 'GNNExplainer'}
    for (ri, me) in enumerate(('ours_frozen', 'ours_plain', 'saliency', 'ig', 'gnnexp'), 1):
        sc = 'sub' if me == 'gnnexp' else 'all'
        Q = S7[S7.scope == sc]

        def cond(e, k, l, col):
            return Q[(Q.explainer == e) & (Q.condition == k) & np.isclose(Q.level, l)].set_index('seed')[col]
        specs7 = [(lambda e: cond(e, 'remove', 0.1, 'spearman'), +1, 'Edge removal', 'spearman remove 0.1'), (lambda e: cond(e, 'add', 0.1, 'spearman'), +1, 'Edge addition', 'spearman add 0.1'), (lambda e: cond(e, 'noise', 0.1, 'spearman'), +1, 'Feature noise', 'spearman noise 0.1')] + [((lambda b: lambda e: Q[Q.explainer == e].groupby('seed')['spearman_%s' % b].mean())(b), +1, {'low': 'Low', 'mid': 'Medium', 'high': 'High'}[b], 'spearman_%s (mean over conditions)' % b) for b in ('low', 'mid', 'high')] + [(lambda e: cond(e, 'remove', 0.1, 'fid_plus_clean'), +1, 'Fid+ clean', 'fid_plus_clean (remove 0.1 units)'), (lambda e: cond(e, 'remove', 0.1, 'fid_plus_perturbed'), +1, 'Fid+ after removal', 'fid_plus_perturbed remove 0.1')]
        for (ci, (fn, d, clab, srcn)) in enumerate(specs7, 1):
            res = dict(result='ref') if me == 'ours_frozen' else test(fn('ours_frozen'), fn(me), d)
            add(out, 'tab_point7_flickr', 'Flickr', ri, 'PHC-BCOS', lab7[me], ci, clab, res, '%s (%s)' % (srcn, sc))
    A = pd.DataFrame(out)
    keep = ['table', 'dataset', 'row', 'row_model', 'row_explainer', 'col', 'column', 'source_column', 'ours_mean', 'row_mean', 'diff', 'p', 'result', 'n_seeds']
    A = A.reindex(columns=keep)
    A.to_csv(os.path.join(O, 'significance_all.csv'), index=False)
    for ((t, ds), g) in A.groupby(['table', 'dataset'], sort=False):
        g = g.sort_values(['row', 'col'])
        g.to_csv(os.path.join(O, 'sig_%s_%s.csv' % (t, ds)), index=False)
        g = g.assign(cell=[r if r in ('ref', 'n/a', '=', '--') else '%s (%.3g)' % (r, p) for (r, p) in zip(g.result, g.p)])
        W = g.pivot_table(index=['row', 'row_model', 'row_explainer'], columns=['col', 'column'], values='cell', aggfunc='first')
        W.columns = [c[1] for c in W.columns]
        W.to_csv(os.path.join(O, 'sig_%s_%s_wide.csv' % (t, ds)))
    tot = A[A.result.isin(['W', 'T', 'L'])].groupby(['table', 'dataset']).result.value_counts().unstack(fill_value=0)
    tot.to_csv(os.path.join(O, 'totals.csv'))
    open(os.path.join(O, 'NOTES.txt'), 'w').write(__doc__)
    pd.set_option('display.width', 200)
    print(tot.to_string())
    print('wrote', O)
if __name__ == '__main__':
    main()
