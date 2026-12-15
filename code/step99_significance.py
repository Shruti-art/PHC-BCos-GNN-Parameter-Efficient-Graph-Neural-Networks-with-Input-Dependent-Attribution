# Paired t-tests (p < 0.05) of every explainer against the exact split for the explainer and stability tables.

import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
H = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(H, 'significance')
POSTHOC = [('saliency', 'Saliency'), ('ig', 'IG'), ('gnnexp', 'GNNExplainer'), ('pg', 'PGExplainer'), ('idea', 'IDEA'), ('gsiq', 'GraphSHAP-IQ'), ('sgx', 'SubgraphX')]

# Ref, oth: Series indexed by seed.
def test(ref, oth, direction):
    j = pd.concat([ref, oth], axis=1, keys=['r', 'o']).dropna()
    out = dict(n_seeds=len(j), ours_mean=j.r.mean() if len(j) else np.nan, row_mean=j.o.mean() if len(j) else np.nan)
    if len(j) < 2:
        return dict(out, diff=np.nan, p=np.nan, result='n/a')
    d = j.r.mean() - j.o.mean()
    if np.allclose(j.r.values, j.o.values, rtol=0, atol=1e-12):
        return dict(out, diff=d, p=1.0, result='=')
    p = float(ttest_rel(j.r, j.o).pvalue)
    if p != p:
        return dict(out, diff=d, p=p, result='n/a')
    if not p < 0.05:
        res = 'T'
    elif direction == 0:
        res = 'd'
    else:
        res = 'W' if d * direction > 0 else 'L'
    return dict(out, diff=d, p=p, result=res)

# D: per-seed rows (model, method, seed, metrics).
def expl_graph(name, D, metric_col, ds, frozen, plain):
    rows = [('Baseline', e, l) for (e, l) in POSTHOC] + ([('Baseline', 'random', 'Random')] if (D.method == 'random').any() else []) + [('BCOS', frozen, 'Ours (frozen)'), ('BCOS', plain, 'Ours (plain)'), ('PHC-BCOS', frozen, 'Ours (frozen)'), ('PHC-BCOS', plain, 'Ours (plain)')]
    cols = [(metric_col, +1, metric_col)] + [('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('compl', -1, 'Compl.'), ('rho', +1, 'rho'), ('jac', +1, 'Jacc.')]
    if 'expl_auc' in D:
        cols.append(('expl_auc', +1, 'Expl. AUC'))
    ref = D[(D.model == 'PHC-BCOS') & (D.method == frozen)].set_index('seed')
    out = []
    for (ri, (mo, e, lab)) in enumerate(rows):
        q = D[(D.model == mo) & (D.method == e)].set_index('seed')
        for (ci, (c, dirn, clab)) in enumerate(cols):
            suf = ''
            if ds == 'molhiv' and c not in (metric_col,) and (e in ('gsiq', 'sgx')):
                suf = '_10' if e == 'sgx' else '_20'
            col = c + suf
            base = dict(table=name, dataset=ds, row=ri + 1, row_model=mo, row_explainer=lab, col=ci + 1, column=clab, source_column=col)
            if mo == 'PHC-BCOS' and e == frozen:
                out.append(dict(base, result='ref'))
                continue
            if ds == 'molhiv' and e == 'sgx' and (c != metric_col):
                use = {s: c + '_10' if pd.notna(q.at[s, c + '_10']) else c + '_20' for s in q.index}
                qs = pd.Series({s: q.at[s, k] for (s, k) in use.items()})
                rs = pd.Series({s: ref.at[s, k] for (s, k) in use.items() if s in ref.index})
                base['source_column'] = '/'.join(sorted(set(use.values())))
                out.append(dict(base, **test(rs, qs, dirn)))
                continue
            if col not in q or col not in ref or (not len(q)):
                out.append(dict(base, result='n/a'))
                continue
            out.append(dict(base, **test(ref[col], q[col], dirn)))
    return out

# Command-line entry point.
def main():
    os.makedirs(O, exist_ok=True)
    allrows = []
    for (ds, mc) in (('molhiv', 'auc'), ('MUTAG', 'acc')):
        D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'two_ds', 'combined', 'two_ds_%s_seed*.csv' % ds))])
        RR = glob.glob(os.path.join(H, 'random_ref', 'job_%s_seed*_*.csv' % ds))
        if RR:
            RD = pd.concat([pd.read_csv(f) for f in RR])
            D = pd.concat([D, RD[(RD.method == 'random') & RD.check_ok.astype(bool)]], ignore_index=True)
        D = D.drop_duplicates(['model', 'method', 'seed'], keep='last')
        if ds == 'molhiv':
            import sys
            sys.path.insert(0, os.path.dirname(H))
            import step80_two_ds as S80
            D = S80.backfill_10(D.reset_index(drop=True), os.path.join(H, 'two_ds'))
        allrows += expl_graph('expl_%s' % ds, D, mc, ds, 'ours', 'ours_plain')
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'two_ds_mutag', 'two_ds_mutag_seed*.csv'))])
    D = D.drop_duplicates(['model', 'method', 'seed'], keep='last')
    allrows += expl_graph('expl_Mutagenicity', D, 'acc', 'Mutagenicity', 'ours_frozen', 'ours')
    F = pd.read_csv(os.path.join(H, 'flickr_expl', 'tables', 'expl_per_seed.csv'))
    frows = [('Baseline', e) for e in ('saliency', 'ig', 'gnnexp', 'ours_frozen', 'ours_plain', 'random')] + [('BCOS', e) for e in ('ours_frozen', 'ours_plain', 'random')] + [('PHC-BCOS', e) for e in ('ours_frozen', 'ours_plain', 'saliency', 'ig', 'gnnexp', 'random')]
    lab = {'saliency': 'Saliency', 'ig': 'IG', 'gnnexp': 'GNNExplainer', 'ours_frozen': 'Ours (frozen)', 'ours_plain': 'Ours (plain)', 'random': 'Random'}
    fcols = [('acc', +1, 'Accuracy'), ('fid_plus', +1, 'Fid+'), ('fid_minus', -1, 'Fid-'), ('rob_spearman', +1, 'rho'), ('rob_jaccard', +1, 'Jacc.'), ('compl', -1, 'Compl.')]
    for (ri, (mo, e)) in enumerate(frows):
        sc = 'sub' if e == 'gnnexp' else 'all'
        q = F[(F.variant == mo) & (F.explainer == e) & (F.scope == sc)].set_index('seed')
        rf = F[(F.variant == 'PHC-BCOS') & (F.explainer == 'ours_frozen') & (F.scope == sc)].set_index('seed')
        for (ci, (c, dirn, clab)) in enumerate(fcols):
            base = dict(table='expl_Flickr', dataset='Flickr', row=ri + 1, row_model=mo, row_explainer=lab[e], col=ci + 1, column=clab, source_column='%s (%s)' % (c, sc))
            if mo == 'PHC-BCOS' and e == 'ours_frozen':
                allrows.append(dict(base, result='ref'))
                continue
            if c == 'compl':
                (cr, cq) = ('compl_frozen', 'compl_frozen' if e == 'ours_frozen' else 'compl_plain' if e == 'ours_plain' else None)
                if cq is None or cq not in q:
                    allrows.append(dict(base, result='n/a'))
                    continue
                allrows.append(dict(base, **test(rf[cr], q[cq], dirn)))
                continue
            if c not in q or (e == 'random' and c.startswith('rob')):
                allrows.append(dict(base, result='n/a'))
                continue
            allrows.append(dict(base, **test(rf[c], q[c], dirn)))
    P = pd.read_csv(os.path.join(H, 'stability_v3', 'combined', 'per_seed_values.csv'))
    P10 = pd.read_csv(os.path.join(H, 'stability_v3', 'combined', 'per_seed_values_molhiv_first10.csv'))
    erows = [('ours', 'Ours (frozen)'), ('ours_plain', 'Ours (plain)')] + POSTHOC
    lev = [('remove', '0.05', '5%'), ('remove', '0.1', '10%'), ('remove', '0.2', '20%'), ('add', '0.05', '5%'), ('add', '0.1', '10%'), ('add', '0.2', '20%'), ('noise', '0.05', '0.05s'), ('noise', '0.1', '0.1s'), ('noise', '0.2', '0.2s')]
    colsA = [('rho_%s_%s' % (k, l), +1, 'rho %s %s' % (k, lb)) for (k, l, lb) in lev] + [('rho_low', +1, 'rho low'), ('rho_mid', +1, 'rho mid'), ('rho_high', +1, 'rho high'), ('r_deg', 0, 'r')]
    colsB = [('fidp_clean', +1, 'Fid+ clean'), ('fidp_remove_0.1', +1, 'Fid+ removal 10%'), ('fidp_add_0.1', +1, 'Fid+ addition 10%'), ('fidp_noise_0.1', +1, 'Fid+ noise 0.1s'), ('compl_clean', -1, 'Compl. clean'), ('compl_pert', -1, 'Compl. perturbed'), ('flips', -1, 'Flips')]
    for ds in ('molhiv', 'MUTAG'):
        for (tname, cols) in (('stability_A', colsA), ('stability_B', colsB)):
            for (ri, (e, labl)) in enumerate(erows):
                src = P10 if ds == 'molhiv' and e == 'sgx' else P
                q = src[(src.dataset == ds) & (src.model == 'PHC-BCOS') & (src.explainer == e)].set_index('seed')
                rf = src[(src.dataset == ds) & (src.model == 'PHC-BCOS') & (src.explainer == 'ours')].set_index('seed')
                for (ci, (c, dirn, clab)) in enumerate(cols):
                    base = dict(table='%s_%s' % (tname, ds), dataset=ds, row=ri + 1, row_model='PHC-BCOS', row_explainer=labl, col=ci + 1, column=clab, source_column=c + (' (first 10 graphs)' if src is P10 else ''))
                    if e == 'ours':
                        allrows.append(dict(base, result='ref'))
                        continue
                    if c not in q or not len(q) or q[c].isna().all():
                        allrows.append(dict(base, result='n/a'))
                        continue
                    allrows.append(dict(base, **test(rf[c], q[c], dirn)))
        colsC = [('rho_remove_0.1', +1, 'Removal'), ('rho_add_0.1', +1, 'Addition'), ('rho_noise_0.1', +1, 'Noise'), ('r_deg', 0, 'r'), ('flips', -1, 'Flips')]
        rf = P[(P.dataset == ds) & (P.model == 'PHC-BCOS') & (P.explainer == 'ours')].set_index('seed')
        for (ri, (mo, e, labl)) in enumerate([('Baseline', 'ours_plain', 'Baseline'), ('PHC', 'ours_plain', 'PHC'), ('BCOS', 'ours', 'B-cos'), ('PHC-BCOS', 'ours', 'PHC-BCos')]):
            q = P[(P.dataset == ds) & (P.model == mo) & (P.explainer == e)].set_index('seed')
            for (ci, (c, dirn, clab)) in enumerate(colsC):
                base = dict(table='stability_C_%s' % ds, dataset=ds, row=ri + 1, row_model=mo, row_explainer=labl, col=ci + 1, column=clab, source_column='%s (%s)' % (c, e))
                if mo == 'PHC-BCOS':
                    allrows.append(dict(base, result='ref'))
                    continue
                if not len(q) or c not in q:
                    allrows.append(dict(base, result='n/a'))
                    continue
                allrows.append(dict(base, **test(rf[c], q[c], dirn)))
    S7 = pd.read_csv(os.path.join(H, 'flickr_expl', 'tables', 'stability_per_seed.csv'))
    S7 = S7[S7.variant == 'PHC-BCOS']
    fl = [('remove', 0.05), ('remove', 0.1), ('remove', 0.2), ('add', 0.05), ('add', 0.1), ('add', 0.2), ('noise', 0.05), ('noise', 0.1), ('noise', 0.2)]
    for (ri, e) in enumerate(('ours_frozen', 'ours_plain', 'saliency', 'ig', 'gnnexp')):
        sc = 'sub' if e == 'gnnexp' else 'all'
        ci = 0
        for (metric, dirn, mlab) in (('spearman', +1, 'rho'), ('jaccard', +1, 'Jacc.'), ('fid_plus_perturbed', +1, 'Fid+ perturbed'), ('flip_rate', -1, 'Flips')):
            for (k, l) in fl:
                ci += 1
                q = S7[(S7.explainer == e) & (S7.scope == sc) & (S7.condition == k) & np.isclose(S7.level, l)].set_index('seed')
                rf = S7[(S7.explainer == 'ours_frozen') & (S7.scope == sc) & (S7.condition == k) & np.isclose(S7.level, l)].set_index('seed')
                base = dict(table='stability_Flickr', dataset='Flickr', row=ri + 1, row_model='PHC-BCOS', row_explainer=lab[e], col=ci, column='%s %s %g' % (mlab, k, l), source_column='%s (%s)' % (metric, sc))
                allrows.append(dict(base, result='ref') if e == 'ours_frozen' else dict(base, **test(rf[metric], q[metric], dirn)))
        for b in ('low', 'mid', 'high'):
            ci += 1
            g = S7[S7.scope == sc].groupby(['explainer', 'seed'])['spearman_%s' % b].mean()
            base = dict(table='stability_Flickr', dataset='Flickr', row=ri + 1, row_model='PHC-BCOS', row_explainer=lab[e], col=ci, column='rho %s (mean over conditions)' % b, source_column='spearman_%s (%s)' % (b, sc))
            allrows.append(dict(base, result='ref') if e == 'ours_frozen' else dict(base, **test(g['ours_frozen'], g[e], +1)))
    A = pd.DataFrame(allrows)
    keep = ['table', 'dataset', 'row', 'row_model', 'row_explainer', 'col', 'column', 'source_column', 'ours_mean', 'row_mean', 'diff', 'p', 'result', 'n_seeds']
    A = A[keep].sort_values(['table', 'row', 'col'], kind='stable')
    A.to_csv(os.path.join(O, 'significance_all.csv'), index=False)
    for (t, g) in A.groupby('table', sort=False):
        g.to_csv(os.path.join(O, 'sig_%s.csv' % t), index=False)
        g = g.assign(cell=[r if r in ('ref', 'n/a', '=') else '%s (%.3g)' % (r, p) for (r, p) in zip(g.result, g.p)])
        Wd = g.pivot_table(index=['row', 'row_model', 'row_explainer'], columns=['col', 'column'], values='cell', aggfunc='first')
        Wd.columns = [c[1] for c in Wd.columns]
        Wd.to_csv(os.path.join(O, 'sig_%s_wide.csv' % t))
    tot = A[A.result.isin(['W', 'T', 'L'])].groupby('table').result.value_counts().unstack(fill_value=0)
    tot.to_csv(os.path.join(O, 'totals.csv'))
    pd.set_option('display.width', 200)
    print(tot.to_string())
    print('wrote', O)
if __name__ == '__main__':
    main()
