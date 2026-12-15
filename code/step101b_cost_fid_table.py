# Table IV, PROTEINS: joins explanation times and fidelity.

"""Table V, PROTEINS: joins explanation times and fidelity."""
import argparse
import glob
import os
import numpy as np
import pandas as pd
H = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(H, 'cost_fid')
SEEDS = [42, 7, 123, 999, 2024]
ROWS = [('B-cos GCN', 'B-cos GCN', ('BCOS', 'ours_frozen'), '', False), ('PHC-BCos GCN', 'PHC-BCos GCN (cached)', ('PHC-BCOS', 'ours_frozen'), '', False), ('GCN + Saliency', 'GCN + Saliency', ('Baseline', 'saliency'), '', False), ('GCN + IG', 'GCN + IG', ('Baseline', 'ig'), '', False), ('GCN + GNNExplainer', 'GCN + GNNExplainer', ('Baseline', 'gnnexp'), '', False), ('GCN + PGExplainer', 'GCN + PGExplainer', ('Baseline', 'pg'), '', True), ('GCN + IDEA', 'GCN + IDEA', ('Baseline', 'idea'), '', True), ('GCN + GraphSHAP-IQ', 'GCN + GraphSHAP-IQ', ('Baseline', 'gsiq'), '_20', False), ('GCN + SubgraphX', 'GCN + SubgraphX', ('Baseline', 'sgx'), '_10', False)]
EXIST = {'B-cos GCN': ('2.46$\\pm$0.59', '0.41 s', '132.5', '3.01$\\pm$1.26'), 'PHC-BCos GCN': ('2.82$\\pm$0.74', '0.47 s', '46.8', '3.30$\\pm$1.25'), 'GCN + Saliency': ('2.36$\\pm$0.42', '0.40 s', '69.5', '2.69$\\pm$0.84'), 'GCN + IG': ('36.8$\\pm$6.8', '6.2 s', '69.5', '2.66$\\pm$0.81'), 'GCN + GNNExplainer': ('231.4$\\pm$44.7', '38.9 s', '69.5', '3.13$\\pm$0.79'), 'GCN + PGExplainer': ('35.0$\\pm$7.9', '5.9 s', '134.0', '2.40$\\pm$0.68'), 'GCN + IDEA': ('341.7$\\pm$66.5', '57.4 s', '101.8', '2.01$\\pm$0.30'), 'GCN + GraphSHAP-IQ': ('2.12e4$\\pm$2.03e4', '59 min', '69.5', '1776.6$\\pm$793.8'), 'GCN + SubgraphX': ('2.01e6$\\pm$2.14e6', '94 h', '69.5', '113.9$\\pm$64.0')}

# 3 significant digits.
def g3(x):
    if x != x:
        return '--'
    if x != 0 and (abs(x) < 0.01 or abs(x) >= 10000.0):
        (m, e) = ('%.2e' % x).split('e')
        return '%s\\times10^{%d}' % (m, int(e))
    return ('%#.3g' % x).rstrip('.')

def cell(v):
    v = pd.Series(v).dropna()
    if not len(v):
        return '--'
    return '$%s\\pm%s$' % (g3(v.mean()), g3(v.std(ddof=1))) if len(v) > 1 else '$%s$' % g3(v.mean())

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--jobs-glob', default='', help='test only: other job CSVs (e.g. the smoke ones)')
    a = ap.parse_args()
    C = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'cost_proteins', 'cost_proteins_seed*.csv')) if 'smoke' not in f])
    fs = glob.glob(a.jobs_glob) if a.jobs_glob else [f for f in glob.glob(os.path.join(O, 'job_PROTEINS_seed*_*.csv')) if 'smoke' not in f]
    J = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    bad = J[~J.check_ok.astype(bool)]
    J = J[J.check_ok.astype(bool)].drop_duplicates(['model', 'method', 'seed'], keep='last')
    rows = []
    for (lab, cm, (mo, me), suf, amort) in ROWS:
        for s in SEEDS:
            c = C[(C.method == cm) & (C.seed == s)]
            q = J[(J.model == mo) & (J.method == me) & (J.seed == s)]
            if not len(c):
                continue
            c = c.iloc[0]
            ms = float(c.explain_ms_10) + (1000.0 * float(c.train_total_s) / float(c.graphs_all) if amort else 0.0)
            r = dict(row=lab, seed=s, explain_ms=ms, fid_model=mo, fid_method=me, device=q.device.iloc[0] if len(q) else '')
            if len(q):
                q = q.iloc[0]
                for k in ('fid_plus', 'fid_minus', 'compl', 'rho', 'jac', 'flip_rate', 'items'):
                    r[k] = q.get(k, np.nan)
                r['fid_plus_per_s'] = r['fid_plus'] / (ms / 1000.0)
                if suf:
                    for om in ('PHC-BCOS', 'BCOS'):
                        z = J[(J.model == om) & (J.method == 'ours_frozen') & (J.seed == s)]
                        if len(z):
                            r['ours_frozen_%s_fid_plus_same_graphs' % om] = float(z.iloc[0]['fid_plus' + suf])
                            r['ours_frozen_%s_fid_minus_same_graphs' % om] = float(z.iloc[0]['fid_minus' + suf])
                if me == 'ours_frozen':
                    z = J[(J.model == mo) & (J.method == 'ours') & (J.seed == s)]
                    if len(z):
                        (r['ours_plain_fid_plus'], r['ours_plain_fid_minus']) = (float(z.iloc[0].fid_plus), float(z.iloc[0].fid_minus))
                        r['ours_plain_fid_plus_per_s'] = r['ours_plain_fid_plus'] / (ms / 1000.0)
            rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(O, 'cost_fid_per_seed.csv'), index=False)
    miss = P[P.fid_plus.isna()] if 'fid_plus' in P else P
    if len(miss) and (not a.allow_partial):
        raise SystemExit('missing Fid for: %s' % miss[['row', 'seed']].values.tolist())
    num = [c for c in P.columns if c not in ('row', 'seed', 'fid_model', 'fid_method', 'device')]
    S = P.groupby('row', sort=False)[num].agg(['mean', lambda x: x.std(ddof=1), 'count'])
    S.columns = ['%s_%s' % (c, {'mean': 'mean', '<lambda_0>': 'sd', 'count': 'n'}[k]) for (c, k) in S.columns]
    S = S.reindex([r[0] for r in ROWS]).reset_index()
    S.to_csv(os.path.join(O, 'cost_fid_summary.csv'), index=False)
    L = ['% generated by step101b_cost_fid_table.py -- PROTEINS, GCN, 5 seeds; Fid+ = edge Fid+ (predicted-class probability,', '% area over sparsity 0.2-0.8) on the same test graphs; Fid+ per s = Fid+ / explain seconds per seed, mean +- sd.', '\\begin{tabular}{l ccc c cc}\\toprule', 'Method & Explain (ms) & Total (168 graphs) & Memory (KiB) & Peak (MiB) & Fid$^{+}\\uparrow$ & Fid$^{+}$ per s $\\uparrow$\\\\\\midrule']
    for (lab, *_) in ROWS:
        q = P[P.row == lab]
        e = EXIST[lab]
        L.append('%s & %s & %s & %s & %s & %s & %s\\\\' % (lab, e[0], e[1], e[2], e[3], cell(q.get('fid_plus', pd.Series(dtype=float))), cell(q.get('fid_plus_per_s', pd.Series(dtype=float)))))
    L.append('\\bottomrule\\end{tabular}')
    L.append('% Caption addition: Fid$^{+}$ per s: edge Fid$^{+}$ on the same test graphs divided by the explanation time in seconds (higher is better). GraphSHAP-IQ and SubgraphX: Fid$^{+}$ on the first 20 / 10 test graphs per seed.')
    L.append('% Note: the B-cos / PHC-BCos rows show Ours (frozen); their time is the timed one-pass attribution (the frozen replay adds about one forward pass, not timed). Ours (frozen) on the same 20 / 10 graphs: see cost_fid_summary.csv.')
    open(os.path.join(O, 'cost_fid_table.tex'), 'w').write('\n'.join(L) + '\n')
    with open(os.path.join(O, 'README.txt'), 'w') as fh:
        fh.write(__doc__ + '\njobs with failed check (excluded): %d\n' % len(bad))
        if len(miss):
            fh.write('PARTIAL: missing Fid for %s\n' % miss[['row', 'seed']].values.tolist())
    pd.set_option('display.width', 250)
    show = ['row', 'explain_ms_mean', 'fid_plus_mean', 'fid_plus_sd', 'fid_plus_per_s_mean', 'fid_plus_per_s_sd', 'fid_minus_mean', 'fid_plus_n'] + [c for c in S.columns if c.startswith('ours_') and c.endswith('_mean')]
    print(S[[c for c in show if c in S]].to_string(index=False))
    print('\n'.join(L))
if __name__ == '__main__':
    main()
