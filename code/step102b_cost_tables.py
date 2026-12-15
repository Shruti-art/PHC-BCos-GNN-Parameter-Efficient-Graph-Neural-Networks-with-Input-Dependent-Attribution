# Table IV: explanation time, total, Fid and size per explainer.

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
ROWS = [('B-cos GCN, Ours (frozen)', 'BCOS', 'ours_frozen', 'frozen', ''), ('B-cos GCN, Ours (plain)', 'BCOS', 'ours', 'plain', ''), ('PHC-BCos GCN, Ours (frozen)', 'PHC-BCOS', 'ours_frozen', 'frozen', ''), ('PHC-BCos GCN, Ours (plain)', 'PHC-BCOS', 'ours', 'plain', ''), ('GCN + Saliency', 'Baseline', 'saliency', 'saliency', ''), ('GCN + IG', 'Baseline', 'ig', 'ig', ''), ('GCN + GNNExplainer', 'Baseline', 'gnnexp', 'gnnexp', ''), ('GCN + PGExplainer', 'Baseline', 'pg', 'pg', '*'), ('GCN + IDEA', 'Baseline', 'idea', 'idea', '*'), ('GCN + GraphSHAP-IQ', 'Baseline', 'gsiq', 'gsiq', 'dag'), ('GCN + SubgraphX', 'Baseline', 'sgx', 'sgx', 'dag')]
REF_MOLHIV = {'GCN + Saliency': (0.204, 0.114), 'GCN + IG': (0.379, -0.039), 'GCN + GNNExplainer': (0.28, 0.004), 'GCN + PGExplainer': (0.238, 0.071), 'GCN + IDEA': (0.083, 0.215), 'GCN + GraphSHAP-IQ': (0.115, 0.157), 'GCN + SubgraphX': (0.139, 0.164), 'B-cos GCN, Ours (frozen)': (0.387, 0.145), 'PHC-BCos GCN, Ours (frozen)': (0.364, 0.166), 'B-cos GCN, Ours (plain)': (0.39, 0.105), 'PHC-BCos GCN, Ours (plain)': (0.378, 0.115)}

def g3(x):
    if x != x:
        return '--'
    if x != 0 and (abs(x) < 0.01 or abs(x) >= 10000.0):
        (m, e) = ('%.2e' % x).split('e')
        return '%s\\times10^{%d}' % (m, int(e))
    return ('%#.3g' % x).rstrip('.')

def cell(v, mark=''):
    v = pd.Series(v, dtype=float).dropna()
    if not len(v):
        return '--'
    s = '%s\\pm%s' % (g3(v.mean()), g3(v.std(ddof=1))) if len(v) > 1 else g3(v.mean())
    return '$%s%s$' % (s, {'*': '^{*}', 'dag': '^{\\dagger}'}.get(mark, ''))

# Formats total.
def fmt_total(sec, mark):
    sec = pd.Series(sec, dtype=float).dropna()
    if not len(sec):
        return '--'
    m = sec.mean()
    t = '%.2g s' % m if m < 60 else '%.3g min' % (m / 60) if m < 3600 else '%.3g h' % (m / 3600)
    return t + {'dag': '$^{\\dagger}$', '*': '$^{*}$'}.get(mark, '')

def fid_molhiv():
    sys.path.insert(0, H)
    import step80_two_ds as S80
    D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RE, 'two_ds', 'combined', 'two_ds_molhiv_seed*.csv'))])
    D = S80.backfill_10(D.drop_duplicates(['model', 'method', 'seed'], keep='last').reset_index(drop=True), os.path.join(RE, 'two_ds'))
    out = {}
    for (lab, mo, _tm, fm, _mk) in ROWS:
        me = {'frozen': 'ours', 'plain': 'ours_plain'}.get(fm, fm)
        q = D[(D.model == mo) & (D.method == me)].set_index('seed')
        suf = '_10' if fm == 'sgx' else '_20' if fm == 'gsiq' else ''
        out[lab] = q[['fid_plus' + suf, 'fid_minus' + suf]].rename(columns=lambda c: c.replace(suf, '') if suf else c)
    return out

def fid_proteins(dirs=('cost_fid',)):
    J = pd.concat([pd.read_csv(f) for d in dirs for f in glob.glob(os.path.join(RE, d, 'job_PROTEINS_seed*_*.csv')) if 'smoke' not in f])
    J = J[J.check_ok.astype(bool)].drop_duplicates(['model', 'method', 'seed'], keep='last')
    out = {}
    for (lab, mo, _tm, fm, _mk) in ROWS:
        me = {'frozen': 'ours_frozen', 'plain': 'ours'}.get(fm, fm)
        out[lab] = J[(J.model == mo) & (J.method == me)].set_index('seed')[['fid_plus', 'fid_minus']]
    return out

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['molhiv', 'PROTEINS'])
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--timing-glob', default='')
    ap.add_argument('--out', default='', help='22 Oct: e.g. cost_proteins_10 (timings read from and tables written to it)')
    ap.add_argument('--fid-dirs', default='cost_fid', help='PROTEINS Fid job folders (comma list, under experiments/)')
    ap.add_argument('--seeds', type=int, default=0, help='seeds required per row (default molhiv 10, PROTEINS 5)')
    a = ap.parse_args()
    O = os.path.join(RE, a.out or ('cost_molhiv' if a.dataset == 'molhiv' else 'cost_proteins_v2'))
    fs = glob.glob(a.timing_glob) if a.timing_glob else [f for f in glob.glob(os.path.join(O, 'time_%s_seed*_*.csv' % a.dataset)) if 'smoke' not in f]
    T = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    T = T.drop_duplicates(['model', 'method', 'seed'], keep='last')
    F = fid_molhiv() if a.dataset == 'molhiv' else fid_proteins(a.fid_dirs.split(','))
    rows = []
    for (lab, mo, tm, fm, mk) in ROWS:
        for (_, t) in T[(T.model == mo) & (T.method == tm)].iterrows():
            s = int(t.seed)
            r = dict(row=lab, seed=s, mark=mk, explain_ms=t.explain_ms_amortised, explain_ms_raw=t.explain_ms_mean, train_s=t.train_s, n_timed=t.n_timed, n_total=t.n_total, total_s=t.total_s, total_extrapolated=t.total_extrapolated, model_kib=t.model_kib, peak_mib=t.peak_mib, load_start=t.load_start, load_end=t.load_end, load_mean_timed=t.get('load_mean_timed', np.nan), load_max_timed=t.get('load_max_timed', np.nan), device=t.device, gate_ok=t.gate_ok)
            f = F[lab]
            if s in f.index:
                (fp, fmn) = (float(f.at[s, 'fid_plus']), float(f.at[s, 'fid_minus']))
                sec = r['explain_ms'] / 1000.0
                (aa, bb) = (fp, 1.0 - fmn)
                ch = 2 * aa * bb / (aa + bb) if aa + bb > 0 else float('nan')
                r.update(fid_plus=fp, fid_minus=fmn, fid_plus_per_s=fp / sec, one_minus_fid_minus_per_s=bb / sec, fid_minus_per_s=fmn / sec, charact=ch, charact_per_s=ch / sec)
            rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(O, 'cost_per_seed.csv'), index=False)
    need = a.seeds or (10 if a.dataset == 'molhiv' else 5)
    cnt = P.groupby('row').fid_plus.count() if 'fid_plus' in P else pd.Series(dtype=int)
    short = [lab for (lab, *_) in ROWS if cnt.get(lab, 0) < need]
    if short and (not a.allow_partial):
        raise SystemExit('rows with fewer than %d seeds: %s' % (need, short))
    num = [c for c in P.columns if c not in ('row', 'seed', 'mark', 'device', 'total_extrapolated', 'gate_ok')]
    S = P.groupby('row', sort=False)[num].agg(['mean', lambda x: x.std(ddof=1), 'count'])
    S.columns = ['%s_%s' % (c, {'mean': 'mean', '<lambda_0>': 'sd', 'count': 'n'}[k]) for (c, k) in S.columns]
    S = S.reindex([r[0] for r in ROWS]).reset_index()
    if a.dataset == 'molhiv':
        S['ref_fid_plus'] = S.row.map(lambda r: REF_MOLHIV[r][0])
        S['ref_fid_minus'] = S.row.map(lambda r: REF_MOLHIV[r][1])
        S['fid_matches_table'] = ((S.fid_plus_mean - S.ref_fid_plus).abs() < 0.0006) & ((S.fid_minus_mean - S.ref_fid_minus).abs() < 0.0006)
    S.to_csv(os.path.join(O, 'cost_summary.csv'), index=False)
    ntot = int(P.n_total.max()) if len(P) else 0
    L = ['%% generated by step102b_cost_tables.py -- %s, GCN; mean $\\pm$ s.d. over seeds; Fid on the same test items.' % a.dataset, '\\begin{tabular}{l cc cc ccc cc}\\toprule', 'Method & Explain (ms) & Total (%d) & Fid$^{+}\\uparrow$ & Fid$^{-}\\downarrow$ & Fid$^{+}$/s$\\uparrow$ & $(1-$Fid$^{-})$/s$\\uparrow$ & Charact./s$\\uparrow$ & Memory (KiB) & Peak (MiB)\\\\\\midrule' % ntot]
    for (lab, mo, tm, fm, mk) in ROWS:
        q = P[P.row == lab]
        if not len(q) or fm == 'plain':
            continue
        L.append('%s & %s & %s & %s & %s & %s & %s & %s & %s & %s\\\\' % (lab, cell(q.explain_ms, mk if mk == '*' else ''), fmt_total(q.total_s, mk), cell(q.get('fid_plus', [])), cell(q.get('fid_minus', [])), cell(q.get('fid_plus_per_s', [])), cell(q.get('one_minus_fid_minus_per_s', [])), cell(q.get('charact_per_s', [])), g3(q.model_kib.mean()), cell(q.peak_mib)))
    L.append('\\bottomrule\\end{tabular}')
    L.append('% * training divided over the test items; dagger: GraphSHAP-IQ / SubgraphX timed and scored on their subset (first 20 / its 10), Total extrapolated to all items. Charact. = harmonic mean of Fid+ and 1 - Fid-.')
    if 'load_mean_timed' in P and P.load_mean_timed.notna().any():
        L.append('%% Timings on a shared machine (CPU, 2 threads per job; all methods of a seed timed back to back in one job); 1-min load average while timing: mean %.1f, range %.1f-%.1f (logged per method and seed in cost_per_seed.csv).' % (P.load_mean_timed.mean(), P.load_mean_timed.min(), P.load_max_timed.max()))
    open(os.path.join(O, 'cost_table.tex'), 'w').write('\n'.join(L) + '\n')
    pd.set_option('display.width', 250)
    show = ['row', 'explain_ms_mean', 'fid_plus_mean', 'fid_minus_mean', 'fid_plus_per_s_mean', 'charact_per_s_mean', 'model_kib_mean', 'peak_mib_mean', 'fid_plus_n'] + (['fid_matches_table'] if a.dataset == 'molhiv' else [])
    print(S[[c for c in show if c in S]].to_string(index=False))
    print('\n'.join(L))
if __name__ == '__main__':
    main()
