# Table II, MUTAG 10 seeds: per-seed values and mean +- s.d.

"""Table III, MUTAG 10 seeds: per-seed values and mean +- s.d."""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
M = os.path.join(RE, 'mutag10_cpu')
PY = sys.executable
SEEDS = [7, 42, 123, 999, 2024, 11, 13, 17, 19, 3407]

def ok_csv(f):
    try:
        R = pd.read_csv(f)
    except Exception:
        return None
    return R if 'check_ok' in R and R.check_ok.astype(bool).all() else None

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--out', default=os.path.join(M, 'tables'))
    a = ap.parse_args()
    O = os.path.abspath(a.out)
    os.makedirs(O, exist_ok=True)
    log = []
    (rows, missing) = ([], [])
    for s in SEEDS:
        for mo in ('Baseline', 'BCOS', 'PHC-BCOS'):
            for (sub, tag, ren) in (('two_ds', '', {'ours': 'ours_plain'}), ('two_ds_frozen', '_oursfrozen', {'ours_frozen': 'ours'}), ('random', '', None)):
                if sub == 'two_ds_frozen' and mo == 'Baseline':
                    continue
                f = os.path.join(M, sub, 'job_MUTAG_seed%d_%s%s.csv' % (s, mo, tag))
                R = ok_csv(f)
                if R is None:
                    missing.append(os.path.relpath(f, M))
                    continue
                if sub == 'random':
                    R = R[R.method == 'random']
                R = R.copy()
                if ren:
                    R['method'] = R.method.replace(ren)
                rows.append(R)
    if missing and (not a.allow_partial):
        raise SystemExit('explainer jobs missing / check failed: %s' % missing)
    D = pd.concat(rows, ignore_index=True).drop_duplicates(['model', 'method', 'seed'], keep='last')
    for (s, g) in D.groupby('seed'):
        g.to_csv(os.path.join(O, 'two_ds_MUTAG_seed%d.csv' % s), index=False)
    met = ['acc', 'auc', 'fid_plus', 'fid_minus', 'compl', 'rho', 'jac']
    S10 = D.groupby(['model', 'method']).agg(seeds=('seed', 'nunique'), **{m + '_mean': (m, 'mean') for m in met}, **{m + '_sd': (m, lambda x: x.std(ddof=1)) for m in met}).reset_index()
    S10.to_csv(os.path.join(O, 'summary_expl_10seed.csv'), index=False)
    S5 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(RE, 'two_ds', 'combined', 'two_ds_MUTAG_seed*.csv'))])
    S5 = S5.groupby(['model', 'method']).agg(seeds5=('seed', 'nunique'), **{m + '_mean5': (m, 'mean') for m in met}).reset_index()
    C2 = S10.merge(S5, on=['model', 'method'], how='outer')
    C2.to_csv(os.path.join(O, 'compare_expl_5_vs_10.csv'), index=False)
    log.append('explainer comparison: %d per-seed rows, %d seeds, missing %d' % (len(D), D.seed.nunique(), len(missing)))
    PC = os.path.join(O, 'stab_combined')
    os.makedirs(PC, exist_ok=True)
    miss7 = []
    for s in SEEDS:
        for k in (0, 1, 2):
            base = 'stab_MUTAG_seed%d_part%d.csv' % (s, k)
            (P, Z) = (ok_csv(os.path.join(M, 'stability', base)), ok_csv(os.path.join(M, 'stability_frozen', base)))
            if P is None or Z is None:
                miss7.append(base)
                continue
            P.loc[P.explainer == 'ours', 'explainer'] = 'ours_plain'
            Z['explainer'] = 'ours'
            pd.concat([P, Z], ignore_index=True).to_csv(os.path.join(PC, base), index=False)
    if miss7 and (not a.allow_partial):
        raise SystemExit('stability parts missing / check failed: %s' % miss7)
    r = subprocess.run([PY, '-u', os.path.join(H, 'step100d_stab_m10.py'), '--summarize', '--out', PC, '--tables-dir', PC], capture_output=True, text=True)
    open(os.path.join(O, 'stability_summarize_log.txt'), 'w').write(r.stdout + '\n' + r.stderr)
    if r.returncode:
        raise SystemExit('stability summarize failed, see stability_summarize_log.txt')
    S7 = pd.read_csv(os.path.join(PC, 'summary.csv'))
    S7 = S7[S7.dataset == 'MUTAG']
    O7 = pd.read_csv(os.path.join(RE, 'stability_v3', 'combined', 'summary.csv'))
    O7 = O7[O7.dataset == 'MUTAG']
    key = ['dataset', 'model', 'explainer']
    C7 = S7.merge(O7, on=key, how='outer', suffixes=('_10seed', '_5seed'))
    C7.to_csv(os.path.join(O, 'compare_point7_5_vs_10.csv'), index=False)
    log.append('stability: parts merged %d, missing %d' % (len(glob.glob(os.path.join(PC, 'stab_*_part*.csv'))), len(miss7)))
    T = os.path.join(O, '_sig_tree')
    if os.path.isdir(T):
        shutil.rmtree(T)
    os.makedirs(os.path.join(T, 'two_ds', 'combined'))
    for f in glob.glob(os.path.join(RE, 'two_ds', 'combined', 'two_ds_molhiv_seed*.csv')):
        os.symlink(f, os.path.join(T, 'two_ds', 'combined', os.path.basename(f)))
    for f in glob.glob(os.path.join(O, 'two_ds_MUTAG_seed*.csv')):
        os.symlink(f, os.path.join(T, 'two_ds', 'combined', os.path.basename(f)))
    os.symlink(os.path.join(RE, 'two_ds', 'per_seed'), os.path.join(T, 'two_ds', 'per_seed'))
    for d in ('two_ds_mutag', 'flickr_expl'):
        os.symlink(os.path.join(RE, d), os.path.join(T, d))
    os.makedirs(os.path.join(T, 'stability_v3', 'combined'))
    old = pd.read_csv(os.path.join(RE, 'stability_v3', 'combined', 'per_seed_values.csv'))
    new = pd.read_csv(os.path.join(PC, 'per_seed_values.csv'))
    pd.concat([old[old.dataset != 'MUTAG'], new[new.dataset == 'MUTAG']]).to_csv(os.path.join(T, 'stability_v3', 'combined', 'per_seed_values.csv'), index=False)
    os.symlink(os.path.join(RE, 'stability_v3', 'combined', 'per_seed_values_molhiv_first10.csv'), os.path.join(T, 'stability_v3', 'combined', 'per_seed_values_molhiv_first10.csv'))
    sys.path.insert(0, H)
    import step99g_significance_v2 as G
    (G.H, G.O) = (T, os.path.join(T, 'significance_out'))
    G.main()
    A = pd.read_csv(os.path.join(G.O, 'significance_all.csv'))
    A = A[A.dataset == 'MUTAG']
    A.to_csv(os.path.join(O, 'significance_MUTAG_10seed.csv'), index=False)
    for f in glob.glob(os.path.join(G.O, 'sig_*_MUTAG*.csv')):
        shutil.copy(f, os.path.join(O, os.path.basename(f)))
    tot = A[A.result.isin(['W', 'T', 'L'])].groupby('table').result.value_counts().unstack(fill_value=0)
    tot.to_csv(os.path.join(O, 'totals_MUTAG_10seed.csv'))
    acc = pd.read_csv(os.path.join(M, 'test_acc_10seeds.csv')) if os.path.isfile(os.path.join(M, 'test_acc_10seeds.csv')) else None
    with open(os.path.join(O, 'README.txt'), 'w') as fh:
        fh.write(__doc__ + '\n' + '\n'.join(log) + '\n\nW/T/L totals (Ours (frozen) PHC-BCos vs each row, MUTAG 10 seeds):\n' + tot.to_string() + '\n')
        if acc is not None:
            fh.write('\n10-seed test accuracy:\n' + acc.groupby('model').acc.agg(['count', 'mean', lambda x: x.std(ddof=1)]).round(4).to_string() + '\n')
        if a.allow_partial:
            fh.write('\nPARTIAL BUILD (--allow-partial): missing %s\n' % (missing + miss7))
    print('\n'.join(log))
    print(tot.to_string())
    print('wrote', O)
if __name__ == '__main__':
    main()
