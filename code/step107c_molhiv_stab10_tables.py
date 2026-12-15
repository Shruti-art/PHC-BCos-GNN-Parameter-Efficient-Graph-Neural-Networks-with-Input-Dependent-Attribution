# Table II, ogbg-molhiv (10 seeds) and MUTAG: per-seed values and mean +- s.d.

"""Table III, ogbg-molhiv (10 seeds) and MUTAG: per-seed values and mean +- s.d."""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
H = os.environ['PHC_ROOT']
RE = os.path.join(H, 'experiments')
S_OLD = os.path.join(RE, 'stability_v3')
S_NEW = os.path.join(RE, 'molhiv_stab10')
NEW_SEEDS = [5, 6, 7, 8, 9]
ap = argparse.ArgumentParser()
ap.add_argument('--allow-partial', action='store_true')
ap.add_argument('--old-only', action='store_true')
ap.add_argument('--out', default=os.path.join(S_NEW, 'tables'))
A_ = ap.parse_args()
T0 = os.path.abspath(A_.out)
O = os.path.join(T0, 'combined')
OP = os.path.join(T0, 'combined_plain')
for d in (O, OP):
    os.makedirs(d, exist_ok=True)

def chk(f):
    R = pd.read_csv(f)
    if not R.check_ok.astype(bool).all():
        raise SystemExit('check failed in ' + f)
    return R
srcs = [(f, os.path.join(S_OLD, 'ours_frozen', os.path.basename(f))) for f in sorted(glob.glob(os.path.join(S_OLD, 'stab_*_part[0-9].csv')))]
missing = []
if not A_.old_only:
    for s_ in NEW_SEEDS:
        for k in (0, 1, 2):
            b = 'stab_molhiv_seed%d_part%d.csv' % (s_, k)
            (f, fz) = (os.path.join(S_NEW, b), os.path.join(S_NEW, 'ours_frozen', b))
            if os.path.isfile(f) and os.path.isfile(fz):
                srcs.append((f, fz))
            else:
                missing.append(b)
if missing and (not A_.allow_partial):
    raise SystemExit('new parts missing: %s' % missing)
for (f, fz) in srcs:
    base = os.path.basename(f)
    if not os.path.isfile(fz):
        raise SystemExit('missing frozen part ' + fz)
    (P, Z) = (chk(f), chk(fz))
    P.to_csv(os.path.join(OP, base), index=False)
    P.loc[P.explainer == 'ours', 'explainer'] = 'ours_plain'
    Z['explainer'] = 'ours'
    pd.concat([P, Z], ignore_index=True).to_csv(os.path.join(O, base), index=False)
print('merged %d parts (missing new: %d)' % (len(srcs), len(missing)))
rp = subprocess.run([sys.executable, '-u', os.path.join(H, 'step82_stability_v3.py'), '--summarize', '--out', OP, '--tables-dir', OP], capture_output=True, text=True)
open(os.path.join(T0, 'summarize_plain_log.txt'), 'w').write(rp.stdout + '\n' + rp.stderr)
if rp.returncode:
    raise SystemExit('plain summary failed')
r = subprocess.run([sys.executable, '-u', os.path.join(H, 'step82_stability_v3.py'), '--summarize', '--out', O, '--tables-dir', O], capture_output=True, text=True)
print('\n'.join((l for l in r.stdout.splitlines() if 'warn' not in l.lower()))[-1500:])
if r.returncode:
    print(r.stderr[-2000:])
    raise SystemExit('summary failed')
SM = pd.read_csv(os.path.join(O, 'summary.csv'))
R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(O, 'stab_*_part[0-9].csv'))])
bias = R[(R.explainer == 'ours') & (R.condition == 'clean') & (R.model == 'PHC-BCOS')].groupby(['dataset', 'seed']).bias_share.median().groupby('dataset').agg(['mean', 'std'])

def cell(ds, mdl, e, c, fmt='%.2f', pct=False):
    q = SM[(SM.dataset == ds) & (SM.model == mdl) & (SM.explainer == e)]
    if not len(q) or c + '_mean' not in q or q.iloc[0][c + '_mean'] != q.iloc[0][c + '_mean']:
        return 'n/a'
    k = 100.0 if pct else 1.0
    (mu, sd) = (q.iloc[0][c + '_mean'], q.iloc[0][c + '_std'])
    return ('$' + fmt + '{\\pm}' + fmt + '$') % (k * mu, k * (sd if sd == sd else 0.0))
CONDS = [('remove', 0.05), ('remove', 0.1), ('remove', 0.2), ('add', 0.05), ('add', 0.1), ('add', 0.2), ('noise', 0.05), ('noise', 0.1), ('noise', 0.2)]
DSN = {'ogbg-molhiv': 'molhiv', 'MUTAG': 'MUTAG'}

def rowA(ds):
    v = [cell(ds, 'PHC-BCOS', 'ours_plain', 'rho_%s_%g' % (k, l)) for (k, l) in CONDS]
    v += [cell(ds, 'PHC-BCOS', 'ours_plain', 'rho_' + b) for b in ('low', 'mid', 'high')]
    v += [cell(ds, 'PHC-BCOS', 'ours_plain', 'r_deg')]
    return ' & Ours (plain) & ' + ' & '.join(v) + ' \\\\'

def rowB(ds):
    v = [cell(ds, 'PHC-BCOS', 'ours_plain', 'fidp_clean', '%.3f')]
    v += [cell(ds, 'PHC-BCOS', 'ours_plain', 'fidp_%s_0.1' % k, '%.3f') for k in ('remove', 'add', 'noise')]
    v += [cell(ds, 'PHC-BCOS', 'ours_plain', 'compl_clean', '%.3g'), cell(ds, 'PHC-BCOS', 'ours_plain', 'compl_pert', '%.3g'), cell(ds, 'PHC-BCOS', 'ours_plain', 'flips', '%.1f', pct=True)]
    return ' & Ours (plain) & ' + ' & '.join(v) + ' \\\\'
for (t, fn) in (('A', rowA), ('B', rowB)):
    p = os.path.join(O, 'tab_stab_%s.tex' % t)
    (L, out, cur) = (open(p).read().split('\n'), [], None)
    for ln in L:
        for (k, ds) in DSN.items():
            if 'multirow' in ln and k in ln:
                cur = ds
        if cur and ln.strip().startswith('& \\textbf{Ours}'):
            ln = ln.replace('\\textbf{Ours}', '\\textbf{Ours (frozen)}')
            if t == 'B':
                parts = ln.split('&')
                b = bias.loc[cur]
                parts[6] = parts[6].rstrip() + ' (b: $%.2f{\\pm}%.2f$) ' % (b['mean'], b['std'])
                ln = '&'.join(parts)
            out.append(ln)
            out.append(fn(cur))
            continue
        if 'multirow{8}' in ln:
            ln = ln.replace('multirow{8}', 'multirow{9}')
        out.append(ln)
    txt = '\n'.join(out)
    txt = txt.replace('\\label{tab:stab%s}' % t, '\\label{tab:stab%s}' % t)
    cap_add = ' \\emph{Ours (frozen)} is the frozen dynamic-linear attribution (the B-cos scales and LayerNorm $1/\\sigma$ held fixed, as in Table~\\ref{tab:gt}); \\emph{Ours (plain)} is $w\\,\\partial f/\\partial w$ through the model as is.'
    if t == 'B':
        cap_add += ' Completeness of Ours (frozen) is $|\\sum W(x)x + b_{\\mathrm{eff}} - f_c|/|f_c|$; b = bias share $|b_{\\mathrm{eff}}|/|f_c|$.'
    lab = '}\n\\label{tab:stab%s}' % t
    txt = txt.replace(lab, cap_add + lab)
    open(p, 'w').write(txt)
C0 = os.path.join(OP, 'tab_stab_C.tex')
if os.path.isfile(C0):
    open(os.path.join(O, 'tab_stab_C_plain.tex'), 'w').write(open(C0).read())
p = os.path.join(O, 'tab_stab_C.tex')
txt = open(p).read().replace('}\n\\label{tab:stabC}', ' Attribution: ours (frozen); the plain version is in tab\\_stab\\_C\\_plain.}\n\\label{tab:stabC}')
open(p, 'w').write(txt)
print('bias share (ours frozen, PHC-BCos, median per seed):', bias.round(3).to_dict())
print('wrote', O)
open(os.path.join(T0, 'summarize_log.txt'), 'w').write(r.stdout + '\n' + r.stderr)
S10 = pd.read_csv(os.path.join(O, 'summary.csv'))
S5 = pd.read_csv(os.path.join(S_OLD, 'combined', 'summary.csv'))
S10.merge(S5, on=['dataset', 'model', 'explainer'], how='outer', suffixes=('_10seed', '_5seed')).to_csv(os.path.join(T0, 'compare_point7_5_vs_10.csv'), index=False)
T = os.path.join(T0, '_sig_tree')
if os.path.isdir(T):
    shutil.rmtree(T)
os.makedirs(os.path.join(T, 'stability_v3'))
os.symlink(O, os.path.join(T, 'stability_v3', 'combined'))
for d in os.listdir(RE):
    if d not in ('stability_v3',) and (not d.startswith('.')):
        os.symlink(os.path.join(RE, d), os.path.join(T, d))
sys.path.insert(0, H)
import step99g_significance_v2 as G
(G.H, G.O) = (T, os.path.join(T0, 'significance'))
G.main()
SA = pd.read_csv(os.path.join(G.O, 'significance_all.csv'))
tot = SA[SA.result.isin(['W', 'T', 'L'])].groupby(['table', 'dataset']).result.value_counts().unstack(fill_value=0)
tot.to_csv(os.path.join(T0, 'totals_significance.csv'))
with open(os.path.join(T0, 'README.txt'), 'w') as fh:
    fh.write(__doc__ + '\nmerged parts: %d; missing new parts: %s\n' % (len(srcs), missing or 'none'))
    fh.write('molhiv seeds in the tables: %s\n' % sorted(S10[S10.dataset == 'ogbg-molhiv'].get('seeds', pd.Series(dtype=int)).unique().tolist()))
    if A_.allow_partial or A_.old_only:
        fh.write('NOT FINAL (--allow-partial / --old-only)\n')
    fh.write('\nW/T/L totals:\n' + tot.to_string() + '\n')
print(tot.to_string())
