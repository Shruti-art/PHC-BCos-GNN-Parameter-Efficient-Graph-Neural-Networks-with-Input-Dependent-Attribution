# Table II: combines the explainer runs and the exact-split runs into one table.

import glob
import os
import subprocess
import sys
import numpy as np
import pandas as pd
H = os.environ['PHC_ROOT']
S = os.path.join(H, 'experiments', 'stability_v3')
O = os.path.join(S, 'combined')
os.makedirs(O, exist_ok=True)
for f in sorted(glob.glob(os.path.join(S, 'stab_*_part[0-9].csv'))):
    base = os.path.basename(f)
    P = pd.read_csv(f)
    fz = os.path.join(S, 'ours_frozen', base)
    if not os.path.isfile(fz):
        raise SystemExit('missing frozen part ' + fz)
    Z = pd.read_csv(fz)
    if not (P.check_ok.all() and Z.check_ok.all()):
        raise SystemExit('check failed in ' + base)
    P.loc[P.explainer == 'ours', 'explainer'] = 'ours_plain'
    Z['explainer'] = 'ours'
    pd.concat([P, Z], ignore_index=True).to_csv(os.path.join(O, base), index=False)
print('merged %d parts' % len(glob.glob(os.path.join(O, 'stab_*_part[0-9].csv'))))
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
C0 = os.path.join(S, 'tab_stab_C.tex')
if os.path.isfile(C0):
    open(os.path.join(O, 'tab_stab_C_plain.tex'), 'w').write(open(C0).read())
p = os.path.join(O, 'tab_stab_C.tex')
txt = open(p).read().replace('}\n\\label{tab:stabC}', ' Attribution: ours (frozen); the plain version is in tab\\_stab\\_C\\_plain.}\n\\label{tab:stabC}')
open(p, 'w').write(txt)
print('bias share (ours frozen, PHC-BCos, median per seed):', bias.round(3).to_dict())
print('wrote', O)
