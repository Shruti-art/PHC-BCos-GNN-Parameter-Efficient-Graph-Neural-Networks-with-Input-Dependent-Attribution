# Helper code for table.py.

import glob, os
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(RE, 'time_phcbcos_orig')
M = ['fid_plus_per_size', 'fid_plus_per_time_size', 'fid_minus_per_size', 'fid_minus_per_time_size', 'one_minus_fid_minus_per_size', 'one_minus_fid_minus_per_time_size']

def ms(x, f='%.4g'):
    x = pd.Series(x, dtype=float).dropna()
    return '' if not len(x) else (f + ' ± ' + f) % (x.mean(), x.std(ddof=1)) if len(x) > 1 else f % x.mean()

def mdt(df):
    c = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(map(str, c)) + ' |', '|' + '---|' * len(c)] + ['| ' + ' | '.join((str(v) for v in r)) + ' |' for r in df.itertuples(index=False)])

def load(pat, label):
    D = pd.concat([pd.read_csv(f) for f in glob.glob(pat) if 'smoke' not in f], ignore_index=True)
    D = D[D.explainer == 'ours'].copy()
    D['row'] = label
    return D
orig = load(os.path.join(O, 'C', '*', 'cost_*PHC-BCOS*_s*.csv'), 'PHC-BCos original')
wid = load(os.path.join(RE, 'cost_large_eq_gpu', 'C', '*', 'cost_*PHC-BCOS*_s*.csv'), 'PHC-BCos widened')
bc = load(os.path.join(RE, 'cost_large_eq_gpu', 'C', '*', 'cost_*_BCOS-GCN_s*.csv'), 'B-cos')
D = pd.concat([orig, wid, bc], ignore_index=True)
D['size_mib'] = D.size_kib / 1024.0
t = D.explain_ms_amortised / 1000.0
s = D.size_mib
D['fid_plus_per_size'] = D.fid_plus / s
D['fid_plus_per_time_size'] = D.fid_plus / (t * s)
D['fid_minus_per_size'] = D.fid_minus / s
D['fid_minus_per_time_size'] = D.fid_minus / (t * s)
D['one_minus_fid_minus_per_size'] = (1 - D.fid_minus) / s
D['one_minus_fid_minus_per_time_size'] = (1 - D.fid_minus) / (t * s)
D.to_csv(os.path.join(O, 'per_seed.csv'), index=False)
ck = []
for (_, r) in orig[orig.scope == 'all100'].iterrows():
    ds = 'arxiv' if 'arxiv' in r.dataset else 'flickr'
    f = pd.read_csv(os.path.join(RE, 'frozen_variants', ds, 'frozen_%s_GCN_PHC-BCOS_s%d.csv' % (ds, r.seed))).iloc[0]
    ck.append(dict(dataset=ds, seed=r.seed, d_fid_plus=abs(r.fid_plus - f.fid_plus_edge), d_fid_minus=abs(r.fid_minus - f.fid_minus_edge), compl=r.compl_frozen_max, gate_ok=bool(r.gate_ok)))
CK = pd.DataFrame(ck)
CK.to_csv(os.path.join(O, 'checks.csv'), index=False)
cols = ['test_acc', 'params', 'size_mib', 'fid_plus', 'fid_minus', 'explain_ms_amortised', 'gpu_peak_mib'] + M
T = D.groupby(['dataset', 'scope', 'row'], sort=False)[cols].agg(ms).reset_index()
T['seeds'] = D.groupby(['dataset', 'scope', 'row'], sort=False).seed.nunique().values
T.to_csv(os.path.join(O, 'table.csv'), index=False)
W = []
for ((ds, sc), q) in D.groupby(['dataset', 'scope']):
    P = q.pivot_table(index='seed', columns='row', values=['fid_plus', 'fid_minus', 'explain_ms_amortised'] + M)
    for m in ['fid_plus', 'fid_minus', 'explain_ms_amortised'] + M:
        (a, b) = (P[m, 'PHC-BCos original'], P[m, 'PHC-BCos widened'])
        j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
        p = float(ttest_rel(j.a, j.b).pvalue) if len(j) > 1 else np.nan
        hi = not (m.startswith('fid_minus') or m == 'explain_ms_amortised')
        W.append(dict(dataset=ds, scope=sc, metric=m, original=j.a.mean(), widened=j.b.mean(), p=p, result='T' if not p < 0.05 else 'W' if (j.a.mean() > j.b.mean()) == hi else 'L', seeds=len(j)))
W = pd.DataFrame(W)
W.to_csv(os.path.join(O, 'wtl.csv'), index=False)
md = ['# time_phcbcos_orig -- original vs widened PHC-BCos vs B-cos (GCN, Ours read-out, GPU)', '', 'size in MiB, time in s per node; mean ± s.d. over seeds (ddof = 1); W/T/L = original vs widened, paired t-test (p < 0.05),', 'higher better except Fid-, Fid-/size, Fid-/(t·size) and time.', '', 'Checks (original): max |Fid+ - frozen_variants| %.1e, max |Fid- - frozen_variants| %.1e, max completeness %.1e, gate ok %d/%d.' % (CK.d_fid_plus.max(), CK.d_fid_minus.max(), CK.compl.max(), int(CK.gate_ok.sum()), len(CK)), '', mdt(T), '', 'W/T/L original vs widened:', '', mdt(W.assign(original=W.original.map('%.4g'.__mod__), widened=W.widened.map('%.4g'.__mod__), p=W.p.map('%.3g'.__mod__))), '']
mc = os.path.join(O, 'manifest_check.txt')
if os.path.isfile(mc):
    md += [open(mc).read().splitlines()[0], '']
open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print(CK.describe().loc[['max']].to_string())
print(W[W.metric.isin(['fid_plus', 'explain_ms_amortised', 'fid_plus_per_time_size'])].to_string(index=False))
