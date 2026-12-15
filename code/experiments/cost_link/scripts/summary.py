# Table S6, links: mean +- s.d. over seeds and paired t-tests.

import glob, os, numpy as np, pandas as pd
from scipy import stats
H = os.environ['PHC_ROOT']
W = os.path.join(H, 'experiments', 'cost_link')
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(W, 'runs', 'cost_*.csv')))], ignore_index=True)
R.to_csv(os.path.join(W, 'per_seed.csv'), index=False)
ms = lambda x: '%.3g ± %.3g' % (x.mean(), x.std(ddof=1))
out = []
for ((ds, mo, ex), g) in R.groupby(['dataset', 'model', 'explainer'], sort=False):
    out.append(dict(dataset=ds, model=mo, explainer=ex, seeds=g.seed.nunique(), pairs=int(g.pairs.iloc[0]), time_ms=ms(g.ms_mean), total_s=ms(g.total_s), fid=ms(g.fid), fid_per_size=ms(g.fid_per_size), fid_per_t_size=ms(g.fid_per_t_size), size_kib='%.1f' % g.size_kib.iloc[0], params_encoder=int(g.params_encoder.iloc[0]), peak_mb='%.0f' % g.gpu_peak_mb.max(), checks_ok=bool(g.check_ok.all())))
S = pd.DataFrame(out)
S.to_csv(os.path.join(W, 'summary.csv'), index=False)
print(S.to_string(index=False))
T = []
for (ds, g) in R.groupby('dataset'):
    ref = g[(g.model == 'PHC-BCos') & (g.explainer == 'ours')].set_index('seed')
    for ((mo, ex), h) in g.groupby(['model', 'explainer']):
        if mo == 'PHC-BCos':
            continue
        h = h.set_index('seed').loc[ref.index]
        for c in ['ms_mean', 'fid', 'fid_per_size', 'fid_per_t_size']:
            T.append(dict(dataset=ds, vs='%s %s' % (mo, ex), metric=c, p=stats.ttest_rel(ref[c], h[c]).pvalue, ours=ref[c].mean(), other=h[c].mean()))
T = pd.DataFrame(T)
T.to_csv(os.path.join(W, 'ttests.csv'), index=False)
print(T.pivot_table(index=['dataset', 'vs'], columns='metric', values='p').to_string(float_format=lambda v: '%.2g' % v))
