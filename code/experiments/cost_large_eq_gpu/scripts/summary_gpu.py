# Table S6, ogbn-arxiv and Flickr: per-seed time, size and Fid.

import glob, os
import numpy as np, pandas as pd
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
(C0, G0) = (os.path.join(RE, 'cost_large_eq'), os.path.join(RE, 'cost_large_eq_gpu'))

def ms(x, f='%.3g'):
    x = pd.Series(x, dtype=float).dropna()
    return '' if not len(x) else (f + ' ± ' + f) % (x.mean(), x.std(ddof=1)) if len(x) > 1 else f % x.mean()

def vk(v):
    v = str(v).upper()
    return 'PHC-BCos' if v.startswith('PHC-BCOS') else 'PHC' if v.startswith('PHC') else 'B-cos' if v.startswith('BCOS') else 'Baseline'

def mdt(df):
    cols = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join((str(v) for v in r)) + ' |' for r in df.itertuples(index=False)])
md = ['# cost_large_eq -- CPU vs GPU (GPU timing column)', '', 'Same models for C (Baseline / B-cos main-table checkpoints; PHC / PHC-BCos = the CPU-trained equal-size checkpoints), same items,', 'explainers and seeds.  GPU timing: cuda.synchronize() around each timer, one cost job per GPU.  B on GPU = new checkpoints', '(training time / accuracy comparison only).  mean ± s.d. over seeds (ddof = 1).', '']
rd = lambda root: pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(root, 'B', '*', 'train_*_s*.csv')) if 'smoke' not in f], ignore_index=True)
try:
    (Bc, Bg) = (rd(C0), rd(G0))
    rows = []
    for ((ds, v), q) in Bc.groupby(['dataset', 'variant']):
        g = Bg[(Bg.dataset == ds) & (Bg.variant == v)]
        rows.append(dict(dataset=ds, model=vk(v), hidden=int(q.hidden.iloc[0]), params=int(q.params.iloc[0]), seeds_cpu=q.seed.nunique(), seeds_gpu=g.seed.nunique(), test_acc_cpu=ms(q.test_acc, '%.4f'), test_acc_gpu=ms(g.test_acc, '%.4f'), epochs_cpu=ms(q.epochs_run, '%.0f'), epochs_gpu=ms(g.epochs_run, '%.0f'), s_per_epoch_cpu=ms(q.s_per_epoch), s_per_epoch_gpu=ms(g.s_per_epoch), train_min_cpu=ms(q.train_s / 60), train_min_gpu=ms(g.train_s / 60), gpu_peak_mb=ms(g.gpu_peak_mb, '%.0f')))
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(G0, 'B_cpu_gpu.csv'), index=False)
    md += ['## B -- equal-size training, CPU vs GPU', '', mdt(B), '']
except ValueError:
    md += ['## B -- no results', '']
rc = lambda root: pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(root, 'C', '*', 'cost_*_s*.csv')) if 'smoke' not in f], ignore_index=True)
try:
    (Cc, Cg) = (rc(C0), rc(G0))
    key = ['dataset', 'variant', 'seed', 'explainer', 'scope']
    M = Cg.merge(Cc[key + ['fid_plus', 'fid_minus', 'explain_ms_amortised', 'total_s', 'peak_mib']], on=key, suffixes=('_gpu', '_cpu'))
    M['model'] = M.variant.map(vk)
    M['dfid_plus'] = (M.fid_plus_gpu - M.fid_plus_cpu).abs()
    M['dfid_minus'] = (M.fid_minus_gpu - M.fid_minus_cpu).abs()
    M['speedup'] = M.explain_ms_amortised_cpu / M.explain_ms_amortised_gpu
    M['fid_plus_per_s_cpu'] = M.fid_plus_cpu / (M.explain_ms_amortised_cpu / 1000)
    M['fid_plus_per_s_gpu'] = M.fid_plus_gpu / (M.explain_ms_amortised_gpu / 1000)
    M = M[~((M.explainer == 'ours') & M.model.isin(['Baseline', 'PHC']))]
    M.to_csv(os.path.join(G0, 'C_cpu_gpu_per_seed.csv'), index=False)
    order = {'ours': 0, 'saliency': 1, 'ig': 2, 'gnnexp': 3, 'pgexp': 4, 'random': 5}
    mo = {'Baseline': 0, 'PHC': 1, 'B-cos': 2, 'PHC-BCos': 3}
    for (ds, q) in M.groupby('dataset'):
        S = q.groupby(['scope', 'explainer', 'model']).agg(seeds=('seed', 'nunique'), ms_cpu=('explain_ms_amortised_cpu', ms), ms_gpu=('explain_ms_amortised_gpu', ms), speedup=('speedup', ms), total_s_cpu=('total_s_cpu', ms), total_s_gpu=('total_s_gpu', ms), peak_ram_mib_cpu=('peak_mib_cpu', ms), peak_gpu_mib=('gpu_peak_mib', ms), fid_plus=('fid_plus_cpu', ms), fid_minus=('fid_minus_cpu', ms), max_dfid_plus=('dfid_plus', 'max'), max_dfid_minus=('dfid_minus', 'max'), fid_plus_per_s_cpu=('fid_plus_per_s_cpu', ms), fid_plus_per_s_gpu=('fid_plus_per_s_gpu', ms)).reset_index()
        S['o'] = S.explainer.map(order) * 10 + S.model.map(mo)
        S = S.sort_values(['scope', 'o']).drop(columns='o')
        S['max_dfid_plus'] = S.max_dfid_plus.map(lambda v: '%.1e' % v)
        S['max_dfid_minus'] = S.max_dfid_minus.map(lambda v: '%.1e' % v)
        S.to_csv(os.path.join(G0, 'C_cpu_gpu_%s.csv' % ds), index=False)
        md += ['## C -- %s: explanation time CPU vs GPU (same models, items, seeds)' % ds, '', 'Fid columns = the CPU table; max_dfid = largest |GPU - CPU| over seeds (deterministic explainers ~1e-6; PGExplainer is retrained on GPU and differs).', '', mdt(S), '']
except ValueError:
    md += ['## C -- no results', '']
mc = os.path.join(G0, 'manifest_check.txt')
if os.path.isfile(mc):
    md += ['## Existing results', '', open(mc).read().splitlines()[0], '']
open(os.path.join(G0, 'summary.md'), 'w').write('\n'.join(md) + '\n')
print('summary written')
