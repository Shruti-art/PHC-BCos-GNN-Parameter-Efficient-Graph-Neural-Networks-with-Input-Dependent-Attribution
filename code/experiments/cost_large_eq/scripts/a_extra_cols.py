# Table IV: Fid, Fid/size and Fid/(time x size) per seed for PROTEINS and ogbg-molhiv.

import os
import numpy as np, pandas as pd
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
O = os.path.join(RE, 'cost_large_eq')

def ms(x):
    x = pd.Series(x, dtype=float).dropna()
    if not len(x):
        return ''
    f = lambda v: '%.3g' % v
    return '%s ± %s' % (f(x.mean()), f(x.std(ddof=1))) if len(x) > 1 else f(x.mean())

def add(D, size_col, suf=''):
    t = D.explain_ms / 1000.0
    s = D[size_col]
    D['fid_plus_per_size' + suf] = D.fid_plus / s
    D['fid_plus_per_time_size' + suf] = D.fid_plus / (t * s)
    D['fid_minus_per_size' + suf] = D.fid_minus / s
    D['fid_minus_per_time_size' + suf] = D.fid_minus / (t * s)
    D['one_minus_fid_minus_per_size' + suf] = (1 - D.fid_minus) / s
    D['one_minus_fid_minus_per_time_size' + suf] = (1 - D.fid_minus) / (t * s)
    return D
NEW = ['fid_plus_per_size', 'fid_plus_per_time_size', 'fid_minus_per_size', 'fid_minus_per_time_size', 'one_minus_fid_minus_per_size', 'one_minus_fid_minus_per_time_size']
md = ['# Extra size-normalised cost columns (cost_large_eq A)', '', 'time = explanation time per graph (s; PGExplainer / IDEA amortised), size = stored model + explainer (KiB).', 'mean ± s.d. over seeds (ddof = 1).  Ours (plain) rows stay in the CSVs and are left out of the tables below.', '']
for name in ('cost_proteins_v2', 'cost_proteins_10', 'cost_molhiv'):
    D = pd.read_csv(os.path.join(RE, name, 'cost_per_seed.csv'))
    D = add(D, 'model_kib')
    D.to_csv(os.path.join(O, 'extra_cols_%s.csv' % name), index=False)
    S = D.groupby('row', sort=False)[['explain_ms', 'model_kib', 'fid_plus', 'fid_minus'] + NEW].agg(ms).reset_index()
    S['seeds'] = D.groupby('row', sort=False).seed.nunique().values
    S.to_csv(os.path.join(O, 'extra_cols_%s_summary.csv' % name), index=False)
    t = S[~S.row.str.contains('plain')]
    md += ['## %s' % name, '', '| row | seeds | time (ms) | size (KiB) | Fid+ | Fid- | Fid+/size | Fid+/(t·size) | Fid-/size | Fid-/(t·size) | (1-Fid-)/size | (1-Fid-)/(t·size) |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    md += ['| %s | %d | %s |' % (r.row, r.seeds, ' | '.join((str(r[c]) for c in ['explain_ms', 'model_kib', 'fid_plus', 'fid_minus'] + NEW))) for (_, r) in t.iterrows()]
    md.append('')
C = pd.read_csv(os.path.join(RE, 'cost_cached', 'cached_per_seed.csv'))
src = {'proteins5': 'cost_proteins_v2', 'proteins10': 'cost_proteins_10', 'molhiv': 'cost_molhiv'}
rowmap = {'B-cos': 'B-cos GCN, Ours (frozen)', 'B-cos (cached)': 'B-cos GCN, Ours (frozen)', 'PHC-BCos': 'PHC-BCos GCN, Ours (frozen)', 'PHC-BCos (cached)': 'PHC-BCos GCN, Ours (frozen)'}
(parts, chk) = ([], [])
for (st, q) in C.groupby('set'):
    ref = pd.read_csv(os.path.join(RE, src[st], 'cost_per_seed.csv'))
    q = q.copy()
    q['ref_row'] = q.row.map(rowmap)
    q = q.merge(ref[['row', 'seed', 'fid_plus', 'fid_minus']].rename(columns={'row': 'ref_row', 'fid_plus': 'fid_plus_ref'}), on=['ref_row', 'seed'], how='left')
    chk.append(dict(set=st, source=src[st], rows=len(q), fid_plus_maxdiff=float((q.fid_plus - q.fid_plus_ref).abs().max())))
    parts.append(q)
C = pd.concat(parts, ignore_index=True)
C['explain_ms'] = C.explain_ms_amortised
C = add(C, 'model_kib')
C = add(C, 'inuse_kib', '_inuse')
C.to_csv(os.path.join(O, 'extra_cols_cost_cached.csv'), index=False)
cols = ['explain_ms', 'model_kib', 'inuse_kib', 'fid_plus', 'fid_minus'] + NEW + [c + '_inuse' for c in NEW]
S = C.groupby(['set', 'row'], sort=False)[cols].agg(ms).reset_index()
S['seeds'] = C.groupby(['set', 'row'], sort=False).seed.nunique().values
S.to_csv(os.path.join(O, 'extra_cols_cost_cached_summary.csv'), index=False)
pd.DataFrame(chk).to_csv(os.path.join(O, 'extra_cols_cost_cached_check.csv'), index=False)
md += ['## cost_cached (Fid- from the matching cost set; Fid+ agreement: %s)' % '; '.join(('%s max |diff| %.1e' % (c['set'], c['fid_plus_maxdiff']) for c in chk)), '', '| set | row | seeds | time (ms) | stored (KiB) | in use (KiB) | Fid+ | Fid- | Fid+/size | Fid+/(t·size) | Fid-/size | Fid-/(t·size) | (1-Fid-)/size | (1-Fid-)/(t·size) | Fid+/size in use | Fid+/(t·size) in use | (1-Fid-)/size in use | (1-Fid-)/(t·size) in use |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for (_, r) in S.iterrows():
    md.append('| %s | %s | %d | %s |' % (r.set, r.row, r.seeds, ' | '.join((str(r[c]) for c in ['explain_ms', 'model_kib', 'inuse_kib', 'fid_plus', 'fid_minus'] + NEW + ['fid_plus_per_size_inuse', 'fid_plus_per_time_size_inuse', 'one_minus_fid_minus_per_size_inuse', 'one_minus_fid_minus_per_time_size_inuse']))))
open(os.path.join(O, 'extra_cols.md'), 'w').write('\n'.join(md) + '\n')
print(pd.DataFrame(chk).to_string(index=False))
