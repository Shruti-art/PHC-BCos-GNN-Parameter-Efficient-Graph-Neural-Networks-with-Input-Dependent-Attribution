# Tables of the Flickr and ogbl-ddi explainer and stability runs (per seed, mean +- s.d., paired t-tests).

import argparse
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
H = os.path.join(os.environ['PHC_ROOT'], 'experiments')
VARS = ['Baseline', 'BCOS', 'PHC-BCOS']
VLAB = {'Baseline': 'Baseline', 'BCOS': 'B-cos', 'PHC-BCOS': 'PHC-BCos'}
ELAB = {'ours_frozen': 'Ours (frozen)', 'ours_plain': 'Ours (plain)', 'saliency': 'Saliency', 'ig': 'IG', 'gnnexp': 'GNNExplainer', 'random': 'Random'}
HIGHER = {'fid_plus': True, 'fid_minus': False, 'spearman': True, 'jaccard': True, 'acc': True}

# Win / tie / loss from a paired t-test (p < 0.05).
def wtl(a, b, metric):
    j = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
    if len(j) < 2:
        return dict(n_seeds=len(j), mean_a=np.nan, mean_b=np.nan, diff=np.nan, p=np.nan, result='n/a')
    d = j.a.mean() - j.b.mean()
    p = float(ttest_rel(j.a, j.b).pvalue) if not np.allclose(j.a, j.b) else 1.0
    better = d > 0 if HIGHER[metric] else d < 0
    return dict(n_seeds=len(j), mean_a=j.a.mean(), mean_b=j.b.mean(), diff=d, p=p, result='T' if not p < 0.05 else 'W' if better else 'L')

def ms(x):
    x = pd.Series(x).dropna()
    if len(x) and x.abs().max() < 0.001 and (x.abs().max() > 0):
        return '%.1e +- %.1e' % (x.mean(), x.std(ddof=1)) if len(x) > 1 else '%.1e' % x.mean()
    return '%.4f +- %.4f' % (x.mean(), x.std(ddof=1)) if len(x) > 1 else '%.4f' % x.mean() if len(x) else '-'

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['flickr', 'ddi', 'collab'])
    ap.add_argument('--root', default=H)
    a = ap.parse_args()
    D = os.path.join(a.root, '%s_expl' % a.dataset)
    O = os.path.join(D, 'tables')
    os.makedirs(O, exist_ok=True)
    pat = re.compile('expl_%s_GCN_(Baseline|BCOS|PHC-BCOS)_s(\\d+)\\.csv$' % a.dataset)
    (parts, excl, chk) = ([], [], [])
    for f in sorted(glob.glob(os.path.join(D, 'expl_%s_GCN_*.csv' % a.dataset))):
        if not pat.search(os.path.basename(f)):
            continue
        R = pd.read_csv(f)
        (mv, ms_) = pat.search(os.path.basename(f)).groups()
        f64 = os.path.join(D, 'frozen_check_f64_%s_%s_s%s.csv' % (a.dataset, mv, ms_))
        if os.path.isfile(f64):
            K = pd.read_csv(f64).iloc[0]
            chk.append(dict(file=os.path.basename(f), frozen_f32_compl_max=R.frozen_check_compl_max.iloc[0], frozen_f32_ok=bool(R.frozen_check_ok.iloc[0]), frozen_f64_compl_max=K.frozen_check_compl_max, frozen_f64_vs_step90_max=K.frozen_check_vs_step90_max, frozen_f64_ok=bool(K.frozen_check_ok), units_f64=K.units))
            R['frozen_check_ok'] = bool(K.frozen_check_ok)
            R['frozen_check_f64_compl_max'] = K.frozen_check_compl_max
            R['check_ok'] = bool(R.gate_ok.iloc[0]) and float(R.identity_max.iloc[0]) < 0.0001 and bool(K.frozen_check_ok)
        if not bool(R.check_ok.iloc[0]):
            excl.append(dict(file=os.path.basename(f), gate_ok=R.gate_ok.iloc[0], identity_max=R.identity_max.iloc[0], frozen_check_ok=R.get('frozen_check_ok', pd.Series([np.nan])).iloc[0], frozen_check_compl_max=R.get('frozen_check_compl_max', pd.Series([np.nan])).iloc[0], frozen_check_vs_step90_max=R.get('frozen_check_vs_step90_max', pd.Series([np.nan])).iloc[0]))
            continue
        parts.append(R)
    pd.DataFrame(excl, columns=['file', 'gate_ok', 'identity_max', 'frozen_check_ok', 'frozen_check_compl_max', 'frozen_check_vs_step90_max']).to_csv(os.path.join(O, 'excluded.csv'), index=False)
    if chk:
        pd.DataFrame(chk).to_csv(os.path.join(O, 'checks_frozen_f32_f64.csv'), index=False)
        open(os.path.join(O, 'NOTES.txt'), 'w').write('Frozen check (task: 3 items, < 1e-5) judged in float64 for ALL runs (user decision 2026-10-15).\nReason: B-cos seed 7 failed in float32 (1.3e-5; a fresh float32 run gave 1.8e-6 -- GPU index_add_ is not\nbit-reproducible); the same 3 items in float64 give 1.6e-15.  float64 check = step97 --f64 --check-only\n(same first 3 units as each job); results per run in checks_frozen_f32_f64.csv.  Runs passing in float64:\n%d / %d.  Every metric in the tables is from the float32 job runs (unchanged).\n' % (sum((c['frozen_f64_ok'] for c in chk)), len(chk)))
    R = pd.concat(parts, ignore_index=True)
    R['flip'] = R.flip.astype(str).str.lower().eq('true')
    R['sub'] = R['sub'].astype(str).str.lower().eq('true')
    met = {'flickr': 'Accuracy', 'ddi': 'Hits@20', 'collab': 'Hits@50'}[a.dataset]
    seeds = R.groupby(['variant', 'seed']).agg(acc=('test_metric', 'first'), params=('params', 'first'), units=('unit', 'nunique'), device=('device', 'first'), exact_sub=('exact_sub', 'mean')).reset_index()
    C = R[R.condition == 'clean']
    rows = []
    for ((v, s, e), g) in C.groupby(['variant', 'seed', 'explainer']):
        for (scope, q) in (('all', g), ('sub', g[g['sub']])):
            if not len(q):
                continue
            r = dict(variant=v, seed=s, explainer=e, scope=scope, n_items=len(q), fid_plus=q.fid_plus.mean(), fid_minus=q.fid_minus.mean())
            if e == 'ours_frozen':
                r.update(compl_frozen=q.compl_frozen.median(), compl_frozen_nob=q.compl_frozen_nob.median())
            if e == 'ours_plain':
                r['compl_plain'] = q.compl_plain.median()
            units = set(q.unit)
            rb = R[(R.variant == v) & (R.seed == s) & (R.explainer == e) & (R.condition == 'robust') & R.unit.isin(units)]
            ok = rb[~rb.flip]
            r.update(rob_spearman=ok.spearman.mean(), rob_jaccard=ok.jaccard.mean(), rob_flip_rate=rb.flip.mean(), rob_n=len(ok))
            rows.append(r)
    PS = pd.DataFrame(rows).merge(seeds, on=['variant', 'seed'])
    PS.to_csv(os.path.join(O, 'expl_per_seed.csv'), index=False)
    P7 = R[R.condition.isin(['remove', 'add', 'noise'])]
    rows7 = []
    for ((v, s, e, cnd, lev), g) in P7.groupby(['variant', 'seed', 'explainer', 'condition', 'level']):
        for (scope, q) in (('all', g), ('sub', g[g['sub']])):
            if not len(q):
                continue
            ok = q[~q.flip]
            cl = C[(C.variant == v) & (C.seed == s) & (C.explainer == e) & C.unit.isin(set(ok.unit))]
            r = dict(variant=v, seed=s, explainer=e, condition=cnd, level=lev, scope=scope, n_items=len(q), n_used=len(ok), flip_rate=q.flip.mean(), spearman=ok.spearman.mean(), jaccard=ok.jaccard.mean(), fid_plus_perturbed=ok.fid_plus.mean(), fid_plus_clean=cl.fid_plus.mean())
            for b in ('low', 'mid', 'high'):
                ob = ok[ok.degree_bin == b]
                (r['spearman_%s' % b], r['jaccard_%s' % b], r['n_%s' % b]) = (ob.spearman.mean(), ob.jaccard.mean(), len(ob))
            rows7.append(r)
    S7 = pd.DataFrame(rows7)
    S7.to_csv(os.path.join(O, 'stability_per_seed.csv'), index=False)
    T2 = []
    for ((v, e, scope), g) in PS.groupby(['variant', 'explainer', 'scope']):
        r = dict(model=VLAB[v], explainer=ELAB.get(e, e), scope=scope, seeds=g.seed.nunique(), n_items=int(g.n_items.iloc[0]) if g.n_items.nunique() == 1 else '%d-%d' % (g.n_items.min(), g.n_items.max()), metric=ms(g.acc), params=int(g.params.iloc[0]), fid_plus=ms(g.fid_plus), fid_minus=ms(g.fid_minus), rob_spearman=ms(g.rob_spearman), rob_jaccard=ms(g.rob_jaccard), rob_flip_rate=ms(g.rob_flip_rate))
        if e == 'ours_frozen':
            r.update(compl_frozen=ms(g.compl_frozen), compl_frozen_nob=ms(g.compl_frozen_nob))
        if e == 'ours_plain':
            r['compl_plain'] = ms(g.compl_plain)
        T2.append(r)
    T2 = pd.DataFrame(T2).rename(columns={'metric': met})
    T2.to_csv(os.path.join(O, 'expl_table.csv'), index=False)
    T7 = []
    for ((v, e, cnd, lev, scope), g) in S7.groupby(['variant', 'explainer', 'condition', 'level', 'scope']):
        r = dict(model=VLAB[v], explainer=ELAB.get(e, e), condition=cnd, level=lev, scope=scope, seeds=g.seed.nunique(), n_items=int(g.n_items.sum() / g.seed.nunique()), spearman=ms(g.spearman), jaccard=ms(g.jaccard), fid_plus_clean=ms(g.fid_plus_clean), fid_plus_perturbed=ms(g.fid_plus_perturbed), flip_rate=ms(g.flip_rate))
        for b in ('low', 'mid', 'high'):
            (r['spearman_%s' % b], r['jaccard_%s' % b]) = (ms(g['spearman_%s' % b]), ms(g['jaccard_%s' % b]))
        T7.append(r)
    T7 = pd.DataFrame(T7)
    T7.to_csv(os.path.join(O, 'stability_table.csv'), index=False)
    W = []
    acc = seeds.pivot(index='seed', columns='variant', values='acc')
    for o in ('Baseline', 'BCOS'):
        if 'PHC-BCOS' in acc and o in acc:
            W.append(dict(kind='model', explainer='-', scope='-', metric='acc', a='PHC-BCos', b=VLAB[o], **wtl(acc['PHC-BCOS'], acc[o], 'acc')))
    for ((e, scope), g) in PS.groupby(['explainer', 'scope']):
        for m in ('fid_plus', 'fid_minus', 'rob_spearman', 'rob_jaccard'):
            pv = g.pivot(index='seed', columns='variant', values=m)
            for o in ('Baseline', 'BCOS'):
                if 'PHC-BCOS' in pv and o in pv:
                    W.append(dict(kind='model', explainer=ELAB.get(e, e), scope=scope, metric=m, a='PHC-BCos', b=VLAB[o], **wtl(pv['PHC-BCOS'], pv[o], m.replace('rob_', ''))))
    for ((v, scope), g) in PS.groupby(['variant', 'scope']):
        for m in ('fid_plus', 'fid_minus', 'rob_spearman', 'rob_jaccard'):
            pv = g.pivot(index='seed', columns='explainer', values=m)
            for ours in ('ours_frozen', 'ours_plain'):
                for o in pv.columns:
                    if o in (ours, 'ours_frozen', 'ours_plain') or ours not in pv or (o == 'random' and m.startswith('rob')):
                        continue
                    W.append(dict(kind='explainer', explainer=VLAB[v], scope=scope, metric=m, a=ELAB[ours], b=ELAB.get(o, o), **wtl(pv[ours], pv[o], m.replace('rob_', ''))))
    for ((cnd, lev, scope), g) in S7.groupby(['condition', 'level', 'scope']):
        for m in ('spearman', 'jaccard'):
            for (e, ge) in g.groupby('explainer'):
                pv = ge.pivot(index='seed', columns='variant', values=m)
                for o in ('Baseline', 'BCOS'):
                    if 'PHC-BCOS' in pv and o in pv:
                        W.append(dict(kind='model_stab', explainer=ELAB.get(e, e), scope=scope, metric='%s %s %.2f' % (m, cnd, lev), a='PHC-BCos', b=VLAB[o], **wtl(pv['PHC-BCOS'], pv[o], m)))
            for (v, gv) in g.groupby('variant'):
                pv = gv.pivot(index='seed', columns='explainer', values=m)
                for ours in ('ours_frozen', 'ours_plain'):
                    for o in pv.columns:
                        if o in ('ours_frozen', 'ours_plain') or ours not in pv:
                            continue
                        W.append(dict(kind='explainer_stab', explainer=VLAB[v], scope=scope, metric='%s %s %.2f' % (m, cnd, lev), a=ELAB[ours], b=ELAB.get(o, o), **wtl(pv[ours], pv[o], m)))
    for (scope, g) in PS.groupby('scope'):
        for m in ('fid_plus', 'fid_minus', 'rob_spearman', 'rob_jaccard'):
            for va in ('PHC-BCOS', 'BCOS'):
                for ours in ('ours_frozen', 'ours_plain'):
                    qa = g[(g.variant == va) & (g.explainer == ours)].set_index('seed')[m]
                    for o in sorted(g[g.variant == 'Baseline'].explainer.unique()):
                        if o in ('ours_frozen', 'ours_plain') or (o == 'random' and m.startswith('rob')):
                            continue
                        qb = g[(g.variant == 'Baseline') & (g.explainer == o)].set_index('seed')[m]
                        W.append(dict(kind='p2_cross', explainer='%s on %s vs Baseline' % (ELAB[ours], VLAB[va]), scope=scope, metric=m, a='%s (%s)' % (ELAB[ours], VLAB[va]), b='%s (Baseline)' % ELAB.get(o, o), **wtl(qa, qb, m.replace('rob_', ''))))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(O, 'wtl.csv'), index=False)
    L = ['# step97 %s -- explainer comparison and stability (GCN; %s; mean +- sd over seeds, ddof=1)' % (a.dataset, met), 'jobs reported: %d; excluded (check failed): %d; seeds per model: %s' % (len(parts), len(excl), seeds.groupby('variant').seed.nunique().to_dict()), 'device: %s; exact 3-hop subgraph share: %.3f' % (sorted(seeds.device.unique()), seeds.exact_sub.mean()), '']
    pd.set_option('display.width', 250)
    pd.set_option('display.max_colwidth', 40)
    L += ['## Explainer comparison', T2.to_string(index=False), '', '## Stability (all-unit scope)', T7[T7.scope == 'all'].drop(columns=['scope']).to_string(index=False), '', '## W/T/L totals', W.groupby(['kind', 'a', 'b']).result.value_counts().unstack(fill_value=0).to_string()]
    open(os.path.join(O, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:4]))
    print('wrote', O)
if __name__ == '__main__':
    main()
