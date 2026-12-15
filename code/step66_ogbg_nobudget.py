# ogbg-molhiv, GCN, GAT and GraphSAGE: picks (n, B) per variant by best validation ROC-AUC of the sweep (no parameter
# budget), trains 10 seeds and reports mean +- s.d.

from __future__ import print_function
import argparse
import os
import shutil
import sys
import time
import numpy as np
SEPT = os.path.expanduser(os.environ['PHC_ROOT'] + '/additional-eval/ogbg-level')

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['select', 'train', 'report'])
    ap.add_argument('--backbone', default='all')
    ap.add_argument('--variant', default='all')
    ap.add_argument('--sept', default=SEPT)
    ap.add_argument('--out', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/ogbg_nobudget/ogbg-level'))
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--seed-from', type=int, default=0)
    ap.add_argument('--seed-to', type=int, default=None, help='last seed (inclusive) of this job; lets one config be split over several parallel jobs')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--epochs', type=int, default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.sept)
    import torch
    torch.set_num_threads(a.threads)
    import pandas as pd
    import ogbg_experiments as E
    out = os.path.abspath(a.out)
    if os.path.abspath(a.sept) in (out, os.path.dirname(out)):
        raise SystemExit('refusing to write into the September folder')
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    if not os.path.exists(os.path.join(out, 'data')):
        os.symlink(os.path.join(a.sept, 'data'), os.path.join(out, 'data'))
    BBS = E.BACKBONES if a.backbone == 'all' else [a.backbone]
    cfg_path = os.path.join(out, 'selected_configs.csv')
    if a.stage == 'select':
        sw = pd.concat([pd.read_csv(os.path.join(a.sept, 'sweep_%s.csv' % b)) for b in E.BACKBONES])
        summ = sw.groupby(['backbone', 'variant', 'n', 'B'], as_index=False).agg(val_auc=('val_auc', 'mean'), val_sd=('val_auc', 'std'), test_auc=('test_auc', 'mean'), params_model=('params_model', 'first'), runs=('seed', 'count'))
        rows = []
        for ((b, v), g) in summ.groupby(['backbone', 'variant']):
            best = g.loc[g.val_auc.idxmax()]
            base = summ[(summ.backbone == b) & (summ.variant == 'Baseline')]
            rows.append(dict(backbone=b, variant=v, n=int(best.n), B=float(best.B), sweep_val_auc=best.val_auc, sweep_runs=int(best.runs), params_model=int(best.params_model), params_pct=100.0 * best.params_model / float(base.params_model.iloc[0])))
        sel = pd.DataFrame(rows)
        sel.to_csv(cfg_path, index=False)
        summ.to_csv(os.path.join(out, 'sweep_summary_by_config.csv'), index=False)
        print('selection: best mean validation AUC over the September sweep, no budget\n')
        print(sel.round(4).to_string(index=False))
        old = pd.read_csv(os.path.join(a.sept, 'reselected_configs.csv'))
        m = sel.merge(old, on=['backbone', 'variant'], how='left', suffixes=('', '_sept'))
        print('\nchanged vs the September (25% budget) selection:')
        for (_, r) in m.iterrows():
            if r.n_sept != r.n_sept:
                note = 'NEW (excluded in Sept by the budget)'
            elif int(r.n_sept) == r.n and abs(float(r.B_sept) - r.B) < 1e-09:
                note = 'same as Sept'
            else:
                note = 'NEW (Sept: n=%d B=%s)' % (int(r.n_sept), r.B_sept)
            print('  %-9s %-9s n=%-2d B=%-4s  %s' % (r.backbone, r.variant, r.n, r.B, note))
        return 0
    sel = pd.read_csv(cfg_path)
    if a.stage == 'train':
        (dataset, loaders, evaluator, pos_weight) = E.load_data(os.path.dirname(out))
        for b in BBS:
            for (_, c) in sel[sel.backbone == b].iterrows():
                (v, n, B) = (c.variant, int(c.n), float(c.B))
                if a.variant != 'all' and v != a.variant:
                    continue
                s_hi = a.seeds - 1 if a.seed_to is None else a.seed_to
                csv_path = os.path.join(out, 'final_%s_%s_s%d-%d.csv' % (b, v, a.seed_from, s_hi))
                prev = pd.read_csv(csv_path) if os.path.isfile(csv_path) else None
                done = set() if prev is None else set(prev.seed.astype(int))
                rows = [] if prev is None else prev.to_dict('records')
                fin = pd.read_csv(os.path.join(a.sept, 'final_%s.csv' % b))
                fin = fin[(fin.variant == v) & (fin.n == n) & ((fin.B - B).abs() < 1e-09)]
                if len(fin):
                    (src, src_name) = (fin, 'sept_final')
                else:
                    sw = pd.read_csv(os.path.join(a.sept, 'sweep_%s.csv' % b))
                    src = sw[(sw.variant == v) & (sw.n == n) & ((sw.B - B).abs() < 1e-09)]
                    src_name = 'sept_sweep'
                print('\n=== %s %s n=%d B=%s ===' % (b, v, n, B))
                for seed in range(a.seed_from, s_hi + 1):
                    if seed in done:
                        continue
                    tag = '%s_%s_n%d_B%s_s%d' % (b, v, n, str(B).replace('.', 'p'), seed)
                    dst = os.path.join(out, 'checkpoints', tag + '.pt')
                    s_row = src[src.seed == seed]
                    s_ck = os.path.join(a.sept, 'checkpoints', tag + '.pt')
                    reuse = len(s_row) > 0 and os.path.isfile(s_ck)
                    if reuse:
                        shutil.copy2(s_ck, dst)
                        r = s_row.iloc[0].to_dict()
                        r['source'] = src_name
                        r['checkpoint'] = os.path.basename(dst)
                        print('  seed %d  copied from %s  val %.4f  test %.4f' % (seed, r['source'], r['val_auc'], r['test_auc']))
                    else:
                        t0 = time.time()
                        r = E.train_one(v, b, n, B, seed, loaders, evaluator, pos_weight, dst, max_epochs=a.epochs or E.MAX_EPOCHS)
                        r['source'] = 'trained_' + str(E.DEVICE)
                        print('    trained in %.1f min' % ((time.time() - t0) / 60))
                    rows.append(r)
                    pd.DataFrame(rows).to_csv(csv_path, index=False)
                print('  written', csv_path)
        return 0
    if a.stage == 'report':
        import glob
        from scipy import stats
        D = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out, 'final_*_*_s*.csv'))])
        D = D.drop_duplicates(subset=['backbone', 'variant', 'n', 'B', 'seed'])
        D.to_csv(os.path.join(out, 'final_all.csv'), index=False)
        print('ogbg-molhiv, no budget, 10 seeds (mean +- sd, ddof=1)\n')
        for (b, g) in D.groupby('backbone'):
            bq = g[g.variant == 'Baseline']
            base = float(bq.params_model.iloc[0]) if len(bq) else float('nan')
            for v in E.M.VARIANTS:
                q = g[g.variant == v]
                if not len(q):
                    print('  %-9s %-9s  missing' % (b, v))
                    continue
                print('  %-9s %-9s n=%-2d B=%-4s seeds %2d  AUC %.4f +- %.4f  AP %.4f +- %.4f  params %6d (%.0f%%)  sources %s' % (b, v, q.n.iloc[0], q.B.iloc[0], len(q), q.test_auc.mean(), q.test_auc.std(), q.test_ap.mean(), q.test_ap.std(), q.params_model.iloc[0], 100.0 * q.params_model.iloc[0] / base, dict(q.source.value_counts())))
            p = g[g.variant == 'PHC-BCOS'].sort_values('seed')
            for v in ('Baseline', 'PHC', 'BCOS'):
                q = g[g.variant == v].sort_values('seed')
                if len(p) == len(q) and len(p) > 2:
                    (t, pv) = stats.ttest_rel(p.test_auc.values, q.test_auc.values)
                    print('     PHC-BCOS vs %-8s  diff %+.4f  p=%.3f' % (v, p.test_auc.mean() - q.test_auc.mean(), pv))
        return 0
if __name__ == '__main__':
    sys.exit(main())
