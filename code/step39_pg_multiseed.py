# PGExplainer, exact split and GNNExplainer on the same graphs; also loads the graph training code.

from __future__ import print_function
import argparse
import ast
import math
import os
import sys
import time
import types
import numpy as np
import torch
SEEDS = [123, 777, 999, 2024, 42, 1234, 2025, 7, 555, 31337]
VARIANTS = {'GCN': ['Baseline-GCN', 'PHC-GCN', 'BCOS-GCN', 'PHC-BCOS-GCN'], 'SAGE': ['Baseline-GraphSAGE', 'PHC-GraphSAGE', 'BCOS-GraphSAGE', 'PHC-BCOS-GraphSAGE'], 'GAT': ['BaselineGAT', 'PHCGAT', 'BCosGAT', 'PHBCosGAT']}
BCOS = {'BCOS-GCN', 'PHC-BCOS-GCN', 'BCOS-GraphSAGE', 'PHC-BCOS-GraphSAGE', 'BCosGAT', 'PHBCosGAT'}
FILES = {'GCN': 'gcn-graph.py', 'SAGE': 'graphSAGE1.py', 'GAT': 'gat-graph.py'}
KEEP = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign, ast.Try)

# Definitions only, REGISTERED in sys.modules so find_aggs works.
def load_harness(path, label):
    tree = ast.parse(open(path).read(), filename=path)
    name = 'h39_' + label
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    ns = mod.__dict__
    for node in tree.body:
        if not isinstance(node, KEEP):
            continue
        m = ast.Module(body=[node], type_ignores=[])
        ast.fix_missing_locations(m)
        try:
            exec(compile(m, path, 'exec'), ns)
        except Exception:
            pass
    return (ns, sorted((k for k in ns if k.endswith('_agg') and callable(ns.get(k)))))

class Graph(object):

    def __init__(self, x, edge_index, batch, y=None):
        (self.x, self.edge_index, self.batch, self.y) = (x, edge_index, batch, y)

    @property
    def num_nodes(self):
        return int(self.x.shape[0])

    def keys(self):
        return ['x', 'edge_index', 'batch', 'y']

# Two-sided p for Student t, no scipy.
def t_two_sided_p(t, df):
    if df <= 0 or t != t:
        return float('nan')
    if not np.isfinite(t):
        return 0.0
    if t == 0.0:
        return 1.0
    x = df / float(df + t * t)
    (a, b) = (0.5 * df, 0.5)

    def betacf(a, b, x):
        (qab, qap, qam) = (a + b, a + 1.0, a - 1.0)
        (c, d) = (1.0, 1.0 - qab * x / qap)
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
            de = d * c
            h *= de
            if abs(de - 1.0) < 3e-16:
                break
        return h
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        ib = math.exp(lb) * betacf(a, b, x) / a
    else:
        ib = 1.0 - math.exp(lb) * betacf(b, a, 1.0 - x) / b
    return float(min(1.0, max(0.0, ib)))

def paired(a, b):
    (a, b) = (np.asarray(a, float), np.asarray(b, float))
    ok = ~(np.isnan(a) | np.isnan(b))
    (a, b) = (a[ok], b[ok])
    n = a.size
    if n < 2:
        return None
    d = a - b
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    if se > 0:
        t = float(d.mean() / se)
    elif d.mean() == 0:
        t = 0.0
    else:
        t = float('inf') if d.mean() > 0 else float('-inf')
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 2.262)
    return {'n': n, 'mean': float(d.mean()), 'sd': sd, 'lo': float(d.mean() - tcrit * se), 'hi': float(d.mean() + tcrit * se), 't': t, 'p': t_two_sided_p(abs(t), n - 1), 'wins': int((d > 0).sum())}

def ms(v):
    v = np.array([x for x in v if x is not None and x == x], dtype=float)
    if v.size == 0:
        return '-'
    if v.size == 1:
        return '%.4f (1 seed)' % v[0]
    return '%.4f +- %.4f' % (v.mean(), v.std(ddof=1))

def bar(t, ch='='):
    print('')
    print(ch * 78)
    print(t)
    print(ch * 78)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dataset', default='Mutagenicity', choices=['BA2Motif', 'Mutagenicity'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--seeds', default=','.join((str(s) for s in SEEDS)))
    ap.add_argument('--root', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/data'))
    ap.add_argument('--out', default=os.path.join(os.environ['PHC_ROOT'], 'experiments'))
    ap.add_argument('--base', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks/Graph-classification/Backbone-graph'))
    ap.add_argument('--graphs', type=int, default=40, help='test graphs with a defined AUC, per seed')
    ap.add_argument('--pg-train-graphs', type=int, default=60)
    ap.add_argument('--pg-epochs', type=int, default=30)
    ap.add_argument('--gnn-epochs', type=int, default=100)
    ap.add_argument('--no-gnnexp', action='store_true')
    ap.add_argument('--convention', default='narrow')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--mid', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--B', type=float, default=1.5)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import phc_eval.edges as ED
    import phc_eval.metrics as MT
    import phc_eval.datasets as DS
    import phc_eval.gnnexplainer as GE
    import phc_eval.pgexplainer as PG
    print('step39   pgexplainer v%s  edges v%s  metrics v%s  datasets v%s' % (PG.__version__, ED.__version__, MT.__version__, DS.__version__))
    if not PG.__version__.startswith('1.1'):
        print('  *** pgexplainer must be v1.1 (logit scores); have %s ***' % PG.__version__)
        return 2
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    import torch_geometric.datasets as D
    if a.dataset == 'BA2Motif':
        ds = D.BA2MotifDataset(os.path.join(a.root, 'BA2Motif'))
        (gtname, build_feat, tag) = ('ba2motif', True, '')
        bad = set()
    else:
        ds = D.TUDataset(os.path.join(a.root, 'TU'), name='Mutagenicity')
        (gtname, build_feat, tag) = ('mutagenicity', False, 'fixsplit')
        bad = set((int(i) for i in DS.malformed_index().tolist()))
    y = DS.class_labels(ds)
    out_dim = int(y.max()) + 1
    feat = 'degfeat' if build_feat else 'rawfeat'
    suf = '__' + tag if tag else ''

    def split(seed):
        if a.dataset == 'BA2Motif':
            idx = DS.stratified_index(ds, y, seed=seed)
            idx = np.array([i for i in idx.tolist() if i not in bad], dtype=np.int64)
            ntr = int(0.8 * idx.size)
            return (idx[:ntr], idx[ntr:])
        return DS.stratified_split(ds, y, seed=seed, train_frac=0.8, exclude=sorted(bad))

    def graph(gi):
        g = ds[int(gi)]
        x = (DS.degree_onehot(g) if build_feat else g.x).to(dev)
        return Graph(x, g.edge_index.to(dev), torch.zeros(x.shape[0], dtype=torch.long, device=dev), int(g.y.view(-1)[0]))
    in_dim = int(graph(0).x.shape[1])
    path = os.path.join(a.base, FILES[a.backbone])
    (ns, aggs) = load_harness(path, '%s_%s' % (a.dataset, a.backbone))
    print('  %s / %s   route: %s' % (a.dataset, a.backbone, 'agg via ' + ', '.join(aggs) if aggs else 'attention'))

    def build(variant):
        bm = ns['build_model']
        if a.backbone == 'GCN':
            return bm(variant, in_dim, a.hidden, out_dim, a.n, a.B, a.dropout).to(dev)
        if a.backbone == 'SAGE':
            return bm(variant, in_dim, a.hidden, a.mid, out_dim, a.n, a.B, a.dropout).to(dev)
        cfg = {'hid': a.hidden, 'pool': 'mean', 'dropout': a.dropout}

        class _DS(object):
            num_features = in_dim
            num_classes = out_dim
        return bm(_DS(), cfg, variant, a.n, a.B).to(dev)
    rows = []
    for variant in VARIANTS[a.backbone]:
        bar('%s / %s / %s' % (a.dataset, a.backbone, variant))
        has_ours = variant in BCOS
        print('  %-6s %-15s %-15s %-15s %-4s %-5s %s' % ('seed', 'pg ROC  AP', 'ours ROC  AP', 'gnn ROC  AP', 'n', 'acc', 'pg train s'))
        print('  ' + '-' * 74)
        for seed in seeds:
            ck = os.path.join(a.out, 'checkpoints', '%s_%s__%s__%s__n%d__seed%d%s.pt' % (a.dataset, feat, a.backbone, variant, a.n, seed, suf))
            if not os.path.isfile(ck):
                print('  %-6d checkpoint missing' % seed)
                continue
            try:
                torch.manual_seed(seed)
                model = build(variant)
                model.load_state_dict(torch.load(ck, map_location=dev))
                model = model.to(dev).eval()
            except Exception as e:
                print('  %-6d load failed %s: %s' % (seed, type(e).__name__, str(e)[:60]))
                continue
            (tr, te) = split(seed)
            trg = [graph(i) for i in tr.tolist()[:a.pg_train_graphs]]
            try:
                t0 = time.time()
                (net, info) = PG.train_pgexplainer(model, trg, dev, epochs=a.pg_epochs, seed=seed)
                pg_train_s = time.time() - t0
            except Exception as e:
                print('  %-6d PGExplainer training failed %s: %s' % (seed, type(e).__name__, str(e)[:70]))
                (net, info, pg_train_s) = (None, None, float('nan'))
            res = {'pg': ([], []), 'ours': ([], []), 'gnn': ([], [])}
            tms = {'pg': [], 'ours': [], 'gnn': []}
            nok = cs = cn = 0
            for gi in te.tolist():
                if nok >= a.graphs:
                    break
                g = graph(gi)
                try:
                    gt = DS.load_edge_groundtruth(gtname, gi, convention=a.convention)
                except Exception:
                    continue
                if gt.size != int(g.edge_index.shape[1]) or gt.sum() == 0:
                    continue
                (gid, _) = MT.edge_pair_groups(g.edge_index.cpu().numpy())
                scores = {}
                try:
                    if net is not None:
                        t0 = time.time()
                        scores['pg'] = PG.explain_pgexplainer(model, g, net)
                        tms['pg'].append(time.time() - t0)
                    if has_ours:
                        t0 = time.time()
                        scores['ours'] = ED.edge_attribution(model, g)['edge_attr'].detach().cpu().numpy()
                        tms['ours'].append(time.time() - t0)
                    if not a.no_gnnexp:
                        t0 = time.time()
                        scores['gnn'] = GE.explain_gnnexplainer(model, g, epochs=a.gnn_epochs, seed=seed)['edge_attr'].detach().cpu().numpy()
                        tms['gnn'].append(time.time() - t0)
                except Exception as e:
                    print('  %-6d graph %d failed: %s: %s' % (seed, gi, type(e).__name__, str(e)[:60]))
                    continue
                evals = {}
                for (k, s) in scores.items():
                    r = MT.explanation_auc(s, gt, groups=gid)
                    if not r.get('defined', True):
                        evals = None
                        break
                    evals[k] = (float(r['roc_auc']), float(r['average_precision']))
                if not evals:
                    continue
                for (k, (roc, apv)) in evals.items():
                    res[k][0].append(roc)
                    res[k][1].append(apv)
                with torch.no_grad():
                    o = model(g.x, g.edge_index, g.batch)
                    if isinstance(o, (tuple, list)):
                        o = o[0]
                    cs += int(int(o.view(-1).argmax()) == int(g.y))
                    cn += 1
                nok += 1

            def m(k, j):
                v = res[k][j]
                return float(np.mean(v)) if v else float('nan')

            def dev_(k):
                v = res[k][0]
                return float(np.mean([abs(x - 0.5) for x in v])) if v else float('nan')
            row = {'dataset': a.dataset, 'backbone': a.backbone, 'variant': variant, 'seed': seed, 'graphs': nok, 'acc_on_eval': cs / float(max(cn, 1)), 'pg_train_s': pg_train_s, 'pg_loss_first': info['loss_first'] if info else None, 'pg_loss_last': info['loss_last'] if info else None}
            for k in ('pg', 'ours', 'gnn'):
                row['%s_roc' % k] = m(k, 0)
                row['%s_ap' % k] = m(k, 1)
                row['%s_absdev' % k] = dev_(k)
                row['%s_ms_cpu' % k] = 1000 * float(np.median(tms[k])) if tms[k] else float('nan')
            rows.append(row)

            def f2(k):
                if not res[k][0]:
                    return '   -      -  '
                return '%.4f %.4f' % (row['%s_roc' % k], row['%s_ap' % k])
            print('  %-6d %-15s %-15s %-15s %-4d %.3f %6.1f' % (seed, f2('pg'), f2('ours'), f2('gnn'), nok, row['acc_on_eval'], pg_train_s))
    if not rows:
        print('no rows -- nothing written')
        return 1
    import csv
    base = os.path.join(a.out, 'multiseed_pg_%s_%s' % (a.dataset, a.backbone))
    keys = list(rows[0].keys())
    with open(base + '.csv', 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    bar('SUMMARY  mean +- sd over seeds  (%s / %s)' % (a.dataset, a.backbone))
    print('')
    print('  %-20s %-10s %-17s %-17s %-17s %s' % ('variant', 'explainer', 'ROC-AUC', 'AvgPrec', '|AUC-0.5|', 'sign >0.5'))
    print('  ' + '-' * 92)
    tex = []
    for variant in VARIANTS[a.backbone]:
        rs = [r for r in rows if r['variant'] == variant]
        if not rs:
            continue
        for (k, lab) in (('ours', 'Ours'), ('pg', 'PGExplainer'), ('gnn', 'GNNExplainer')):
            roc = [r['%s_roc' % k] for r in rs]
            if all((v != v for v in roc)):
                continue
            apv = [r['%s_ap' % k] for r in rs]
            ad = [r['%s_absdev' % k] for r in rs]
            above = sum((1 for v in roc if v == v and v > 0.5))
            nn = sum((1 for v in roc if v == v))
            print('  %-20s %-10s %-17s %-17s %-17s %d/%d' % (variant, lab[:10], ms(roc), ms(apv), ms(ad), above, nn))
            tex.append((variant, lab, ms(roc), ms(apv), ms(ad), above, nn))
    bar('PAIRED COMPARISONS  (same model, same seed, same graphs)')
    for variant in VARIANTS[a.backbone]:
        rs = [r for r in rows if r['variant'] == variant]
        if len(rs) < 2:
            continue
        pairs = [('pg', 'gnn', 'PGExplainer - GNNExplainer')]
        if variant in BCOS:
            pairs = [('ours', 'pg', 'Ours - PGExplainer'), ('ours', 'gnn', 'Ours - GNNExplainer')] + pairs
        print('')
        print('  %s' % variant)
        for (x, z, lab) in pairs:
            for metric in ('roc', 'ap', 'absdev'):
                st = paired([r['%s_%s' % (x, metric)] for r in rs], [r['%s_%s' % (z, metric)] for r in rs])
                if st is None:
                    continue
                print('    %-27s %-7s %+.4f +- %.4f  95%% CI [%+.4f, %+.4f]  t=%.2f p=%.2g  wins %d/%d  %s' % (lab, metric, st['mean'], st['sd'], st['lo'], st['hi'], st['t'], st['p'], st['wins'], st['n'], 'CI excludes 0' if st['lo'] > 0 or st['hi'] < 0 else 'CI contains 0'))
    with open(base + '.tex', 'w') as fh:
        fh.write('%% %s / %s, mean $\\pm$ std over %d seeds; PGExplainer, ours and GNNExplainer on identical test graphs\n' % (a.dataset, a.backbone, len(seeds)))
        fh.write('\\begin{tabular}{llrrrr}\n\\toprule\n')
        fh.write('Variant & Explainer & ROC-AUC & AvgPrec & $|$AUC$-0.5|$ & sign \\\\\n\\midrule\n')
        for (variant, lab, roc, apv, ad, above, nn) in tex:

            def t(s):
                return s.replace('+-', '$\\pm$')
            fh.write('%s & %s & %s & %s & %s & %d/%d \\\\\n' % (variant, lab, t(roc), t(apv), t(ad), above, nn))
        fh.write('\\bottomrule\n\\end{tabular}\n')
    print('')
    print('  written %s.csv / .tex' % os.path.basename(base))
    print("\n  Timings in the CSV are *_ms_cpu: measured on whatever this ran on, for\n  diagnosis only.  The efficiency table comes from step38 on an idle GPU.\n  PGExplainer's one-off training cost is pg_train_s and must be reported\n  separately from its per-graph inference time, never folded into it.\n")
    return 0
if __name__ == '__main__':
    sys.exit(main())
