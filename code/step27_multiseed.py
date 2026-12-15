# Graph classification helpers used by the explainer scripts: multi-seed loading and mean +- s.d.

from __future__ import print_function
import argparse
import ast
import io
import os
import sys
import time
import types
import numpy as np
import torch
BASE = os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks/Graph-classification')
SRC = os.path.join(BASE, 'Backbone-graph')
OUT = os.path.join(os.environ['PHC_ROOT'], 'experiments')
CKPT = os.path.join(OUT, 'checkpoints')
FILES = {'GAT': os.path.join(SRC, 'gat-graph.py'), 'GCN': os.path.join(SRC, 'gcn-graph.py'), 'SAGE': os.path.join(SRC, 'graphSAGE1.py')}
VARIANTS = {'GCN': ['Baseline-GCN', 'PHC-GCN', 'BCOS-GCN', 'PHC-BCOS-GCN'], 'SAGE': ['Baseline-GraphSAGE', 'PHC-GraphSAGE', 'BCOS-GraphSAGE', 'PHC-BCOS-GraphSAGE'], 'GAT': ['BaselineGAT', 'PHCGAT', 'BCosGAT', 'PHBCosGAT']}
BCOS = {'BCOS-GCN', 'PHC-BCOS-GCN', 'BCOS-GraphSAGE', 'PHC-BCOS-GraphSAGE', 'BCosGAT', 'PHBCosGAT'}
KEEP = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign, ast.Try)

def bar(t):
    print('\n' + '=' * 78)
    print(t)
    print('=' * 78)

# Loads module.
def load_module(tag, path):
    with io.open(path, encoding='utf-8', errors='replace') as f:
        src = f.read()
    tree = ast.parse(src)
    tree.body = [n for n in tree.body if isinstance(n, KEEP)]
    mod = types.ModuleType('mod_' + tag)
    mod.__file__ = path
    sys.modules[mod.__name__] = mod
    for node in tree.body:
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), mod.__dict__)
        except Exception:
            pass
    return mod

class Graph(object):

    def __init__(self, x, edge_index, batch, y=None):
        (self.x, self.edge_index, self.batch, self.y) = (x, edge_index, batch, y)

    @property
    def num_nodes(self):
        return int(self.x.shape[0])

    def keys(self):
        return ['x', 'edge_index', 'batch', 'y']

# Mean +- std, or '-' when empty.
def ms(vals, fmt='%.4f'):
    v = np.array([x for x in vals if x is not None and x == x], dtype=float)
    if v.size == 0:
        return '-'
    if v.size == 1:
        return fmt % v[0] + ' (1 seed)'
    return (fmt + ' $\\pm$ ' + fmt) % (v.mean(), v.std(ddof=1))

def plain(vals, fmt='%.4f'):
    v = np.array([x for x in vals if x is not None and x == x], dtype=float)
    if v.size == 0:
        return '-'
    if v.size == 1:
        return fmt % v[0]
    return (fmt + ' +- ' + fmt) % (v.mean(), v.std(ddof=1))

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--dataset', default='BA2Motif', choices=['BA2Motif', 'Mutagenicity'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--seeds', default='123,2024,777')
    ap.add_argument('--root', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/data'))
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.01)
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--mid', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--B', type=float, default=1.5)
    ap.add_argument('--auc-graphs', type=int, default=100)
    ap.add_argument('--fid-graphs', type=int, default=40)
    ap.add_argument('--with-subgraphx', action='store_true')
    ap.add_argument('--subgraphx-graphs', type=int, default=10)
    ap.add_argument('--convention', default='narrow')
    ap.add_argument('--retrain', action='store_true')
    ap.add_argument('--tag', default='', help='suffix for checkpoints AND output files, so two configurations of the same (dataset, backbone) do not overwrite each other')
    a = ap.parse_args()
    dev = torch.device(a.device)
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import phc_eval.metrics as MT
    import phc_eval.edges as ED
    import phc_eval.baselines as BL
    import phc_eval.datasets as DS
    import phc_eval.gnnexplainer as GE
    for (nm, m, v) in (('metrics', MT, '1.8'), ('datasets', DS, '1.2'), ('edges', ED, '1.2')):
        got = getattr(m, '__version__', '0')
        if not got.startswith(v):
            print('  *** stale phc_eval: %s needs %s.x (have %s) ***' % (nm, v, got))
            return 2
    print('  seeds: %s   dataset %s   backbone %s' % (seeds, a.dataset, a.backbone))
    import torch_geometric.datasets as D
    if a.dataset == 'BA2Motif':
        ds = D.BA2MotifDataset(os.path.join(a.root, 'BA2Motif'))
        (gtname, build_feat) = ('ba2motif', True)
    else:
        ds = D.TUDataset(os.path.join(a.root, 'TU'), name='Mutagenicity')
        (gtname, build_feat) = ('mutagenicity', False)
    bins = DS.DEGREE_BINS
    in_dim = bins if build_feat else int(ds.num_features)
    out_dim = int(ds.num_classes)
    print('  %s: %d graphs, in_dim %d (constructed features: %s), %d classes' % (a.dataset, len(ds), in_dim, build_feat, out_dim))
    bad = set(DS.malformed_index().tolist()) if gtname == 'mutagenicity' else set()
    mod = load_module(a.backbone, FILES[a.backbone])
    if not os.path.isdir(CKPT):
        os.makedirs(CKPT)
    sgx = None
    if a.with_subgraphx:
        try:
            import dig_shim2
            sgx = dig_shim2.SubgraphX
            print('  SubgraphX loaded')
        except Exception as e:
            print('  SubgraphX unavailable: %s' % str(e)[:80])

    def graph(gi):
        g = ds[int(gi)]
        x = (DS.degree_onehot(g, bins=bins) if build_feat else g.x).to(dev)
        return Graph(x, g.edge_index.to(dev), torch.zeros(x.shape[0], dtype=torch.long, device=dev), int(g.y.view(-1)[0]))

    def batched(index, bs=32, shuffle=False, rng=None):
        order = np.array(index)
        if shuffle:
            order = order[(rng or np.random).permutation(order.size)]
        for k in range(0, order.size, bs):
            (xs, eis, bb, ys, off) = ([], [], [], [], 0)
            for (j, gi) in enumerate(order[k:k + bs].tolist()):
                g = graph(gi)
                xs.append(g.x)
                eis.append(g.edge_index + off)
                bb.append(torch.full((g.x.shape[0],), j, dtype=torch.long, device=dev))
                ys.append(g.y)
                off += g.x.shape[0]
            yield (torch.cat(xs), torch.cat(eis, dim=1), torch.cat(bb), torch.tensor(ys, dtype=torch.long, device=dev))

    def make(variant):
        if a.backbone == 'GCN':
            return mod.build_model(variant, in_dim, a.hidden, out_dim, a.n, a.B, a.dropout).to(dev)
        if a.backbone == 'SAGE':
            return mod.build_model(variant, in_dim, a.hidden, a.mid, out_dim, a.n, a.B, a.dropout).to(dev)
        cfg = {'hid': a.hidden, 'pool': 'mean', 'dropout': a.dropout}

        class _DS(object):
            num_features = in_dim
            num_classes = out_dim
        return mod.build_model(_DS(), cfg, variant, a.n, a.B).to(dev)
    per_seed = []
    t_all = time.time()
    for variant in VARIANTS[a.backbone]:
        bar('%s / %s / %s   over %d seeds' % (a.dataset, a.backbone, variant, len(seeds)))
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng = np.random.default_rng(seed)
            y = DS.class_labels(ds)
            (tr, te) = DS.stratified_split(ds, y, seed=seed, train_frac=0.8, exclude=bad)
            idx = np.concatenate([tr, te])
            if seed == seeds[0] and variant == VARIANTS[a.backbone][0]:
                _sr = DS.split_report(ds, y, tr, te)
                print('  split: train %s (maj %.4f)  test %s (maj %.4f)  full maj %.4f  overlap %d' % (_sr['train'], _sr['train_majority'], _sr['test'], _sr['test_majority'], _sr['full_majority'], _sr['overlap']))
            row = dict(dataset=a.dataset, backbone=a.backbone, variant=variant, seed=seed, n=a.n, B=a.B)
            try:
                model = make(variant)
            except Exception as e:
                print('   seed %d build failed: %s' % (seed, str(e)[:90]))
                continue
            row['params'] = sum((p.numel() for p in model.parameters()))
            tagfeat = 'degfeat' if build_feat else 'rawfeat'
            _tsuf = '__' + a.tag if a.tag else ''
            path = os.path.join(CKPT, '%s_%s__%s__%s__n%d__seed%d%s.pt' % (a.dataset, tagfeat, a.backbone, variant, a.n, seed, _tsuf))
            if os.path.isfile(path) and (not a.retrain):
                model.load_state_dict(torch.load(path, map_location=dev))
                row['sec_per_epoch'] = None
            else:
                opt = torch.optim.Adam(model.parameters(), lr=a.lr)
                model.train()
                eps = []
                for _ in range(a.epochs):
                    t0 = time.time()
                    for (x, ei, bb, yy) in batched(tr, shuffle=True, rng=rng):
                        opt.zero_grad()
                        o = model(x, ei, bb)
                        if isinstance(o, (tuple, list)):
                            o = o[0]
                        loss = torch.nn.functional.cross_entropy(o, yy)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    eps.append(time.time() - t0)
                torch.save(model.state_dict(), path)
                row['sec_per_epoch'] = float(np.median(eps))
            model.eval()
            c = t = 0
            for (x, ei, bb, yy) in batched(te, bs=64):
                with torch.no_grad():
                    o = model(x, ei, bb)
                    if isinstance(o, (tuple, list)):
                        o = o[0]
                c += int((o.argmax(dim=1) == yy).sum())
                t += int(yy.numel())
            row['test_acc'] = c / float(t)
            maj = float(np.bincount(y[te]).max()) / float(te.size)
            row['majority'] = maj
            predict = BL.probability_predictor(model)
            (mo, ra) = ([], [])
            for gi in te.tolist()[:a.auc_graphs]:
                g = graph(gi)
                E = int(g.edge_index.shape[1])
                try:
                    gt = DS.load_edge_groundtruth(gtname, gi, convention='narrow' if build_feat else a.convention)
                except Exception:
                    continue
                if gt.size != E or gt.sum() == 0:
                    continue
                base = predict(g)
                cls = int(np.argmax(base))
                mo.append(float(base[cls] - predict(BL.apply_edge_mask(g, gt.astype(bool), keep=False))[cls]))
                dr = []
                k = int(gt.sum())
                for _ in range(3):
                    m = np.zeros(E, dtype=bool)
                    m[rng.choice(E, size=k, replace=False)] = True
                    dr.append(float(base[cls] - predict(BL.apply_edge_mask(g, m, keep=False))[cls]))
                ra.append(float(np.mean(dr)))
            if mo:
                d = np.array(mo) - np.array(ra)
                se = float(d.std(ddof=1) / np.sqrt(d.size)) or 1e-12
                row['gt_ratio'] = float(np.mean(mo) / max(np.mean(ra), 1e-09))
                row['gt_t'] = float(d.mean() / se)
                row['gt_sign'] = float((d > 0).mean())
            methods = ['gnnexplainer'] + (['ours'] if variant in BCOS else [])
            if sgx is not None:
                methods.append('subgraphx')
            for name in methods:
                (aucs, aps, tms) = ([], [], [])
                lim = a.subgraphx_graphs if name == 'subgraphx' else a.auc_graphs
                for gi in te.tolist()[:lim]:
                    g = graph(gi)
                    try:
                        gt = DS.load_edge_groundtruth(gtname, gi, convention='narrow' if build_feat else a.convention)
                    except Exception:
                        continue
                    if gt.size != int(g.edge_index.shape[1]) or gt.sum() == 0:
                        continue
                    (gid, _) = MT.edge_pair_groups(g.edge_index.cpu().numpy())
                    t0 = time.time()
                    try:
                        if name == 'ours':
                            sc = ED.edge_attribution(model, g)['edge_attr']
                        elif name == 'gnnexplainer':
                            sc = GE.explain_gnnexplainer(model, g, epochs=100, seed=seed)['edge_attr']
                        else:
                            sc = BL.explain_subgraphx(model, g, out_dim, dev, max_nodes=5, cls=sgx)
                            if isinstance(sc, tuple):
                                continue
                    except Exception:
                        continue
                    tms.append(time.time() - t0)
                    r = MT.explanation_auc(sc.detach().cpu().numpy(), gt, groups=gid)
                    if r['defined']:
                        aucs.append(r['roc_auc'])
                        aps.append(r['average_precision'])
                if aucs:
                    row['%s_roc' % name] = float(np.mean(aucs))
                    row['%s_ap' % name] = float(np.mean(aps))
                    row['%s_ms' % name] = 1000 * float(np.median(tms))
                    row['%s_graphs' % name] = len(aucs)
            for name in methods:
                if name == 'subgraphx':
                    continue
                curves = []
                for gi in te.tolist()[:a.fid_graphs]:
                    g = graph(gi)
                    if g.edge_index.shape[1] < 6:
                        continue
                    (gid, _) = MT.edge_pair_groups(g.edge_index.cpu().numpy())
                    tgt = int(np.argmax(predict(g)))
                    try:
                        sc = ED.edge_attribution(model, g)['edge_attr'] if name == 'ours' else GE.explain_gnnexplainer(model, g, epochs=100, seed=seed)['edge_attr']
                    except Exception:
                        continue
                    curves.append(MT.fidelity_curve(predict, BL.apply_edge_mask, g, sc.detach().cpu().numpy(), tgt, groups=gid))
                if curves:
                    agg = MT.aggregate_curves(curves)
                    row['%s_fidauc_plus' % name] = MT.fid_auc(agg, 'fid_plus', lo=0.2)
                    row['%s_fidauc_minus' % name] = MT.fid_auc(agg, 'fid_minus', lo=0.2)
            per_seed.append(row)
            print('   seed %-5d acc %.3f  ours ROC %s  AP %s  gnnexp ROC %s' % (seed, row['test_acc'], '%.4f' % row['ours_roc'] if 'ours_roc' in row else '-', '%.4f' % row['ours_ap'] if 'ours_ap' in row else '-', '%.4f' % row['gnnexplainer_roc'] if 'gnnexplainer_roc' in row else '-'))
    bar('MEAN +- STD OVER %d SEEDS' % len(seeds))
    import collections
    byvar = collections.OrderedDict()
    for r in per_seed:
        byvar.setdefault(r['variant'], []).append(r)
    (agg_rows, tex) = ([], [])
    print('  %-20s %7s %-18s %-20s %-20s' % ('variant', 'params', 'test acc', 'ours ROC-AUC', 'ours AvgPrec'))
    for (variant, rs) in byvar.items():
        line = dict(dataset=a.dataset, backbone=a.backbone, variant=variant, seeds=len(rs), params=rs[0].get('params'))
        for key in ('test_acc', 'majority', 'sec_per_epoch', 'gt_ratio', 'gt_t', 'gt_sign', 'ours_roc', 'ours_ap', 'ours_ms', 'ours_fidauc_plus', 'ours_fidauc_minus', 'gnnexplainer_roc', 'gnnexplainer_ap', 'gnnexplainer_ms', 'gnnexplainer_fidauc_plus', 'gnnexplainer_fidauc_minus', 'subgraphx_roc', 'subgraphx_ap', 'subgraphx_ms'):
            v = [r.get(key) for r in rs]
            vv = np.array([x for x in v if x is not None and x == x], dtype=float)
            line[key + '_mean'] = float(vv.mean()) if vv.size else None
            line[key + '_std'] = float(vv.std(ddof=1)) if vv.size > 1 else None
            line[key + '_n'] = int(vv.size)
        agg_rows.append(line)
        print('  %-20s %7s %-18s %-20s %-20s' % (variant, line['params'], plain([r.get('test_acc') for r in rs], '%.3f'), plain([r.get('ours_roc') for r in rs]), plain([r.get('ours_ap') for r in rs])))
    print('\n  %-20s %-20s %-20s %-14s' % ('variant', 'gnnexp ROC-AUC', 'gnnexp AvgPrec', 'gnnexp ms'))
    for (variant, rs) in byvar.items():
        print('  %-20s %-20s %-20s %-14s' % (variant, plain([r.get('gnnexplainer_roc') for r in rs]), plain([r.get('gnnexplainer_ap') for r in rs]), plain([r.get('gnnexplainer_ms') for r in rs], '%.0f')))
    if a.with_subgraphx:
        print('\n  %-20s %-20s %-20s %-14s' % ('variant', 'subgraphx ROC', 'subgraphx AP', 'subgraphx ms'))
        for (variant, rs) in byvar.items():
            print('  %-20s %-20s %-20s %-14s' % (variant, plain([r.get('subgraphx_roc') for r in rs]), plain([r.get('subgraphx_ap') for r in rs]), plain([r.get('subgraphx_ms') for r in rs], '%.0f')))
    print('\n  %-20s %-18s %-20s %-20s' % ('variant', 's/epoch', 'Fid-AUC+ ours', 'Fid-AUC+ gnnexp'))
    for (variant, rs) in byvar.items():
        print('  %-20s %-18s %-20s %-20s' % (variant, plain([r.get('sec_per_epoch') for r in rs], '%.3f'), plain([r.get('ours_fidauc_plus') for r in rs]), plain([r.get('gnnexplainer_fidauc_plus') for r in rs])))
    tex.append('% ' + '%s / %s, mean $\\pm$ std over %d seeds (%s)' % (a.dataset, a.backbone, len(seeds), ','.join((str(s) for s in seeds))))
    tex.append('\\begin{tabular}{llrrrrr}')
    tex.append('\\toprule')
    tex.append('Variant & Explainer & Params & Accuracy & ROC-AUC & AvgPrec & ms/graph \\\\')
    tex.append('\\midrule')
    for (variant, rs) in byvar.items():
        for name in ('ours', 'gnnexplainer', 'subgraphx'):
            if not any(('%s_roc' % name in r for r in rs)):
                continue
            tex.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (variant.replace('_', '\\_'), {'ours': 'Ours', 'gnnexplainer': 'GNNExplainer', 'subgraphx': 'SubgraphX'}[name], rs[0].get('params', '-'), ms([r.get('test_acc') for r in rs], '%.3f'), ms([r.get('%s_roc' % name) for r in rs]), ms([r.get('%s_ap' % name) for r in rs]), ms([r.get('%s_ms' % name) for r in rs], '%.0f')))
    tex.append('\\bottomrule')
    tex.append('\\end{tabular}')
    try:
        import pandas as pd
        if not os.path.isdir(OUT):
            os.makedirs(OUT)
        base = os.path.join(OUT, 'multiseed_%s_%s%s' % (a.dataset, a.backbone, '_' + a.tag if a.tag else ''))
        pd.DataFrame(per_seed).to_csv(base + '.csv', index=False)
        pd.DataFrame(agg_rows).to_csv(base + '_agg.csv', index=False)
        with io.open(base + '.tex', 'w', encoding='utf-8') as f:
            f.write('\n'.join(tex) + '\n')
        print('\n  written %s.csv / _agg.csv / .tex' % os.path.basename(base))
    except Exception as e:
        print('\n  could not write: %s' % e)
    print('\n  total %.1f min' % ((time.time() - t_all) / 60.0))
    print('\n  The +- is over SEEDS: each seed is an independent training run and its own\n  explanation pass.  Per-graph spread within a seed stays in the per-seed CSV\n  and is not mixed into it.')
    return 0
if __name__ == '__main__':
    sys.exit(main())
