# GraphSHAP-IQ explainer (order-1 node scores, mean-feature baseline) on MUTAG, PROTEINS and ogbg-molhiv.

from __future__ import print_function
import argparse
import csv
import importlib
import math
import os
import sys
import time
import types
from itertools import combinations
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from step39_pg_multiseed import SEEDS, VARIANTS, BCOS, FILES, load_harness, Graph, paired, ms, bar
GS_ROOT = os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/third_party/GraphSHAP-IQ')

# Return (GraphSHAPIQ, GraphGame, MoebiusConverter, how).
def import_graphshapiq(root):
    if not os.path.isdir(os.path.join(root, 'shapiq')):
        raise IOError('GraphSHAP-IQ not found at %s -- run setup_third_party.sh' % root)
    for k in [k for k in sys.modules if k == 'shapiq' or k.startswith('shapiq.')]:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        import shapiq
        from shapiq.explainer.graph.graphshapiq import GraphSHAPIQ
        from shapiq.games.benchmark.local_xai.benchmark_graph import GraphGame
        from shapiq.moebius_converter import MoebiusConverter
        how = 'full package import'
    except Exception as e:
        first_error = '%s: %s' % (type(e).__name__, str(e)[:120])
        for k in [k for k in sys.modules if k == 'shapiq' or k.startswith('shapiq.')]:
            del sys.modules[k]
        for pkg in ('shapiq', 'shapiq.games', 'shapiq.games.benchmark', 'shapiq.games.benchmark.local_xai', 'shapiq.explainer', 'shapiq.explainer.graph'):
            m = types.ModuleType(pkg)
            m.__path__ = [os.path.join(root, *pkg.split('.'))]
            sys.modules[pkg] = m
        GraphGame = importlib.import_module('shapiq.games.benchmark.local_xai.benchmark_graph').GraphGame
        MoebiusConverter = importlib.import_module('shapiq.moebius_converter').MoebiusConverter
        GraphSHAPIQ = importlib.import_module('shapiq.explainer.graph.graphshapiq').GraphSHAPIQ
        how = 'namespace import (package __init__ failed: %s)' % first_error
    src = sys.modules['shapiq.explainer.graph.graphshapiq'].__file__
    if not os.path.abspath(src).startswith(os.path.abspath(root)):
        raise RuntimeError('imported GraphSHAPIQ from %s, not the repository' % src)
    return (GraphSHAPIQ, GraphGame, MoebiusConverter, how)

# model(x=, edge_index=, batch=) -> logits, as their GraphGame calls it.
class Wrap(torch.nn.Module):

    def __init__(self, m):
        super(Wrap, self).__init__()
        self.m = m

    # Forward pass.
    def forward(self, x, edge_index, batch=None, **kw):
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long)
        o = self.m(x, edge_index, batch)
        return o[0] if isinstance(o, (tuple, list)) else o

# Makes fast game.
def make_fast_game(GraphGame):

    class FastGraphGame(GraphGame):

        def __init__(self, *a, chunk=2048, **kw):
            self._chunk = int(chunk)
            self._use_parent = False
            super(FastGraphGame, self).__init__(*a, **kw)

        def value_function(self, coalitions):
            one = np.asarray(coalitions).ndim == 1
            if self._use_parent:
                v = GraphGame.value_function(self, coalitions)
                return np.asarray(v).reshape(-1)[0] if one else v
            C = np.atleast_2d(np.asarray(coalitions, dtype=np.float32))
            x = self.x_graph.x.float()
            ei = self.x_graph.edge_index.long()
            (n, E, dfeat) = (x.shape[0], ei.shape[1], x.shape[1])
            base = torch.zeros(dfeat) if self.baseline is None else torch.as_tensor(self.baseline, dtype=torch.float32).view(-1)
            out = []
            with torch.no_grad():
                for s in range(0, C.shape[0], self._chunk):
                    c = torch.from_numpy(C[s:s + self._chunk])
                    b = c.shape[0]
                    if self.baseline is None:
                        xm = x.unsqueeze(0) * c.unsqueeze(-1)
                    else:
                        xm = x.unsqueeze(0) * c.unsqueeze(-1) + base.view(1, 1, -1) * (1 - c).unsqueeze(-1)
                    X = xm.reshape(b * n, dfeat)
                    off = (torch.arange(b) * n).view(b, 1, 1)
                    EI = (ei.unsqueeze(0) + off).permute(1, 0, 2).reshape(2, b * E)
                    B = torch.arange(b).repeat_interleave(n)
                    o = self.model(x=X, edge_index=EI, batch=B)
                    out.append(o[:, self.y_index].detach().numpy())
            v = np.concatenate(out)
            return v[0] if one else v

        def parity(self, rng, k=16):
            n = self.n_players
            C = np.vstack([np.zeros(n), np.ones(n), (rng.random((k, n)) < 0.5).astype(float)])
            a = self.value_function(C)
            b = GraphGame.value_function(self, C)
            return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    return FastGraphGame

# Makes lite.
def make_lite(GraphSHAPIQ):

    class GraphSHAPIQLite(GraphSHAPIQ):

        def __init__(self, game, verbose=False):
            self._last_n_model_calls = None
            self.edge_index = game.edge_index
            self.n_players = game.n_players
            self.sparsify_threshold = 1e-09
            self.max_neighborhood_size = game.max_neighborhood_size
            self._grand_coalition_set = game._grand_coalition_set
            self.n_jobs = 1
            (neighbors, mx) = ({}, 0)
            for node in sorted(self._grand_coalition_set):
                t = self._get_k_neighborhood(node)
                neighbors[node] = t
                mx = max(mx, len(t))
            (self.neighbors, self.max_size_neighbors) = (neighbors, mx)
            self.output_dim = game.output_dim
            self.game = game
            self._grand_coalition_prediction = game(np.ones(game.n_players))
            self.total_budget = None
            self.budget_estimated = True
            self.verbose = verbose
    return GraphSHAPIQLite

# Largest hop distance of any node that influences a node's embedding.
def receptive_field(site, g, max_probe=6):
    n = int(g.x.shape[0])
    adj = [[] for _ in range(n)]
    ei = g.edge_index.cpu().numpy()
    for (u, v) in zip(ei[0], ei[1]):
        adj[int(u)].append(int(v))

    def hops(src):
        d = [-1] * n
        d[src] = 0
        q = [src]
        while q:
            u = q.pop(0)
            for v in adj[u]:
                if d[v] < 0:
                    d[v] = d[u] + 1
                    q.append(v)
        return d
    L = 0
    for v in range(min(n, max_probe)):
        x = g.x.detach().clone().requires_grad_(True)

        class _D(object):
            pass
        d2 = _D()
        (d2.x, d2.edge_index, d2.batch) = (x, g.edge_index, g.batch)
        z = site.embedding(d2, grad=True)
        (gr,) = torch.autograd.grad(z[v].sum(), x, allow_unused=True)
        if gr is None:
            continue
        infl = (gr.abs().sum(1) > 0).nonzero().view(-1).tolist()
        dist = hops(v)
        L = max([L] + [dist[u] for u in infl if dist[u] >= 0])
    return L

# Largest interaction size whose (upper-bounded) cost fits the budget.
def choose_k(neigh, max_calls, max_work):
    sizes = [len(t) for t in neigh.values()]
    top = max(sizes)
    best = 1
    for K in range(1, top + 1):
        calls = sum((sum((math.comb(s, k) for k in range(K + 1))) for s in sizes))
        work = sum((sum((math.comb(s, k) * 2 ** k for k in range(K + 1))) for s in sizes))
        if calls <= max_calls and work <= max_work:
            best = K
        else:
            break
    return (best, top)

# True Shapley values by enumerating all 2^n coalitions (small n only).
def exact_shapley(game, n):
    N = 1 << n
    C = (np.arange(N)[:, None] >> np.arange(n) & 1).astype(float)
    v = np.asarray(game(C), dtype=float)
    size = C.sum(1).astype(int)
    w = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) if s < n else 0.0 for s in range(n + 1)])
    phi = np.zeros(n)
    for i in range(n):
        without = np.where(C[:, i] == 0)[0]
        with_i = without | 1 << i
        phi[i] = np.sum(w[size[without]] * (v[with_i] - v[without]))
    return phi

def iv_get(iv, key):
    look = getattr(iv, 'interaction_lookup', {})
    key = tuple(sorted(key))
    if key in look:
        return float(iv.values[look[key]])
    return 0.0

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='Mutagenicity', choices=['BA2Motif', 'Mutagenicity'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--seeds', default=','.join((str(s) for s in SEEDS)))
    ap.add_argument('--graphs', type=int, default=10)
    ap.add_argument('--all-variants', action='store_true')
    ap.add_argument('--max-calls', type=int, default=200000)
    ap.add_argument('--max-work', type=int, default=3000000)
    ap.add_argument('--exact-max-nodes', type=int, default=16)
    ap.add_argument('--exact-only', action='store_true', help="run ONLY the exactness check; writes multiseed_gsiq_exact_* so a running full job's output is not overwritten")
    ap.add_argument('--exact-checks', type=int, default=3, help='small graphs per seed checked against full enumeration')
    ap.add_argument('--gs-root', default=GS_ROOT)
    ap.add_argument('--root', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/data'))
    ap.add_argument('--out', default=os.path.join(os.environ['PHC_ROOT'], 'experiments'))
    ap.add_argument('--base', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks/Graph-classification/Backbone-graph'))
    ap.add_argument('--convention', default='narrow')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--mid', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--B', type=float, default=1.5)
    a = ap.parse_args()
    (GraphSHAPIQ, GraphGame, MoebiusConverter, how) = import_graphshapiq(a.gs_root)
    FastGraphGame = make_fast_game(GraphGame)
    Lite = make_lite(GraphSHAPIQ)
    import phc_eval.edges as ED
    import phc_eval.metrics as MT
    import phc_eval.datasets as DS
    import phc_eval.embedhook as EH
    from torch_geometric.data import Data
    print('step41   GraphSHAP-IQ from %s' % a.gs_root)
    print('         import: %s' % how)
    dev = torch.device('cpu')
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    import torch_geometric.datasets as D
    if a.dataset == 'BA2Motif':
        ds = D.BA2MotifDataset(os.path.join(a.root, 'BA2Motif'))
        (gtname, build_feat, tag, bad) = ('ba2motif', True, '', set())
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
            ntr = int(0.8 * idx.size)
            return (idx[:ntr], idx[ntr:])
        return DS.stratified_split(ds, y, seed=seed, train_frac=0.8, exclude=sorted(bad))

    def graph(gi):
        g = ds[int(gi)]
        x = (DS.degree_onehot(g) if build_feat else g.x).float()
        return Graph(x, g.edge_index.long(), torch.zeros(x.shape[0], dtype=torch.long), int(g.y.view(-1)[0]))
    in_dim = int(graph(0).x.shape[1])
    (ns, aggs) = load_harness(os.path.join(a.base, FILES[a.backbone]), 's41_%s_%s' % (a.dataset, a.backbone))

    def build(variant):
        bm = ns['build_model']
        if a.backbone == 'GCN':
            return bm(variant, in_dim, a.hidden, out_dim, a.n, a.B, a.dropout)
        if a.backbone == 'SAGE':
            return bm(variant, in_dim, a.hidden, a.mid, out_dim, a.n, a.B, a.dropout)
        cfg = {'hid': a.hidden, 'pool': 'mean', 'dropout': a.dropout}

        class _DS(object):
            num_features = in_dim
            num_classes = out_dim
        return bm(_DS(), cfg, variant, a.n, a.B)
    variants = [v for v in VARIANTS[a.backbone] if a.all_variants or v in BCOS]
    rng = np.random.default_rng(0)
    rows = []
    for variant in variants:
        bar('%s / %s / %s   GraphSHAP-IQ' % (a.dataset, a.backbone, variant))
        printed_setup = False
        for seed in seeds:
            ck = os.path.join(a.out, 'checkpoints', '%s_%s__%s__%s__n%d__seed%d%s.pt' % (a.dataset, feat, a.backbone, variant, a.n, seed, suf))
            if not os.path.isfile(ck):
                print('  %-6d checkpoint missing' % seed)
                continue
            torch.manual_seed(seed)
            model = build(variant)
            model.load_state_dict(torch.load(ck, map_location=dev))
            model = model.to(dev).eval()
            wrapped = Wrap(model).eval()
            (_tr, te) = split(seed)
            g0 = graph(te[0])
            site = EH.EmbeddingSite(model, g0)
            L = receptive_field(site, g0)
            if not printed_setup:
                print('  embedding site %s; receptive field L = %d hops' % (site, L))
                print('  %-6s %-6s %-5s %-4s %-7s %-9s %-9s %-9s %s' % ('seed', 'graph', 'nodes', 'K', 'exact', 'gs node', 'gs pair', 'ours', 'calls  s'))
                print('  ' + '-' * 76)
                printed_setup = True
            res = {'node': [], 'pair': [], 'ours': [], 'node_ap': [], 'pair_ap': [], 'ours_ap': []}
            (rel_errs, Ks, full, secs, calls) = ([], [], 0, [], [])
            nok = nexact = 0
            for gi in te.tolist():
                if a.exact_only or nok >= a.graphs:
                    break
                g = graph(gi)
                try:
                    gt = DS.load_edge_groundtruth(gtname, gi, convention=a.convention)
                except Exception:
                    continue
                if gt.size != int(g.edge_index.shape[1]) or gt.sum() == 0:
                    continue
                (gid, _) = MT.edge_pair_groups(g.edge_index.numpy())
                data = Data(x=g.x, edge_index=g.edge_index, y=torch.tensor([g.y]))
                data.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
                with torch.no_grad():
                    pred = int(wrapped(g.x, g.edge_index, data.batch).view(-1).argmax())
                t0 = time.time()
                try:
                    game = FastGraphGame(wrapped, x_graph=data, max_neighborhood_size=L, class_id=pred, masking_mode='feature-removal', normalize=True, baseline=data.x.mean(0))
                    if nok == 0:
                        perr = game.parity(rng)
                        if perr > 0.0001:
                            print('  parity FAILED (%.2e) -- using their value_function' % perr)
                            game._use_parent = True
                        elif seed == seeds[0]:
                            print('  value-function parity vs theirs: %.2e' % perr)
                    gs = Lite(game)
                    (K, top) = choose_k(gs.neighbors, a.max_calls, a.max_work)
                    (moeb, si2) = gs.explain(max_interaction_size=K, order=2, efficiency_routine=True)
                    sv = MoebiusConverter(moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
                except Exception as e:
                    print('  %-6d %-6d GraphSHAP-IQ failed: %s: %s' % (seed, gi, type(e).__name__, str(e)[:80]))
                    continue
                dt = time.time() - t0
                n = int(g.x.shape[0])
                phi = np.array([iv_get(sv, (i,)) for i in range(n)])
                ei = g.edge_index.numpy()
                s_node = (phi[ei[0]] + phi[ei[1]]) / 2.0
                s_pair = np.array([iv_get(si2, (int(u), int(v))) for (u, v) in zip(ei[0], ei[1])])
                try:
                    s_ours = ED.edge_attribution(model, g)['edge_attr'].detach().numpy() if variant in BCOS else None
                except Exception:
                    s_ours = None
                ok = True
                ev = {}
                for (k, s) in (('node', s_node), ('pair', s_pair), ('ours', s_ours)):
                    if s is None:
                        continue
                    r = MT.explanation_auc(s, gt, groups=gid)
                    if not r.get('defined', True):
                        ok = False
                        break
                    ev[k] = (float(r['roc_auc']), float(r['average_precision']))
                if not ok:
                    continue
                for (k, (roc, apv)) in ev.items():
                    res[k].append(roc)
                    res[k + '_ap'].append(apv)
                exact_flag = K >= top
                full += int(exact_flag)
                Ks.append(K)
                secs.append(dt)
                calls.append(getattr(gs, 'last_n_model_calls', 0) or 0)
                nok += 1
                print('  %-6d %-6d %-5d %-4d %-7s %-9s %-9s %-9s %-6d %.1f' % (seed, gi, n, K, 'yes' if exact_flag else 'capped', '%.4f' % ev['node'][0], '%.4f' % ev['pair'][0], '%.4f' % ev['ours'][0] if 'ours' in ev else '-', calls[-1], dt))
            sizes = sorted(((int(ds[int(gi)].num_nodes), int(gi)) for gi in te.tolist()))
            vacuous = 0
            for (n_small, gi) in sizes:
                if n_small > a.exact_max_nodes or nexact >= a.exact_checks:
                    break
                g = graph(gi)
                data = Data(x=g.x, edge_index=g.edge_index, y=torch.tensor([g.y]))
                data.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
                try:
                    with torch.no_grad():
                        pred = int(wrapped(g.x, g.edge_index, data.batch).view(-1).argmax())
                    game = FastGraphGame(wrapped, x_graph=data, max_neighborhood_size=L, class_id=pred, masking_mode='feature-removal', normalize=True, baseline=data.x.mean(0))
                    gs = Lite(game)
                    (K, top) = choose_k(gs.neighbors, a.max_calls, a.max_work)
                    if K < top:
                        continue
                    if top >= n_small:
                        vacuous += 1
                        continue
                    (moeb, _) = gs.explain(max_interaction_size=K, order=1, efficiency_routine=True)
                    evaluated = int(getattr(gs, 'last_n_model_calls', 0) or 0)
                    sv = MoebiusConverter(moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
                    phi = np.array([iv_get(sv, (i,)) for i in range(n_small)])
                    phi_ex = exact_shapley(game, n_small)
                except Exception as e:
                    print('  %-6d exactness check on graph %d failed: %s' % (seed, gi, type(e).__name__))
                    continue
                den = np.linalg.norm(phi_ex)
                rel = float(np.linalg.norm(phi - phi_ex) / den) if den > 0 else float('nan')
                rel_errs.append(rel)
                nexact += 1
                print('  %-6d exactness: graph %d (%d nodes, largest neighbourhood %d < %d)  GraphSHAP-IQ evaluated %d of 2^%d = %d coalitions;  relative error vs exact = %.3g' % (seed, gi, n_small, top, n_small, evaluated, n_small, 1 << n_small, rel))

            def mean(k):
                return float(np.mean(res[k])) if res[k] else float('nan')
            row = {'dataset': a.dataset, 'backbone': a.backbone, 'variant': variant, 'seed': seed, 'graphs': nok, 'receptive_field': L, 'K_median': float(np.median(Ks)) if Ks else float('nan'), 'frac_full_neighbourhood': full / float(max(nok, 1)), 'exactness_rel_err_median': float(np.median(rel_errs)) if rel_errs else float('nan'), 'exactness_checks': len(rel_errs), 'exactness_vacuous_skipped': vacuous, 'gs_s_per_graph_cpu': float(np.median(secs)) if secs else float('nan'), 'gs_calls_median': float(np.median(calls)) if calls else float('nan')}
            for k in ('node', 'pair', 'ours'):
                row['%s_roc' % k] = mean(k)
                row['%s_ap' % k] = mean(k + '_ap')
                row['%s_absdev' % k] = float(np.mean([abs(v - 0.5) for v in res[k]])) if res[k] else float('nan')
            rows.append(row)
            if rel_errs:
                print('  %-6d exactness vs full enumeration (%d non-trivial graphs): median relative error %.3g   (%d vacuous skipped)' % (seed, len(rel_errs), row['exactness_rel_err_median'], vacuous))
            elif a.exact_only:
                print('  %-6d no non-trivial graph <= %d nodes found (%d vacuous skipped)' % (seed, a.exact_max_nodes, vacuous))
    if not rows:
        print('no rows -- nothing written')
        return 1
    base = os.path.join(a.out, 'multiseed_gsiq_%s%s_%s' % ('exact_' if a.exact_only else '', a.dataset, a.backbone))
    with open(base + '.csv', 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    bar('SUMMARY  mean +- sd over seeds')
    tex = []
    for variant in variants:
        rs = [r for r in rows if r['variant'] == variant]
        if not rs:
            continue
        print('  %s' % variant)
        for (k, lab) in (('ours', 'Ours'), ('node', 'GraphSHAP-IQ (node)'), ('pair', 'GraphSHAP-IQ (pair)')):
            roc = [r['%s_roc' % k] for r in rs]
            if all((v != v for v in roc)):
                continue
            above = sum((1 for v in roc if v == v and v > 0.5))
            nn = sum((1 for v in roc if v == v))
            print('    %-22s ROC %-17s AP %-17s |dev| %-17s sign %d/%d' % (lab, ms(roc), ms([r['%s_ap' % k] for r in rs]), ms([r['%s_absdev' % k] for r in rs]), above, nn))
            tex.append((variant, lab, ms(roc), ms([r['%s_ap' % k] for r in rs]), above, nn))
        print('    receptive field %s hops;  K median %s;  full neighbourhood on %s of graphs' % (ms([r['receptive_field'] for r in rs]), ms([r['K_median'] for r in rs]), ms([r['frac_full_neighbourhood'] for r in rs])))
        print('    exactness vs enumeration (rel. err., median per seed): %s' % ms([r['exactness_rel_err_median'] for r in rs]))
        print('    cost: %s s/graph, %s model calls (CPU)' % (ms([r['gs_s_per_graph_cpu'] for r in rs]), ms([r['gs_calls_median'] for r in rs])))
        if variant in BCOS:
            for metric in ('roc', 'ap'):
                st = paired([r['ours_%s' % metric] for r in rs], [r['node_%s' % metric] for r in rs])
                if st:
                    print('    Ours - GraphSHAP-IQ(node) %-4s %+.4f +- %.4f  CI [%+.4f, %+.4f]  t=%.2f p=%.2g  wins %d/%d' % (metric, st['mean'], st['sd'], st['lo'], st['hi'], st['t'], st['p'], st['wins'], st['n']))
    with open(base + '.tex', 'w') as fh:
        fh.write('%% %s / %s, GraphSHAP-IQ (official code, k-SII), %d graphs/seed x %d seeds, mean $\\pm$ std; node convention = (phi_u+phi_v)/2 (primary), pair = 2-SII\n' % (a.dataset, a.backbone, a.graphs, len(seeds)))
        fh.write('\\begin{tabular}{llrrr}\n\\toprule\nVariant & Explainer & ROC-AUC & AvgPrec & sign \\\\\n\\midrule\n')
        for (variant, lab, roc, apv, above, nn) in tex:
            fh.write('%s & %s & %s & %s & %d/%d \\\\\n' % (variant, lab, roc.replace('+-', '$\\pm$'), apv.replace('+-', '$\\pm$'), above, nn))
        fh.write('\\bottomrule\n\\end{tabular}\n')
    print('\n  written %s.csv / .tex' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
