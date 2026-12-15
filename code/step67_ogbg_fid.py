# ogbg-molhiv: Fid+ and Fid- of the four variants for GCN, GraphSAGE and GAT.

from __future__ import print_function
import argparse
import csv
import os
import sys
import time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
SEPT = os.path.join(H, 'additional-eval', 'ogbg-level')
NB = os.path.join(H, 'experiments', 'ogbg_nobudget', 'ogbg-level')
SP_E = (0.0, 0.2, 0.4, 0.6, 0.8)
SP_S = (0.2, 0.4, 0.6, 0.8)

# Edge-weighted copies of ogbg_models' aggregations (module globals).
class Weighted(object):

    def __init__(self, M):
        (self.M, self.w) = (M, None)
        self.orig = {k: getattr(M, k) for k in ('gcn_aggregate', 'sage_aggregate', 'gat_aggregate')}

    def __enter__(self):
        (M, S) = (self.M, self)
        (degree, softmax) = (M.degree, M.softmax)

        def gcn_w(h, edge_index):
            (src, dst) = edge_index
            deg = degree(dst, h.size(0), dtype=h.dtype)
            dis = (deg + 1e-06).pow(-0.5)
            norm = dis[src] * dis[dst] * S.w
            out = torch.zeros_like(h)
            out.index_add_(0, dst, norm.unsqueeze(1) * h[src])
            return out

        def sage_w(h, edge_index):
            (src, dst) = edge_index
            out = torch.zeros_like(h)
            out.index_add_(0, dst, S.w.unsqueeze(1) * h[src])
            counts = torch.zeros(h.size(0), dtype=h.dtype)
            counts.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
            return out / counts.clamp_min(1.0).unsqueeze(1)

        def gat_w(h, edge_index):
            (src, dst) = edge_index
            hn = h.norm(dim=1, keepdim=True) + 1e-06
            c = (h[src] * h[dst]).sum(dim=1, keepdim=True) / (hn[src] * hn[dst])
            alpha = softmax(torch.clamp(c, -1, 1), dst)
            out = torch.zeros_like(h)
            out.index_add_(0, dst, alpha * S.w.view(-1, 1) * h[src])
            return (out, alpha)
        (M.gcn_aggregate, M.sage_aggregate, M.gat_aggregate) = (gcn_w, sage_w, gat_w)
        return self

    def __exit__(self, *a):
        for (k, v) in self.orig.items():
            setattr(self.M, k, v)
        return False

def grow(score, nbrs, rng=None):
    N = len(score)
    (left, order, frontier) = (set(range(N)), [], set())
    while left:
        cand = list(frontier) if frontier else list(left)
        u = max(cand, key=lambda i: (score[i], -i)) if rng is None else cand[int(rng.integers(len(cand)))]
        order.append(u)
        left.discard(u)
        frontier.discard(u)
        frontier |= nbrs[u] & left
    return order

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'GAT', 'GraphSAGE'])
    ap.add_argument('--variant', required=True, choices=['Baseline', 'PHC', 'BCOS', 'PHC-BCOS'])
    ap.add_argument('--sept', default=SEPT)
    ap.add_argument('--nb', default=NB, help='step66 output (checkpoints, CSVs)')
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'ogbg_fid'))
    ap.add_argument('--graphs', type=int, default=0, help='0 = every test graph; N = a fixed random N per seed')
    ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.sept)
    import pandas as pd
    import ogbg_experiments as E
    import ogbg_models as M
    import phc_eval.metrics as MT
    from torch_geometric.utils import subgraph
    E.DEVICE = torch.device('cpu')
    (dataset, loaders, evaluator, _pw) = E.load_data(os.path.dirname(a.nb))
    split = dataset.get_idx_split()
    test_idx = split['test'].tolist()
    fin = pd.read_csv(os.path.join(a.nb, 'final_all.csv'))
    fin = fin[(fin.backbone == a.backbone) & (fin.variant == a.variant)]
    (lo, hi) = [int(x) for x in a.seeds.split('-')]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, 'ogbg_fid_%s_%s_s%d-%d%s.csv' % (a.backbone, a.variant, lo, hi, '_smoke' if a.smoke else ''))
    rows = []
    if os.path.isfile(base) and (not a.smoke):
        rows = pd.read_csv(base).to_dict('records')
    done = {int(r['seed']) for r in rows}
    print('step67 ogbg-molhiv Fid  %s %s  (%d test graphs)' % (a.backbone, a.variant, len(test_idx)))
    W = Weighted(M)
    for (_, rr) in fin.sort_values('seed').iterrows():
        seed = int(rr.seed)
        if seed < lo or seed > hi or seed in done:
            continue
        ck = os.path.join(a.nb, 'checkpoints', rr.checkpoint)
        if not os.path.isfile(ck):
            print('  seed %d: checkpoint missing %s' % (seed, ck))
            continue
        t0 = time.time()
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model = M.build_model(a.variant, a.backbone, E.HIDDEN, E.OUT_DIM, int(rr.n), float(rr.B), 0.0, E.LAYERS)
        model.load_state_dict(st['model_state_dict'])
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        (auc, _) = E.score(model, loaders['test'], evaluator)
        gate = abs(auc - float(rr.test_auc)) < 0.001
        rng = np.random.default_rng(seed)
        idx = test_idx if not (a.graphs or a.smoke) else sorted(rng.choice(test_idx, size=5 if a.smoke else min(a.graphs, len(test_idx)), replace=False).tolist())
        rrng = np.random.default_rng(seed + 7)
        cur = {k: [] for k in ('edge', 'edge_rand', 'sub', 'sub_rand')}
        (ms_e, ms_s, id_err, dump, skipped) = ([], [], 0.0, [], 0)
        for gi in idx:
            g = dataset[gi]
            (x, ei) = (g.x, g.edge_index)
            (N, Ecount) = (x.size(0), ei.size(1))
            if N < 3 or Ecount < 2:
                skipped += 1
                continue
            b = torch.zeros(N, dtype=torch.long)

            def logit(x_, e_):
                return model(x_, e_, torch.zeros(x_.size(0), dtype=torch.long))[0]
            with torch.no_grad():
                l0 = logit(x, ei)
            c = 1 if float(l0) > 0 else 0
            sgn = 1.0 if c == 1 else -1.0

            def prob(l):
                p1 = float(torch.sigmoid(l))
                return p1 if c == 1 else 1.0 - p1
            p0 = prob(l0)
            t1 = time.perf_counter()
            w = torch.ones(Ecount, requires_grad=True)
            W.w = w
            with W:
                lw = model(x, ei, b)[0]
            (gw,) = torch.autograd.grad(sgn * lw, w)
            esc = (gw * 1.0).numpy().astype(np.float64)
            ms_e.append(1000.0 * (time.perf_counter() - t1))
            id_err = max(id_err, abs(float(lw.detach() - l0)))
            (gid, _) = MT.edge_pair_groups(ei.numpy())

            def ecurve(sc):
                (plus, minus) = ([], [])
                for s in SP_E:
                    m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid))
                    with torch.no_grad():
                        plus.append(p0 - prob(logit(x, ei[:, ~m])))
                        minus.append(p0 - prob(logit(x, ei[:, m])))
                return (plus, minus)
            t1 = time.perf_counter()
            h0 = model.embed(x).detach().requires_grad_(True)
            (lh, _, _) = model.forward_from_embedding(h0, ei, b)
            (gh,) = torch.autograd.grad(sgn * lh[0], h0)
            nsc = (h0.detach() * gh).sum(1).numpy().astype(np.float64)
            nbrs = [set() for _ in range(N)]
            for (s_, t_) in ei.t().tolist():
                if s_ != t_:
                    nbrs[s_].add(t_)
                    nbrs[t_].add(s_)
            od = grow(nsc, nbrs)
            ms_s.append(1000.0 * (time.perf_counter() - t1))

            def scurve(order):
                (plus, minus) = ([], [])
                for s in SP_S:
                    k = min(max(int(round((1.0 - s) * N)), 1), N - 1)
                    keep = torch.as_tensor(sorted(order[:k]))
                    rest = torch.as_tensor(sorted(order[k:]))
                    (er, _) = subgraph(rest, ei, relabel_nodes=True, num_nodes=N)
                    (ek, _) = subgraph(keep, ei, relabel_nodes=True, num_nodes=N)
                    with torch.no_grad():
                        plus.append(p0 - prob(logit(x[rest], er)))
                        minus.append(p0 - prob(logit(x[keep], ek)))
                return (plus, minus)
            res = {'edge': ecurve(esc), 'edge_rand': ecurve(rrng.permutation(Ecount).astype(float)), 'sub': scurve(od), 'sub_rand': scurve(grow(nsc, nbrs, rrng))}
            for (k_, (pl, mi)) in res.items():
                sp = SP_E if k_.startswith('edge') else SP_S
                cur[k_].append({'sparsity': list(sp), 'fid_plus': pl, 'fid_minus': mi, 'fid_delta': [u - v for (u, v) in zip(pl, mi)]})
            dump.append(dict(graph=int(gi), y=int(g.y.view(-1)[0]), cls=c, p0=p0, edge_score=esc.astype(np.float32), node_score=nsc.astype(np.float32), order=np.asarray(od, np.int64), curves={k_: (np.asarray(v[0], np.float32), np.asarray(v[1], np.float32)) for (k_, v) in res.items()}))
        r = dict(backbone=a.backbone, variant=a.variant, n=int(rr.n), B=float(rr.B), seed=seed, params_model=int(rr.params_model), test_auc_stored=float(rr.test_auc), test_auc_recomputed=auc, gate_ok=gate, graphs=len(dump), skipped=skipped, identity_err=id_err, ms_edge=float(np.mean(ms_e)), ms_node=float(np.mean(ms_s)), pred_pos_share=float(np.mean([d['cls'] for d in dump])))
        for k_ in cur:
            ag = MT.aggregate_curves(cur[k_])
            r['fid_plus_' + k_] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
            r['fid_minus_' + k_] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
        r['check_ok'] = gate and id_err < 0.0001
        r['sec'] = time.time() - t0
        if not a.smoke:
            dd = os.path.join(a.out, 'per_seed', a.backbone, a.variant)
            os.makedirs(dd, exist_ok=True)
            torch.save(dict(meta=r, graphs=dump), os.path.join(dd, 'seed%d.pt' % seed))
        rows.append(r)
        if not a.smoke:
            keys = []
            for q in rows:
                keys += [k for k in q if k not in keys]
            with open(base, 'w') as fh:
                wr = csv.DictWriter(fh, fieldnames=keys, restval='')
                wr.writeheader()
                for q in rows:
                    wr.writerow(q)
        print('  seed %d  AUC %.4f (stored %.4f %s)  edge Fid+ %.4f Fid- %.4f (rand %.4f)  sub Fid+ %.4f Fid- %.4f (rand %.4f)  graphs %d  check %s  %.0fs' % (seed, auc, rr.test_auc, 'ok' if gate else 'MISMATCH', r['fid_plus_edge'], r['fid_minus_edge'], r['fid_plus_edge_rand'], r['fid_plus_sub'], r['fid_minus_sub'], r['fid_plus_sub_rand'], r['graphs'], 'ok' if r['check_ok'] else 'FAILED (AUC gate %s, identity %.1e)' % (gate, id_err), r['sec']))
    print('written', base)
    return 0
if __name__ == '__main__':
    sys.exit(main())
