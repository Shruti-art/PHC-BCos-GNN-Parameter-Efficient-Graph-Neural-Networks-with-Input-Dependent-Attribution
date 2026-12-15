# Graph classification subgraph fidelity with the exact split.

from __future__ import print_function
import argparse
import csv
import os
import sys
import time
import numpy as np
import frozen36 as FRZ
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step59_graph_fid as S
H = os.environ['PHC_ROOT']
SPARSITY = (0.2, 0.4, 0.6, 0.8)

# Node order of greedy connected growth (rng given: random growth).
def grow(score, nbrs, rng=None):
    N = len(score)
    left = set(range(N))
    (order, frontier) = ([], set())
    while left:
        if frontier:
            cand = list(frontier)
        else:
            cand = list(left)
        if rng is None:
            u = max(cand, key=lambda i: (score[i], -i))
        else:
            u = cand[int(rng.integers(len(cand)))]
        order.append(u)
        left.discard(u)
        frontier.discard(u)
        frontier |= nbrs[u] & left
    return order

def n_components(nodes, nbrs):
    nodes = set(nodes)
    (seen, k) = (set(), 0)
    for s0 in nodes:
        if s0 in seen:
            continue
        k += 1
        st = [s0]
        seen.add(s0)
        while st:
            u = st.pop()
            for w in nbrs[u] & nodes:
                if w not in seen:
                    seen.add(w)
                    st.append(w)
    return k

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='MUTAG,PROTEINS')
    ap.add_argument('--code-dir', default=os.path.join(S.G, 'Backbone-graph'))
    ap.add_argument('--configs', default=os.path.join(H, 'paper_graph_configs.csv'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'graph_subgraph_fid'))
    ap.add_argument('--dump', default=os.path.join(H, 'experiments', 'per_seed_graph_subgraph'))
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + getattr(a, 'tag', '') if getattr(a, 'tag', '') else '')))
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.utils import subgraph
    from step39_pg_multiseed import load_harness
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()]
    S.prepare_data(a.work, datasets)
    (ns, _) = load_harness(os.path.join(a.code_dir, S.SCRIPT[a.backbone]), 'g65_' + a.backbone)
    cfgs = pd.read_csv(a.configs)
    cfgs = cfgs[cfgs.backbone == a.backbone]
    seedwise = None
    if a.backbone == 'GCN':
        p = os.path.join(S.G, S.RES['GCN'], 'seedwise_results.csv')
        seedwise = pd.read_csv(p) if os.path.isfile(p) else None
    base = os.path.join(a.out, 'graph_subgraph_fid_%s%s' % (a.backbone, '_smoke' if a.smoke else ''))
    print('step65 graph subgraph Fid  backbone %s' % a.backbone)
    rows = []
    cwd = os.getcwd()

    def write(path):
        keys = []
        for rr in rows:
            keys += [k for k in rr if k not in keys]
        with open(path, 'w') as fh:
            w_ = csv.DictWriter(fh, fieldnames=keys, restval='')
            w_.writeheader()
            for rr in rows:
                w_.writerow(rr)
    for ds in datasets:
        os.chdir(a.work)
        dset = ns['load_dataset'](ds)
        os.chdir(cwd)
        dcfg = ns['DATASET_CONFIG'][ds]
        for (_, c) in cfgs[cfgs.dataset == ds].iterrows():
            (v, n, B) = (c.variant, int(c.n), float(c.B))
            print('\n  %s / %s  n=%d B=%s' % (ds, v, n, B))
            for seed in S.SEEDS[:1] if a.smoke else S.SEEDS:
                ck = S.ckpt_path(a.backbone, ds, v, seed, n, B)
                if not os.path.isfile(ck):
                    print('    seed %d: checkpoint missing %s' % (seed, ck))
                    continue
                t0 = time.time()
                if a.backbone == 'GAT':
                    (tr, va, te) = ns['make_split_indices'](len(dset), seed)
                    (test_ds, val_ds) = (dset[te], dset[va])
                else:
                    ns['set_seed'](seed)
                    (_, vl, tl) = ns['build_loaders'](dset, batch=dcfg['batch'])
                    (test_ds, val_ds) = (tl.dataset, vl.dataset)
                if a.backbone == 'GCN':
                    model = ns['build_model'](v, dset.num_features, dcfg['hidden'], dset.num_classes, n, B, dcfg['dropout'])
                elif a.backbone == 'SAGE':
                    model = ns['build_model'](v, dset.num_features, dcfg['hidden'], dcfg['mid'], dset.num_classes, n, B, dcfg['dropout'])
                else:
                    model = ns['build_model'](dset, dcfg, v, n, B)
                st = torch.load(ck, map_location='cpu')
                sd = st.get('model_state_dict', st) if isinstance(st, dict) else st
                model.load_state_dict(sd, strict=True)
                model.eval()
                FRZ.set(model, ns, (ds, v, seed))
                for p_ in model.parameters():
                    p_.requires_grad_(False)

                def fwd(x, ei):
                    b = torch.zeros(x.size(0), dtype=torch.long)
                    out = model(x, ei, b)
                    return out[0] if isinstance(out, (tuple, list)) else out
                with torch.no_grad():
                    lt = torch.cat([fwd(g.x, g.edge_index) for g in test_ds])
                    lv = torch.cat([fwd(g.x, g.edge_index) for g in val_ds])
                yt = torch.cat([g.y for g in test_ds]).view(-1)
                yv = torch.cat([g.y for g in val_ds]).view(-1)
                acc = float((lt.argmax(1) == yt).float().mean())
                vacc = float((lv.argmax(1) == yv).float().mean())
                if a.backbone == 'GCN':
                    ref = float('nan')
                    if seedwise is not None:
                        q = seedwise[(seedwise.dataset == ds) & (seedwise.model == v) & (seedwise.seed == seed) & (seedwise.n == n) & ((seedwise.B - B).abs() < 1e-09)]
                        ref = float(q.acc.iloc[0]) if len(q) else float('nan')
                    (got, what) = (acc, 'test')
                elif a.backbone == 'SAGE':
                    ref = float(st.get('meta', {}).get('best_test', float('nan')))
                    (got, what) = (acc, 'test')
                else:
                    ref = float(st.get('best_val_acc', float('nan')))
                    (got, what) = (vacc, 'val')
                gate_ok = ref == ref and abs(got - ref) < 1e-06
                rrng = np.random.default_rng(int(seed) + 7)
                cur = {'ours': [], 'random': []}
                (conn, dgraphs, tms, chk) = ([], [], [], [])
                graphs = list(test_ds)[:3] if a.smoke else list(test_ds)
                for (gi, g) in enumerate(graphs):
                    N = g.x.size(0)
                    if N < 3:
                        continue
                    gx = g.x.float()
                    ei = g.edge_index
                    with torch.no_grad():
                        lo = fwd(gx, ei)
                    cl = int(lo.argmax(1))
                    p0 = float(torch.softmax(lo, 1)[0, cl])
                    t1 = time.perf_counter()
                    x = gx.clone().requires_grad_(True)
                    gr = FRZ.grad_x(lambda xx: fwd(xx, ei)[0, cl], x)
                    FRZ.check(lambda xx: fwd(xx, ei)[0, cl], gx)
                    score = (gx * gr).sum(1).numpy().astype(np.float64)
                    nbrs = [set() for _ in range(N)]
                    for (s_, t_) in ei.t().tolist():
                        if s_ != t_:
                            nbrs[s_].add(t_)
                            nbrs[t_].add(s_)
                    allv = torch.arange(N)
                    (e_all, _) = subgraph(allv, ei, relabel_nodes=True, num_nodes=N)
                    with torch.no_grad():
                        chk.append(abs(float(torch.softmax(fwd(gx[allv], e_all), 1)[0, cl]) - p0))
                    orders = {'ours': grow(score, nbrs), 'random': grow(score, nbrs, rrng)}
                    tms.append(1000.0 * (time.perf_counter() - t1))
                    rec = dict(test_pos=gi, cls=cl, p0=p0, nodes=N, score=score.astype(np.float32), order={}, curves={})
                    for (en, od) in orders.items():
                        (plus, minus) = ([], [])
                        for s in SPARSITY:
                            k = int(round((1.0 - s) * N))
                            k = min(max(k, 1), N - 1)
                            expl = torch.as_tensor(sorted(od[:k]))
                            rest = torch.as_tensor(sorted(od[k:]))
                            if en == 'ours':
                                conn.append(n_components(od[:k], nbrs) == 1)
                            (e_r, _) = subgraph(rest, ei, relabel_nodes=True, num_nodes=N)
                            (e_k, _) = subgraph(expl, ei, relabel_nodes=True, num_nodes=N)
                            with torch.no_grad():
                                pp = float(torch.softmax(fwd(gx[rest], e_r), 1)[0, cl])
                                pq = float(torch.softmax(fwd(gx[expl], e_k), 1)[0, cl])
                            plus.append(p0 - pp)
                            minus.append(p0 - pq)
                        cur[en].append({'sparsity': list(SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x_ - y_ for (x_, y_) in zip(plus, minus)]})
                        rec['order'][en] = np.asarray(od, np.int64)
                        rec['curves'][en] = (np.asarray(plus, np.float32), np.asarray(minus, np.float32))
                    dgraphs.append(rec)
                if not cur['ours']:
                    continue
                r = dict(dataset=ds, backbone=a.backbone, variant=v, n=n, B=B, seed=seed, params=sum((p_.numel() for p_ in model.parameters())), test_acc=acc, val_acc=vacc, gate=what, gate_ref=ref, gate_ok=gate_ok, graphs=len(dgraphs), connected=float(np.mean(conn)), ms_ours=float(np.mean(tms)), check_err=float(np.max(chk)))
                r['check_ok'] = r['check_err'] < 1e-05
                for en in ('ours', 'random'):
                    ag = MT.aggregate_curves(cur[en])
                    sfx = '' if en == 'ours' else '_random'
                    r['sub_fid_plus' + sfx] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                    r['sub_fid_minus' + sfx] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                r['sec'] = time.time() - t0
                if not a.smoke:
                    dd = os.path.join(a.dump, 'graph', a.backbone, ds, v)
                    os.makedirs(dd, exist_ok=True)
                    (r['checkpoint'], r['checkpoint_md5']) = (ck, S.md5(ck))
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY), node_score='sum_j x*dlogit_c/dx', explanation='greedy connected growth'), test_logits=lt, test_y=yt, graphs=dgraphs), os.path.join(dd, 'seed%d.pt' % seed))
                rows.append(r)
                if not a.smoke:
                    write(base + '.csv')
                print('    seed %-5d %s acc %.4f (ref %.4f %s)  subFid+ %.4f  subFid- %.4f | random %.4f / %.4f  connected %.2f  graphs %d  check %s  %.0fs' % (seed, what, got, ref, 'ok' if gate_ok else 'MISMATCH', r['sub_fid_plus'], r['sub_fid_minus'], r['sub_fid_plus_random'], r['sub_fid_minus_random'], r['connected'], r['graphs'], 'ok' if r['check_ok'] else 'FAILED %.1e' % r['check_err'], r['sec']))
    if not rows:
        print('no rows')
        return 1
    write(base + '.csv')
    df = pd.DataFrame(rows)
    print('\nSUMMARY (mean +- sd over seeds)')
    for ((ds, v), g) in df.groupby(['dataset', 'variant'], sort=False):
        sd = lambda c: g[c].std(ddof=1) if len(g) > 1 else 0.0
        print('  %-9s %-20s acc %.3f +- %.3f  subFid+ %.3f +- %.3f  subFid- %.3f +- %.3f  random %.3f / %.3f  connected %.2f  gate %d/%d' % (ds, v, g.test_acc.mean(), sd('test_acc'), g.sub_fid_plus.mean(), sd('sub_fid_plus'), g.sub_fid_minus.mean(), sd('sub_fid_minus'), g.sub_fid_plus_random.mean(), g.sub_fid_minus_random.mean(), g.connected.mean(), int(g.gate_ok.sum()), len(g)))
    print('written %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
