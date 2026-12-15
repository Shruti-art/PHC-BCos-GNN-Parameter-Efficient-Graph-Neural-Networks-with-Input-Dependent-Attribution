# Tables S4 and S9, graph classification (MUTAG, PROTEINS): edge Fid+/Fid- of every variant with the exact split.

from __future__ import print_function
import argparse
import csv
import glob
import hashlib
import os
import shutil
import sys
import time
import numpy as np
import frozen36 as FRZ
import torch
import torch.nn.functional as F
H = os.environ['PHC_ROOT']
G = os.path.join(H, 'small_benchmarks', 'Graph-classification')
SCRIPT = {'GCN': 'gcn-graph.py', 'SAGE': 'graphSAGE1.py', 'GAT': 'gat-graph.py'}
RES = {'GCN': 'gcn-graph-result', 'SAGE': 'sage-graph-result1', 'GAT': 'results-gat-graph-alignment-fixed'}
SEEDS = [42, 7, 123, 999, 2024]
SPARSITY = (0.0, 0.2, 0.4, 0.6, 0.8)

def ckpt_path(bb, ds, v, seed, n, B):
    d = os.path.join(G, RES[bb], 'checkpoints')
    if bb == 'GCN':
        return os.path.join(d, '%s_%s_seed%d_n%d_B%s.pt' % (ds, v, seed, n, str(float(B)).replace('.', 'p')))
    if bb == 'SAGE':
        return os.path.join(d, '%s__%s__n%d__B%s__seed%d.pt' % (ds, v, n, str(float(B)).replace('.', 'p'), seed))
    return os.path.join(d, '%s_%s_seed%d_n%d_B%.1f.pt' % (ds, v, seed, n, B))

# GAT graph models: weighted copies of the script's own gat_propagate, cosine_propagate and PHBCosLayer.forward.
class GatWeighter(object):
    route = 'gat-patch'

    def __init__(self, ns, model, g):
        (self.ns, self.model, self.g) = (ns, model, g)
        self.w = None

    def _run(self, w):
        (ns, S) = (self.ns, self)
        softmax = ns['softmax']
        F_ = ns['F']
        (o_gat, o_cos) = (ns['gat_propagate'], ns['cosine_propagate'])
        o_phb = ns['PHBCosLayer'].forward

        def gat_w(x, edge_index, att_src, att_dst):
            (row, col) = edge_index
            alpha = (x[row] * att_src).sum(-1) + (x[col] * att_dst).sum(-1)
            alpha = F_.leaky_relu(alpha, 0.2)
            alpha = softmax(alpha, row)
            out = torch.zeros_like(x)
            out.index_add_(0, row, (alpha * S.w).unsqueeze(1) * x[col])
            return out

        def cos_w(x, edge_index):
            (row, col) = edge_index
            sim = F_.cosine_similarity(x[row], x[col], dim=1)
            alpha = softmax(sim, row)
            out = torch.zeros_like(x)
            out.index_add_(0, row, (alpha * S.w).unsqueeze(1) * x[col])
            return out

        def phb_w(self_, x, ei):
            h = self_.phm(x)
            (row, col) = ei
            tau = torch.clamp(self_.tau, min=0.3, max=2.0)
            sim = F_.cosine_similarity(h[row], h[col], dim=1) / tau
            alpha = softmax(sim, row)
            agg = torch.zeros_like(h)
            agg.index_add_(0, row, (alpha * S.w).unsqueeze(1) * h[col])
            W = self_.phm.compute_weight()
            out = self_.bcos(agg, W)
            out = x + self_.gamma * self_.drop(out)
            return self_.norm(out)
        (ns['gat_propagate'], ns['cosine_propagate']) = (gat_w, cos_w)
        ns['PHBCosLayer'].forward = phb_w
        try:
            self.w = w
            b = getattr(self.g, 'batch', None)
            if b is None:
                b = torch.zeros(self.g.x.size(0), dtype=torch.long)
            out = self.model(self.g.x, self.g.edge_index, b)
        finally:
            (ns['gat_propagate'], ns['cosine_propagate']) = (o_gat, o_cos)
            ns['PHBCosLayer'].forward = o_phb
        return out[0] if isinstance(out, (tuple, list)) else out

    def __call__(self, w):
        return self._run(w)

    # Checks identity.
    def check_identity(self):
        with torch.no_grad():
            b = getattr(self.g, 'batch', None)
            if b is None:
                b = torch.zeros(self.g.x.size(0), dtype=torch.long)
            plain = self.model(self.g.x, self.g.edge_index, b)
            plain = plain[0] if isinstance(plain, (tuple, list)) else plain
            got = self._run(torch.ones(self.g.edge_index.size(1)))
        return float((plain - got).abs().max())

# md5 checksum of a file.
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        for b in iter(lambda : fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

# TUDataset raw files copied (never written in place) into work/data.
def prepare_data(work, names):
    for nm in names:
        dst = os.path.join(work, 'data', nm, 'raw')
        if os.path.isdir(dst) and os.listdir(dst):
            continue
        cands = []
        for root in (os.path.join(H, 'data'), G, os.path.join(H, 'additional-eval')):
            cands += glob.glob(os.path.join(root, '**', nm, 'raw'), recursive=True)
        if cands:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copytree(cands[0], dst)
            print('  data %s: raw copied from %s' % (nm, cands[0]))
        else:
            print('  data %s: not found on disk, TUDataset will download' % nm)

def _gt_edges(model, g):
    try:
        import phc_eval.edges as ED
        return ED.edge_attribution(model, g)['edge_attr'].detach().numpy()
    except Exception:
        return None

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='MUTAG,PROTEINS')
    ap.add_argument('--code-dir', default=os.path.join(G, 'Backbone-graph'))
    ap.add_argument('--configs', default=os.path.join(H, 'paper_graph_configs.csv'))
    ap.add_argument('--explainers', default='ours,saliency,ig,gnnexp')
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'graph_fid'))
    ap.add_argument('--dump', default='')
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--prepare-only', action='store_true')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + a.tag if a.tag else '')))
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import pandas as pd
    import phc_eval.metrics as MT
    import phc_eval.weighting as WT
    import edge_explainers as EX
    from step39_pg_multiseed import load_harness
    EXPL = [e.strip() for e in a.explainers.split(',') if e.strip()]
    for e in EXPL:
        if e not in EX.NAMES:
            raise SystemExit('unknown explainer ' + e)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()]
    prepare_data(a.work, datasets)
    if a.prepare_only:
        import pandas as pd
        from step39_pg_multiseed import load_harness
        (ns, _) = load_harness(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'prep')
        os.chdir(a.work)
        for d in datasets:
            print('  %s: %s' % (d, ns['load_dataset'](d)))
        return 0
    (ns, aggs) = load_harness(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'g59_' + a.backbone)
    print('step59 graph Fid  backbone %s  aggs %s  explainers %s' % (a.backbone, aggs, EXPL))
    cfgs = pd.read_csv(a.configs)
    cfgs = cfgs[cfgs.backbone == a.backbone]
    seedwise = None
    if a.backbone == 'GCN':
        p = os.path.join(G, RES['GCN'], 'seedwise_results.csv')
        seedwise = pd.read_csv(p) if os.path.isfile(p) else None
    dev = torch.device('cpu')
    base = os.path.join(a.out, 'graph_fid_%s%s%s' % (a.backbone, '_smoke' if a.smoke else '', '_' + a.tag if a.tag else ''))
    rows = []
    cwd = os.getcwd()
    for ds in datasets:
        os.chdir(a.work)
        dset = ns['load_dataset'](ds)
        os.chdir(cwd)
        dcfg = ns['DATASET_CONFIG'][ds]
        for (_, c) in cfgs[cfgs.dataset == ds].iterrows():
            (v, n, B) = (c.variant, int(c.n), float(c.B))
            print('\n  %s / %s  n=%d B=%s' % (ds, v, n, B))
            for seed in SEEDS[:1] if a.smoke else SEEDS:
                ck = ckpt_path(a.backbone, ds, v, seed, n, B)
                if not os.path.isfile(ck):
                    print('    seed %d: checkpoint missing %s' % (seed, ck))
                    continue
                t0 = time.time()
                if a.backbone == 'GAT':
                    (tr, va, te) = ns['make_split_indices'](len(dset), seed)
                    (test_ds, val_ds) = (dset[te], dset[va])
                    te_idx = te.cpu().numpy()
                else:
                    ns['set_seed'](seed)
                    (_, vl, tl) = ns['build_loaders'](dset, batch=dcfg['batch'])
                    (test_ds, val_ds) = (tl.dataset, vl.dataset)
                    ti = getattr(test_ds, '_indices', None)
                    te_idx = np.asarray([] if ti is None else ti.cpu().numpy() if torch.is_tensor(ti) else list(ti), dtype=np.int64)
                if a.backbone == 'GCN':
                    model = ns['build_model'](v, dset.num_features, dcfg['hidden'], dset.num_classes, n, B, dcfg['dropout'])
                elif a.backbone == 'SAGE':
                    model = ns['build_model'](v, dset.num_features, dcfg['hidden'], dcfg['mid'], dset.num_classes, n, B, dcfg['dropout'])
                else:
                    model = ns['build_model'](dset, dcfg, v, n, B)
                st = torch.load(ck, map_location=dev)
                sd = st.get('model_state_dict', st) if isinstance(st, dict) else st
                model.load_state_dict(sd, strict=True)
                model.eval()
                FRZ.set(model, ns, (ds, v, seed))
                for p_ in model.parameters():
                    p_.requires_grad_(False)

                def fwd(g):
                    b = torch.zeros(g.x.size(0), dtype=torch.long)
                    out = model(g.x, g.edge_index, b)
                    return out[0] if isinstance(out, (tuple, list)) else out
                with torch.no_grad():
                    lt = torch.cat([fwd(g) for g in test_ds])
                    lv = torch.cat([fwd(g) for g in val_ds])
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
                ok = ref == ref and abs(got - ref) < 1e-06
                ecur = {e: [] for e in EXPL}
                etime = {e: [] for e in EXPL}
                dgraphs = []
                skipped = 0
                route = None
                graphs = list(test_ds)[:3] if a.smoke else list(test_ds)
                for (gi, g) in enumerate(graphs):
                    E = g.edge_index.size(1)
                    if E < 2:
                        skipped += 1
                        continue
                    g.batch = torch.zeros(g.x.size(0), dtype=torch.long)
                    ew = GatWeighter(ns, model, g) if a.backbone == 'GAT' else WT.EdgeWeighter(model, g, freeze=False)
                    route = ew.route
                    if ew.check_identity() > 0.0001:
                        skipped += 1
                        continue
                    with torch.no_grad():
                        lo = fwd(g)
                    cl = int(lo.argmax(1))
                    p0 = float(torch.softmax(lo, 1)[0, cl])
                    cand = torch.arange(E)
                    (gid, _) = MT.edge_pair_groups(g.edge_index.numpy())

                    def f_logit(w):
                        return ew(w)[0, cl]

                    def f_logp(w):
                        return torch.log_softmax(ew(w), 1)[0, cl]

                    def curve(sc):
                        (plus, minus) = ([], [])
                        for s in SPARSITY:
                            m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid))
                            with torch.no_grad():
                                pp = torch.softmax(fwd(type(g)(x=g.x, edge_index=g.edge_index[:, ~m])), 1)
                                pm = torch.softmax(fwd(type(g)(x=g.x, edge_index=g.edge_index[:, m])), 1)
                            plus.append(p0 - float(pp[0, cl]))
                            minus.append(p0 - float(pm[0, cl]))
                        return (plus, minus)
                    FRZ.check(lambda xx: fwd(type(g)(x=xx, edge_index=g.edge_index))[0, cl], g.x.float())
                    rec = dict(test_pos=gi, p0=p0, cls=cl, edges=E, scores={}, curves={})
                    for e in EXPL:
                        t1 = time.perf_counter()
                        sc = np.asarray(FRZ.run(e, f_logit, f_logp, E, cand, dev, seed=seed * 100003 + gi), np.float64)
                        etime[e].append(1000.0 * (time.perf_counter() - t1))
                        if e == 'ours':
                            _ref = _gt_edges(model, g)
                            if _ref is not None:
                                FRZ.check_edges(sc, _ref)
                        (pl, mi) = curve(sc)
                        ecur[e].append({'sparsity': list(SPARSITY), 'fid_plus': pl, 'fid_minus': mi, 'fid_delta': [x - y for (x, y) in zip(pl, mi)]})
                        rec['scores'][e] = sc.astype(np.float32)
                        rec['curves'][e] = (np.asarray(pl, np.float32), np.asarray(mi, np.float32))
                    dgraphs.append(rec)
                r = dict(dataset=ds, backbone=a.backbone, variant=v, n=n, B=B, seed=seed, params=sum((p_.numel() for p_ in model.parameters())), test_acc=acc, val_acc=vacc, gate=what, gate_ref=ref, gate_ok=ok, route=route, graphs=len(dgraphs), skipped=skipped, paper_acc=c.get('paper_acc'), paper_sd=c.get('paper_sd'), paper_params_K=c.get('paper_params_K'))
                for e in EXPL:
                    if ecur[e]:
                        ag = MT.aggregate_curves(ecur[e])
                        r['fid_plus_' + e] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                        r['fid_minus_' + e] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                        r['ms_' + e] = float(np.mean(etime[e]))
                r['fid_plus'] = r.get('fid_plus_' + EXPL[0], float('nan'))
                r['fid_minus'] = r.get('fid_minus_' + EXPL[0], float('nan'))
                r['sec'] = time.time() - t0
                if a.dump:
                    dd = os.path.join(a.dump, 'graph', a.backbone, ds, v)
                    os.makedirs(os.path.join(dd, 'ckpt'), exist_ok=True)
                    cdst = os.path.join(dd, 'ckpt', os.path.basename(ck))
                    if not os.path.isfile(cdst):
                        shutil.copy2(ck, cdst)
                    (r['checkpoint'], r['checkpoint_md5']) = (ck, md5(ck))
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY)), test_logits=lt, test_y=yt, val_logits=lv, val_y=yv, test_index=te_idx, graphs=dgraphs), os.path.join(dd, 'seed%d.pt' % seed))
                rows.append(r)
                print('    seed %-5d %s acc %.4f (ref %.4f %s)  graphs %d  %s  %.0fs' % (seed, what, got, ref, 'ok' if ok else 'MISMATCH', len(dgraphs), '  '.join(('%s %.3f/%.3f' % (e, r.get('fid_plus_' + e, np.nan), r.get('fid_minus_' + e, np.nan)) for e in EXPL)), r['sec']))
                keys = []
                for rr in rows:
                    keys += [k for k in rr if k not in keys]
                with open(base + '.csv', 'w') as fh:
                    w_ = csv.DictWriter(fh, fieldnames=keys, restval='')
                    w_.writeheader()
                    for rr in rows:
                        w_.writerow(rr)
    if not rows:
        print('no rows')
        return 1
    df = pd.DataFrame(rows)
    print('\nSUMMARY  test acc mean (sd ddof=0 | ddof=1)  vs paper, params, Fid+ ours')
    for ((ds, v), g) in df.groupby(['dataset', 'variant'], sort=False):
        print('  %-9s %-20s acc %.3f (%.3f|%.3f)  paper %.3f+-%.3f  params %.1fK (paper %.1fK)  gate %d/%d  Fid+ %.3f' % (ds, v, g.test_acc.mean(), g.test_acc.std(ddof=0), g.test_acc.std(ddof=1) if len(g) > 1 else 0, g.paper_acc.iloc[0], g.paper_sd.iloc[0], g.params.iloc[0] / 1000.0, g.paper_params_K.iloc[0], int(g.gate_ok.sum()), len(g), g.fid_plus.mean()))
    print('written %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
