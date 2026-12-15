# Tables S4 and S9, node classification: edge Fid+/Fid- of every variant with the exact split.

from __future__ import print_function
import argparse
import ast
import csv
import os
import sys
import time
import types
import numpy as np
import frozen36 as FRZ
import torch
import torch.nn.functional as F
H = os.environ['PHC_ROOT']
SCRIPT = {'GCN': 'gcn.py', 'SAGE': 'graphSAGE.py', 'GAT': 'gat.py'}
RESDIR = {'GCN': 'results-gcnfixed', 'SAGE': 'results-graphsage-node-all-models-final', 'GAT': 'results-gat-node-all-models-final'}
VARIANTS = {'GCN': ['Baseline-GCN', 'PHC-GCN', 'BCOS-GCN', 'PHC-BCOS-GCN'], 'SAGE': ['Baseline-GraphSAGE', 'PHC-GraphSAGE', 'BCOS-GraphSAGE', 'PHC-BCOS-GraphSAGE'], 'GAT': ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']}
SPARSITY = (0.0, 0.2, 0.4, 0.6, 0.8)
KEEP = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.Assign, ast.AnnAssign, ast.Try)

# Loads the model definitions from a training script without running it.
def load_defs(path, name):
    tree = ast.parse(open(path).read(), filename=path)
    mod = types.ModuleType(name)
    mod.__file__ = path
    sys.modules[name] = mod
    for node in tree.body:
        if isinstance(node, KEEP):
            m = ast.Module(body=[node], type_ignores=[])
            ast.fix_missing_locations(m)
            try:
                exec(compile(m, path, 'exec'), mod.__dict__)
            except Exception:
                pass
    return mod

# Edge-weighted copies of the aggregation functions of a model.
class Patch(object):

    def __init__(self, mod):
        self.mod = mod
        self.w = None
        self.undo = []

    def _wfull(self, n_nodes, e_total, device, dtype):
        w = self.w
        e = w.numel()
        return torch.cat([w.to(dtype), torch.ones(e_total - e, device=device, dtype=dtype)])

    def __enter__(self):
        (m, P) = (self.mod, self)
        asl = m.add_self_loops

        def gcn_w(x, edge_index):
            (ei, _) = asl(edge_index, num_nodes=x.size(0))
            (source, target) = ei
            deg = torch.bincount(target, minlength=x.size(0)).float()
            dis = deg.pow(-0.5)
            dis[dis == float('inf')] = 0.0
            norm = dis[source] * dis[target]
            wf = P._wfull(x.size(0), ei.size(1), x.device, norm.dtype)
            out = torch.zeros_like(x)
            out.index_add_(0, target, (norm * wf).unsqueeze(1) * x[source])
            return out

        def legacy_w(self_, x, edge_index, W):
            (ei, _) = asl(edge_index, num_nodes=x.size(0))
            (row, col) = ei
            deg = torch.bincount(row, minlength=x.size(0)).float()
            di = deg.pow(-0.5)
            di[di == float('inf')] = 0.0
            norm = di[row] * di[col]
            wf = P._wfull(x.size(0), ei.size(1), x.device, norm.dtype)
            xp = x @ W.t()
            out = torch.zeros_like(xp)
            out.index_add_(0, row, (norm * wf).unsqueeze(1) * xp[col])
            return out

        def sage_w(x, edge_index):
            (ei, _) = asl(edge_index, num_nodes=x.size(0))
            (row, col) = ei
            deg = torch.bincount(row, minlength=x.size(0)).float().clamp(min=1)
            wf = P._wfull(x.size(0), ei.size(1), x.device, x.dtype)
            out = torch.zeros_like(x)
            out.index_add_(0, row, wf.unsqueeze(1) * x[col])
            return out / deg.unsqueeze(1)

        def dot_w(h, edge_index):
            import math
            (ei, _) = asl(edge_index, num_nodes=h.size(0))
            (row, col) = ei
            score = (h[row] * h[col]).sum(dim=1) / math.sqrt(max(1, h.size(1)))
            alpha = m.softmax(score, row, num_nodes=h.size(0))
            wf = P._wfull(h.size(0), ei.size(1), h.device, alpha.dtype)
            out = torch.zeros_like(h)
            out.index_add_(0, row, (alpha * wf).unsqueeze(1) * h[col])
            return out

        def bcos_att_w(h, edge_index, B, dropout_layer=None):
            (ei, _) = asl(edge_index, num_nodes=h.size(0))
            (row, col) = ei
            cos = F.cosine_similarity(h[row], h[col], dim=1, eps=1e-08)
            score = torch.abs(cos).pow(B)
            denom = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
            denom.index_add_(0, row, score)
            alpha = score / (denom[row] + 1e-08)
            if dropout_layer is not None:
                alpha = dropout_layer(alpha)
            wf = P._wfull(h.size(0), ei.size(1), h.device, alpha.dtype)
            out = torch.zeros_like(h)
            out.index_add_(0, row, (alpha * wf).unsqueeze(1) * h[col])
            return out
        for (name, fn) in (('gcn_normalized_aggregate', gcn_w), ('sage_aggregate', sage_w), ('dot_gat_aggregate', dot_w), ('bcos_attention_aggregate', bcos_att_w)):
            if name in m.__dict__:
                self.undo.append((m.__dict__, name, m.__dict__[name]))
                m.__dict__[name] = fn
        cls = m.__dict__.get('PHBCosGCNLayer')
        if cls is not None and hasattr(cls, '_legacy_preproject_aggregate'):
            self.undo.append((cls, '_legacy_preproject_aggregate', cls.__dict__['_legacy_preproject_aggregate']))
            setattr(cls, '_legacy_preproject_aggregate', legacy_w)
        return self

    def __exit__(self, *a):
        for (holder, name, orig) in reversed(self.undo):
            if isinstance(holder, dict):
                holder[name] = orig
            else:
                setattr(holder, name, orig)
        self.undo = []
        return False

# Message direction of this model's aggregation: GCN's gcn_normalized_aggregate sends edge_index[0] -> edge_index[1].
def flow_of(mod, model):
    if 'gcn_normalized_aggregate' in mod.__dict__:
        legacy = any((getattr(mm, 'hidden_mode', '') == 'legacy_preproject' for mm in model.modules()))
        return 'target_to_source' if legacy else 'source_to_target'
    return 'target_to_source'

def dump_path(a, ds, variant, seed, split):
    return os.path.join(a.dump, 'node', a.backbone, ds, variant, 'seed%d_split%d.pt' % (int(seed), int(split)))

# md5 checksum of a file.
def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda : fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def ms(v):
    v = [x for x in v if x == x]
    if not v:
        return '-'
    return '%.4f +- %.4f' % (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='Cora,CiteSeer,PubMed,Cornell,Texas')
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'node'))
    ap.add_argument('--orig', default=os.path.join(H, 'small_benchmarks', 'Node-classification'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'node_fid'))
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--configs', default=os.path.join(H, 'paper_node_configs.csv'), help="the paper's (manually chosen) n and B per cell, with the table's accuracy for a reproduction check")
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--eval-set', default='test', choices=['test', 'val'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--explainers', default='ours', help='comma list from edge_explainers.NAMES')
    ap.add_argument('--dump', default='', help='save per-seed explanations/logits + a checkpoint copy under this folder (see header)')
    ap.add_argument('--acc-only', action='store_true', help='only reproduce accuracy/params of every run (minutes): checks the paper configs before Fid')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + a.tag if a.tag else '')))
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import phc_eval.metrics as MT
    import edge_explainers as EX
    EXPL = [e.strip() for e in a.explainers.split(',') if e.strip()]
    for e in EXPL:
        if e not in EX.NAMES:
            raise SystemExit('unknown explainer %s (have %s)' % (e, EX.NAMES))
    from torch_geometric.datasets import Planetoid, WebKB
    from torch_geometric.utils import k_hop_subgraph
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    mod = load_defs(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'node_%s' % a.backbone)
    resdir = os.path.join(a.orig, RESDIR[a.backbone])
    best = pd.read_csv(a.configs)
    best = best[best.backbone == a.backbone]
    print('step51 node Fid  backbone %s  code %s' % (a.backbone, a.code_dir))
    rows = []
    base = os.path.join(a.out, 'node_fid_%s%s%s' % (a.backbone, '_smoke' if a.smoke else '_acc' if a.acc_only else '', '_' + a.tag if a.tag else ''))

    def key(ds, variant, n, B, seed, split):
        return (ds, variant, int(n), round(float(B), 4), int(seed), int(split))

    def cfg_list(ds):
        for variant in VARIANTS[a.backbone]:
            bb_ = best[(best.dataset == ds) & (best.variant == variant)]
            if not len(bb_):
                print('  %s %s: not in %s' % (ds, variant, a.configs))
            for i in range(len(bb_)):
                yield (variant, bb_.iloc[i:i + 1])

    def pcol(b, c):
        return float(b[c].iloc[0]) if c in b.columns else float('nan')
    done = set()
    if os.path.isfile(base + '_partial.csv') and (not a.smoke):
        prev = pd.read_csv(base + '_partial.csv')
        rows = prev.to_dict('records')
        if a.dump:
            rows = [r for r in rows if os.path.isfile(dump_path(a, r['dataset'], r['variant'], r['seed'], r['split']))]
        done = {key(r['dataset'], r['variant'], r['n'], r['B'], r['seed'], r['split']) for r in rows}
        print('resuming: %d runs already in %s_partial.csv' % (len(done), os.path.basename(base)))

    def flush():
        if not rows:
            return
        keys = []
        for rr in rows:
            keys += [kk for kk in rr if kk not in keys]
        with open(base + '_partial.csv', 'w') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval='')
            w.writeheader()
            for r in rows:
                w.writerow(r)
    for ds in [d.strip() for d in a.datasets.split(',') if d.strip()]:
        if ds in ('Cora', 'CiteSeer', 'PubMed'):
            dset = Planetoid(os.path.join(a.data_root, 'Planetoid'), ds)
        else:
            dset = WebKB(a.data_root, ds)
        data = dset[0].to(dev)
        cfg = mod.DATASET_CONFIG[ds]
        runs = mod.evaluation_runs(data)
        if a.smoke:
            runs = runs[:1]
        ei_all = data.edge_index
        E = ei_all.size(1)
        ei_und = torch.cat([ei_all, ei_all.flip(0)], 1)
        for (variant, b) in cfg_list(ds):
            paper_acc = pcol(b, 'paper_acc')
            paper_sd = pcol(b, 'paper_sd')
            paper_k = pcol(b, 'paper_params_K')
            (n, B) = (int(b.n.iloc[0]), float(b.B.iloc[0]))
            print('\n  %s / %s  n=%d B=%s  (%d runs)' % (ds, variant, n, B, len(runs)))
            for (seed, split) in runs:
                if key(ds, variant, n, B, seed, split) in done:
                    continue
                ck = os.path.join(resdir, 'checkpoints', ds, '%s_%s_n%d_B%s_seed%d_split%d.pt' % (ds, variant, n, mod.safe_name(B), seed, split))
                if not os.path.isfile(ck):
                    print('    seed %d split %d: checkpoint missing %s' % (seed, split, os.path.basename(ck)))
                    continue
                t0 = time.time()
                st = torch.load(ck, map_location=dev)
                model = mod.build_model(variant, dset.num_node_features, cfg['hid'], dset.num_classes, n, B, cfg.get('dropout', cfg.get('drop')), ds).to(dev)
                model.load_state_dict(st['model_state_dict'], strict=True)
                model.eval()
                FRZ.set(model, mod, (ds, variant, seed, split))
                for p in model.parameters():
                    p.requires_grad_(False)
                test_mask = mod.get_mask(data.test_mask, split)
                with torch.no_grad():
                    logits = model(data.x, ei_all)
                acc = float((logits.argmax(1)[test_mask] == data.y[test_mask]).float().mean())
                acc_ck = float(st.get('test_acc', float('nan')))
                val_mask = mod.get_mask(data.val_mask, split)
                val_acc = float((logits.argmax(1)[val_mask] == data.y[val_mask]).float().mean())
                P = Patch(mod)
                P.w = torch.ones(E, device=dev)
                with P, torch.no_grad():
                    lw = model(data.x, ei_all)
                ident = float((lw - logits).abs().max())
                if ident > 0.0001 * max(1.0, float(logits.abs().max())):
                    print('    seed %d: weighted forward differs from the model (%.2e) -- skipping' % (seed, ident))
                    continue
                flow = flow_of(mod, model)
                probs = torch.softmax(logits, 1)
                tidx = torch.nonzero(val_mask if a.eval_set == 'val' else test_mask).view(-1).cpu().numpy()
                rng = np.random.default_rng(seed)
                k = 0 if a.acc_only else min(len(tidx), 5 if a.smoke else a.nodes)
                pick = np.sort(rng.choice(tidx, size=k, replace=False))
                curves = []
                dnodes = []
                ecurves = {e: [] for e in EXPL}
                etime = {e: [] for e in EXPL}
                zero_grad = 0
                no_edges = 0
                full_nodes = 0
                sub_sizes = []
                for v in pick.tolist():
                    c = int(logits[v].argmax())
                    p0 = float(probs[v, c])
                    (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, ei_und, num_nodes=data.num_nodes)
                    nin = torch.zeros(data.num_nodes, dtype=torch.bool, device=dev)
                    nin[subset] = True
                    eid = torch.nonzero(nin[ei_all[0]] & nin[ei_all[1]]).view(-1)
                    relab = torch.full((data.num_nodes,), -1, dtype=torch.long, device=dev)
                    relab[subset] = torch.arange(subset.numel(), device=dev)
                    G_ei = relab[ei_all[:, eid]]
                    G_x = data.x[subset]
                    G_v = int(relab[v])
                    with torch.no_grad():
                        ls = model(G_x, G_ei)[G_v]
                    if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
                        full_nodes += 1
                        (G_ei, G_x, G_v) = (ei_all, data.x, int(v))
                        eid = torch.arange(E, device=dev)
                    sub_sizes.append(int(G_x.size(0)))
                    GE = G_ei.size(1)
                    (recv_nodes, _e, _m, _em) = k_hop_subgraph(G_v, 1, G_ei, num_nodes=G_x.size(0), flow=flow)
                    recv = G_ei[1] if flow == 'source_to_target' else G_ei[0]
                    inset = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
                    inset[recv_nodes] = True
                    cand = torch.nonzero(inset[recv]).view(-1)
                    if cand.numel() < 1:
                        no_edges += 1
                        continue

                    def f_logit(wv):
                        P.w = wv
                        with P:
                            return model(G_x, G_ei)[G_v, c]

                    def f_logp(wv):
                        P.w = wv
                        with P:
                            return torch.log_softmax(model(G_x, G_ei), 1)[G_v, c]
                    (gid, _) = MT.edge_pair_groups(ei_all[:, eid[cand]].cpu().numpy())

                    def curve(sc):
                        (plus, minus) = ([], [])
                        for s in SPARSITY:
                            m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
                            keep_p = torch.ones(GE, dtype=torch.bool, device=dev)
                            keep_p[cand[m]] = False
                            keep_m = torch.ones(GE, dtype=torch.bool, device=dev)
                            keep_m[cand[~m]] = False
                            with torch.no_grad():
                                pp = torch.softmax(model(G_x, G_ei[:, keep_p]), 1)
                                pm = torch.softmax(model(G_x, G_ei[:, keep_m]), 1)
                            plus.append(p0 - float(pp[G_v, c]))
                            minus.append(p0 - float(pm[G_v, c]))
                        return (plus, minus)
                    FRZ.check(lambda xx: model(xx, G_ei)[G_v, c], G_x)
                    (esc, ecur) = ({}, {})
                    for en in EXPL:
                        t1 = time.perf_counter()
                        esc[en] = np.asarray(FRZ.run(en, f_logit, f_logp, GE, cand, dev, seed=int(seed) * 100003 + int(v)), np.float64)
                        etime[en].append(1000.0 * (time.perf_counter() - t1))
                        ecur[en] = curve(esc[en])
                        ecurves[en].append({'sparsity': list(SPARSITY), 'fid_plus': ecur[en][0], 'fid_minus': ecur[en][1], 'fid_delta': [x - y for (x, y) in zip(*ecur[en])]})
                    sc = esc[EXPL[0]]
                    (plus, minus) = ecur[EXPL[0]]
                    if not np.any(sc != 0):
                        zero_grad += 1
                    dnodes.append(dict(node=int(v), cls=c, p0=p0, cand_eid=eid[cand].cpu().numpy().astype(np.int64), score=sc.astype(np.float32), fid_plus=np.asarray(plus, np.float32), fid_minus=np.asarray(minus, np.float32), sub_nodes=int(G_x.size(0)), **{} if len(EXPL) == 1 else dict(scores={e: esc[e].astype(np.float32) for e in EXPL}, curves={e: (np.asarray(ecur[e][0], np.float32), np.asarray(ecur[e][1], np.float32)) for e in EXPL})))
                    curves.append({'sparsity': list(SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x - y for (x, y) in zip(plus, minus)]})
                if not curves and (not a.acc_only):
                    continue
                agg = MT.aggregate_curves(curves) if curves else None
                fp = MT.fid_auc(agg, 'fid_plus', lo=0.2) if agg else float('nan')
                fm = MT.fid_auc(agg, 'fid_minus', lo=0.2) if agg else float('nan')
                r = dict(dataset=ds, backbone=a.backbone, variant=variant, n=n, B=B, seed=seed, split=split, params=sum((p.numel() for p in model.parameters())), test_acc=acc, test_acc_ckpt=acc_ck, val_acc=val_acc, eval_set=a.eval_set, acc_match=abs(acc - acc_ck) < 1e-06, identity_err=ident, nodes=len(curves), nodes_zero_grad=zero_grad, nodes_no_edges=no_edges, nodes_fullgraph=full_nodes, sub_nodes_median=float(np.median(sub_sizes)) if sub_sizes else float('nan'), paper_acc=paper_acc, paper_sd=paper_sd, paper_params_K=paper_k, fid_plus=fp, fid_minus=fm, explained_by=EXPL[0], sec=time.time() - t0)
                if a.dump and (not a.acc_only):
                    import shutil
                    dp = dump_path(a, ds, variant, seed, split)
                    os.makedirs(os.path.join(os.path.dirname(dp), 'ckpt'), exist_ok=True)
                    cdst = os.path.join(os.path.dirname(dp), 'ckpt', os.path.basename(ck))
                    if not os.path.isfile(cdst):
                        shutil.copy2(ck, cdst)
                    r['checkpoint'] = ck
                    r['checkpoint_md5'] = md5(ck)
                    tmasks = {}
                    for nm in ('train_mask', 'val_mask', 'test_mask'):
                        mm = getattr(data, nm, None)
                        if mm is not None:
                            tmasks[nm] = mod.get_mask(mm, split).cpu()
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY), flow=flow, explanation='w*dlogit_c(v)/dw at w=1', candidates='2-layer computation graph'), logits=logits.detach().cpu().float(), y=data.y.cpu(), masks=tmasks, nodes=dnodes), dp + '.tmp')
                    os.replace(dp + '.tmp', dp)
                if len(EXPL) > 1 and curves:
                    for e in EXPL:
                        ag = MT.aggregate_curves(ecurves[e])
                        r['fid_plus_' + e] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                        r['fid_minus_' + e] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                        r['ms_' + e] = float(np.mean(etime[e]))
                rows.append(r)
                if not a.smoke:
                    flush()
                print('    seed %-5d split %d  acc %.4f (ckpt %.4f %s)  Fid+ %.4f  Fid- %.4f  nodes %d  full-graph %d  sub-nodes %.0f  %.0fs' % (seed, split, acc, acc_ck, 'ok' if r['acc_match'] else 'MISMATCH', r['fid_plus'], r['fid_minus'], len(curves), full_nodes, r['sub_nodes_median'], r['sec']))
                if len(EXPL) > 1 and curves:
                    print('        ' + '  '.join(('%s Fid+ %.4f Fid- %.4f (%.1f ms)' % (e, r['fid_plus_' + e], r['fid_minus_' + e], r['ms_' + e]) for e in EXPL)))
    if not rows:
        print('no rows')
        return 1
    keys = []
    for rr in rows:
        keys += [kk for kk in rr if kk not in keys]
    with open(base + '.csv', 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval='')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print('\nSUMMARY (mean +- sd over runs)')
    df = pd.DataFrame(rows)
    bad = 0
    grid = df.groupby(['dataset', 'variant']).apply(lambda g: len(g[['n', 'B']].drop_duplicates())).max() > 1
    for ((ds, v, n_, B_), g) in df.groupby(['dataset', 'variant', 'n', 'B'], sort=False):
        if grid:
            print('  %-9s %-20s n=%-2d B=%-4s val %s test %s  Fid+ %s  Fid- %s' % (ds, v, int(n_), B_, ms(g.val_acc.tolist()), ms(g.test_acc.tolist()), ms(g.fid_plus.tolist()), ms(g.fid_minus.tolist())))
            continue
        am = float(g.test_acc.mean())
        ok = abs(am - g.paper_acc.iloc[0]) <= 0.0015 and abs(g.params.iloc[0] / 1000.0 - g.paper_params_K.iloc[0]) <= 0.15
        bad += 0 if ok else 1
        print('  %-9s %-20s acc %s (paper %.3f +- %.3f)  params %.1fK (paper %.1fK)  Fid+ %s  Fid- %s  ckpt-acc %d/%d  %s' % (ds, v, ms(g.test_acc.tolist()), g.paper_acc.iloc[0], g.paper_sd.iloc[0], g.params.iloc[0] / 1000.0, g.paper_params_K.iloc[0], ms(g.fid_plus.tolist()), ms(g.fid_minus.tolist()), int(g.acc_match.sum()), len(g), 'matches paper' if ok else 'DIFFERS FROM PAPER'))
    print('\n  cells differing from the paper table: %d' % bad)
    print('\nwritten %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
