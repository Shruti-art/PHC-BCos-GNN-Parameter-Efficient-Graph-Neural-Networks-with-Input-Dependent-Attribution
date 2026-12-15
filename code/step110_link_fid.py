# Tables S4 and S9, link prediction: edge Fid+/Fid- of every variant with the exact split.

from __future__ import print_function
import argparse
import ast
import csv
import inspect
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
CKPT = {'GCN': os.path.join(H, 'small_benchmarks', 'Link-prediction', 'gcn1-result', 'checkpoints'), 'SAGE': os.path.join(H, 'small_benchmarks', 'Link-prediction', 'gs-gs1-result', 'checkpoints'), 'GAT': os.path.join(H, 'additional-eval', 'link-level', 'gat-result', 'checkpoints')}
SPARSITY = (0.0, 0.2, 0.4, 0.6, 0.8)
KEEP = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.Assign, ast.AnnAssign, ast.Try)

# md5 checksum of a file.
def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda : fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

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

# Weighted copies of the link scripts' message functions.
class Patch(object):

    def __init__(self, mod):
        (self.mod, self.w, self.undo) = (mod, None, [])

    def wf(self, total, like):
        e = self.w.numel()
        return torch.cat([self.w.to(like.dtype), torch.ones(total - e, device=like.device, dtype=like.dtype)])

    def __enter__(self):
        (m, P) = (self.mod, self)
        from torch_geometric.utils import add_self_loops as asl

        def gcn_w(x, edge_index):
            (ei, _) = asl(edge_index, num_nodes=x.size(0))
            (row, col) = ei
            deg = torch.bincount(col, minlength=x.size(0)).float()
            dis = deg.pow(-0.5)
            dis[dis == float('inf')] = 0
            norm = dis[row] * dis[col] * P.wf(ei.size(1), x)
            agg = torch.zeros_like(x)
            agg.index_add_(0, col, x[row] * norm.unsqueeze(1))
            return agg

        def sage_w(x, edge_index):
            (row, col) = edge_index
            out = torch.zeros_like(x)
            deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
            out.index_add_(0, col, x[row] * P.wf(row.numel(), x).unsqueeze(1))
            deg.index_add_(0, col, torch.ones_like(col, dtype=x.dtype))
            return out / deg.clamp(min=1.0).unsqueeze(1)

        def gat_w(x_src, x_dst, edge_index, att_src, att_dst, heads, head_dim, dropout_p, training):
            (row, col) = edge_index
            xs = x_src.view(-1, heads, head_dim)
            xd = x_dst.view(-1, heads, head_dim)
            alpha = (xs[row] * att_src).sum(-1) + (xd[col] * att_dst).sum(-1)
            alpha = F.leaky_relu(alpha, negative_slope=0.2)
            alpha = m.softmax(alpha, col, num_nodes=x_dst.size(0))
            alpha = F.dropout(alpha, p=dropout_p, training=training)
            alpha = alpha * P.wf(row.numel(), alpha).unsqueeze(-1)
            msg = xs[row] * alpha.unsqueeze(-1)
            out = torch.zeros(x_dst.size(0), heads, head_dim, device=x_src.device, dtype=x_src.dtype)
            out.index_add_(0, col, msg)
            return out.reshape(x_dst.size(0), heads * head_dim)

        def cos_w(x_src, x_dst, edge_index, heads, head_dim, B, dropout_p, training, temperature=1.0):
            (row, col) = edge_index
            xs = x_src.view(-1, heads, head_dim)
            xd = x_dst.view(-1, heads, head_dim)
            (xs_e, xd_e) = (xs[row], xd[col])
            dot = (xs_e * xd_e).sum(-1)
            den = xs_e.norm(dim=-1) * xd_e.norm(dim=-1) + 1e-08
            cos = torch.clamp(dot / den, -1.0 + 1e-06, 1.0 - 1e-06)
            score = torch.sign(cos) * torch.abs(cos).pow(float(B))
            score = score / max(float(temperature), 1e-06)
            alpha = m.softmax(score, col, num_nodes=x_dst.size(0))
            alpha = F.dropout(alpha, p=dropout_p, training=training)
            alpha = alpha * P.wf(row.numel(), alpha).unsqueeze(-1)
            msg = xs_e * alpha.unsqueeze(-1)
            out = torch.zeros(x_dst.size(0), heads, head_dim, device=x_src.device, dtype=x_src.dtype)
            out.index_add_(0, col, msg)
            return out.reshape(x_dst.size(0), heads * head_dim)
        for (name, fn) in (('gcn_aggregate', gcn_w), ('sage_mean_aggregate', sage_w), ('standard_gat_attention', gat_w), ('cosine_attention', cos_w)):
            if name in m.__dict__:
                self.undo.append((name, m.__dict__[name]))
                m.__dict__[name] = fn
        return self

    def __exit__(self, *a):
        for (name, orig) in reversed(self.undo):
            self.mod.__dict__[name] = orig
        self.undo = []
        return False

def ms(v, ddof=0):
    v = [x for x in v if x == x]
    if not v:
        return '-'
    return '%.4f +- %.4f' % (np.mean(v), np.std(v, ddof=ddof) if len(v) > 1 else 0.0)

def tag(mod, v):
    if v is None or v != v:
        return 'NA'
    return mod.safe_tag(v)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='PubMed,Roman-empire,Amazon-ratings')
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'link'))
    ap.add_argument('--ckpt-root', default=None)
    ap.add_argument('--configs', default=os.path.join(H, 'paper_link_configs.csv'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'link_fid'))
    ap.add_argument('--edges', type=int, default=100)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--eval-set', default='test', choices=['test', 'val'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--explainers', default='ours')
    ap.add_argument('--dump', default='', help='save per-seed explanations/scores + a checkpoint copy under this folder (see header)')
    ap.add_argument('--check', action='store_true', help='only validation/test reproduction, no Fid')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + a.tag if a.tag else '')))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pandas as pd
    import phc_eval.metrics as MT
    import edge_explainers as EX
    EXPL = [e.strip() for e in a.explainers.split(',') if e.strip()]
    for e in EXPL:
        if e not in EX.NAMES:
            raise SystemExit('unknown explainer %s (have %s)' % (e, EX.NAMES))
    from torch_geometric.datasets import Planetoid, HeterophilousGraphDataset
    from torch_geometric.utils import k_hop_subgraph
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    mod = load_defs(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'link_%s' % a.backbone)
    ckroot = a.ckpt_root or CKPT[a.backbone]
    cfgs = pd.read_csv(a.configs)
    cfgs = cfgs[cfgs.backbone == a.backbone]
    split_takes_device = 'device' in inspect.signature(mod.make_split).parameters
    print('step52 link Fid  backbone %s  ckpts %s' % (a.backbone, ckroot))
    rows = []
    suffix0 = '_check' if a.check else '_smoke' if a.smoke else ''
    base0 = os.path.join(a.out, 'link_fid_%s%s%s.csv' % (a.backbone, suffix0, '_' + a.tag if a.tag else ''))
    done = set()

    def lkey(ds, v, n, B, seed):
        n = None if n is None or n != n else int(n)
        B = None if B is None or B != B else round(float(B), 4)
        return (ds, v, n, B, int(seed))
    if os.path.isfile(base0) and (not (a.smoke or a.dump)):
        rows = pd.read_csv(base0).to_dict('records')
        done = {lkey(r['dataset'], r['variant'], r['n'], r['B'], r['seed']) for r in rows}
        print('resuming: %d runs already in %s' % (len(done), os.path.basename(base0)))
    for ds in [d.strip() for d in a.datasets.split(',') if d.strip()]:
        if ds == 'PubMed':
            dset = Planetoid(os.path.join(a.data_root, 'Planetoid'), ds)
        else:
            dset = HeterophilousGraphDataset(os.path.join(a.data_root, 'HeterophilousGraphDataset'), ds)
        data = dset[0]
        seeds = list(mod.SEEDS)[:1] if a.smoke else list(mod.SEEDS)
        splits = {}
        for seed in seeds:
            sp = mod.make_split(data, seed, torch.device('cpu')) if split_takes_device else mod.make_split(data, seed)
            splits[seed] = sp
        for (_, c) in cfgs[cfgs.dataset == ds].iterrows():
            variant = c.variant
            n = None if pd.isna(c.n) else int(c.n)
            B = None if pd.isna(c.B) else float(c.B)
            print('\n  %s / %s  n=%s B=%s' % (ds, variant, n, B))
            for seed in seeds:
                if lkey(ds, variant, n, B, seed) in done:
                    continue
                ck = os.path.join(ckroot, ds, variant, '%s_%s_seed%d_B%s_n%s.pt' % (ds, variant, seed, tag(mod, B), tag(mod, n)))
                if not os.path.isfile(ck):
                    print('    seed %d: checkpoint missing %s' % (seed, os.path.basename(ck)))
                    continue
                t0 = time.time()
                st = torch.load(ck, map_location='cpu')
                cfg = dict(st['config'])
                in_dim = data.num_features
                if hasattr(mod, 'instantiate_model'):
                    model = mod.instantiate_model(variant, in_dim, cfg, B=B, n=n)[0]
                else:
                    model = mod.build_model(variant, in_dim, cfg['hid'], cfg['out'], cfg['drop'], n=n, B=B)
                model.load_state_dict(st['model_state_dict'], strict=True)
                model = model.to(dev).eval()
                FRZ.set(model, mod, (ds, variant, seed))
                for p in model.parameters():
                    p.requires_grad_(False)
                (tr, va, te) = [x.to(dev) for x in splits[seed]]
                pm = cfg.get('primary_metric') or getattr(mod, 'PRIMARY_METRIC_BY_DATASET', {}).get(ds, 'auc')
                with torch.no_grad():
                    vm = mod.evaluate(model, va)
                    tm = mod.evaluate(model, te)
                stored = st.get('best_val_score', st.get('best_val'))
                val_ok = stored is not None and abs(float(vm[pm]) - float(stored)) < 1e-06
                r = dict(dataset=ds, backbone=a.backbone, variant=variant, n=n, B=B, seed=seed, params=sum((p.numel() for p in model.parameters())), test_auc=tm['auc'], test_ap=tm['ap'], val_primary=vm[pm], val_stored=stored, val_match=val_ok, primary=pm, eval_set=a.eval_set, **{k: c.get(k, float('nan')) for k in ('paper_auc', 'paper_auc_sd', 'paper_ap', 'paper_params_K')})
                if a.check:
                    r.update(fid_plus=float('nan'), fid_minus=float('nan'), edges=0, sub_err=float('nan'))
                    rows.append(r)
                    print('    seed %d  val %s %.4f (ckpt %.4f %s)  test AUC %.4f AP %.4f' % (seed, pm, vm[pm], float(stored), 'ok' if val_ok else 'MISMATCH', tm['auc'], tm['ap']))
                    continue
                ev = va if a.eval_set == 'val' else te
                ei = ev.edge_index
                pos = ev.edge_label_index[:, ev.edge_label == 1]
                rng = np.random.default_rng(seed)
                k = min(pos.size(1), 5 if a.smoke else a.edges)
                pick = rng.choice(pos.size(1), size=k, replace=False)
                P = Patch(mod)
                (curves, sub_err) = ([], 0.0)
                dedges = []
                ecurves = {e: [] for e in EXPL}
                etime = {e: [] for e in EXPL}
                for (j, idx) in enumerate(pick.tolist()):
                    (u, v) = (int(pos[0, idx]), int(pos[1, idx]))
                    (subset, sei, mp, _em) = k_hop_subgraph([u, v], 3, ei, relabel_nodes=True, num_nodes=ev.num_nodes, flow='source_to_target')
                    xs = ev.x[subset]
                    pair = mp.view(2, 1)

                    def logit(edge_index, wt=None):
                        if wt is None:
                            z = model.encode(xs, edge_index)
                        else:
                            P.w = wt
                            with P:
                                z = model.encode(xs, edge_index)
                        return model.decode(z, pair)[0]
                    with torch.no_grad():
                        l0 = logit(sei)
                        if j == 0:
                            zf = model.encode(ev.x, ei)
                            lf = model.decode(zf, torch.tensor([[u], [v]], device=dev))[0]
                            sub_err = float((l0 - lf).abs())
                            P.w = torch.ones(sei.size(1), device=dev)
                            with P:
                                lw = model.decode(model.encode(xs, sei), pair)[0]
                            if abs(float(lw - l0)) > 0.0001 or sub_err > 0.0001:
                                print('    seed %d: identity/subgraph check failed (%.2e / %.2e) -- skipping' % (seed, float(lw - l0), sub_err))
                                curves = None
                                break
                    p0 = float(torch.sigmoid(l0))
                    recv = torch.zeros(subset.numel(), dtype=torch.bool, device=dev)
                    recv[mp] = True
                    one_hop = sei[0][recv[sei[1]]]
                    recv[one_hop] = True
                    cand = torch.nonzero(recv[sei[1]]).view(-1)
                    if cand.numel() < 1:
                        continue
                    (gid, _) = MT.edge_pair_groups(sei[:, cand].cpu().numpy())
                    GE = sei.size(1)

                    def curve(sc):
                        (plus, minus) = ([], [])
                        for s in SPARSITY:
                            msk = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
                            kp = torch.ones(GE, dtype=torch.bool, device=dev)
                            kp[cand[msk]] = False
                            km = torch.ones(GE, dtype=torch.bool, device=dev)
                            km[cand[~msk]] = False
                            with torch.no_grad():
                                pp = float(torch.sigmoid(logit(sei[:, kp])))
                                pmn = float(torch.sigmoid(logit(sei[:, km])))
                            plus.append(p0 - pp)
                            minus.append(p0 - pmn)
                        return (plus, minus)
                    FRZ.check(lambda xx: model.decode(model.encode(xx, sei), pair)[0], xs, quadratic=True)
                    (esc, ecur) = ({}, {})
                    for en in EXPL:
                        t1 = time.perf_counter()
                        esc[en] = np.asarray(FRZ.run(en, lambda wv: logit(sei, wv), lambda wv: F.logsigmoid(logit(sei, wv)), GE, cand, dev, seed=int(seed) * 100003 + int(idx)), np.float64)
                        etime[en].append(1000.0 * (time.perf_counter() - t1))
                        ecur[en] = curve(esc[en])
                        ecurves[en].append({'sparsity': list(SPARSITY), 'fid_plus': ecur[en][0], 'fid_minus': ecur[en][1], 'fid_delta': [x - y for (x, y) in zip(*ecur[en])]})
                    sc = esc[EXPL[0]]
                    (plus, minus) = ecur[EXPL[0]]
                    geid = torch.nonzero(_em).view(-1)
                    dedges.append(dict(u=u, v=v, test_pair=int(idx), p0=p0, cand_eid=geid[cand].cpu().numpy().astype(np.int64), score=sc.astype(np.float32), fid_plus=np.asarray(plus, np.float32), fid_minus=np.asarray(minus, np.float32), sub_nodes=int(subset.numel()), **{} if len(EXPL) == 1 else dict(scores={e: esc[e].astype(np.float32) for e in EXPL}, curves={e: (np.asarray(ecur[e][0], np.float32), np.asarray(ecur[e][1], np.float32)) for e in EXPL})))
                    curves.append({'sparsity': list(SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x - y for (x, y) in zip(plus, minus)]})
                if not curves:
                    continue
                agg = MT.aggregate_curves(curves)
                r.update(fid_plus=MT.fid_auc(agg, 'fid_plus', lo=0.2), fid_minus=MT.fid_auc(agg, 'fid_minus', lo=0.2), edges=len(curves), sub_err=sub_err, explained_by=EXPL[0], sec=time.time() - t0)
                if len(EXPL) > 1:
                    for e in EXPL:
                        ag = MT.aggregate_curves(ecurves[e])
                        r['fid_plus_' + e] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                        r['fid_minus_' + e] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                        r['ms_' + e] = float(np.mean(etime[e]))
                    print('        ' + '  '.join(('%s Fid+ %.4f Fid- %.4f (%.1f ms)' % (e, r['fid_plus_' + e], r['fid_minus_' + e], r['ms_' + e]) for e in EXPL)))
                if a.dump:
                    import shutil
                    dd = os.path.join(a.dump, 'link', a.backbone, ds, variant)
                    os.makedirs(os.path.join(dd, 'ckpt'), exist_ok=True)
                    cdst = os.path.join(dd, 'ckpt', os.path.basename(ck))
                    if not os.path.isfile(cdst):
                        shutil.copy2(ck, cdst)
                    r['checkpoint'] = ck
                    r['checkpoint_md5'] = md5(ck)
                    sc_all = {}
                    with torch.no_grad():
                        for (nm, sp_) in (('val', va), ('test', te)):
                            z = model.encode(sp_.x, sp_.edge_index)
                            sc_all[nm] = dict(logit=model.decode(z, sp_.edge_label_index).cpu().float(), label=sp_.edge_label.cpu(), pair=sp_.edge_label_index.cpu())
                    dp = os.path.join(dd, 'seed%d.pt' % seed)
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY), explanation='w*dlogit(u,v)/dw at w=1', message_graph='test split edge_index'), scores=sc_all, edges=dedges), dp + '.tmp')
                    os.replace(dp + '.tmp', dp)
                rows.append(r)
                print('    seed %d  val %s %s  test AUC %.4f AP %.4f  Fid+ %.4f Fid- %.4f  edges %d  %.0fs' % (seed, pm, 'ok' if val_ok else 'MISMATCH', tm['auc'], tm['ap'], r['fid_plus'], r['fid_minus'], len(curves), r['sec']))
    if not rows:
        print('no rows')
        return 1
    suffix = '_check' if a.check else '_smoke' if a.smoke else ''
    base = os.path.join(a.out, 'link_fid_%s%s%s' % (a.backbone, suffix, '_' + a.tag if a.tag else ''))
    keys = []
    for r in rows:
        for kk in r:
            if kk not in keys:
                keys.append(kk)
    with open(base + '.csv', 'w') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    df = pd.DataFrame(rows)
    print('\nSUMMARY (mean +- sd over seeds, sd as in the paper tables)')
    bad = 0
    grid = df.groupby(['dataset', 'variant'], dropna=False).apply(lambda g: len(g[['n', 'B']].drop_duplicates())).max() > 1
    for ((ds, v, n_, B_), g) in df.groupby(['dataset', 'variant', 'n', 'B'], sort=False, dropna=False):
        if grid:
            print('  %-15s %-19s n=%-4s B=%-4s val %s %s  test AUC %s  Fid+ %s  Fid- %s' % (ds, v, n_, B_, g.primary.iloc[0], ms(g.val_primary.tolist()), ms(g.test_auc.tolist()), ms(g.fid_plus.tolist()), ms(g.fid_minus.tolist())))
            continue
        am = float(g.test_auc.mean())
        ok = abs(am - g.paper_auc.iloc[0]) <= 0.0015 and abs(g.params.iloc[0] / 1000.0 - g.paper_params_K.iloc[0]) <= 0.15
        bad += 0 if ok else 1
        print('  %-15s %-19s AUC %s (paper %.4f)  AP %.4f (paper %.3f)  params %.1fK (paper %.1fK)  Fid+ %s  Fid- %s  val %d/%d  %s' % (ds, v, ms(g.test_auc.tolist()), g.paper_auc.iloc[0], g.test_ap.mean(), g.paper_ap.iloc[0], g.params.iloc[0] / 1000.0, g.paper_params_K.iloc[0], ms(g.fid_plus.tolist()), ms(g.fid_minus.tolist()), int(g.val_match.sum()), len(g), 'matches paper' if ok else 'DIFFERS FROM PAPER'))
    print('\n  cells differing from the paper table: %d' % bad)
    print('written %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
