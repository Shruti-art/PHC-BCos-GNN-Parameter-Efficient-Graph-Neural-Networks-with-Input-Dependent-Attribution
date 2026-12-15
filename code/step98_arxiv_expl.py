# ogbn-arxiv: exact split, Saliency, IG, GNNExplainer and PGExplainer on the same models (all variants, 10 seeds).

from __future__ import print_function
import argparse
import glob
import math
import os
import re
import sys
import time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step51_node_fid as S
import step68_ogbn_arxiv as A
H = os.environ['PHC_ROOT']
SP = S.SPARSITY
VPRE = {'Baseline': 'Baseline-', 'PHC': 'PHC-', 'BCOS': 'BCOS-', 'PHC-BCOS': 'PHC-BCOS-'}
SLOW = ('ig', 'gnnexp', 'pgexp')

# Record / replay of B-cos scales, LayerNorm 1/sigma and attention coefficients.
class FrozenOp(object):

    def __init__(self, net, mod):
        (self.net, self.mod, self.mode) = (net, mod, 'record')
        self.rec = {'b': [], 'l': [], 'a': []}

    def _t(self, k, val):
        if self.mode == 'record':
            self.rec[k].append(val)
            return val
        v = self.rec[k][self.i[k]]
        self.i[k] += 1
        return v

    def __enter__(self):
        (S_, m, P) = (self, self.mod, self)
        S_.i = {'b': 0, 'l': 0, 'a': 0}
        (self.saved, self.undo) = ([], [])
        bc = m.__dict__.get('BCosTransform')
        for md in self.net.modules():
            if bc is not None and isinstance(md, bc):

                def bf(h, W, _m=md):
                    z = h @ W.t()
                    r = torch.where(z != 0, type(_m).forward(_m, h, W) / z, torch.zeros_like(z)).detach() if S_.mode == 'record' else None
                    return z * S_._t('b', r)
                self.saved.append((md, md.__dict__.get('forward')))
                md.forward = bf
            elif isinstance(md, torch.nn.LayerNorm):

                def lf(y, _m=md):
                    inv = torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + _m.eps).detach() if S_.mode == 'record' else None
                    o = (y - y.mean(-1, keepdim=True)) * S_._t('l', inv)
                    if _m.elementwise_affine:
                        o = o * _m.weight
                        if _m.bias is not None:
                            o = o + _m.bias
                    return o
                self.saved.append((md, md.__dict__.get('forward')))
                md.forward = lf
        asl = m.add_self_loops
        PW = self.patch

        def dot_w(h, edge_index):
            (ei, _) = asl(edge_index, num_nodes=h.size(0))
            (row, col) = ei
            if S_.mode == 'record':
                score = (h[row] * h[col]).sum(dim=1) / math.sqrt(max(1, h.size(1)))
                alpha = m.softmax(score, row, num_nodes=h.size(0)).detach()
            else:
                alpha = None
            alpha = S_._t('a', alpha)
            wf = PW._wfull(h.size(0), ei.size(1), h.device, alpha.dtype)
            out = torch.zeros_like(h)
            out.index_add_(0, row, (alpha * wf).unsqueeze(1) * h[col])
            return out

        def bcos_att_w(h, edge_index, B, dropout_layer=None):
            (ei, _) = asl(edge_index, num_nodes=h.size(0))
            (row, col) = ei
            if S_.mode == 'record':
                cos = torch.nn.functional.cosine_similarity(h[row], h[col], dim=1, eps=1e-08)
                score = torch.abs(cos).pow(B)
                denom = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
                denom.index_add_(0, row, score)
                alpha = (score / (denom[row] + 1e-08)).detach()
                if dropout_layer is not None:
                    alpha = dropout_layer(alpha)
            else:
                alpha = None
            alpha = S_._t('a', alpha)
            wf = PW._wfull(h.size(0), ei.size(1), h.device, alpha.dtype)
            out = torch.zeros_like(h)
            out.index_add_(0, row, (alpha * wf).unsqueeze(1) * h[col])
            return out
        for (name, fn) in (('dot_gat_aggregate', dot_w), ('bcos_attention_aggregate', bcos_att_w)):
            if name in m.__dict__:
                self.undo.append((name, m.__dict__[name]))
                m.__dict__[name] = fn
        return self

    def __exit__(self, *a):
        for (md, prev) in self.saved:
            if prev is None:
                md.__dict__.pop('forward', None)
            else:
                md.forward = prev
        for (name, fn) in reversed(self.undo):
            self.mod.__dict__[name] = fn
        return False

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True, choices=list(VPRE))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--slow', type=int, default=30, help='slow explainers on the first N nodes (0 = all)')
    ap.add_argument('--pg-train', type=int, default=100)
    ap.add_argument('--pg-epochs', type=int, default=30)
    ap.add_argument('--smoke', action='store_true', help='3 nodes, slow on all 3, pg 5 nodes x 2 epochs')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'arxiv_expl'))
    a = ap.parse_args()
    torch.set_num_threads(2)
    import pandas as pd
    import phc_eval.metrics as MT
    import edge_explainers as EX
    from torch_geometric.utils import k_hop_subgraph
    from torch_geometric.nn import MessagePassing
    from torch_geometric.explain.algorithm import PGExplainer
    from torch_geometric.explain.config import ExplainerConfig, ModelConfig
    t_start = time.time()
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), dev.index if dev.index is not None else torch.cuda.current_device())
    os.makedirs(a.out, exist_ok=True)
    variant = VPRE[a.variant] + A.VNAME[a.backbone]
    bcos = a.variant in ('BCOS', 'PHC-BCOS')
    fin = pd.read_csv(os.path.join(H, 'experiments', 'ogbn_arxiv', 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == variant) & (fin.seed == a.seed)].iloc[0]
    mod = S.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', A.SCRIPT[a.backbone]), 'axe_' + a.backbone)
    (data, ncls) = A.load_data(os.path.join(H, 'data', 'ogb'), dev)
    (N, E) = (data.num_nodes, data.edge_index.size(1))
    ei_all = data.edge_index
    st = torch.load(os.path.join(H, 'experiments', 'ogbn_arxiv', a.backbone, 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
    model = mod.build_model(variant, data.num_features, A.CFG['hid'], ncls, int(rr.n), float(rr.B), A.CFG['dropout'], A.DS)
    model.load_state_dict(st['model_state_dict'], strict=True)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        logits = model(data.x, ei_all)
    acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
    acc_ck = float(st.get('test_acc', rr.test_acc))
    probs = torch.softmax(logits, 1)
    flow = S.flow_of(mod, model)
    P = S.Patch(mod)
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    pick = np.sort(np.random.default_rng(a.seed).choice(tidx, size=a.nodes, replace=False))
    if a.smoke:
        pick = pick[:3]
    nslow = len(pick) if a.smoke or a.slow == 0 else a.slow
    rrng = np.random.default_rng(a.seed + 7)
    print('step98 arxiv %s %s seed %d  acc %.4f (ckpt %.4f %s)  nodes %d  slow %d  device %s' % (a.backbone, variant, a.seed, acc, acc_ck, 'ok' if abs(acc - acc_ck) < 0.0001 else 'MISMATCH', len(pick), nslow, dev), flush=True)

    def subgraph_of(v):
        (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, ei_all, num_nodes=N)
        nin = torch.zeros(N, dtype=torch.bool, device=dev)
        nin[subset] = True
        eid = torch.nonzero(nin[ei_all[0]] & nin[ei_all[1]]).view(-1)
        relab = torch.full((N,), -1, dtype=torch.long, device=dev)
        relab[subset] = torch.arange(subset.numel(), device=dev)
        return (relab[ei_all[:, eid]], data.x[subset], int(relab[v]), subset, eid)

    class _Id(MessagePassing):

        def __init__(self):
            super(_Id, self).__init__(flow=flow)

        def forward(self, h):
            return h

    class Bridge(torch.nn.Module):

        def __init__(self):
            super(Bridge, self).__init__()
            (self.net, self.mp1, self.mp2) = (model, _Id(), _Id())

        def forward(self, x, edge_index):
            m = self.mp1._edge_mask if self.mp1.explain and getattr(self.mp1, '_edge_mask', None) is not None else None
            if m is None:
                (out, h) = self.net(x, edge_index, return_embed=True)
            else:
                P.w = m.sigmoid() if self.mp1._apply_sigmoid else m
                with P:
                    (out, h) = self.net(x, edge_index, return_embed=True)
            self.mp2(self.mp1(h))
            return out
    bridge = Bridge().to(dev).eval()
    (pg, pg_train_s, pg_err) = (None, float('nan'), '')
    if True:
        try:
            t0 = time.time()
            pg = PGExplainer(epochs=2 if a.smoke else a.pg_epochs, lr=0.003).to(dev)
            pg.connect(ExplainerConfig(explanation_type='phenomenon', edge_mask_type='object'), ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw'))
            tr = torch.nonzero(data.train_mask).view(-1).cpu().numpy()
            tnodes = np.random.default_rng(a.seed + 11).choice(tr, size=5 if a.smoke else a.pg_train, replace=False)
            subs = []
            for v in tnodes.tolist():
                (Gei, _x, Gv, subset, _eid) = subgraph_of(v)
                with torch.no_grad():
                    tgt = model(data.x[subset], Gei).argmax(1)
                subs.append((Gei, subset, Gv, tgt))
            for ep in range(pg.epochs):
                for (Gei, subset, Gv, tgt) in subs:
                    pg.train(ep, bridge, data.x[subset], Gei, target=tgt, index=Gv)
            pg_train_s = time.time() - t0
            print('  PGExplainer trained: %d nodes x %d epochs  %.0f s' % (len(subs), pg.epochs, pg_train_s), flush=True)
        except Exception as ex:
            (pg, pg_err) = (None, '%s: %s' % (type(ex).__name__, str(ex)[:200]))
            print('  PGExplainer FAILED to attach/train: ' + pg_err, flush=True)
    (rows, chk) = ([], dict(ident=0.0, edge_out=0.0, feat_p=0.0, feat_g=0.0, compl=0.0, compl_nob=0.0, full_nodes=0, sub_nodes=[], cand=[], featc=[]))
    dump_nodes = {}
    for (ui, v) in enumerate(pick.tolist()):
        c = int(logits[v].argmax())
        p0 = float(probs[v, c])
        (G_ei, G_x, G_v, gmap, eid) = subgraph_of(v)
        with torch.no_grad():
            ls = model(G_x, G_ei)[G_v]
        ref_c = float(ls[c])
        if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
            chk['full_nodes'] += 1
            (G_ei, G_x, G_v, gmap) = (ei_all, data.x, int(v), torch.arange(N, device=dev))
            eid = torch.arange(E, device=dev)
            ref_c = float(logits[v, c])
        chk['sub_nodes'].append(int(G_x.size(0)))
        GE = G_ei.size(1)

        def prob_at(x_, e_):
            with torch.no_grad():
                return float(torch.softmax(model(x_, e_), 1)[G_v, c])

        def f_w(w):
            P.w = w
            with P:
                return model(G_x, G_ei)[G_v, c]

        def lp_w(w):
            P.w = w
            with P:
                return torch.log_softmax(model(G_x, G_ei)[G_v], 0)[c]
        (recv_nodes, _e, _m, _em) = k_hop_subgraph(G_v, 1, G_ei, num_nodes=G_x.size(0), flow=flow)
        recv = G_ei[1] if flow == 'source_to_target' else G_ei[0]
        inset = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
        inset[recv_nodes] = True
        cand = torch.nonzero(inset[recv]).view(-1)
        if cand.numel() < 1:
            continue
        (gid, _) = MT.edge_pair_groups(ei_all[:, eid[cand]].cpu().numpy())
        (rn, _e, _m, _em) = k_hop_subgraph(G_v, 2, G_ei, num_nodes=G_x.size(0), flow=flow)
        rmask = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
        rmask[rn] = True
        ci = torch.nonzero((G_x != 0) & rmask.unsqueeze(1))
        chk['cand'].append(int(cand.numel()))
        chk['featc'].append(int(ci.size(0)))

        def ecurve(sc):
            (plus, minus) = ([], [])
            for s in SP:
                m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
                kp = torch.ones(GE, dtype=torch.bool, device=dev)
                kp[cand[m]] = False
                km = torch.ones(GE, dtype=torch.bool, device=dev)
                km[cand[~m]] = False
                plus.append(p0 - prob_at(G_x, G_ei[:, kp]))
                minus.append(p0 - prob_at(G_x, G_ei[:, km]))
            return (plus, minus)

        def fcurve(sc):
            (plus, minus) = ([], [])
            for s in SP:
                m = torch.as_tensor(MT.topk_mask(sc, s), device=dev)
                xp = G_x.clone()
                sel = ci[m]
                xp[sel[:, 0], sel[:, 1]] = 0
                xm = G_x.clone()
                sel = ci[~m]
                xm[sel[:, 0], sel[:, 1]] = 0
                plus.append(p0 - prob_at(xp, G_ei))
                minus.append(p0 - prob_at(xm, G_ei))
            return (plus, minus)

        def auc(curve):
            (pl, mi) = curve
            ag = {'sparsity': list(SP), 'fid_plus': pl, 'fid_minus': mi}
            return (MT.fid_auc(ag, 'fid_plus', lo=0.2), MT.fid_auc(ag, 'fid_minus', lo=0.2))
        (res, tms) = ({}, {})
        t1 = time.perf_counter()
        w = torch.ones(GE, requires_grad=True, device=dev)
        P.w = w
        with P:
            lw = model(G_x, G_ei)[G_v, c]
        (gw,) = torch.autograd.grad(lw, w)
        chk['ident'] = max(chk['ident'], abs(float(lw.detach()) - ref_c))
        out_mask = torch.ones(GE, dtype=torch.bool, device=dev)
        out_mask[cand] = False
        chk['edge_out'] = max(chk['edge_out'], float(gw[out_mask].abs().max()) if out_mask.any() else 0.0)
        esc = gw[cand].cpu().numpy().astype(np.float64)
        x = G_x.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(model(x, G_ei)[G_v, c], x)
        fsc = (x.detach() * g)[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64)
        tms['ours_plain'] = time.perf_counter() - t1
        xa = G_x.clone()
        xa[ci[:, 0], ci[:, 1]] = 0
        chk['feat_p'] = max(chk['feat_p'], abs(prob_at(xa, G_ei) - prob_at(torch.zeros_like(G_x), G_ei)))
        go = g.clone()
        go[ci[:, 0], ci[:, 1]] = 0
        go[G_x == 0] = 0
        chk['feat_g'] = max(chk['feat_g'], float((go * G_x).abs().max()))
        res['ours_plain'] = (esc, fsc)
        res['saliency'] = (np.abs(gw[cand].cpu().numpy().astype(np.float64)), np.abs(g[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64)))
        tms['saliency'] = 0.0
        er = rrng.permutation(len(esc)).astype(float)
        fr = rrng.permutation(len(fsc)).astype(float)
        if bcos:
            t1 = time.perf_counter()
            Fz = FrozenOp(model, mod)
            Fz.patch = P
            P.w = torch.ones(GE, device=dev)
            with P, Fz, torch.no_grad():
                model(G_x, G_ei)
            Fz.mode = 'replay'
            w = torch.ones(GE, requires_grad=True, device=dev)
            P.w = w
            with P, Fz:
                o = model(G_x, G_ei)[G_v, c]
            (gwF,) = torch.autograd.grad(o, w)
            xr = G_x.clone().requires_grad_(True)
            P.w = torch.ones(GE, device=dev)
            with P, Fz:
                o = model(xr, G_ei)[G_v, c]
            (gxF,) = torch.autograd.grad(o, xr)
            with P, Fz, torch.no_grad():
                b = float(model(torch.zeros_like(G_x), G_ei)[G_v, c])
            Sx = float((gxF * G_x).sum())
            chk['compl'] = max(chk['compl'], abs(Sx + b - ref_c) / max(abs(ref_c), 1e-12))
            chk['compl_nob'] = max(chk['compl_nob'], abs(Sx - ref_c) / max(abs(ref_c), 1e-12))
            res['ours_frozen'] = (gwF[cand].cpu().numpy().astype(np.float64), (G_x * gxF)[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64))
            tms['ours_frozen'] = time.perf_counter() - t1
        in_sub = ui < nslow
        if in_sub:
            t1 = time.perf_counter()
            eig = np.asarray(EX.ig(f_w, GE, cand, dev), np.float64)
            xb = G_x.clone()
            xb[ci[:, 0], ci[:, 1]] = 0
            tot = torch.zeros_like(G_x)
            for i in range(20):
                al = (i + 0.5) / 20
                xi = (xb + al * (G_x - xb)).requires_grad_(True)
                (gi,) = torch.autograd.grad(model(xi, G_ei)[G_v, c], xi)
                tot += gi
            fig = (tot / 20 * (G_x - xb))[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64)
            res['ig'] = (eig, fig)
            tms['ig'] = time.perf_counter() - t1
            t1 = time.perf_counter()
            sd = a.seed * 100003 + int(v)
            egx = np.asarray(EX.gnnexp(lp_w, GE, cand, dev, seed=sd), np.float64)
            gen = torch.Generator(device='cpu').manual_seed(sd + 1)
            mk = (torch.randn(ci.size(0), generator=gen) * 0.1).to(dev).requires_grad_(True)
            opt = torch.optim.Adam([mk], lr=0.01)
            xv = G_x[ci[:, 0], ci[:, 1]]
            for _ in range(100):
                opt.zero_grad()
                s_ = mk.sigmoid()
                xm_ = G_x.index_put((ci[:, 0], ci[:, 1]), xv * s_)
                loss = -torch.log_softmax(model(xm_, G_ei)[G_v], 0)[c]
                ent = -s_ * torch.log(s_ + 1e-15) - (1 - s_) * torch.log(1 - s_ + 1e-15)
                loss = loss + 1.0 * s_.mean() + 0.1 * ent.mean()
                loss.backward()
                opt.step()
            res['gnnexp'] = (egx, mk.detach().sigmoid().cpu().numpy().astype(np.float64))
            tms['gnnexp'] = time.perf_counter() - t1
            if pg is not None:
                t1 = time.perf_counter()
                with torch.no_grad():
                    tgt = model(G_x, G_ei).argmax(1)
                ex = pg(bridge, G_x, G_ei, target=tgt, index=G_v)
                res['pgexp'] = (ex.edge_mask.detach()[cand].cpu().numpy().astype(np.float64), None)
                tms['pgexp'] = time.perf_counter() - t1
        cur = {}
        for (e_, (es, fs)) in res.items():
            ce = ecurve(es)
            cf = fcurve(fs) if fs is not None else None
            cur[e_] = (ce, cf)
        cur['random'] = (ecurve(er), fcurve(fr))
        base = dict(dataset=A.DS, backbone=a.backbone, variant=variant, seed=a.seed, node=int(v), cls=c, p0=p0, sub=in_sub, sub_nodes=int(G_x.size(0)), cand_edges=int(cand.numel()), cand_feats=int(ci.size(0)), device=str(dev))
        for (e_, (ce, cf)) in cur.items():
            r = dict(base, explainer=e_, sec=tms.get(e_, float('nan')))
            (r['fid_plus_edge'], r['fid_minus_edge']) = auc(ce)
            if cf is not None:
                (r['fid_plus_feat'], r['fid_minus_feat']) = auc(cf)
            rows.append(r)
        dump_nodes[int(v)] = dict(edge_score=esc, curves={'edge': cur['ours_plain'][0], 'feat': cur['ours_plain'][1], 'edge_rand': cur['random'][0], 'feat_rand': cur['random'][1]})
        if ui < 3 or (ui + 1) % 10 == 0:
            print('  node %3d/%d  sub %d cand %d feats %d  %s  %.0f s' % (ui + 1, len(pick), G_x.size(0), cand.numel(), ci.size(0), ' '.join(('%s %.1fs' % (k, t) for (k, t) in tms.items())), time.time() - t_start), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, 'arxiv_expl_%s_%s_seed%d%s.partial.csv' % (a.backbone, a.variant, a.seed, '_' + a.tag if a.tag else '')), index=False)
    (rep_node, rep_seed) = (float('nan'), float('nan'))
    dp = os.path.join(H, 'experiments', 'ogbn_arxiv_fid', 'per_seed', a.backbone, a.variant, 'seed%d.pt' % a.seed)
    if os.path.isfile(dp):
        D = torch.load(dp, weights_only=False)
        dm = 0.0
        for dn in D['nodes']:
            q = dump_nodes.get(int(dn['node']))
            if q is None:
                continue
            dm = max(dm, float(np.abs(q['edge_score'] - dn['edge_score']).max()))
            for k_ in ('edge', 'feat', 'edge_rand', 'feat_rand'):
                for j in (0, 1):
                    dm = max(dm, float(np.abs(np.asarray(q['curves'][k_][j]) - np.asarray(dn['curves'][k_][j])).max()))
        rep_node = dm
        R0 = pd.DataFrame(rows)
        if not a.smoke:
            ref = None
            for f in glob.glob(os.path.join(H, 'experiments', 'ogbn_arxiv_fid', 'arxiv_fid_%s_%s*.csv' % (a.backbone, a.variant))):
                if 'smoke' in f or not re.search('arxiv_fid_%s_%s(_[a-z0-9_]+)?\\.csv$' % (a.backbone, re.escape(a.variant)), os.path.basename(f)):
                    continue
                q = pd.read_csv(f)
                q = q[q.seed == a.seed]
                if len(q):
                    ref = q.iloc[-1]
            if ref is not None:
                mine = {('edge', ''): R0[R0.explainer == 'ours_plain'], ('edge', '_rand'): R0[R0.explainer == 'random']}
                rep_seed = 0.0
                for ((kind, suf), q) in mine.items():
                    for k_ in ('edge', 'feat'):
                        for pm in ('plus', 'minus'):
                            rep_seed = max(rep_seed, abs(float(q['fid_%s_%s' % (pm, k_)].mean()) - float(ref['fid_%s_%s%s' % (pm, k_, suf)])))
    R = pd.DataFrame(rows)
    R['params'] = int(rr.params)
    (R['n'], R['B']) = (rr.n, rr.B)
    (R['test_acc'], R['test_acc_ckpt']) = (acc, acc_ck)
    R['acc_match'] = abs(acc - acc_ck) < 0.0001
    (R['identity_err'], R['check_edge_grad_outside']) = (chk['ident'], chk['edge_out'])
    (R['check_feat_prob_err'], R['check_feat_grad_outside']) = (chk['feat_p'], chk['feat_g'])
    R['frozen_compl_max'] = chk['compl'] if bcos else float('nan')
    R['frozen_compl_nob_max'] = chk['compl_nob'] if bcos else float('nan')
    R['nodes_fullgraph'] = chk['full_nodes']
    (R['repro_node_maxdiff'], R['repro_seed_fid_maxdiff']) = (rep_node, rep_seed)
    (R['pg_train_s'], R['pg_error'], R['pg_train_nodes']) = (pg_train_s, pg_err, 5 if a.smoke else a.pg_train)
    R['slow_nodes'] = nslow
    ok = bool(R.acc_match.iloc[0] and chk['ident'] < 0.0001 and (chk['edge_out'] < 1e-06) and (chk['feat_p'] < 1e-05) and (chk['feat_g'] < 1e-06) and (not bcos or chk['compl'] < 1e-05))
    R['check_ok'] = ok
    R['gpu_peak_mb'] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    R['job_sec'] = time.time() - t_start
    path = os.path.join(a.out, 'arxiv_expl_%s_%s_seed%d%s%s.csv' % (a.backbone, a.variant, a.seed, '_' + a.tag if a.tag else '', '_smoke' if a.smoke else ''))
    R.to_csv(path, index=False)
    print('  checks: acc %s | ident %.1e | edge grad outside %.1e | feat %.1e / %.1e | frozen compl %s | repro vs step71: nodes %.1e, seed Fid %s | PG %s | -> %s' % ('ok' if R.acc_match.iloc[0] else 'MISMATCH', chk['ident'], chk['edge_out'], chk['feat_p'], chk['feat_g'], '%.1e (no b %.1e)' % (chk['compl'], chk['compl_nob']) if bcos else 'n/a', rep_node, '%.1e' % rep_seed if rep_seed == rep_seed else 'n/a', 'train %.0f s' % pg_train_s if pg is not None else 'FAILED ' + pg_err, 'check ok' if ok else 'check FAILED'))
    C = R.groupby('explainer')[['fid_plus_edge', 'fid_minus_edge', 'fid_plus_feat', 'fid_minus_feat']].mean()
    print(C.round(4).to_string())
    print('  peak %.0f MB  %.0f s  wrote %s' % (R.gpu_peak_mb.iloc[0], R.job_sec.iloc[0], path), flush=True)
if __name__ == '__main__':
    main()
