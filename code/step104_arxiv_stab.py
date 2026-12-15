# Table II, ogbn-arxiv: stability of every explainer under edge removal, edge addition and feature noise (PHC-BCos
# GCN).

import argparse
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
SP = (0.0, 0.2, 0.4, 0.6, 0.8)
CONDS = [('remove', 0.05), ('remove', 0.1), ('remove', 0.2), ('add', 0.05), ('add', 0.1), ('add', 0.2), ('noise', 0.05), ('noise', 0.1), ('noise', 0.2)]
KIND = {'remove': 1, 'add': 2, 'noise': 3, 'robust': 4}
METHODS = ('ours_frozen', 'ours_plain', 'saliency', 'ig', 'gnnexp')
METHODS_ARXIV = METHODS + ('pgexp',)

# Spearman rank correlation of two edge rankings.
def spearman(a, b):
    from scipy.stats import spearmanr
    (a, b) = (np.asarray(a), np.asarray(b))
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return float(spearmanr(a, b).correlation)

# Jaccard overlap of the top-ranked edge sets.
def jaccard(a, b, frac=0.25):
    k = max(1, int(math.ceil(frac * len(a))))
    A = set(np.argsort(-np.asarray(a), kind='stable')[:k].tolist())
    B = set(np.argsort(-np.asarray(b), kind='stable')[:k].tolist())
    return len(A & B) / float(len(A | B))

# Record / replay of the dynamic scalings: B-cos ratio, LayerNorm 1/sigma, F.normalize, ReLU gate.
class Freeze(object):

    def __init__(self, net, bcos_cls):
        (self.net, self.bc, self.mode) = (net, bcos_cls, 'record')
        self.rec = {'b': [], 'l': [], 'n': [], 'r': []}

    def _t(self, k, val):
        if self.mode == 'record':
            self.rec[k].append(val)
            return val
        v = self.rec[k][self.i[k]]
        self.i[k] += 1
        return v

    def __enter__(self):
        S = self
        S.i = {'b': 0, 'l': 0, 'n': 0, 'r': 0}
        self.saved = []
        for m in self.net.modules():
            if isinstance(m, self.bc):

                def bf(h, W, _m=m):
                    z = h @ W.t()
                    r = torch.where(z != 0, type(_m).forward(_m, h, W) / z, torch.zeros_like(z)).detach() if S.mode == 'record' else None
                    return z * S._t('b', r)
                self.saved.append((m, m.__dict__.get('forward')))
                m.forward = bf
            elif isinstance(m, torch.nn.LayerNorm):

                def lf(y, _m=m):
                    inv = torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + _m.eps).detach() if S.mode == 'record' else None
                    o = (y - y.mean(-1, keepdim=True)) * S._t('l', inv)
                    if _m.elementwise_affine:
                        o = o * _m.weight
                        if _m.bias is not None:
                            o = o + _m.bias
                    return o
                self.saved.append((m, m.__dict__.get('forward')))
                m.forward = lf
        (self.onorm, self.orelu) = (F.normalize, F.relu)

        def rf(y, inplace=False):
            m_ = (y > 0).to(y.dtype).detach() if S.mode == 'record' else None
            return y * S._t('r', m_)
        torch.nn.functional.relu = rf

        def nf(x, p=2.0, dim=1, eps=1e-12, out=None, _o=self.onorm):
            if S.mode == 'record':
                d = x.norm(p=p, dim=dim, keepdim=True).clamp_min(eps).detach()
            else:
                d = None
            return x / S._t('n', d)
        torch.nn.functional.normalize = nf
        return self

    def __exit__(self, *a):
        for (m, prev) in self.saved:
            if prev is None:
                m.__dict__.pop('forward', None)
            else:
                m.forward = prev
        torch.nn.functional.normalize = self.onorm
        torch.nn.functional.relu = self.orelu
        return False

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['flickr', 'ddi', 'arxiv'])
    ap.add_argument('--variant', required=True, choices=['Baseline', 'BCOS', 'PHC-BCOS'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--units', type=int, default=0)
    ap.add_argument('--slow', type=int, default=20)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--f64', action='store_true', help='model and inputs in float64 (frozen check re-run)')
    ap.add_argument('--check-only', action='store_true', help="only the frozen check on the job's first 3 units (same draw as the job); writes frozen_check[_f64]_<ds>_<variant>_s<seed>.csv")
    ap.add_argument('--pg-train', type=int, default=100)
    ap.add_argument('--pg-epochs', type=int, default=30)
    ap.add_argument('--plan', default='spec', choices=['spec', 'full'], help='spec: Baseline = all explainers, B-cos = ours only, both clean + robustness; PHC-BCos = all explainers, robustness + stability.  full: everything on every model')
    a = ap.parse_args()
    torch.set_num_threads(2)
    import pandas as pd
    import phc_eval.metrics as MT
    import edge_explainers as EX
    import step51_node_fid as S51
    from torch_geometric.utils import k_hop_subgraph
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), torch.cuda.current_device())
    t_start = time.time()
    OUT = os.path.join(H, 'experiments', {'flickr': 'flickr_expl', 'ddi': 'ddi_expl', 'arxiv': 'arxiv_stab'}[a.dataset])
    os.makedirs(OUT, exist_ok=True)
    nunits = a.units or (200 if a.dataset == 'ddi' else 100)
    (rows, units) = ([], [])
    if a.dataset == 'flickr':
        import step88_flickr as A2
        fin = pd.read_csv(os.path.join(H, 'experiments', 'flickr', 'final_all.csv'))
        vname = {'Baseline': 'Baseline-GCN', 'BCOS': 'BCOS-GCN', 'PHC-BCOS': 'PHC-BCOS-GCN'}[a.variant]
        g_ = fin[(fin.backbone == 'GCN') & (fin.variant == vname)]
        cf = g_[g_.source == 'final'].iloc[0]
        rr = g_[(g_.seed == a.seed) & (g_.n == cf.n) & (g_.B == cf.B)].iloc[0]
        mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', 'gcn.py'), 'fx_gcn')
        (data, ncls) = A2.load_data(os.path.join(H, 'data', 'Flickr'), dev)
        model = mod.build_model(vname, data.num_features, A2.CFG['hid'], ncls, int(rr.n), float(rr.B), A2.CFG['dropout'], A2.DS)
        st = torch.load(os.path.join(H, 'experiments', 'flickr', 'GCN', 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
        model.load_state_dict(st['model_state_dict'], strict=True)
        model = model.to(dev).eval()
        if a.f64:
            (model, data.x) = (model.double(), data.x.double())
        for p_ in model.parameters():
            p_.requires_grad_(False)
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
        acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
        gate = abs(acc - float(rr.test_acc)) < 0.0001
        params = sum((p_.numel() for p_ in model.parameters()))
        flow = S51.flow_of(mod, model)
        P = S51.Patch(mod)
        N = data.num_nodes
        deg = torch.bincount(data.edge_index[1], minlength=N).cpu().numpy()
        tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
        pick = np.sort(np.random.default_rng(a.seed).choice(tidx, size=nunits, replace=False))
        sigma = data.x[data.train_mask].std(0)
        (q1, q2) = np.quantile(deg[tidx], [1 / 3.0, 2 / 3.0])
        for v in pick.tolist():
            c = int(logits[v].argmax())
            (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, data.edge_index, num_nodes=N, flow=flow)
            (sub2, _e, _m, _em) = k_hop_subgraph(int(v), 2, data.edge_index, num_nodes=N, flow=flow)
            nin = torch.zeros(N, dtype=torch.bool, device=dev)
            nin[subset] = True
            eid = torch.nonzero(nin[data.edge_index[0]] & nin[data.edge_index[1]]).view(-1)
            relab = torch.full((N,), -1, dtype=torch.long, device=dev)
            relab[subset] = torch.arange(subset.numel(), device=dev)
            (Gei, Gx, Gv) = (relab[data.edge_index[:, eid]], data.x[subset], int(relab[v]))
            with torch.no_grad():
                ok = float((model(Gx, Gei)[Gv] - logits[v]).abs().max()) <= 0.0001 * max(1.0, float(logits[v].abs().max()))
            pool = relab[sub2]
            if not ok:
                (Gei, Gx, Gv, pool) = (data.edge_index, data.x, int(v), sub2)

            def f_fn(ei, w=None, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                xx = _Gx if x is None else x
                if w is None:
                    return model(xx, ei)[_Gv, _c]
                P.w = w
                with P:
                    return model(xx, ei)[_Gv, _c]

            def lp_fn(ei, w=None, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                xx = _Gx if x is None else x
                if w is None:
                    return torch.log_softmax(model(xx, ei)[_Gv], 0)[_c]
                P.w = w
                with P:
                    return torch.log_softmax(model(xx, ei)[_Gv], 0)[_c]

            def pr_fn(ei, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                with torch.no_grad():
                    return float(torch.softmax(model(_Gx if x is None else x, ei)[_Gv], 0)[_c])

            def pred_fn(ei, x=None, _Gx=Gx, _Gv=Gv):
                with torch.no_grad():
                    return int(model(_Gx if x is None else x, ei)[_Gv].argmax())

            def cand_fn(ei, _Gv=Gv, _n=Gx.size(0)):
                (rn, _e2, _m2, _em2) = k_hop_subgraph(_Gv, 1, ei, num_nodes=_n, flow=flow)
                recv = ei[1] if flow == 'source_to_target' else ei[0]
                ins = torch.zeros(_n, dtype=torch.bool, device=dev)
                ins[rn] = True
                return torch.nonzero(ins[recv]).view(-1)
            d = float(deg[v])
            units.append(dict(uid=int(v), gv=Gv, x=Gx, ei=Gei, cls=c, f=f_fn, lp=lp_fn, pr=pr_fn, pred=pred_fn, cand=cand_fn, degree=d, nodes=int(Gx.size(0)), sigma=sigma, pool=pool, exact=ok, rrow=1 if flow == 'source_to_target' else 0, bin='low' if d <= q1 else 'mid' if d <= q2 else 'high'))
        (bcos_cls, net) = (mod.BCosTransform, model)
    elif a.dataset == 'arxiv':
        import step68_ogbn_arxiv as A2
        fin = pd.read_csv(os.path.join(H, 'experiments', 'ogbn_arxiv', 'final_all.csv'))
        vname = {'Baseline': 'Baseline-GCN', 'BCOS': 'BCOS-GCN', 'PHC-BCOS': 'PHC-BCOS-GCN'}[a.variant]
        rr = fin[(fin.backbone == 'GCN') & (fin.variant == vname) & (fin.seed == a.seed)].iloc[0]
        mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', 'gcn.py'), 'ax_gcn')
        (data, ncls) = A2.load_data(os.path.join(H, 'data', 'ogb'), dev)
        model = mod.build_model(vname, data.num_features, A2.CFG['hid'], ncls, int(rr.n), float(rr.B), A2.CFG['dropout'], A2.DS)
        st = torch.load(os.path.join(H, 'experiments', 'ogbn_arxiv', 'GCN', 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
        model.load_state_dict(st['model_state_dict'], strict=True)
        model = model.to(dev).eval()
        if a.f64:
            (model, data.x) = (model.double(), data.x.double())
        for p_ in model.parameters():
            p_.requires_grad_(False)
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
        acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
        gate = abs(acc - float(rr.test_acc)) < 0.0001
        params = sum((p_.numel() for p_ in model.parameters()))
        flow = S51.flow_of(mod, model)
        P = S51.Patch(mod)
        N = data.num_nodes
        deg = torch.bincount(data.edge_index[1], minlength=N).cpu().numpy()
        tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
        pick = np.sort(np.random.default_rng(a.seed).choice(tidx, size=nunits, replace=False))
        sigma = data.x[data.train_mask].std(0)
        (q1, q2) = np.quantile(deg[tidx], [1 / 3.0, 2 / 3.0])
        for v in pick.tolist():
            c = int(logits[v].argmax())
            (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, data.edge_index, num_nodes=N, flow=flow)
            (sub2, _e, _m, _em) = k_hop_subgraph(int(v), 2, data.edge_index, num_nodes=N, flow=flow)
            nin = torch.zeros(N, dtype=torch.bool, device=dev)
            nin[subset] = True
            eid = torch.nonzero(nin[data.edge_index[0]] & nin[data.edge_index[1]]).view(-1)
            relab = torch.full((N,), -1, dtype=torch.long, device=dev)
            relab[subset] = torch.arange(subset.numel(), device=dev)
            (Gei, Gx, Gv) = (relab[data.edge_index[:, eid]], data.x[subset], int(relab[v]))
            with torch.no_grad():
                ok = float((model(Gx, Gei)[Gv] - logits[v]).abs().max()) <= 0.0001 * max(1.0, float(logits[v].abs().max()))
            pool = relab[sub2]
            if not ok:
                (Gei, Gx, Gv, pool) = (data.edge_index, data.x, int(v), sub2)

            def f_fn(ei, w=None, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                xx = _Gx if x is None else x
                if w is None:
                    return model(xx, ei)[_Gv, _c]
                P.w = w
                with P:
                    return model(xx, ei)[_Gv, _c]

            def lp_fn(ei, w=None, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                xx = _Gx if x is None else x
                if w is None:
                    return torch.log_softmax(model(xx, ei)[_Gv], 0)[_c]
                P.w = w
                with P:
                    return torch.log_softmax(model(xx, ei)[_Gv], 0)[_c]

            def pr_fn(ei, x=None, _Gx=Gx, _Gv=Gv, _c=c):
                with torch.no_grad():
                    return float(torch.softmax(model(_Gx if x is None else x, ei)[_Gv], 0)[_c])

            def pred_fn(ei, x=None, _Gx=Gx, _Gv=Gv):
                with torch.no_grad():
                    return int(model(_Gx if x is None else x, ei)[_Gv].argmax())

            def cand_fn(ei, _Gv=Gv, _n=Gx.size(0)):
                (rn, _e2, _m2, _em2) = k_hop_subgraph(_Gv, 1, ei, num_nodes=_n, flow=flow)
                recv = ei[1] if flow == 'source_to_target' else ei[0]
                ins = torch.zeros(_n, dtype=torch.bool, device=dev)
                ins[rn] = True
                return torch.nonzero(ins[recv]).view(-1)
            d = float(deg[v])
            units.append(dict(uid=int(v), gv=Gv, x=Gx, ei=Gei, cls=c, f=f_fn, lp=lp_fn, pr=pr_fn, pred=pred_fn, cand=cand_fn, degree=d, nodes=int(Gx.size(0)), sigma=sigma, pool=pool, exact=ok, rrow=1 if flow == 'source_to_target' else 0, bin='low' if d <= q1 else 'mid' if d <= q2 else 'high'))
        (bcos_cls, net) = (mod.BCosTransform, model)
    else:
        import step52_link_fid as S52
        import step87_ogbl_ddi as S87
        from ogb.linkproppred import Evaluator
        fin = pd.read_csv(os.path.join(H, 'experiments', 'ogbl_ddi', 'final_all.csv'))
        vname = {'Baseline': 'GCN', 'BCOS': 'BCOS-GCN', 'PHC-BCOS': 'PHC-BCOS-GCN'}[a.variant]
        g_ = fin[(fin.backbone == 'GCN') & (fin.variant == vname)]
        cf = g_[g_.source == 'final'].iloc[0]
        same = lambda col: (g_[col] == cf[col]) | g_[col].isna() & (cf[col] != cf[col])
        rr = g_[(g_.seed == a.seed) & same('n') & same('B')].iloc[0]
        mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', 'gcn.py'), 'dx_gcn')
        D = S87.load_data(os.path.join(H, 'data', 'ogb'), dev)
        nrm = lambda x: None if x != x or x == -1 else x
        mod.set_seed(a.seed)
        (model, _cfg) = S87.build(mod, 'GCN', vname, nrm(rr.n), nrm(rr.B), D['x'].size(1), N=D['N'])
        st = torch.load(os.path.join(H, 'experiments', 'ogbl_ddi', 'GCN', 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
        model.load_state_dict(st['model_state_dict'])
        model = model.to(dev).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        tm = S87.metrics(model, D, 'test', Evaluator(name=S87.DS))
        (acc, gate) = (tm['hits20'], abs(tm['hits20'] - float(rr.test_hits20)) < 0.0001)
        params = int(rr.params_model)
        P = S52.Patch(mod)
        (ei0, N, X0) = (D['msg'], D['N'], model.emb.weight.detach())
        deg = torch.bincount(ei0[1], minlength=N).cpu().numpy()
        pos = D['test'][0]
        pk = np.random.default_rng(a.seed).choice(pos.size(1), size=min(nunits, pos.size(1)), replace=False)
        sigma = X0.std(0)
        dd = (deg[pos[0].cpu().numpy()] + deg[pos[1].cpu().numpy()]) / 2.0
        (q1, q2) = np.quantile(dd, [1 / 3.0, 2 / 3.0])
        inner = model.inner
        allnodes = torch.arange(N, device=dev)
        for idx in pk.tolist():
            (u, v) = (int(pos[0, idx]), int(pos[1, idx]))
            pair = torch.tensor([[u], [v]], device=dev)

            def f_fn(ei, w=None, x=None, _pair=pair):
                xx = X0 if x is None else x
                if w is None:
                    return inner.decode(inner.encode(xx, ei), _pair)[0]
                P.w = w
                with P:
                    return inner.decode(inner.encode(xx, ei), _pair)[0]

            def lp_fn(ei, w=None, x=None, _f=f_fn):
                return F.logsigmoid(_f(ei, w, x))

            def pr_fn(ei, x=None, _f=f_fn):
                with torch.no_grad():
                    return float(torch.sigmoid(_f(ei, None, x)))

            def pred_fn(ei, x=None, _f=f_fn):
                with torch.no_grad():
                    return int(float(_f(ei, None, x)) > 0)

            def cand_fn(ei, _u=u, _v=v):
                recv = torch.zeros(N, dtype=torch.bool, device=dev)
                recv[[_u, _v]] = True
                recv[ei[0][recv[ei[1]]]] = True
                return torch.nonzero(recv[ei[1]]).view(-1)
            d = float((deg[u] + deg[v]) / 2.0)
            units.append(dict(uid=int(idx), x=X0, ei=ei0, cls=1, f=f_fn, lp=lp_fn, pr=pr_fn, pred=pred_fn, cand=cand_fn, degree=d, nodes=N, sigma=sigma, pool=allnodes, exact=True, rrow=1, bin='low' if d <= q1 else 'mid' if d <= q2 else 'high'))
        (bcos_cls, net) = (mod.BCosTransform, model)
    if a.check_only:
        units = units[:3]
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    print('step97 %s GCN %s seed %d  test metric %.4f (stored %s %s)  units %d  slow %d' % (a.dataset, a.variant, a.seed, acc, rr.get('test_acc', rr.get('test_hits20')), 'ok' if gate else 'MISMATCH', len(units), min(a.slow, len(units))), flush=True)

    def explain(U, e, ei, x=None, seed_=0):
        E = ei.size(1)
        cand = U['cand'](ei)
        fw = lambda w: U['f'](ei, w, x)
        if e == 'pgexp':
            xx = U['x'] if x is None else x
            with torch.no_grad():
                tg = model(xx, ei).argmax(1)
            ex = pg(bridge, xx, ei, target=tg, index=U['gv'])
            return (ex.edge_mask.detach()[cand].cpu().numpy().astype(np.float64), cand)
        if e in ('ours_plain', 'saliency', 'ig', 'gnnexp'):
            name = {'ours_plain': 'ours'}.get(e, e)
            sc = EX.run(name, fw, lambda w: U['lp'](ei, w, x), E, cand, dev, seed=seed_)
            return (np.asarray(sc, np.float64), cand)
        Fz = Freeze(net, bcos_cls)
        with Fz, torch.no_grad():
            fw(torch.ones(E, device=dev))
        Fz.mode = 'replay'
        w = torch.ones(E, device=dev, requires_grad=True)
        with Fz:
            out = fw(w)
        (g,) = torch.autograd.grad(out, w)
        return (g[cand].detach().cpu().numpy().astype(np.float64), cand)

    def fid(U, sc, cand, ei, x=None):
        if cand.numel() == 0:
            return (float('nan'), float('nan'))
        p0 = U['pr'](ei, x)
        (gid, _) = MT.edge_pair_groups(ei[:, cand].cpu().numpy())
        E = ei.size(1)
        (plus, minus) = ([], [])
        for s in SP:
            msk = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
            kp = torch.ones(E, dtype=torch.bool, device=dev)
            kp[cand[msk]] = False
            km = torch.ones(E, dtype=torch.bool, device=dev)
            km[cand[~msk]] = False
            plus.append(p0 - U['pr'](ei[:, kp], x))
            minus.append(p0 - U['pr'](ei[:, km], x))
        ag = MT.aggregate_curves([{'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [p - m for (p, m) in zip(plus, minus)]}])
        return (MT.fid_auc(ag, 'fid_plus', lo=0.2), MT.fid_auc(ag, 'fid_minus', lo=0.2))

    def perturb(U, kind, lev, ui, draw=0):
        rng = np.random.default_rng([a.seed, ui, KIND[kind], int(round(lev * 100)), draw])
        ei = U['ei']
        if kind == 'noise':
            z = torch.as_tensor(rng.standard_normal(tuple(U['x'].shape)), dtype=U['x'].dtype, device=dev)
            return (ei, U['x'] + lev * U['sigma'] * z, None)
        if 'gid' not in U:
            U['gid'] = MT.edge_pair_groups(ei.cpu().numpy())[0]
        gid = U['gid']
        cand = U['cand'](ei).cpu().numpy()
        groups = np.unique(gid[cand])
        if len(groups) == 0:
            return (ei, None, np.ones(ei.size(1), dtype=bool))
        k = max(1, int(round(lev * len(groups))))
        if kind in ('remove', 'robust'):
            drop = rng.choice(groups, size=k, replace=False)
            keep = ~np.isin(gid, drop)
            return (ei[:, torch.as_tensor(keep, device=dev)], None, keep)
        e_c = ei[:, torch.as_tensor(cand, device=dev)].t().tolist()
        have = set(map(tuple, e_c)) | set(((b, a_) for (a_, b) in e_c))
        recv = np.unique(np.asarray(e_c)[:, U['rrow']])
        pool = U['pool'].cpu().numpy()
        (new, tries) = (set(), 0)
        while len(new) < k and tries < 100 * k:
            tries += 1
            (uu, vv) = (int(rng.choice(recv)), int(rng.choice(pool)))
            if uu == vv or (uu, vv) in have or (uu, vv) in new or ((vv, uu) in new):
                continue
            new.add((uu, vv))
        new = list(new)
        add = torch.tensor([[p[0] for p in new] + [p[1] for p in new], [p[1] for p in new] + [p[0] for p in new]], dtype=ei.dtype, device=dev).view(2, -1)
        return (torch.cat([ei, add], 1), None, 'add')

    def compare(sc, cand, sp, cand2, keep, E0):
        c1 = cand.cpu().numpy()
        c2 = cand2.cpu().numpy()
        if keep is None or isinstance(keep, str):
            pos2 = {int(e): i for (i, e) in enumerate(c2)}
            common = [(i, pos2[int(e)]) for (i, e) in enumerate(c1) if int(e) in pos2]
        else:
            newid = np.cumsum(keep) - 1
            pos2 = {int(e): i for (i, e) in enumerate(c2)}
            common = [(i, pos2[int(newid[e])]) for (i, e) in enumerate(c1) if keep[e] and int(newid[e]) in pos2]
        if len(common) < 2:
            return (float('nan'), float('nan'), len(common))
        a_ = np.array([sc[i] for (i, _) in common])
        b_ = np.array([sp[j] for (_, j) in common])
        return (spearman(a_, b_), jaccard(a_, b_), len(common))

    def compl_frozen_at(U, ei2, x2):
        x = (U['x'] if x2 is None else x2).detach()
        f = lambda xx: U['f'](ei2, None, xx)
        with torch.no_grad():
            f1 = float(f(x))
        Fz = Freeze(net, bcos_cls)
        with Fz, torch.no_grad():
            f(x)
        Fz.mode = 'replay'
        xr = x.clone().requires_grad_(True)
        with Fz:
            fz = f(xr)
        (gx,) = torch.autograd.grad(fz, xr)
        with Fz, torch.no_grad():
            b = float(f(torch.zeros_like(x)))
        Sx = float((gx * x).sum())
        return (abs(Sx + b - f1) / max(abs(f1), 1e-12), abs(Sx - f1) / max(abs(f1), 1e-12))

    def compl_feat(U, frozen):
        x = U['x'].detach()
        ei = U['ei']
        f = lambda xx: U['f'](ei, None, xx)
        with torch.no_grad():
            f1 = float(f(x))
        if not frozen:
            xr = x.clone().requires_grad_(True)
            (gx,) = torch.autograd.grad(f(xr), xr)
            return (abs(float((gx * x).sum()) - f1) / max(abs(f1), 1e-12), float('nan'))
        Fz = Freeze(net, bcos_cls)
        with Fz, torch.no_grad():
            f(x)
        Fz.mode = 'replay'
        xr = x.clone().requires_grad_(True)
        with Fz:
            fz = f(xr)
        (gx,) = torch.autograd.grad(fz, xr)
        with Fz, torch.no_grad():
            b = float(f(torch.zeros_like(x)))
        Sx = float((gx * x).sum())
        if a.dataset == 'ddi':
            x0 = torch.zeros_like(x).requires_grad_(True)
            with Fz:
                (g0,) = torch.autograd.grad(f(x0), x0)
            S0 = float((g0 * x).sum())
            return (abs(b + 0.5 * (Sx + S0) - f1) / max(abs(f1), 1e-12), abs(0.5 * Sx - f1) / max(abs(f1), 1e-12))
        return (abs(Sx + b - f1) / max(abs(f1), 1e-12), abs(Sx - f1) / max(abs(f1), 1e-12))
    slow = {'gnnexp'} | ({'ig'} if a.dataset == 'ddi' else set()) | ({'ig', 'pgexp'} if a.dataset == 'arxiv' else set())
    methods = (METHODS_ARXIV if a.dataset == 'arxiv' else METHODS) if a.plan == 'full' or a.variant != 'BCOS' else ('ours_frozen', 'ours_plain')
    conds = CONDS if a.plan == 'full' or a.variant == 'PHC-BCOS' else []
    if a.check_only:
        (methods, conds) = ((), [])
    print('  plan %s: methods %s; point-7 conditions %d' % (a.plan, list(methods), len(conds)), flush=True)
    pg = bridge = None
    pg_train_s = float('nan')
    if a.dataset == 'arxiv' and 'pgexp' in methods and (not a.check_only):
        from torch_geometric.nn import MessagePassing
        from torch_geometric.explain.algorithm import PGExplainer
        from torch_geometric.explain.config import ExplainerConfig, ModelConfig

        class _Id(MessagePassing):

            def __init__(self):
                super(_Id, self).__init__(flow=flow)

            def forward(self, h):
                return h

        class _Bridge(torch.nn.Module):

            def __init__(self):
                super(_Bridge, self).__init__()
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
        bridge = _Bridge().to(dev).eval()
        t0_ = time.time()
        pg = PGExplainer(epochs=a.pg_epochs, lr=0.003).to(dev)
        pg.connect(ExplainerConfig(explanation_type='phenomenon', edge_mask_type='object'), ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw'))
        tr_ = torch.nonzero(data.train_mask).view(-1).cpu().numpy()
        subs = []
        for v_ in np.random.default_rng(a.seed + 11).choice(tr_, size=a.pg_train, replace=False).tolist():
            (ss_, _e, _m, _em) = k_hop_subgraph(int(v_), 3, data.edge_index, num_nodes=N)
            nin_ = torch.zeros(N, dtype=torch.bool, device=dev)
            nin_[ss_] = True
            eid_ = torch.nonzero(nin_[data.edge_index[0]] & nin_[data.edge_index[1]]).view(-1)
            rl_ = torch.full((N,), -1, dtype=torch.long, device=dev)
            rl_[ss_] = torch.arange(ss_.numel(), device=dev)
            gei_ = rl_[data.edge_index[:, eid_]]
            with torch.no_grad():
                tg_ = model(data.x[ss_], gei_).argmax(1)
            subs.append((data.x[ss_], gei_, int(rl_[v_]), tg_))
        for ep in range(a.pg_epochs):
            for (xx_, ee_, vv_, tt_) in subs:
                pg.train(ep, bridge, xx_, ee_, target=tt_, index=vv_)
        pg_train_s = time.time() - t0_
        print('  PGExplainer trained: %d nodes x %d epochs  %.0f s' % (len(subs), a.pg_epochs, pg_train_s), flush=True)
    import frozen_attr as FA

    def frozen_step90(U):
        E = U['ei'].size(1)
        fw = lambda w: U['f'](U['ei'], w, None)
        Fi = FA.FrozenI(net, bcos_cls)
        with Fi, torch.no_grad():
            fw(torch.ones(E, device=dev))
        Fi.mode = 'replay'
        w = torch.ones(E, device=dev, requires_grad=True)
        with Fi:
            out = fw(w)
        (g,) = torch.autograd.grad(out, w)
        return g[U['cand'](U['ei'])].detach().cpu().numpy().astype(np.float64)
    (fchk_compl, fchk_s90) = ([], [])
    ppath = os.path.join(OUT, 'expl_%s_GCN_%s_s%d%s.partial.csv' % (a.dataset, a.variant, a.seed, '_' + a.tag if a.tag else ''))
    ident_max = 0.0
    for (ui, U) in enumerate(units):
        E0 = U['ei'].size(1)
        with torch.no_grad():
            ident_max = max(ident_max, abs(float(U['f'](U['ei'], torch.ones(E0, device=dev)) - U['f'](U['ei']))))
        in_sub = ui < a.slow
        (cf_fz, cf_fz_nob) = compl_feat(U, True)
        (cf_pl, _) = compl_feat(U, False)
        if ui < 3:
            fchk_compl.append(cf_fz)
            if a.dataset in ('flickr', 'arxiv'):
                (mine, _c) = explain(U, 'ours_frozen', U['ei'], None)
                fchk_s90.append(float(np.abs(mine - frozen_step90(U)).max()) if len(mine) else 0.0)
        pert = {}
        for (kind, lev) in conds:
            (ei2, x2, keep) = perturb(U, kind, lev, U['uid'])
            pert[kind, lev] = (ei2, x2, keep, U['pred'](ei2, x2) != U['cls'])
        for d_ in range(0 if a.check_only else 3):
            (ei2, x2, keep) = perturb(U, 'robust', 0.1, U['uid'], d_)
            pert['robust', d_] = (ei2, x2, keep, U['pred'](ei2, x2) != U['cls'])
        base = dict(dataset=a.dataset, backbone='GCN', variant=a.variant, seed=a.seed, unit=U['uid'], degree=U['degree'], degree_bin=U['bin'], sub=in_sub, nodes=U['nodes'], input_edges=E0, exact_sub=U['exact'], device=str(dev))
        for e in methods:
            if e in slow and (not in_sub):
                continue
            sd = a.seed * 100003 + U['uid']
            t0 = time.perf_counter()
            (sc, cand) = explain(U, e, U['ei'], None, sd)
            ms = 1000.0 * (time.perf_counter() - t0)
            (fp, fm) = fid(U, sc, cand, U['ei'])
            r = dict(base, explainer=e, condition='clean', level=0.0, flip=False, fid_plus=fp, fid_minus=fm, ms=ms, cand_edges=int(cand.numel()))
            if e == 'ours_frozen':
                r.update(compl_frozen=cf_fz, compl_frozen_nob=cf_fz_nob)
            if e == 'ours_plain':
                r.update(compl_plain=cf_pl)
            rows.append(r)
            if e == 'ours_plain' or e == 'ours_frozen':
                rr_ = np.random.default_rng([a.seed, U['uid'], 9]).permutation(cand.numel()).astype(float)
                if e == 'ours_frozen':
                    (rp, rm) = fid(U, rr_, cand, U['ei'])
                    rows.append(dict(base, explainer='random', condition='clean', level=0.0, flip=False, fid_plus=rp, fid_minus=rm))
            for (key, (ei2, x2, keep, flip)) in pert.items():
                (kind, lev) = (key[0], key[1]) if key[0] != 'robust' else ('robust', 0.1)
                rp = dict(base, explainer=e, condition=kind, level=lev, draw=key[1] if key[0] == 'robust' else 0, flip=bool(flip))
                if flip:
                    rows.append(rp)
                    continue
                (sp, cand2) = explain(U, e, ei2, x2, sd)
                (rho, jac, ncom) = compare(sc, cand, sp, cand2, keep, E0)
                rp.update(spearman=rho, jaccard=jac, common=ncom)
                if kind != 'robust':
                    (rp['fid_plus'], rp['fid_minus']) = fid(U, sp, cand2, ei2, x2)
                if e == 'ours_frozen' and a.dataset == 'arxiv':
                    (rp['compl_frozen_pert'], rp['compl_frozen_pert_nob']) = compl_frozen_at(U, ei2, x2)
                rows.append(rp)
        if (ui + 1) % 10 == 0:
            pd.DataFrame(rows).to_csv(ppath, index=False)
        if ui < 3 or ui % 10 == 0:
            print('  unit %3d/%d (%s, deg %.0f) done  %.0f s' % (ui + 1, len(units), U['bin'], U['degree'], time.time() - t_start), flush=True)
    if a.check_only:
        fz_ok = bool(max(fchk_compl) < 1e-05 and (not fchk_s90 or max(fchk_s90) < 1e-05))
        row = dict(dataset=a.dataset, variant=a.variant, seed=a.seed, dtype='float64' if a.f64 else 'float32', units=','.join((str(U['uid']) for U in units)), frozen_check_compl_max=max(fchk_compl), frozen_check_vs_step90_max=max(fchk_s90) if fchk_s90 else float('nan'), frozen_check_ok=fz_ok, gate_ok=gate, identity_max=ident_max, device=str(dev))
        cp = os.path.join(OUT, 'frozen_check%s_%s_%s_s%d.csv' % ('_f64' if a.f64 else '', a.dataset, a.variant, a.seed))
        pd.DataFrame([row]).to_csv(cp, index=False)
        print('  frozen check (%s, units %s): completeness max %.1e, vs step90 %s -> %s; wrote %s' % (row['dtype'], row['units'], row['frozen_check_compl_max'], '%.1e' % row['frozen_check_vs_step90_max'] if fchk_s90 else 'n/a', 'ok' if fz_ok else 'FAILED', cp))
        return
    R = pd.DataFrame(rows)
    (R['test_metric'], R['test_metric_stored']) = (acc, float(rr.get('test_acc', rr.get('test_hits20'))))
    (R['gate_ok'], R['identity_max']) = (gate, ident_max)
    R['params'] = params
    R['plan'] = a.plan
    R['frozen_check_compl_max'] = max(fchk_compl) if fchk_compl else float('nan')
    R['frozen_check_vs_step90_max'] = max(fchk_s90) if fchk_s90 else float('nan')
    fz_ok = bool(max(fchk_compl) < 1e-05 and (not fchk_s90 or max(fchk_s90) < 1e-05))
    R['frozen_check_ok'] = fz_ok
    R['check_ok'] = bool(gate and ident_max < 0.0001 and fz_ok)
    R['pg_train_s'] = pg_train_s
    R['gpu_peak_mb'] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    R['sec'] = time.time() - t_start
    path = os.path.join(OUT, 'expl_%s_GCN_%s_s%d%s.csv' % (a.dataset, a.variant, a.seed, '_' + a.tag if a.tag else ''))
    R.to_csv(path, index=False)
    C = R[R.condition == 'clean']
    print('  clean Fid+: %s' % {e: round(float(C[C.explainer == e].fid_plus.mean()), 4) for e in C.explainer.unique()})
    print('  compl frozen %.2e (no b %.2e)  plain %.2e | identity %.1e | peak %.0f MB | %.0f s | %s' % (C.compl_frozen.median() if 'compl_frozen' in C else float('nan'), C.compl_frozen_nob.median() if 'compl_frozen_nob' in C else float('nan'), C.compl_plain.median() if 'compl_plain' in C else float('nan'), ident_max, R.gpu_peak_mb.iloc[0], R.sec.iloc[0], 'check ok' if R.check_ok.iloc[0] else 'check FAILED'))
    print('  frozen check (3 items): completeness max %.1e, vs step90 FrozenI max %s -> %s' % (max(fchk_compl), '%.1e' % max(fchk_s90) if fchk_s90 else 'n/a (link: F.normalize / ReLU not in FrozenI)', 'ok' if fz_ok else 'FAILED'))
    print('wrote', path)
if __name__ == '__main__':
    main()
