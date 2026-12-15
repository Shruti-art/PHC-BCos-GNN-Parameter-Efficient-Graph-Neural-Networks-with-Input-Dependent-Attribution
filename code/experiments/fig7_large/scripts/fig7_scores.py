# Fig. S4 and the node / link examples: node scores of every explainer on one test item per dataset.

import argparse
import copy
import json
import os
import sys
import time
import types
import numpy as np
import torch
import torch.nn.functional as F
H = os.environ['PHC_ROOT']
sys.path.insert(0, H)
RE = os.path.join(H, 'experiments')
W = os.path.join(RE, 'fig7_large')
METHODS = {'flickr': ['ours', 'ixg', 'sal', 'gnnexp'], 'arxiv': ['ours', 'ixg', 'sal', 'gnnexp', 'pg'], 'collab': ['ours', 'ixg', 'sal', 'gnnexp'], 'ddi': ['ours', 'ixg', 'sal', 'gnnexp'], 'molhiv': ['ours', 'ixg', 'sal', 'gnnexp', 'idea', 'gsiq']}

def grad_x(f, x):
    xr = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(f(xr), xr)
    return g.detach()

# PyG GNNExplainer with node_mask_type='attributes' (edge mask off), written on a closure.
def gnnexp_feat(logp, x, epochs, seed, lr=0.01, size=1.0, ent=0.1):
    torch.manual_seed(seed)
    m = (torch.randn(tuple(x.shape), dtype=x.dtype) * 0.1).to(x.device).requires_grad_(True)
    opt = torch.optim.Adam([m], lr=lr)
    (hard, eps) = (None, 1e-15)
    for i in range(epochs):
        opt.zero_grad()
        loss = -logp(x * m.sigmoid())
        if hard is not None and bool(hard.any()):
            s = m[hard].sigmoid()
            loss = loss + size * s.mean()
            h = -s * torch.log(s + eps) - (1 - s) * torch.log(1 - s + eps)
            loss = loss + ent * h.mean()
        loss.backward()
        opt.step()
        if i == 0:
            hard = m.grad != 0
    return (m.detach().sigmoid() * hard).sum(1)

# Undirected edge = mean of its directed scores.
def edge_to_node(ei, sc, n):
    ei = np.asarray(ei)
    sc = np.asarray(sc, np.float64)
    (a, b) = (np.minimum(ei[0], ei[1]), np.maximum(ei[0], ei[1]))
    acc = {}
    for (u, v, s) in zip(a.tolist(), b.tolist(), sc.tolist()):
        if u == v:
            continue
        t = acc.setdefault((u, v), [0.0, 0])
        t[0] += s
        t[1] += 1
    out = np.zeros(n)
    for ((u, v), (s, k)) in acc.items():
        out[u] += s / k
        out[v] += s / k
    return out

# nb_n nodes (local 0..nb_n-1), undirected pairs, target indices -> top-k, display nodes, hops, parent.
def display_set(nb_n, adj_pairs, tgt, scores, k=5, cap=16):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order
    p = np.asarray(adj_pairs).reshape(2, -1)
    A = sp.coo_matrix((np.ones(p.shape[1]), (p[0], p[1])), shape=(nb_n, nb_n)).tocsr()
    A = (A + A.T > 0).astype(np.int8).tocsr()
    (pred, dist) = ({}, {})
    for t in tgt:
        (_o, pr) = breadth_first_order(A, t, directed=False, return_predecessors=True)
        pred[t] = pr
        d = np.full(nb_n, -1)
        d[t] = 0
        for v in _o[1:]:
            d[v] = d[pr[v]] + 1
        dist[t] = d
    top = {}
    for (e, s) in scores.items():
        top[e] = [int(i) for i in np.argsort(-np.abs(s), kind='stable')[:k]]
    disp = list(tgt)
    for e in scores:
        for i in top[e]:
            if i not in disp:
                disp.append(i)
    (hop, parent) = ({t: 0 for t in tgt}, {t: -1 for t in tgt})
    for i in list(disp):
        if i in tgt:
            continue
        cand = [(dist[t][i], t) for t in tgt if dist[t][i] >= 0]
        if not cand:
            (hop[i], parent[i]) = (-1, -1)
            continue
        (d, t) = min(cand)
        hop[i] = int(d)
        v = i
        while v != t:
            u = int(pred[t][v])
            if v not in parent:
                parent[v] = u
            if u not in disp:
                disp.append(u)
            if u not in hop:
                hop[u] = int(dist[t][u])
            v = u
    rel = np.mean([np.abs(s) / (np.abs(s).max() or 1.0) for s in scores.values()], 0)
    nbr = sorted(set((int(v) for t in tgt for v in np.nonzero(dist[t] == 1)[0])) - set(disp), key=lambda v: (-rel[v], v))
    for v in nbr:
        if len(disp) >= cap:
            break
        disp.append(v)
        cand = [(dist[t][v], t) for t in tgt if dist[t][v] == 1]
        (hop[v], parent[v]) = (1, cand[0][1])
    dm = np.zeros(nb_n, dtype=bool)
    dm[disp] = True
    Ac = A.tocoo()
    mk = dm[Ac.row] & dm[Ac.col] & (Ac.row < Ac.col)
    edges = sorted(zip(Ac.row[mk].astype(int).tolist(), Ac.col[mk].astype(int).tolist()))
    return (top, disp, edges, hop, parent)

def finish(a, R, t0):
    out = os.path.join(W, 'smoke' if a.smoke else '', 'scores')
    os.makedirs(out, exist_ok=True)
    R['meta']['sec'] = time.time() - t0
    path = os.path.join(out, 'scores_%s.pt' % a.dataset)
    if os.path.exists(path):
        os.rename(path, path.replace('.pt', '_old_%s.pt' % time.strftime('%Y%m%d_%H%M%S')))
    torch.save(R, path)
    m = R['meta']
    print('\n== %s  seed %d  item %s  (%s)' % (m['dataset'], m['seed'], m['item'], m['item_text']))
    print('gate: %s   identity %.1e   ours completeness (float64) %.1e   gradient outside neighbourhood %.1e' % (m['gate_text'], m['identity_err'], m['compl_err'], m['grad_outside']))
    print('neighbourhood %d nodes, displayed %d nodes / %d edges' % (len(R['nb']), len(R['disp']), len(R['edges'])))
    if 'maxpool_ties' in m:
        print('max-pool: %d of %d features have tied atoms; ours, two CPU runs: max difference %.1e' % (m['maxpool_ties'], m['hidden'], m['repeat_diff']))
    for e in R['methods']:
        s = R['scores'][e]
        mx = float(np.abs(s).max()) if len(s) else float('nan')
        print('  %-7s top5 %-44s  rel %s   %s  %.1f s' % (e, [int(R['nb'][i]) for i in R['top'][e]], ['%.2f' % (abs(s[i]) / mx) for i in R['top'][e]], m['device'][e], m['ms'][e] / 1000.0))
    ok = m['gate_ok'] and m['identity_err'] < 1e-05 * max(1.0, abs(m['logit'])) and (m['compl_err'] < 1e-09) and (m['grad_outside'] == 0.0) and (m.get('repeat_diff', 0.0) == 0.0)
    print('check %s -> %s' % ('ok' if ok else 'FAILED', path), flush=True)

# Runs node.
def run_node(a, dev, t0):
    import pandas as pd
    import step51_node_fid as S51
    import frozen_full as FZ
    from torch_geometric.utils import k_hop_subgraph
    ds = a.dataset
    vname = 'PHC-BCOS-GCN'
    if ds == 'arxiv':
        import step68_ogbn_arxiv as A2
        (root, droot) = ('ogbn_arxiv', os.path.join(H, 'data', 'ogb'))
        fin = pd.read_csv(os.path.join(RE, root, 'final_all.csv'))
        g2 = fin[(fin.backbone == 'GCN') & (fin.variant == vname)]
    else:
        import step88_flickr as A2
        (root, droot) = ('flickr', os.path.join(H, 'data', 'Flickr'))
        fin = pd.read_csv(os.path.join(RE, root, 'final_all.csv'))
        g_ = fin[(fin.backbone == 'GCN') & (fin.variant == vname)]
        cf = g_[g_.source == 'final'].iloc[0]
        g2 = g_[(g_.n == cf.n) & (g_.B == cf.B)]
    seed = int(g2.seed.min()) if a.seed is None else a.seed
    rr = g2[g2.seed == seed].iloc[0]
    mod = S51.load_defs(os.path.join(RE, 'orig_code', 'node', 'gcn.py'), 'f7_gcn')
    (data, ncls) = A2.load_data(droot, dev)
    model = mod.build_model(vname, data.num_features, A2.CFG['hid'], ncls, int(rr.n), float(rr.B), A2.CFG['dropout'], A2.DS)
    st = torch.load(os.path.join(RE, root, 'GCN', 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
    model.load_state_dict(st['model_state_dict'], strict=True)
    model = model.to(dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
    acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
    gate = abs(acc - float(rr.test_acc)) < 0.0001
    flow = S51.flow_of(mod, model)
    P = S51.Patch(mod)
    N = data.num_nodes
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    pick = np.sort(np.random.default_rng(seed).choice(tidx, size=100, replace=False))
    good = [(k, int(v)) for (k, v) in enumerate(pick.tolist()) if int(logits[v].argmax()) == int(data.y[v])]
    (pos, v) = good[a.unit]
    c = int(logits[v].argmax())
    p0 = float(torch.softmax(logits[v], 0)[c])
    (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, data.edge_index, num_nodes=N, flow=flow)
    (sub2, _e, _m, _em) = k_hop_subgraph(int(v), 2, data.edge_index, num_nodes=N, flow=flow)
    nin = torch.zeros(N, dtype=torch.bool, device=dev)
    nin[subset] = True
    eid = torch.nonzero(nin[data.edge_index[0]] & nin[data.edge_index[1]]).view(-1)
    relab = torch.full((N,), -1, dtype=torch.long, device=dev)
    relab[subset] = torch.arange(subset.numel(), device=dev)
    (Gei, Gx, Gv) = (relab[data.edge_index[:, eid]], data.x[subset], int(relab[v]))
    with torch.no_grad():
        exact = float((model(Gx, Gei)[Gv] - logits[v]).abs().max()) <= 0.0001 * max(1.0, float(logits[v].abs().max()))
    gl = subset
    if not exact:
        (Gei, Gx, Gv, gl) = (data.edge_index, data.x, int(v), torch.arange(N, device=dev))
    nbl = relab[sub2] if exact else sub2
    nbl = torch.sort(nbl).values
    n_loc = Gx.size(0)
    R = dict(methods=list(METHODS[ds]), scores={}, raw={})
    pge = ptr = 0
    (dev_used, ms) = ({}, {})
    t1 = time.perf_counter()
    m64 = copy.deepcopy(model).double()
    x64 = Gx.double()
    bc = mod.BCosTransform
    Fz = FZ.FreezeFull(m64, bc, mod, P)
    P.w = torch.ones(Gei.size(1), device=dev, dtype=torch.float64)
    with P, Fz, torch.no_grad():
        f1 = float(m64(x64, Gei)[Gv, c])
    Fz.mode = 'replay'
    xr = x64.clone().requires_grad_(True)
    with P, Fz:
        fz = m64(xr, Gei)[Gv, c]
    (gz,) = torch.autograd.grad(fz, xr)
    with P, Fz, torch.no_grad():
        b = float(m64(torch.zeros_like(x64), Gei)[Gv, c])
    with torch.no_grad():
        f_orig = float(m64(x64, Gei)[Gv, c])
    C = (x64 * gz).detach()
    compl = abs(float(C.sum()) + b - f1) / max(abs(f1), 1e-12)
    ident = max(abs(f1 - f_orig), abs(float(fz) - f_orig))
    R['scores']['ours'] = C.abs().sum(1)
    (ms['ours'], dev_used['ours']) = (1000.0 * (time.perf_counter() - t1), str(dev))
    t1 = time.perf_counter()
    g = grad_x(lambda xx: m64(xx, Gei)[Gv, c], x64)
    R['scores']['ixg'] = (x64 * g).abs().sum(1)
    R['scores']['sal'] = g.abs().sum(1)
    ms['ixg'] = ms['sal'] = 1000.0 * (time.perf_counter() - t1)
    dev_used['ixg'] = dev_used['sal'] = str(dev)
    inn = torch.zeros(n_loc, dtype=torch.bool, device=dev)
    inn[nbl] = True
    outside = float(g.abs().sum(1)[~inn].max()) if bool((~inn).any()) else 0.0
    t1 = time.perf_counter()
    R['scores']['gnnexp'] = gnnexp_feat(lambda xx: torch.log_softmax(model(xx, Gei)[Gv], 0)[c], Gx, a.gnnexp_epochs, a.gnnexp_seed)
    (ms['gnnexp'], dev_used['gnnexp']) = (1000.0 * (time.perf_counter() - t1), str(dev))
    if 'pg' in R['methods']:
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
        t1 = time.perf_counter()
        bridge = _Bridge().to(dev).eval()
        (pge, ptr) = (1, 3) if a.smoke else (a.pg_epochs, a.pg_train)
        torch.manual_seed(seed)
        pg = PGExplainer(epochs=pge, lr=0.003).to(dev)
        pg.connect(ExplainerConfig(explanation_type='phenomenon', edge_mask_type='object'), ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw'))
        tr_ = torch.nonzero(data.train_mask).view(-1).cpu().numpy()
        subs = []
        for v_ in np.random.default_rng(seed + 11).choice(tr_, size=ptr, replace=False).tolist():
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
        for ep in range(pge):
            for (xx_, ee_, vv_, tt_) in subs:
                pg.train(ep, bridge, xx_, ee_, target=tt_, index=vv_)
        with torch.no_grad():
            tg = model(Gx, Gei).argmax(1)
        ex = pg(bridge, Gx, Gei, target=tg, index=Gv)
        (rn, _e2, _m2, _em2) = k_hop_subgraph(Gv, 1, Gei, num_nodes=n_loc, flow=flow)
        recv = Gei[1] if flow == 'source_to_target' else Gei[0]
        ins = torch.zeros(n_loc, dtype=torch.bool, device=dev)
        ins[rn] = True
        cand = torch.nonzero(ins[recv]).view(-1)
        em = ex.edge_mask.detach()[cand].double().cpu().numpy()
        R['raw']['pg'] = dict(edges=Gei[:, cand].cpu().numpy(), score=em)
        R['scores']['pg'] = torch.as_tensor(edge_to_node(Gei[:, cand].cpu().numpy(), em, n_loc))
        (ms['pg'], dev_used['pg']) = (1000.0 * (time.perf_counter() - t1), str(dev))
    nbn = nbl.cpu().numpy()
    pos_in = -np.ones(n_loc, dtype=np.int64)
    pos_in[nbn] = np.arange(len(nbn))
    E_ = Gei.cpu().numpy()
    keep = (pos_in[E_[0]] >= 0) & (pos_in[E_[1]] >= 0)
    pairs = np.stack([pos_in[E_[0][keep]], pos_in[E_[1][keep]]])
    sc = {e: np.asarray(torch.as_tensor(R['scores'][e]).double().cpu().numpy())[nbn] for e in R['methods']}
    tgt = [int(pos_in[Gv])]
    (top, disp, edges, hop, parent) = display_set(len(nbn), pairs, tgt, sc)
    glob = gl.cpu().numpy()[nbn]
    y = int(data.y[v])
    R.update(nb=glob, scores=sc, top=top, disp=disp, edges=edges, hop=hop, parent=parent, targets=tgt)
    R['meta'] = dict(dataset=ds, label={'arxiv': 'ogbn-arxiv', 'flickr': 'Flickr'}[ds], seed=seed, n=int(rr.n), B=float(rr.B), item=int(v), item_pos=pos, item_text='test node %d, class %d (true %d), p = %.3f, %d-th of the Table IV draw' % (v, c, y, p0, pos), cls=c, true=y, prob=p0, gate_ok=bool(gate), gate_text='test acc %.4f vs stored %.4f %s' % (acc, float(rr.test_acc), 'ok' if gate else 'MISMATCH'), identity_err=ident, compl_err=compl, b_eff=b, logit=f1, grad_outside=outside, exact_sub=bool(exact), device=dev_used, ms=ms, gnnexp=dict(epochs=a.gnnexp_epochs, seed=a.gnnexp_seed), pg=dict(train_nodes=ptr, epochs=pge), checkpoint=rr.checkpoint, sub_nodes=int(n_loc))
    finish(a, R, t0)

# Runs link.
def run_link(a, dev, t0):
    import pandas as pd
    import step51_node_fid as S51
    import step52_link_fid as S52
    import frozen_full as FZ
    from ogb.linkproppred import Evaluator
    from torch_geometric.utils import k_hop_subgraph
    ds = a.dataset
    if ds == 'ddi':
        import step87_ogbl_ddi as S87
        (root, met, ndraw) = ('ogbl_ddi', 'hits20', 200)
    else:
        import step69_ogbl_collab as S87
        (root, met, ndraw) = ('ogbl_collab', 'hits50', 100)
    fin = pd.read_csv(os.path.join(RE, root, 'final_all.csv'))
    vname = 'PHC-BCOS-GCN'
    g_ = fin[(fin.backbone == 'GCN') & (fin.variant == vname)]
    cf = g_[g_.source == 'final'].iloc[0]
    same = lambda col: (g_[col] == cf[col]) | g_[col].isna() & (cf[col] != cf[col])
    g2 = g_[same('n') & same('B')]
    seed = int(g2.seed.min()) if a.seed is None else a.seed
    rr = g2[g2.seed == seed].iloc[0]
    mod = S51.load_defs(os.path.join(RE, 'orig_code', 'link', 'gcn.py'), 'f7d_gcn')
    D = S87.load_data(os.path.join(H, 'data', 'ogb'), dev)
    nrm = lambda x: None if x != x or x == -1 else x
    mod.set_seed(seed)
    if ds == 'ddi':
        (model, _cfg) = S87.build(mod, 'GCN', vname, nrm(rr.n), nrm(rr.B), D['x'].size(1), N=D['N'])
    else:
        (model, _cfg) = S87.build(mod, 'GCN', vname, nrm(rr.n), nrm(rr.B), D['x'].size(1))
    st = torch.load(os.path.join(RE, root, 'GCN', 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
    model.load_state_dict(st['model_state_dict'])
    model = model.to(dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    tm = S87.metrics(model, D, 'test', Evaluator(name=S87.DS))
    gate = abs(tm[met] - float(rr['test_' + met])) < 0.0001
    P = S52.Patch(mod)
    (ei, N) = (D['msg'], D['N'])
    pos = D['test'][0]
    pk = np.random.default_rng(seed).choice(pos.size(1), size=min(ndraw, pos.size(1)), replace=False)
    if ds == 'ddi':
        X0 = model.emb.weight.detach()
        enc = lambda net, xx, pair: net.inner.decode(net.inner.encode(xx, ei), pair)[0]
    else:
        X0 = D['x']
        enc = lambda net, xx, pair: net.decode(net.encode(xx, ei), pair)[0]
    good = []
    with torch.no_grad():
        for (k, idx) in enumerate(pk.tolist()):
            pr = torch.tensor([[int(pos[0, idx])], [int(pos[1, idx])]], device=dev)
            if float(enc(model, X0, pr)) > 0:
                good.append((k, idx))
            if len(good) > a.unit:
                break
    (kpos, idx) = good[a.unit]
    (u, v) = (int(pos[0, idx]), int(pos[1, idx]))
    pair = torch.tensor([[u], [v]], device=dev)
    with torch.no_grad():
        l0 = float(enc(model, X0, pair))
    p0 = float(torch.sigmoid(torch.tensor(l0)))
    R = dict(methods=list(METHODS[ds]), scores={}, raw={})
    (dev_used, ms) = ({}, {})
    t1 = time.perf_counter()
    m64 = copy.deepcopy(model).double()
    x64 = X0.double()
    Fz = FZ.FreezeFull(m64, mod.BCosTransform, mod, P)
    P.w = torch.ones(ei.size(1), device=dev, dtype=torch.float64)
    with P, Fz, torch.no_grad():
        f1 = float(enc(m64, x64, pair))
    Fz.mode = 'replay'
    xr = x64.clone().requires_grad_(True)
    with P, Fz:
        fz = enc(m64, xr, pair)
        (gx,) = torch.autograd.grad(fz, xr)
    x0 = torch.zeros_like(x64).requires_grad_(True)
    with P, Fz:
        f0t = enc(m64, x0, pair)
        (g0,) = torch.autograd.grad(f0t, x0)
    with torch.no_grad():
        f_orig = float(enc(m64, x64, pair))
    C = (0.5 * x64 * (gx + g0)).detach()
    f0 = float(f0t.detach())
    compl = abs(f0 + float(C.sum()) - f1) / max(abs(f1), 1e-12)
    ident = max(abs(f1 - f_orig), abs(float(fz.detach()) - f_orig))
    R['scores']['ours'] = C.abs().sum(1)
    (ms['ours'], dev_used['ours']) = (1000.0 * (time.perf_counter() - t1), str(dev))
    del xr, x0, gx, g0
    t1 = time.perf_counter()
    g = grad_x(lambda xx: enc(m64, xx, pair), x64)
    R['scores']['ixg'] = (x64 * g).abs().sum(1)
    R['scores']['sal'] = g.abs().sum(1)
    ms['ixg'] = ms['sal'] = 1000.0 * (time.perf_counter() - t1)
    dev_used['ixg'] = dev_used['sal'] = str(dev)
    del m64
    (nb, _e, _m, _em) = k_hop_subgraph(torch.tensor([u, v], device=dev), 2, ei, num_nodes=N)
    nb = torch.sort(nb).values
    inn = torch.zeros(N, dtype=torch.bool, device=dev)
    inn[nb] = True
    outside = float(g.abs().sum(1)[~inn].max()) if bool((~inn).any()) else 0.0
    t1 = time.perf_counter()
    R['scores']['gnnexp'] = gnnexp_feat(lambda xx: F.logsigmoid(enc(model, xx, pair)), X0, a.gnnexp_epochs, a.gnnexp_seed)
    (ms['gnnexp'], dev_used['gnnexp']) = (1000.0 * (time.perf_counter() - t1), str(dev))
    nbn = nb.cpu().numpy()
    pos_in = -np.ones(N, dtype=np.int64)
    pos_in[nbn] = np.arange(len(nbn))
    E_ = ei.cpu().numpy()
    keep = (pos_in[E_[0]] >= 0) & (pos_in[E_[1]] >= 0)
    pairs = np.stack([pos_in[E_[0][keep]], pos_in[E_[1][keep]]])
    sc = {e: np.asarray(torch.as_tensor(R['scores'][e]).double().cpu().numpy())[nbn] for e in R['methods']}
    tgt = [int(pos_in[u]), int(pos_in[v])]
    (top, disp, edges, hop, parent) = display_set(len(nbn), pairs, tgt, sc)
    R.update(nb=nbn, scores=sc, top=top, disp=disp, edges=edges, hop=hop, parent=parent, targets=tgt)
    R['meta'] = dict(dataset=ds, label={'ddi': 'ogbl-ddi', 'collab': 'ogbl-collab'}[ds], seed=seed, n=nrm(rr.n), B=nrm(rr.B), item='(%d, %d)' % (u, v), item_pos=kpos, item_text='positive test pair (%d, %d), link logit %.3f, p = %.3f, %d-th of the Table IV draw' % (u, v, l0, p0, kpos), cls=1, true=1, prob=p0, gate_ok=bool(gate), gate_text='test %s %.4f vs stored %.4f %s' % (met, tm[met], float(rr['test_' + met]), 'ok' if gate else 'MISMATCH'), identity_err=ident, compl_err=compl, b_eff=f0, logit=f1, grad_outside=outside, device=dev_used, ms=ms, gnnexp=dict(epochs=a.gnnexp_epochs, seed=a.gnnexp_seed), checkpoint=rr.checkpoint, pair_adjacent=bool(((ei[0] == u) & (ei[1] == v)).any()))
    finish(a, R, t0)

# Runs molhiv.
def run_molhiv(a, dev, t0):
    import step82_stability_v3 as S82
    import frozen_attr as FA
    seed = 0 if a.seed is None else a.seed
    D = S82.Data_('molhiv', seed, None)
    Mo = S82.Model_(D, 'PHC-BCOS', None)
    good = [(k, i) for (k, i) in enumerate(D.sel) if Mo.pred(Mo.graphs[i]) == int(Mo.graphs[i].y)]
    (kpos, gi) = good[a.unit]
    g = Mo.graphs[gi]
    cl = Mo.pred(g)
    p0 = float(torch.softmax(Mo.out(g), 1)[0, cl])
    n_at = int(g.x.shape[0])
    (BCC, MPM) = (D.M.BCosTransform, D.M)
    R = dict(methods=list(METHODS['molhiv']), scores={}, raw={})
    (dev_used, ms) = ({}, {})

    def on(devc, fn):
        try:
            return (fn(devc), str(devc))
        except RuntimeError as ex:
            if devc.type != 'cuda':
                raise
            print('  GPU call failed (%s) -> CPU' % str(ex)[:100], flush=True)
            return (fn(torch.device('cpu')), 'cpu (GPU failed)')

    def ours_fn(dv):
        net = copy.deepcopy(Mo.net).double().to(dv)
        (x, ei) = (g.x.double().to(dv), g.edge_index.to(dv))
        bt = torch.zeros(n_at, dtype=torch.long, device=dv)
        Fr = FA.FrozenI(net, BCC, MPM)
        with Fr, torch.no_grad():
            f1 = float(Mo.fc(net(x, ei, bt), cl))
        Fr.mode = 'replay'
        xr = x.clone().requires_grad_(True)
        with Fr:
            fz = Mo.fc(net(xr, ei, bt), cl)
        (gz,) = torch.autograd.grad(fz, xr)
        with Fr, torch.no_grad():
            b = float(Mo.fc(net(torch.zeros_like(x), ei, bt), cl))
        with torch.no_grad():
            fo = float(Mo.fc(net(x, ei, bt), cl))
        C = (x * gz).detach()
        return (C, b, f1, float(fz.detach()), fo, net, x, ei, bt)
    cpu = torch.device('cpu')
    with torch.no_grad():
        (_l, hN, _a) = Mo.net.m.forward_from_embedding(g.x, g.edge_index, torch.zeros(n_at, dtype=torch.long))
    srt = torch.sort(hN, 0, descending=True).values
    tie = (srt[0] - srt[1]).abs() <= 1e-06 * srt[0].abs().clamp_min(1e-12)
    ties = int(tie.sum())
    t1 = time.perf_counter()
    ((C, b, f1, fzv, fo, net64, x64, ei_d, bt), dev_used['ours']) = on(cpu, ours_fn)
    C2 = on(cpu, ours_fn)[0][0]
    repeat = float((C - C2).abs().max())
    compl = abs(float(C.sum()) + b - f1) / max(abs(f1), 1e-12)
    ident = max(abs(f1 - fo), abs(fzv - fo))
    R['scores']['ours'] = C.abs().sum(1).cpu()
    ms['ours'] = 1000.0 * (time.perf_counter() - t1)
    t1 = time.perf_counter()
    gg = grad_x(lambda xx: Mo.fc(net64(xx, ei_d, bt), cl), x64)
    R['scores']['ixg'] = (x64 * gg).abs().sum(1).cpu()
    R['scores']['sal'] = gg.abs().sum(1).cpu()
    ms['ixg'] = ms['sal'] = 1000.0 * (time.perf_counter() - t1)
    dev_used['ixg'] = dev_used['sal'] = dev_used['ours']

    def gx_fn(dv):
        net = copy.deepcopy(Mo.net).to(dv)
        (x, ei) = (g.x.to(dv), g.edge_index.to(dv))
        bt_ = torch.zeros(n_at, dtype=torch.long, device=dv)
        return gnnexp_feat(lambda xx: torch.log_softmax(net(xx, ei, bt_), 1)[0, cl], x, a.gnnexp_epochs, a.gnnexp_seed).cpu()
    t1 = time.perf_counter()
    (R['scores']['gnnexp'], dev_used['gnnexp']) = on(cpu, gx_fn)
    ms['gnnexp'] = 1000.0 * (time.perf_counter() - t1)
    import phc_eval.embedhook as EH
    import step42_idea as S42
    import step41_graphshapiq as S41
    from torch_geometric.data import Data
    td = os.path.join(RE, 'stability_v3' if seed < 5 else 'molhiv_stab10', 'trained', 'molhiv', 'seed%d' % seed)
    t1 = time.perf_counter()
    site = EH.EmbeddingSite(Mo.net, g)
    iexp = types.SimpleNamespace(mlp=torch.load(os.path.join(td, 'idea_mlp.pt'), weights_only=False))
    il = np.asarray(S42.idea_scores(iexp, site, g), np.float64).reshape(-1)
    imask = 1.0 / (1.0 + np.exp(-il))
    R['raw']['idea'] = dict(edges=g.edge_index.numpy(), score=imask, logit=il)
    R['scores']['idea'] = torch.as_tensor(edge_to_node(g.edge_index.numpy(), imask, n_at))
    (ms['idea'], dev_used['idea']) = (1000.0 * (time.perf_counter() - t1), 'cpu (Table IV code)')
    t1 = time.perf_counter()
    (GSIQ, GGame, Moeb, _how) = S41.import_graphshapiq(S41.GS_ROOT)
    (Fast, Lite) = (S41.make_fast_game(GGame), S41.make_lite(GSIQ))
    wrapped = S41.Wrap(Mo.net).eval()
    L = S41.receptive_field(site, g)
    dd = Data(x=g.x, edge_index=g.edge_index, y=torch.tensor([g.y]))
    dd.batch = torch.zeros(n_at, dtype=torch.long)
    mk = lambda : Fast(wrapped, x_graph=dd, max_neighborhood_size=L, class_id=cl, masking_mode='feature-removal', normalize=True, baseline=dd.x.mean(0))
    parity = mk().parity(np.random.default_rng(0))
    game = mk()
    game._use_parent = parity > 0.0001
    gs = Lite(game)
    (K, _t) = S41.choose_k(gs.neighbors, 200000, 3000000)
    (moeb, _s) = gs.explain(max_interaction_size=K, order=2, efficiency_routine=True)
    sv = Moeb(moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
    phi = np.array([S41.iv_get(sv, (q,)) for q in range(n_at)])
    R['raw']['gsiq'] = dict(phi=phi, K=K, L=L)
    R['scores']['gsiq'] = torch.as_tensor(np.abs(phi))
    (ms['gsiq'], dev_used['gsiq']) = (1000.0 * (time.perf_counter() - t1), 'cpu (Table IV code)')
    ei_np = g.edge_index.numpy()
    sc = {e: np.asarray(torch.as_tensor(R['scores'][e]).double().cpu().numpy()) for e in R['methods']}
    top = {e: [int(i) for i in np.argsort(-np.abs(s), kind='stable')[:5]] for (e, s) in sc.items()}
    edges = sorted(set(((int(min(p, q)), int(max(p, q))) for (p, q) in zip(ei_np[0], ei_np[1]) if p != q)))
    atoms = (D.dataset[gi].x[:, 0] + 1).numpy().astype(int)
    smiles = ''
    try:
        import pandas as pd
        mp = os.path.join(D.dataset.root, 'mapping', 'mol.csv.gz')
        smiles = str(pd.read_csv(mp).smiles.iloc[gi])
    except Exception as ex:
        print('  smiles not read (%s); the plot uses a graph layout' % str(ex)[:80])
    y = int(g.y)
    R.update(nb=np.arange(n_at), scores=sc, top=top, disp=list(range(n_at)), edges=edges, hop={}, parent={}, targets=[], atoms=atoms, smiles=smiles)
    R['meta'] = dict(dataset='molhiv', label='ogbg-molhiv', seed=seed, n=Mo.n, B=Mo.B, item=int(gi), item_pos=kpos, item_text='test molecule %d, %d atoms, predicted %s (true %s), p = %.3f, %d-th of the Table IV draw' % (gi, n_at, 'active' if cl else 'inactive', 'active' if y else 'inactive', p0, kpos), cls=cl, true=y, prob=p0, gate_ok=bool(Mo.gate), gate_text='test AUC %.4f (gate vs stored < 1e-3: %s)' % (Mo.auc, 'ok' if Mo.gate else 'MISMATCH'), identity_err=ident, compl_err=compl, b_eff=b, logit=f1, grad_outside=0.0, device=dev_used, ms=ms, gnnexp=dict(epochs=a.gnnexp_epochs, seed=a.gnnexp_seed), trained_dir=td, maxpool_ties=ties, hidden=int(hN.size(1)), repeat_diff=repeat, gsiq_K=int(K), gsiq_L=int(L))
    finish(a, R, t0)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['flickr', 'arxiv', 'collab', 'ddi', 'molhiv'])
    ap.add_argument('--seed', type=int, default=None, help='default: the first Table IV seed')
    ap.add_argument('--unit', type=int, default=0, help='k-th correctly predicted item of the Table IV draw')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--gnnexp-epochs', type=int, default=120)
    ap.add_argument('--gnnexp-seed', type=int, default=42)
    ap.add_argument('--pg-train', type=int, default=100)
    ap.add_argument('--pg-epochs', type=int, default=30)
    ap.add_argument('--smoke', action='store_true', help='GNNExplainer 5 epochs, PGExplainer 3 nodes x 1 epoch; output smoke/')
    a = ap.parse_args()
    if a.smoke:
        a.gnnexp_epochs = 5
    torch.set_num_threads(2)
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == 'cpu' else 'cpu')
    print('fig7_scores %s  device %s  smoke %s' % (a.dataset, dev, a.smoke), flush=True)
    t0 = time.time()
    {'flickr': run_node, 'arxiv': run_node, 'collab': run_link, 'ddi': run_link, 'molhiv': run_molhiv}[a.dataset](a, dev, t0)
if __name__ == '__main__':
    main()
