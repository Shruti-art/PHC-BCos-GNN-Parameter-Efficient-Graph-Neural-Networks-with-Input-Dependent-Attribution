# Table S6, ogbn-arxiv and Flickr: explanation time on GPU, size and Fid of every node explainer.

import argparse
import copy
import ctypes
import gc
import os
import resource
import sys
import time
import numpy as np
import torch
H = os.environ['PHC_ROOT']
sys.path.insert(0, H)
import step51_node_fid as S
import step68_ogbn_arxiv as A
import step88_flickr as A2
import frozen_full as FZ
import edge_explainers as EX
SP = S.SPARSITY
VPRE = {'Baseline': 'Baseline-', 'PHC': 'PHC-', 'BCOS': 'BCOS-', 'PHC-BCOS': 'PHC-BCOS-'}
DSI = {'arxiv': (A, os.path.join(H, 'data', 'ogb'), 'ogbn_arxiv'), 'flickr': (A2, os.path.join(H, 'data', 'Flickr'), 'flickr')}
EQ = os.path.join(H, 'experiments', 'cost_large_eq', 'B')

def _status(k):
    for l in open('/proc/self/status'):
        if l.startswith(k + ':'):
            return int(l.split()[1])
    return 0

def mem_reset():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass
    try:
        with open('/proc/self/clear_refs', 'w') as fh:
            fh.write('5')
    except Exception:
        pass
    return _status('VmRSS')

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DSI))
    ap.add_argument('--variant', required=True, choices=list(VPRE))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--slow', type=int, default=30)
    ap.add_argument('--pg-train', type=int, default=100)
    ap.add_argument('--pg-epochs', type=int, default=30)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'cost_large_eq_gpu', 'C'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.utils import k_hop_subgraph
    from torch_geometric.nn import MessagePassing
    from torch_geometric.explain.algorithm import PGExplainer
    from torch_geometric.explain.config import ExplainerConfig, ModelConfig
    (M, root, folder) = DSI[a.dataset]
    dsname = M.DS if a.dataset == 'arxiv' else 'Flickr'
    out = os.path.join(a.out, a.dataset)
    os.makedirs(out, exist_ok=True)
    variant = VPRE[a.variant] + 'GCN'
    dev = torch.device(a.device)
    sync = (lambda : torch.cuda.synchronize(dev)) if dev.type == 'cuda' else lambda : None
    mod = S.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', 'gcn.py'), 'ceq_' + a.dataset)
    (data, ncls) = M.load_data(root, dev)
    N = data.num_nodes
    ei_all = data.edge_index
    if a.variant in ('Baseline', 'BCOS'):
        fin = pd.read_csv(os.path.join(H, 'experiments', folder, 'final_all.csv'))
        rr = fin[(fin.backbone == 'GCN') & (fin.variant == variant) & (fin.seed == a.seed)].iloc[0]
        (n_, B_, hid) = (int(rr.n), float(rr.B), M.CFG['hid'])
        ck = os.path.join(H, 'experiments', folder, 'GCN', 'checkpoints', rr.checkpoint)
        acc_ref = None
    else:
        tr = pd.read_csv(os.path.join(EQ, a.dataset, 'train_%s_%s_s%d.csv' % (a.dataset, variant, a.seed))).iloc[0]
        (n_, B_, hid) = (int(tr.n), float(tr.B), int(tr.hidden))
        ck = os.path.join(EQ, a.dataset, 'checkpoints', tr.checkpoint)
        acc_ref = float(tr.test_acc)
    st = torch.load(ck, map_location='cpu', weights_only=False)
    model = mod.build_model(variant, data.num_features, hid, ncls, n_, B_, M.CFG['dropout'], dsname)
    model.load_state_dict(st['model_state_dict'], strict=True)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        logits = model(data.x, ei_all)
    acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
    acc_ref = float(st.get('test_acc', acc_ref))
    gate = abs(acc - acc_ref) < 0.0001
    probs = torch.softmax(logits, 1)
    flow = S.flow_of(mod, model)
    P = S.Patch(mod)
    bcos_cls = mod.BCosTransform
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    pick = np.sort(np.random.default_rng(a.seed).choice(tidx, size=100, replace=False))[:a.nodes]
    nslow = min(a.slow, len(pick))
    rrng = np.random.default_rng(a.seed + 7)
    gparams = sum((p.numel() for p in model.parameters()))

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
                (out_, h) = self.net(x, edge_index, return_embed=True)
            else:
                P.w = m.sigmoid() if self.mp1._apply_sigmoid else m
                with P:
                    (out_, h) = self.net(x, edge_index, return_embed=True)
            self.mp2(self.mp1(h))
            return out_
    bridge = Bridge().to(dev).eval()
    t0 = time.time()
    pg = PGExplainer(epochs=a.pg_epochs, lr=0.003).to(dev)
    pg.connect(ExplainerConfig(explanation_type='phenomenon', edge_mask_type='object'), ModelConfig(mode='multiclass_classification', task_level='node', return_type='raw'))
    trn = torch.nonzero(data.train_mask).view(-1).cpu().numpy()
    tnodes = np.random.default_rng(a.seed + 11).choice(trn, size=a.pg_train, replace=False)
    subs = []
    for v in tnodes.tolist():
        (Gei, _x, Gv, subset, _eid) = subgraph_of(v)
        with torch.no_grad():
            tgt = model(data.x[subset], Gei).argmax(1)
        subs.append((Gei, subset, Gv, tgt))
    for ep in range(pg.epochs):
        for (Gei, subset, Gv, tgt) in subs:
            pg.train(ep, bridge, data.x[subset], Gei, target=tgt, index=Gv)
    sync()
    pg_train_s = time.time() - t0
    pg_params = sum((p.numel() for p in pg.parameters()))

    def ours(G_x, G_ei, G_v, c, cand, GE, _seed, net=None):
        net = net or model
        Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
        P.w = torch.ones(GE, dtype=G_x.dtype, device=dev)
        with P, Fz, torch.no_grad():
            net(G_x, G_ei)
        Fz.mode = 'replay'
        w = torch.ones(GE, dtype=G_x.dtype, requires_grad=True, device=dev)
        P.w = w
        with P, Fz:
            o = net(G_x, G_ei)[G_v, c]
        (g,) = torch.autograd.grad(o, w)
        return g[cand].cpu().numpy().astype(np.float64)

    def flog_of(G_x, G_ei, G_v, c):

        def f(wv):
            P.w = wv
            with P:
                return model(G_x, G_ei)[G_v, c]
        return f

    def flogp_of(G_x, G_ei, G_v, c):

        def f(wv):
            P.w = wv
            with P:
                return torch.log_softmax(model(G_x, G_ei)[G_v], 0)[c]
        return f

    def make(name):

        def run(G_x, G_ei, G_v, c, cand, GE, sd):
            if name == 'ours':
                return ours(G_x, G_ei, G_v, c, cand, GE, sd)
            if name == 'pgexp':
                with torch.no_grad():
                    tgt = model(G_x, G_ei).argmax(1)
                ex = pg(bridge, G_x, G_ei, target=tgt, index=G_v)
                return ex.edge_mask.detach()[cand].cpu().numpy().astype(np.float64)
            return np.asarray(EX.run(name, flog_of(G_x, G_ei, G_v, c), flogp_of(G_x, G_ei, G_v, c), GE, cand, dev, seed=sd), np.float64)
        return run
    EXPL = {e: make(e) for e in ('ours', 'saliency', 'ig', 'gnnexp', 'pgexp')}
    SLOW = ('ig', 'gnnexp', 'pgexp')

    def completeness(G_x, G_ei, G_v, c, net):
        Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
        P.w = torch.ones(G_ei.size(1), dtype=G_x.dtype, device=dev)
        with P, Fz, torch.no_grad():
            f1 = float(net(G_x, G_ei)[G_v, c])
        Fz.mode = 'replay'
        x = G_x.clone().requires_grad_(True)
        with P, Fz:
            (g,) = torch.autograd.grad(net(x, G_ei)[G_v, c], x)
        with P, Fz, torch.no_grad():
            b = float(net(torch.zeros_like(G_x), G_ei)[G_v, c])
        return abs(float((G_x * g).sum()) + b - f1) / max(abs(f1), 1e-12)
    (items, compl, compl32, model64, full_nodes) = ([], [], [], None, 0)
    prep = []
    for (k, v) in enumerate(pick.tolist()):
        c = int(logits[v].argmax())
        (G_ei, G_x, G_v, gmap, eid) = subgraph_of(v)
        with torch.no_grad():
            ls = model(G_x, G_ei)[G_v]
        if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
            full_nodes += 1
            (G_ei, G_x, G_v, eid) = (ei_all, data.x, int(v), torch.arange(ei_all.size(1), device=dev))
        (recv_nodes, _e, _m, _em) = k_hop_subgraph(G_v, 1, G_ei, num_nodes=G_x.size(0), flow=flow)
        recv = G_ei[1] if flow == 'source_to_target' else G_ei[0]
        inset = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
        inset[recv_nodes] = True
        cand = torch.nonzero(inset[recv]).view(-1)
        if cand.numel() < 1:
            continue
        prep.append((k, v, c, float(probs[v, c]), G_ei, G_x, G_v, eid, cand))
        if len([1 for q in prep]) <= 3:
            compl32.append(completeness(G_x, G_ei, G_v, c, model))
            if model64 is None:
                model64 = copy.deepcopy(model).double()
            compl.append(completeness(G_x.double(), G_ei, G_v, c, model64))
    load0 = os.getloadavg()[0]
    (timing, scores) = ({}, {})
    for (e, fn) in EXPL.items():
        its = prep[:nslow] if e in SLOW else prep
        (k, v, c, p0, G_ei, G_x, G_v, eid, cand) = its[0]
        fn(G_x, G_ei, G_v, c, cand, G_ei.size(1), a.seed * 100003 + int(v))
        (msl, loads) = ([], [])
        rss0 = mem_reset()
        peak = 0.0
        gpeak = 0.0
        if dev.type == 'cuda':
            sync()
            torch.cuda.reset_peak_memory_stats(dev)
            g0 = torch.cuda.memory_allocated(dev)
        for (j, (k, v, c, p0, G_ei, G_x, G_v, eid, cand)) in enumerate(its):
            sync()
            t1 = time.perf_counter()
            sc = fn(G_x, G_ei, G_v, c, cand, G_ei.size(1), a.seed * 100003 + int(v))
            sync()
            msl.append(1000.0 * (time.perf_counter() - t1))
            loads.append(os.getloadavg()[0])
            scores[e, k] = sc
            if j == 9:
                peak = max(_status('VmHWM') - rss0, 0) / 1024.0
                gpeak = (torch.cuda.max_memory_allocated(dev) - g0) / 2 ** 20 if dev.type == 'cuda' else float('nan')
        if len(its) < 10:
            peak = max(_status('VmHWM') - rss0, 0) / 1024.0
            gpeak = (torch.cuda.max_memory_allocated(dev) - g0) / 2 ** 20 if dev.type == 'cuda' else float('nan')
        timing[e] = dict(explain_ms_mean=float(np.mean(msl)), n_timed=len(msl), peak_mib=peak, gpu_peak_mib=gpeak, load_mean=float(np.mean(loads)), load_max=float(np.max(loads)), train_s=pg_train_s if e == 'pgexp' else 0.0, explain_ms_amortised=float(np.mean(msl)) + (1000.0 * pg_train_s / len(prep) if e == 'pgexp' else 0.0), size_kib=(gparams + (pg_params if e == 'pgexp' else 0)) * 4 / 1024.0)
    for (k, v, c, p0, G_ei, G_x, G_v, eid, cand) in prep:
        GE = G_ei.size(1)
        (gid, _) = MT.edge_pair_groups(ei_all[:, eid[cand]].cpu().numpy())

        def prob_at(e_):
            with torch.no_grad():
                return float(torch.softmax(model(G_x, e_), 1)[G_v, c])

        def ecurve(sc):
            (plus, minus) = ([], [])
            for s in SP:
                m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
                kp = torch.ones(GE, dtype=torch.bool, device=dev)
                kp[cand[m]] = False
                km = torch.ones(GE, dtype=torch.bool, device=dev)
                km[cand[~m]] = False
                plus.append(p0 - prob_at(G_ei[:, kp]))
                minus.append(p0 - prob_at(G_ei[:, km]))
            ag = {'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus}
            return (MT.fid_auc(ag, 'fid_plus', lo=0.2), MT.fid_auc(ag, 'fid_minus', lo=0.2))
        rnd = rrng.permutation(cand.numel()).astype(float)
        for e in list(EXPL) + ['random']:
            sc = rnd if e == 'random' else scores.get((e, k))
            if sc is None:
                continue
            (fp, fm) = ecurve(sc)
            items.append(dict(node=int(v), pos=k, sub=k < nslow, explainer=e, fid_plus=fp, fid_minus=fm, cand_edges=int(cand.numel())))
    I = pd.DataFrame(items)
    base = '%s_%s_s%d%s' % (a.dataset, variant, a.seed, '_' + a.tag if a.tag else '')
    I.to_csv(os.path.join(out, 'items_' + base + '.csv'), index=False)
    rows = []
    for e in list(EXPL) + ['random']:
        for (scope, q) in (('all100', I[I.explainer == e]), ('sub30', I[(I.explainer == e) & I['sub']])):
            if not len(q) or (scope == 'all100' and e in SLOW):
                continue
            r = dict(dataset=dsname, variant=variant, n=n_, B=B_, hidden=hid, seed=a.seed, explainer=e, scope=scope, items=len(q), fid_plus=q.fid_plus.mean(), fid_minus=q.fid_minus.mean(), test_acc=acc, test_acc_ref=acc_ref, gate_ok=gate, params=gparams, compl_frozen_max=max(compl), compl_frozen_f32_max=max(compl32), nodes_fullgraph=full_nodes, pg_params=pg_params, threads=a.threads, load_start=load0, device=str(dev), checkpoint=os.path.basename(ck))
            r.update(timing.get(e, {}))
            r['total_s'] = r.get('explain_ms_amortised', np.nan) * len(prep) / 1000.0
            rows.append(r)
    R = pd.DataFrame(rows)
    R['check_ok'] = bool(gate and max(compl) < 1e-05)
    R['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    R['sec'] = time.time() - t0
    R.to_csv(os.path.join(out, 'cost_' + base + '.csv'), index=False)
    print('  %s  acc %.4f (ref %.4f %s)  compl64 %.1e  nodes %d (slow %d)  PG train %.0f s  peak RSS %.2f GB  %.0f s  %s' % (base, acc, acc_ref, 'ok' if gate else 'MISMATCH', max(compl), len(prep), nslow, pg_train_s, R.peak_rss_gb.iloc[0], R.sec.iloc[0], 'check ok' if R.check_ok.iloc[0] else 'check FAILED'), flush=True)
    for (e, t) in timing.items():
        print('    %-9s %8.1f ms/node (n %d)  peak %.1f MiB' % (e, t['explain_ms_amortised'], t['n_timed'], t['peak_mib']), flush=True)
if __name__ == '__main__':
    main()
