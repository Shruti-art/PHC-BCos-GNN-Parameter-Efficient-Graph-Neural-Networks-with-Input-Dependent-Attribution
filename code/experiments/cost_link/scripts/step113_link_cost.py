# Table S6, ogbl-collab and ogbl-ddi: explanation time on GPU, size and Fid of the exact split, Saliency, IG and
# GNNExplainer.

import argparse
import copy
import os
import resource
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
H = os.environ['PHC_ROOT']
sys.path.insert(0, H)
SP = (0.0, 0.2, 0.4, 0.6, 0.8)
RUNS = [('Baseline', 'GCN', ['saliency', 'ig', 'gnnexp']), ('B-cos', 'BCOS-GCN', ['ours']), ('PHC-BCos', 'PHC-BCOS-GCN', ['ours'])]

def fidc(p, m):
    return 2 * p * (1 - m) / (p + 1 - m)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['ddi', 'collab'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--pairs', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    import step51_node_fid as S51
    import step52_link_fid as S52
    import frozen_full as FZ
    import edge_explainers as EX
    from ogb.linkproppred import Evaluator
    if a.dataset == 'ddi':
        import step87_ogbl_ddi as SD
        (root, met) = ('ogbl_ddi', 'hits20')
    else:
        import step69_ogbl_collab as SD
        (root, met) = ('ogbl_collab', 'hits50')
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    sync = (lambda : torch.cuda.synchronize(dev)) if dev.type == 'cuda' else lambda : None
    t_all = time.time()
    fin = pd.read_csv(os.path.join(H, 'experiments', root, 'final_all.csv'))
    D = SD.load_data(os.path.join(H, 'data', 'ogb'), dev)
    ei = D['msg']
    E = ei.size(1)
    pos = D['test'][0]
    pick = np.random.default_rng(a.seed).choice(pos.size(1), size=min(50, pos.size(1)), replace=False)[:a.pairs]
    (rows, items) = ([], [])
    nrm = lambda x: None if x is None or x != x or x == -1 else x
    for (label, variant, expls) in RUNS:
        t0 = time.time()
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        rr = fin[(fin.backbone == 'GCN') & (fin.variant == variant) & (fin.seed == a.seed)].iloc[0]
        (n_, B_) = (nrm(rr.n), nrm(rr.B))
        stored = float(rr['test_' + met])
        mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', SD.SCRIPT['GCN']), 's113%s_%s_%s' % (a.dataset, variant.replace('-', '_'), a.seed))
        mod.set_seed(a.seed)
        if a.dataset == 'ddi':
            (model, _cfg) = SD.build(mod, 'GCN', variant, n_, B_, D['x'].size(1), N=D['N'])
        else:
            (model, _cfg) = SD.build(mod, 'GCN', variant, n_, B_, D['x'].size(1))
        ckp = os.path.join(H, 'experiments', root, 'GCN', 'checkpoints', rr.checkpoint)
        st = torch.load(ckp, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model_state_dict'])
        model = model.to(dev).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        tm = SD.metrics(model, D, 'test', Evaluator(name=SD.DS))
        gate = abs(tm[met] - stored) < 0.0001
        params = sum((p.numel() for p in model.parameters()))
        size_kib = sum((p.numel() * p.element_size() for p in model.parameters())) / 1024.0
        ddi_emb = hasattr(model, 'inner') and hasattr(model, 'emb')
        emb_params = model.emb.weight.numel() if ddi_emb else 0
        P = S52.Patch(mod)
        bcos_cls = mod.BCosTransform
        X0 = model.emb.weight.detach() if ddi_emb else D['x']

        def encdec(net, x, edge_index, pair):
            if hasattr(net, 'inner') and hasattr(net, 'emb'):
                return net.inner.decode(net.inner.encode(x, edge_index), pair)[0]
            return net.decode(net.encode(x, edge_index), pair)[0]

        def frozen_compl(net, x, pair):
            (eic, pair) = (ei.to(x.device), pair.to(x.device))
            Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
            P.w = torch.ones(E, dtype=x.dtype, device=x.device)
            with P, Fz, torch.no_grad():
                f1 = float(encdec(net, x, eic, pair))
            Fz.mode = 'replay'
            xr = x.clone().requires_grad_(True)
            with P, Fz:
                (gx,) = torch.autograd.grad(encdec(net, xr, eic, pair), xr)
            x0 = torch.zeros_like(x).requires_grad_(True)
            with P, Fz:
                f0t = encdec(net, x0, eic, pair)
                (g0,) = torch.autograd.grad(f0t, x0)
            return abs(float(f0t.detach()) + 0.5 * float((gx * x).sum() + (g0 * x).sum()) - f1) / max(abs(f1), 1e-12)

        def make_pair(idx):
            (u, v) = (int(pos[0, idx]), int(pos[1, idx]))
            pair = torch.tensor([[u], [v]], device=dev)

            def logit(edge_index, wt=None):
                if wt is None:
                    z = model.encode(D['x'], edge_index)
                else:
                    P.w = wt
                    with P:
                        z = model.encode(D['x'], edge_index)
                return model.decode(z, pair)[0]
            recv = torch.zeros(D['N'], dtype=torch.bool, device=dev)
            recv[[u, v]] = True
            recv[ei[0][recv[ei[1]]]] = True
            cand = torch.nonzero(recv[ei[1]]).view(-1)
            return (u, v, pair, logit, cand)

        def explain(e, pair, logit, cand, j):
            if e == 'ours':
                Fz = FZ.FreezeFull(model, bcos_cls, mod, P)
                P.w = torch.ones(E, device=dev)
                with P, Fz, torch.no_grad():
                    model.decode(model.encode(D['x'], ei), pair)
                Fz.mode = 'replay'
                w = torch.ones(E, requires_grad=True, device=dev)
                P.w = w
                with P, Fz:
                    fz = model.decode(model.encode(D['x'], ei), pair)[0]
                (g,) = torch.autograd.grad(fz, w)
                return (g[cand].detach().cpu().numpy().astype(np.float64), float(fz.detach()))
            if e in ('saliency', 'ig'):
                return (np.asarray(EX.run(e, lambda wv: logit(ei, wv), None, E, cand, dev), np.float64), None)
            if e == 'gnnexp':
                return (np.asarray(EX.run('gnnexp', None, lambda wv: F.logsigmoid(logit(ei, wv)), E, cand, dev, seed=int(a.seed) * 100003 + int(j)), np.float64), None)
            raise ValueError(e)
        (u0, v0, pair0, logit0, cand0) = make_pair(int(pick[0]))
        for e in expls:
            explain(e, pair0, logit0, cand0, 0)
        sync()
        rec = {e: [] for e in expls}
        ms = {e: [] for e in expls}
        (compl, ident) = ([], 0.0)
        model64 = None
        for (j, idx) in enumerate(pick.tolist()):
            (u, v, pair, logit, cand) = make_pair(idx)
            with torch.no_grad():
                l0 = logit(ei)
                ident = max(ident, abs(float(logit(ei, torch.ones(E, device=dev)) - l0)))
            p0 = float(torch.sigmoid(l0))
            (gid, _) = MT.edge_pair_groups(ei[:, cand].cpu().numpy())
            if 'ours' in expls and j < 3:
                c = frozen_compl(model, X0, pair)
                if c >= 1e-05:
                    if model64 is None:
                        model64 = copy.deepcopy(model).cpu().double()
                    c = frozen_compl(model64, X0.cpu().double(), pair)
                compl.append(c)
            for e in expls:
                sync()
                ti = time.perf_counter()
                (sc, fz) = explain(e, pair, logit, cand, j)
                sync()
                dt = 1000.0 * (time.perf_counter() - ti)
                ms[e].append(dt)
                if fz is not None:
                    ident = max(ident, abs(fz - float(l0)))
                (plus, minus) = ([], [])
                for s in SP:
                    msk = torch.as_tensor(MT.topk_mask(sc, s, groups=gid), device=dev)
                    kp = torch.ones(E, dtype=torch.bool, device=dev)
                    kp[cand[msk]] = False
                    km = torch.ones(E, dtype=torch.bool, device=dev)
                    km[cand[~msk]] = False
                    with torch.no_grad():
                        plus.append(p0 - float(torch.sigmoid(logit(ei[:, kp]))))
                        minus.append(p0 - float(torch.sigmoid(logit(ei[:, km]))))
                cv = {'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x - y for (x, y) in zip(plus, minus)]}
                rec[e].append(cv)
                ag1 = MT.aggregate_curves([cv])
                items.append(dict(dataset=SD.DS, seed=a.seed, model=label, variant=variant, explainer=e, pair_idx=int(idx), u=u, v=v, p0=p0, cand_edges=int(cand.numel()), ms=dt, fid_plus=MT.fid_auc(ag1, 'fid_plus', lo=0.2), fid_minus=MT.fid_auc(ag1, 'fid_minus', lo=0.2)))
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
        for e in expls:
            ag = MT.aggregate_curves(rec[e])
            (fp, fm) = (MT.fid_auc(ag, 'fid_plus', lo=0.2), MT.fid_auc(ag, 'fid_minus', lo=0.2))
            t_ms = float(np.mean(ms[e]))
            size_mib = size_kib / 1024.0
            f = fidc(fp, fm)
            rows.append(dict(dataset=SD.DS, seed=a.seed, model=label, variant=variant, explainer=e, n=n_ if n_ is not None else -1, B=B_ if B_ is not None else -1, checkpoint=rr.checkpoint, pairs=len(pick), params=params, params_encoder=params - emb_params, size_kib=size_kib, **{'test_%s_stored' % met: stored, 'test_%s_recomputed' % met: tm[met]}, gate_ok=gate, identity_err=ident, compl_frozen_max=float(max(compl)) if compl else float('nan'), fid_plus=fp, fid_minus=fm, fid=f, ms_mean=t_ms, ms_median=float(np.median(ms[e])), n_timed=len(ms[e]), total_s=t_ms * len(pick) / 1000.0, fid_per_size=f / size_mib, fid_per_t_size=f / (t_ms / 1000.0 * size_mib), gpu_peak_mb=peak, device=str(dev), threads=a.threads, check_ok=bool(gate and ident < 0.0001 and (not compl or max(compl) < 1e-05)), sec_model=time.time() - t0))
        print('  %s s%d %-8s %s %.4f (stored %.4f %s) ident %.1e compl %s | %s | peak %.0f MB | %.0f s' % (a.dataset, a.seed, label, met, tm[met], stored, 'ok' if gate else 'MISMATCH', ident, '%.1e' % max(compl) if compl else '-', '  '.join(('%s Fid %.3f %.1f ms' % (e, fidc(*[MT.fid_auc(MT.aggregate_curves(rec[e]), k, lo=0.2) for k in ('fid_plus', 'fid_minus')]), np.mean(ms[e])) for e in expls)), peak, time.time() - t0), flush=True)
        del model, model64
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    R = pd.DataFrame(rows)
    R['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    R['sec_job'] = time.time() - t_all
    R.to_csv(os.path.join(a.out, 'cost_%s_s%d.csv' % (a.dataset, a.seed)), index=False)
    pd.DataFrame(items).to_csv(os.path.join(a.out, 'items_%s_s%d.csv' % (a.dataset, a.seed)), index=False)
    print('DONE %s s%d  all checks %s  %.0f s' % (a.dataset, a.seed, 'ok' if R.check_ok.all() else 'FAILED', time.time() - t_all), flush=True)
if __name__ == '__main__':
    main()
