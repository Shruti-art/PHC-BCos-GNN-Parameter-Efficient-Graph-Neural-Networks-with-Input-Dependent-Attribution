# Table S8, ogbl-collab and ogbl-ddi: IG on the same models and links as the exact split.

import argparse
import copy
import os
import resource
import sys
import time
import numpy as np
import torch
H = os.environ['PHC_ROOT']
sys.path.insert(0, H)
SP = (0.0, 0.2, 0.4, 0.6, 0.8)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['subset', 'ceiling', 'bab', 'ig'])
    ap.add_argument('--dataset', required=True, choices=['ddi', 'collab'])
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--pairs', type=int, default=50)
    ap.add_argument('--checkpoint', default='')
    ap.add_argument('--n', type=float, default=None)
    ap.add_argument('--B', type=float, default=None)
    ap.add_argument('--stored', type=float, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    a = ap.parse_args()
    torch.set_num_threads(2)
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
    if dev.type == 'cuda':
        if a.mem_gb:
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory), torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    fin = pd.read_csv(os.path.join(H, 'experiments', root, 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == a.variant) & (fin.seed == a.seed)].iloc[0]
    nrm = lambda x: None if x is None or x != x or x == -1 else x
    (n_, B_) = (nrm(a.n), nrm(a.B)) if a.mode == 'bab' else (nrm(rr.n), nrm(rr.B))
    ckname = a.checkpoint if a.mode == 'bab' else rr.checkpoint
    stored = a.stored if a.mode == 'bab' else float(rr['test_' + met])
    mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', SD.SCRIPT[a.backbone]), 's111%s_%s' % (a.dataset, a.backbone))
    D = SD.load_data(os.path.join(H, 'data', 'ogb'), dev)
    mod.set_seed(a.seed)
    if a.dataset == 'ddi':
        (model, _cfg) = SD.build(mod, a.backbone, a.variant, n_, B_, D['x'].size(1), N=D['N'])
    else:
        (model, _cfg) = SD.build(mod, a.backbone, a.variant, n_, B_, D['x'].size(1))
    ckp = os.path.join(H, 'experiments', root, a.backbone, 'checkpoints', ckname)
    st = torch.load(ckp, map_location='cpu', weights_only=False)
    model.load_state_dict(st['model_state_dict'])
    model = model.to(dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    tm = SD.metrics(model, D, 'test', Evaluator(name=SD.DS))
    gate = abs(tm[met] - float(stored)) < 0.0001
    ei = D['msg']
    E = ei.size(1)
    pos = D['test'][0]
    npair = a.pairs
    pick = np.random.default_rng(a.seed).choice(pos.size(1), size=min(50, pos.size(1)), replace=False)[:npair]
    P = S52.Patch(mod)
    bcos_cls = mod.BCosTransform
    ddi_emb = hasattr(model, 'inner') and hasattr(model, 'emb')

    def encdec(net, x, edge_index, pair):
        if hasattr(net, 'inner') and hasattr(net, 'emb'):
            return net.inner.decode(net.inner.encode(x, edge_index), pair)[0]
        return net.decode(net.encode(x, edge_index), pair)[0]
    X0 = model.emb.weight.detach() if ddi_emb else D['x']
    rrng = np.random.default_rng(a.seed + 7)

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
    (model64, n64, compl32, compl, ident) = (None, 0, [], [], 0.0)
    names = {'subset': ('ours', 'rand'), 'ceiling': (), 'bab': ('ours', 'rand', 'saliency'), 'ig': ('ours', 'ig')}[a.mode]
    rec = {e: [] for e in names}
    items = []
    tl0 = time.time()
    for (j, idx) in enumerate(pick.tolist()):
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
        with torch.no_grad():
            l0 = logit(ei)
            ident = max(ident, abs(float(logit(ei, torch.ones(E, device=dev)) - l0)))
        p0 = float(torch.sigmoid(l0))
        recv = torch.zeros(D['N'], dtype=torch.bool, device=dev)
        recv[[u, v]] = True
        recv[ei[0][recv[ei[1]]]] = True
        cand = torch.nonzero(recv[ei[1]]).view(-1)
        it = dict(pair_idx=int(idx), u=u, v=v, p0=p0, cand_edges=int(cand.numel()))
        if j < 3:
            c32 = frozen_compl(model, X0, pair)
            compl32.append(c32)
            if c32 < 1e-05:
                compl.append(c32)
            else:
                if model64 is None:
                    model64 = copy.deepcopy(model).cpu().double()
                compl.append(frozen_compl(model64, X0.cpu().double(), pair))
                n64 += 1
        if a.mode == 'ceiling':
            keep = torch.ones(E, dtype=torch.bool, device=dev)
            keep[cand] = False
            with torch.no_grad():
                pe = float(torch.sigmoid(logit(ei[:, keep])))
            it.update(p_empty=pe, ceiling=p0 - pe)
            items.append(it)
            continue
        (gid, _) = MT.edge_pair_groups(ei[:, cand].cpu().numpy())

        def curve(sc):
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
            return {'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x - y for (x, y) in zip(plus, minus)]}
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
        ident = max(ident, abs(float(fz.detach()) - float(l0)))
        scores = {'ours': g[cand].detach().cpu().numpy().astype(np.float64), 'rand': rrng.permutation(cand.numel()).astype(float)}
        if 'saliency' in names:
            scores['saliency'] = np.asarray(EX.run('saliency', lambda wv: logit(ei, wv), None, E, cand, dev), np.float64)
        if 'ig' in names:
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            ti = time.perf_counter()
            scores['ig'] = np.asarray(EX.run('ig', lambda wv: logit(ei, wv), None, E, cand, dev), np.float64)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            it['ig_ms'] = 1000.0 * (time.perf_counter() - ti)
        for e in names:
            cv = curve(scores[e])
            rec[e].append(cv)
            it['fid_plus_' + e] = MT.fid_auc(MT.aggregate_curves([cv]), 'fid_plus', lo=0.2)
            it['fid_minus_' + e] = MT.fid_auc(MT.aggregate_curves([cv]), 'fid_minus', lo=0.2)
        items.append(it)
    I = pd.DataFrame(items)
    row = dict(run=a.mode, dataset=SD.DS, backbone=a.backbone, variant=a.variant, n=n_ if n_ is not None else -1, B=B_ if B_ is not None else -1, seed=a.seed, checkpoint=ckname, pairs=len(pick), gate_ok=gate, identity_err=ident, read_out='frozen', device=str(dev), compl_frozen_max=float(max(compl)), compl_frozen_f32_max=float(max(compl32)), compl_f64_rechecks=n64)
    (row['test_%s_stored' % met], row['test_%s_recomputed' % met]) = (float(stored), tm[met])
    for e in names:
        nm = {'ours': 'edge', 'rand': 'edge_rand', 'saliency': 'saliency', 'ig': 'ig'}[e]
        ag = MT.aggregate_curves(rec[e])
        row['fid_plus_' + nm] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
        row['fid_minus_' + nm] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
    if a.mode == 'ceiling':
        row.update(ceiling_mean=float(I.ceiling.mean()), ceiling_median=float(I.ceiling.median()), frac_ceiling_lt_0p05=float((I.ceiling < 0.05).mean()), p0_mean=float(I.p0.mean()))
    row['compl_ok'] = bool(row['compl_frozen_max'] < 1e-05)
    row['check_ok'] = bool(gate and ident < 0.0001 and row['compl_ok'])
    row['gpu_peak_mb'] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    row['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    row['sec'] = time.time() - t0
    (row['sec_setup'], row['sec_items']) = (tl0 - t0, time.time() - tl0)
    base = '%s_%s_%s_%s_s%d%s%s' % (a.mode, a.dataset, a.backbone, a.variant, a.seed, '_n%g_B%g' % (row['n'], row['B']) if a.mode == 'bab' else '', '_' + a.tag if a.tag else '')
    pd.DataFrame([row]).to_csv(os.path.join(a.out, base + '.csv'), index=False)
    I.to_csv(os.path.join(a.out, 'items_' + base + '.csv'), index=False)
    print('  %s  %s %.4f (stored %.4f %s)  ident %.1e  compl %.1e  %s  pairs %d  peak %.2f GB  %.0f s  %s' % (base, met, tm[met], float(stored), 'ok' if gate else 'MISMATCH', ident, row['compl_frozen_max'], 'Fid+ %.4f Fid- %.4f rand %.4f' % (row['fid_plus_edge'], row['fid_minus_edge'], row.get('fid_plus_edge_rand', float('nan'))) if 'ours' in names else 'ceiling %.4f (<0.05: %.2f)' % (row['ceiling_mean'], row['frac_ceiling_lt_0p05']), len(pick), row['peak_rss_gb'], row['sec'], 'check ok' if row['check_ok'] else 'check FAILED'), flush=True)
if __name__ == '__main__':
    main()
