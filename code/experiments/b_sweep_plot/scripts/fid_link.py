# B sweep: edge Fid of one link-prediction point (exact split).

import argparse
import copy
import os
import hashlib as _hl
CODE_MD5 = _hl.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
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
    ap.add_argument('--dataset', required=True, choices=['ddi', 'collab'])
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--pairs', type=int, default=50)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--ckpt', default='', help='b_sweep_plot: checkpoint path (instead of the final_all.csv row)')
    ap.add_argument('--n', type=float, default=float('nan'))
    ap.add_argument('--B', type=float, default=float('nan'))
    ap.add_argument('--stored', type=float, default=float('nan'), help='stored test metric of --ckpt')
    a = ap.parse_args()
    torch.set_num_threads(2)
    import pandas as pd
    import phc_eval.metrics as MT
    import step51_node_fid as S51
    import step52_link_fid as S52
    import frozen_full as FZ
    from ogb.linkproppred import Evaluator
    if a.dataset == 'ddi':
        import step87_ogbl_ddi as SD
        (root, met) = ('ogbl_ddi', 'hits20')
    else:
        import step69_ogbl_collab as SD
        (root, met) = ('ogbl_collab', 'hits50')
    out = a.out or os.path.join(H, 'experiments', 'frozen_variants', a.dataset)
    os.makedirs(out, exist_ok=True)
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), torch.cuda.current_device())
    t0 = time.time()
    fin = pd.read_csv(os.path.join(H, 'experiments', root, 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == a.variant) & (fin.seed == a.seed)].iloc[0] if not a.ckpt else pd.Series({'n': a.n, 'B': a.B, 'checkpoint': os.path.basename(a.ckpt), 'test_' + met: a.stored})
    mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', SD.SCRIPT[a.backbone]), 'frz%s_%s' % (a.dataset, a.backbone))
    D = SD.load_data(os.path.join(H, 'data', 'ogb'), dev)
    nrm = lambda x: None if x != x or x == -1 else x
    mod.set_seed(a.seed)
    if a.dataset == 'ddi':
        (model, _cfg) = SD.build(mod, a.backbone, a.variant, nrm(rr.n), nrm(rr.B), D['x'].size(1), N=D['N'])
    else:
        (model, _cfg) = SD.build(mod, a.backbone, a.variant, nrm(rr.n), nrm(rr.B), D['x'].size(1))
    st = torch.load(a.ckpt or os.path.join(H, 'experiments', root, a.backbone, 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
    model.load_state_dict(st['model_state_dict'])
    model = model.to(dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    tm = SD.metrics(model, D, 'test', Evaluator(name=SD.DS))
    gate = abs(tm[met] - float(rr['test_' + met])) < 0.0001
    ei = D['msg']
    E = ei.size(1)
    pos = D['test'][0]
    pick = np.random.default_rng(a.seed).choice(pos.size(1), size=min(50, pos.size(1)), replace=False)[:a.pairs]
    P = S52.Patch(mod)
    bcos_cls = mod.BCosTransform
    ddi_emb = hasattr(model, 'inner') and hasattr(model, 'emb')

    def encdec(net, x, edge_index, pair):
        if hasattr(net, 'inner') and hasattr(net, 'emb'):
            return net.inner.decode(net.inner.encode(x, edge_index), pair)[0]
        return net.decode(net.encode(x, edge_index), pair)[0]
    X0 = model.emb.weight.detach() if ddi_emb else D['x']
    rec = {'ours': [], 'rand': []}
    (ident, compl32, compl, ms) = (0.0, [], [], [])
    rrng = np.random.default_rng(a.seed + 7)

    def frozen_compl(net, x, pair, devc):
        eic = ei.to(devc)
        Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
        P.w = torch.ones(E, device=devc, dtype=x.dtype)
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
        f0 = float(f0t.detach())
        return abs(f0 + 0.5 * float((gx * x).sum() + (g0 * x).sum()) - f1) / max(abs(f1), 1e-12)
    (model64, n64) = (None, 0)
    item_ids = []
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
        t1 = time.perf_counter()
        Fz = FZ.FreezeFull(model, bcos_cls, mod, P)
        P.w = torch.ones(E, device=dev)
        with P, Fz, torch.no_grad():
            model.decode(model.encode(D['x'], ei), pair)
        Fz.mode = 'replay'
        w = torch.ones(E, device=dev, requires_grad=True)
        P.w = w
        with P, Fz:
            fz = model.decode(model.encode(D['x'], ei), pair)[0]
        (g,) = torch.autograd.grad(fz, w)
        ident = max(ident, abs(float(fz.detach()) - float(l0)))
        sc = g[cand].detach().cpu().numpy().astype(np.float64)
        ms.append(1000.0 * (time.perf_counter() - t1))
        rec['ours'].append(curve(sc))
        rec['rand'].append(curve(rrng.permutation(cand.numel()).astype(float)))
        item_ids.append((int(idx), u, v, ms[-1]))
        if j < 3:
            c32 = frozen_compl(model, X0, pair, dev)
            compl32.append(c32)
            if c32 < 1e-05:
                compl.append(c32)
            else:
                if model64 is None:
                    model64 = copy.deepcopy(model).cpu().double()
                compl.append(frozen_compl(model64, X0.cpu().double(), pair.cpu(), torch.device('cpu')))
                n64 += 1
    row = dict(dataset=SD.DS, backbone=a.backbone, variant=a.variant, n=rr.n, B=rr.B, seed=a.seed, params=sum((p_.numel() for p_ in model.parameters())), gate_ok=gate, identity_err=ident, pairs=len(pick), read_out='frozen', device=str(dev), compl_frozen_max=float(max(compl)), compl_frozen_f32_max=float(max(compl32)), compl_f64_rechecks=n64, ms_ours=float(np.mean(ms)), gpu_peak_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan'))
    (row['test_%s_stored' % met], row['test_%s_recomputed' % met], row['test_auc']) = (float(rr['test_' + met]), tm[met], tm['auc'])
    for (e, nm) in (('ours', 'edge'), ('rand', 'edge_rand')):
        ag = MT.aggregate_curves(rec[e])
        row['fid_plus_' + nm] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
        row['fid_minus_' + nm] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
    row['compl_ok'] = bool(row['compl_frozen_max'] < 1e-05)
    row['check_ok'] = bool(gate and ident < 0.0001 and row['compl_ok'])
    row['sec'] = time.time() - t0
    row['code_md5'] = CODE_MD5
    row['checkpoint'] = a.ckpt or rr.checkpoint
    path = os.path.join(out, 'frozen_%s_%s_%s_B%s_s%d%s.csv' % (a.dataset, a.backbone, a.variant, str(float(rr.B)).replace('.', 'p'), a.seed, '_smoke' if a.pairs != 50 else ''))
    pd.DataFrame([row]).to_csv(path, index=False)
    it = []
    for (q_, (ix_, u_, v_, ms_)) in enumerate(item_ids):
        x_ = dict(dataset=SD.DS, backbone=a.backbone, variant=a.variant, B=float(rr.B), seed=a.seed, test_pos=ix_, u=u_, v=v_, ms_ours=ms_)
        for (e_, k_) in (('ours', 'edge'), ('rand', 'edge_rand')):
            ag_ = MT.aggregate_curves([rec[e_][q_]])
            (x_['fid_plus_' + k_], x_['fid_minus_' + k_]) = (MT.fid_auc(ag_, 'fid_plus', lo=0.2), MT.fid_auc(ag_, 'fid_minus', lo=0.2))
            x_.update({'%s_plus_s%.1f' % (k_, s_): w_ for (s_, w_) in zip(SP, rec[e_][q_]['fid_plus'])})
            x_.update({'%s_minus_s%.1f' % (k_, s_): w_ for (s_, w_) in zip(SP, rec[e_][q_]['fid_minus'])})
        it.append(x_)
    pd.DataFrame(it).to_csv(path.replace('.csv', '_items.csv'), index=False)
    print('  %s %s %s seed %d  %s %.4f (stored %.4f %s)  ident %.1e  compl %.1e (f32 %.1e)  edge Fid+ %.4f Fid- %.4f (rand %.4f)  pairs %d  peak %.0f MB  %.0f s  %s' % (a.dataset, a.backbone, a.variant, a.seed, met, tm[met], float(rr['test_' + met]), 'ok' if gate else 'MISMATCH', ident, row['compl_frozen_max'], row['compl_frozen_f32_max'], row['fid_plus_edge'], row['fid_minus_edge'], row['fid_plus_edge_rand'], len(pick), row['gpu_peak_mb'], row['sec'], 'check ok' if row['check_ok'] else 'check FAILED'), flush=True)
if __name__ == '__main__':
    main()
