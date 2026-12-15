# B sweep: edge Fid of one node-classification point (exact split).

import argparse
import os
import hashlib as _hl
CODE_MD5 = _hl.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
import sys
import time
import numpy as np
import torch
HERE = os.environ['PHC_ROOT']
sys.path.insert(0, HERE)
import step51_node_fid as S
import step68_ogbn_arxiv as A
import step88_flickr as A2
import frozen_full as FZ
H = HERE
SP = S.SPARSITY
VPRE = {'Baseline': 'Baseline-', 'PHC': 'PHC-', 'BCOS': 'BCOS-', 'PHC-BCOS': 'PHC-BCOS-'}
DS = {'flickr': dict(name='Flickr', data=os.path.join(H, 'data', 'Flickr'), ckpt=os.path.join(H, 'experiments', 'flickr')), 'arxiv': dict(name=A.DS, data=os.path.join(H, 'data', 'ogb'), ckpt=os.path.join(H, 'experiments', 'ogbn_arxiv'))}

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DS))
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True, choices=list(VPRE))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--out', default='')
    ap.add_argument('--ckpt', default='', help='b_sweep_plot: checkpoint path (instead of the final_all.csv row)')
    ap.add_argument('--n', type=float, default=float('nan'))
    ap.add_argument('--B', type=float, default=float('nan'))
    ap.add_argument('--stored', type=float, default=float('nan'), help='stored test metric of --ckpt')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.utils import k_hop_subgraph
    cfg = DS[a.dataset]
    out = a.out or os.path.join(H, 'experiments', 'frozen_variants', a.dataset)
    os.makedirs(out, exist_ok=True)
    variant = VPRE[a.variant] + A.VNAME[a.backbone]
    fin = pd.read_csv(os.path.join(cfg['ckpt'], 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == variant) & (fin.seed == a.seed)].iloc[0] if not a.ckpt else pd.Series(dict(n=a.n, B=a.B, checkpoint=os.path.basename(a.ckpt), test_acc=a.stored, params=-1))
    mod = S.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', A.SCRIPT[a.backbone]), 'frz_%s_%s' % (a.dataset, a.backbone))
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), torch.cuda.current_device())
    (data, ncls) = (A2 if a.dataset == 'flickr' else A).load_data(cfg['data'], dev)
    (N, E) = (data.num_nodes, data.edge_index.size(1))
    ei_all = data.edge_index
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    t0 = time.time()
    seed = a.seed
    ck = a.ckpt or os.path.join(cfg['ckpt'], a.backbone, 'checkpoints', rr.checkpoint)
    st = torch.load(ck, map_location='cpu', weights_only=False)
    model = mod.build_model(variant, data.num_features, A.CFG['hid'], ncls, int(rr.n), float(rr.B), A.CFG['dropout'], cfg['name'])
    model.load_state_dict(st['model_state_dict'], strict=True)
    model = model.to(dev).eval()
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        logits = model(data.x, ei_all)
    acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
    acc_ck = float(st.get('test_acc', rr.test_acc))
    probs = torch.softmax(logits, 1)
    flow = S.flow_of(mod, model)
    P = S.Patch(mod)
    bcos_cls = mod.BCosTransform
    pick = np.sort(np.random.default_rng(seed).choice(tidx, size=a.nodes, replace=False))
    if a.nodes != 100:
        pick = np.sort(np.random.default_rng(seed).choice(tidx, size=100, replace=False))[:a.nodes]
    rrng = np.random.default_rng(seed + 7)
    cur = {k: [] for k in ('edge', 'edge_rand', 'feat', 'feat_rand')}
    compl32 = []
    (ident, chk_e, compl, compl_nob, ms_e, ms_f, full_nodes, sub_n) = (0.0, 0.0, [], [], [], [], 0, [])

    def frozen_grad(G_x, G_ei, G_v, c, wrt, net=None):
        net = net or model
        GE = G_ei.size(1)
        Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
        P.w = torch.ones(GE, device=dev, dtype=G_x.dtype)
        with P, Fz, torch.no_grad():
            f1 = net(G_x, G_ei)[G_v, c]
        Fz.mode = 'replay'
        if wrt == 'w':
            w = torch.ones(GE, device=dev, dtype=G_x.dtype, requires_grad=True)
            P.w = w
            with P, Fz:
                f = net(G_x, G_ei)[G_v, c]
            (g,) = torch.autograd.grad(f, w)
        else:
            x = G_x.clone().requires_grad_(True)
            with P, Fz:
                f = net(x, G_ei)[G_v, c]
            (g,) = torch.autograd.grad(f, x)
        return (g, float(f1), float(f.detach()), Fz)

    def completeness(G_x, G_ei, G_v, c, net):
        (gx, f1x, _fx, Fz) = frozen_grad(G_x, G_ei, G_v, c, 'x', net)
        P.w = torch.ones(G_ei.size(1), device=dev, dtype=G_x.dtype)
        with P, Fz, torch.no_grad():
            b = float(net(torch.zeros_like(G_x), G_ei)[G_v, c])
        Sx = float((G_x * gx).sum())
        return (abs(Sx + b - f1x) / max(abs(f1x), 1e-12), abs(Sx - f1x) / max(abs(f1x), 1e-12))
    import copy
    model64 = None
    item_ids = []
    for (k, v) in enumerate(pick.tolist()):
        c = int(logits[v].argmax())
        p0 = float(probs[v, c])
        (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, ei_all, num_nodes=N)
        nin = torch.zeros(N, dtype=torch.bool, device=dev)
        nin[subset] = True
        eid = torch.nonzero(nin[ei_all[0]] & nin[ei_all[1]]).view(-1)
        relab = torch.full((N,), -1, dtype=torch.long, device=dev)
        relab[subset] = torch.arange(subset.numel(), device=dev)
        (G_ei, G_x, G_v) = (relab[ei_all[:, eid]], data.x[subset], int(relab[v]))
        with torch.no_grad():
            ls = model(G_x, G_ei)[G_v]
        ref_c = float(ls[c])
        if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
            full_nodes += 1
            (G_ei, G_x, G_v) = (ei_all, data.x, int(v))
            eid = torch.arange(E, device=dev)
            ref_c = float(logits[v, c])
        sub_n.append(int(G_x.size(0)))
        GE = G_ei.size(1)

        def prob_at(x_, e_):
            with torch.no_grad():
                return float(torch.softmax(model(x_, e_), 1)[G_v, c])
        (recv_nodes, _e, _m, _em) = k_hop_subgraph(G_v, 1, G_ei, num_nodes=G_x.size(0), flow=flow)
        recv = G_ei[1] if flow == 'source_to_target' else G_ei[0]
        inset = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
        inset[recv_nodes] = True
        cand = torch.nonzero(inset[recv]).view(-1)
        if cand.numel() < 1:
            continue
        t1 = time.perf_counter()
        (gw, f1, fw, _) = frozen_grad(G_x, G_ei, G_v, c, 'w')
        ms_e.append(1000.0 * (time.perf_counter() - t1))
        ident = max(ident, abs(f1 - ref_c), abs(fw - ref_c))
        out_mask = torch.ones(GE, dtype=torch.bool, device=dev)
        out_mask[cand] = False
        chk_e = max(chk_e, float(gw[out_mask].abs().max()) if out_mask.any() else 0.0)
        esc = gw[cand].cpu().numpy().astype(np.float64)
        (gid, _) = MT.edge_pair_groups(ei_all[:, eid[cand]].cpu().numpy())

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
        (rn, _e, _m, _em) = k_hop_subgraph(G_v, 2, G_ei, num_nodes=G_x.size(0), flow=flow)
        rmask = torch.zeros(G_x.size(0), dtype=torch.bool, device=dev)
        rmask[rn] = True
        ci = torch.nonzero((G_x != 0) & rmask.unsqueeze(1))
        t1 = time.perf_counter()
        (gx, f1x, _fx, Fz) = frozen_grad(G_x, G_ei, G_v, c, 'x')
        att = G_x * gx
        fsc = att[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64)
        ms_f.append(1000.0 * (time.perf_counter() - t1))
        if k < 3:
            (c32, _) = completeness(G_x, G_ei, G_v, c, model)
            if model64 is None:
                model64 = copy.deepcopy(model).double()
            (c64, c64n) = completeness(G_x.double(), G_ei, G_v, c, model64)
            compl.append(c64)
            compl_nob.append(c64n)
            compl32.append(c32)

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
        item_ids.append(int(v))
        res = {'edge': ecurve(esc), 'edge_rand': ecurve(rrng.permutation(len(esc)).astype(float)), 'feat': fcurve(fsc), 'feat_rand': fcurve(rrng.permutation(len(fsc)).astype(float))}
        for (k_, (pl, mi)) in res.items():
            cur[k_].append({'sparsity': list(SP), 'fid_plus': pl, 'fid_minus': mi, 'fid_delta': [u - q for (u, q) in zip(pl, mi)]})
    r = dict(dataset=cfg['name'], backbone=a.backbone, variant=variant, n=int(rr.n), B=float(rr.B), seed=seed, params=int(sum((p_.numel() for p_ in model.parameters()))), test_acc=acc, test_acc_ckpt=acc_ck, acc_match=abs(acc - acc_ck) < 0.0001, nodes=len(cur['edge']), nodes_fullgraph=full_nodes, sub_nodes_median=float(np.median(sub_n)), identity_err=ident, check_edge_grad_outside=chk_e, compl_frozen_max=float(max(compl)) if compl else float('nan'), compl_frozen_nob_max=float(max(compl_nob)) if compl_nob else float('nan'), compl_frozen_f32_max=float(max(compl32)) if compl32 else float('nan'), ms_edge=float(np.mean(ms_e)), ms_feat=float(np.mean(ms_f)), read_out='frozen', device=str(dev), gpu_peak_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan'))
    for k_ in cur:
        ag = MT.aggregate_curves(cur[k_])
        r['fid_plus_' + k_] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
        r['fid_minus_' + k_] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
    r['compl_ok'] = bool(r['compl_frozen_max'] < 1e-05)
    r['check_ok'] = bool(r['acc_match'] and ident < 0.001 and (chk_e < 1e-06) and r['compl_ok'])
    r['sec'] = time.time() - t0
    r['code_md5'] = CODE_MD5
    r['checkpoint'] = ck
    path = os.path.join(out, 'frozen_%s_%s_%s_B%s_s%d%s.csv' % (a.dataset, a.backbone, a.variant, str(float(rr.B)).replace('.', 'p'), seed, '_smoke' if a.nodes != 100 else ''))
    pd.DataFrame([r]).to_csv(path, index=False)
    it = []
    for (q_, v_) in enumerate(item_ids):
        x_ = dict(dataset=cfg['name'], backbone=a.backbone, variant=variant, B=float(rr.B), seed=seed, node=v_, ms_edge=ms_e[q_])
        for k_ in ('edge', 'edge_rand'):
            ag_ = MT.aggregate_curves([cur[k_][q_]])
            (x_['fid_plus_' + k_], x_['fid_minus_' + k_]) = (MT.fid_auc(ag_, 'fid_plus', lo=0.2), MT.fid_auc(ag_, 'fid_minus', lo=0.2))
            x_.update({'%s_plus_s%.1f' % (k_, s_): u_ for (s_, u_) in zip(SP, cur[k_][q_]['fid_plus'])})
            x_.update({'%s_minus_s%.1f' % (k_, s_): u_ for (s_, u_) in zip(SP, cur[k_][q_]['fid_minus'])})
        it.append(x_)
    pd.DataFrame(it).to_csv(path.replace('.csv', '_items.csv'), index=False)
    print('  %s %s %s seed %d  acc %.4f (ckpt %.4f %s)  edge Fid+ %.4f Fid- %.4f (rand %.4f)  feat Fid+ %.4f Fid- %.4f (rand %.4f)  compl64 %.1e (f32 %.1e)  ident %.1e  edge-out %.1e  nodes %d  peak %.0f MB  %.0f s  %s' % (a.dataset, a.backbone, a.variant, seed, acc, acc_ck, 'ok' if r['acc_match'] else 'MISMATCH', r['fid_plus_edge'], r['fid_minus_edge'], r['fid_plus_edge_rand'], r['fid_plus_feat'], r['fid_minus_feat'], r['fid_plus_feat_rand'], r['compl_frozen_max'], r['compl_frozen_f32_max'], ident, chk_e, r['nodes'], r['gpu_peak_mb'], r['sec'], 'check ok' if r['check_ok'] else 'check FAILED'), flush=True)
if __name__ == '__main__':
    main()
