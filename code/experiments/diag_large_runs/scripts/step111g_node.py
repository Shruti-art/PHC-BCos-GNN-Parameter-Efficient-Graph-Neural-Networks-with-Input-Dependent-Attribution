# Flickr, ogbn-arxiv (GPU): explainer subsets (Table S8), all-edge reliance (Table III) and random ranking (Table S7).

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
import step51_node_fid as S
import step68_ogbn_arxiv as A
import step88_flickr as A2
import frozen_full as FZ
import edge_explainers as EX
SP = S.SPARSITY
VPRE = {'Baseline': 'Baseline-', 'PHC': 'PHC-', 'BCOS': 'BCOS-', 'PHC-BCOS': 'PHC-BCOS-'}
DS = {'flickr': dict(name='Flickr', data=os.path.join(H, 'data', 'Flickr'), ckpt=os.path.join(H, 'experiments', 'flickr')), 'arxiv': dict(name=A.DS, data=os.path.join(H, 'data', 'ogb'), ckpt=os.path.join(H, 'experiments', 'ogbn_arxiv'))}

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['subset', 'ceiling', 'bab'])
    ap.add_argument('--dataset', required=True, choices=list(DS))
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True, choices=list(VPRE))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--nodes', type=int, default=100)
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
    from torch_geometric.utils import k_hop_subgraph
    cfg = DS[a.dataset]
    os.makedirs(a.out, exist_ok=True)
    variant = VPRE[a.variant] + A.VNAME[a.backbone]
    fin = pd.read_csv(os.path.join(cfg['ckpt'], 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == variant) & (fin.seed == a.seed)]
    rr = rr.iloc[0] if len(rr) else None
    (n_, B_) = (a.n, a.B) if a.mode == 'bab' else (float(rr.n), float(rr.B))
    ckname = a.checkpoint if a.mode == 'bab' else rr.checkpoint
    mod = S.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', A.SCRIPT[a.backbone]), 's111_%s_%s' % (a.dataset, a.backbone))
    dev = torch.device(a.device)
    if dev.type == 'cuda':
        if a.mem_gb:
            torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory), torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(dev)
    (data, ncls) = (A2 if a.dataset == 'flickr' else A).load_data(cfg['data'], dev)
    (N, E) = (data.num_nodes, data.edge_index.size(1))
    ei_all = data.edge_index
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    t0 = time.time()
    seed = a.seed
    st = torch.load(os.path.join(cfg['ckpt'], a.backbone, 'checkpoints', ckname), map_location='cpu', weights_only=False)
    model = mod.build_model(variant, data.num_features, A.CFG['hid'], ncls, int(n_), float(B_), A.CFG['dropout'], cfg['name'])
    model.load_state_dict(st['model_state_dict'], strict=True)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        logits = model(data.x, ei_all)
    acc = float((logits.argmax(1)[data.test_mask] == data.y[data.test_mask]).float().mean())
    stored = a.stored if a.mode == 'bab' else float(st.get('test_acc', rr.test_acc))
    probs = torch.softmax(logits, 1)
    flow = S.flow_of(mod, model)
    P = S.Patch(mod)
    bcos_cls = mod.BCosTransform
    pick = np.sort(np.random.default_rng(seed).choice(tidx, size=100, replace=False))
    if a.mode == 'subset':
        pick = pick[:a.nodes]
    elif a.nodes != 100:
        pick = pick[:a.nodes]
    rrng = np.random.default_rng(seed + 7)
    names = {'subset': ('ours', 'rand'), 'ceiling': (), 'bab': ('ours', 'rand', 'saliency')}[a.mode]
    cur = {e: [] for e in names}
    (items, compl, compl32, ident, chk_e, full_nodes) = ([], [], [], 0.0, 0.0, 0)

    def frozen_grad(G_x, G_ei, G_v, c, wrt, net):
        GE = G_ei.size(1)
        Fz = FZ.FreezeFull(net, bcos_cls, mod, P)
        P.w = torch.ones(GE, dtype=G_x.dtype, device=dev)
        with P, Fz, torch.no_grad():
            f1 = net(G_x, G_ei)[G_v, c]
        Fz.mode = 'replay'
        if wrt == 'w':
            w = torch.ones(GE, dtype=G_x.dtype, requires_grad=True, device=dev)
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
        P.w = torch.ones(G_ei.size(1), dtype=G_x.dtype, device=dev)
        with P, Fz, torch.no_grad():
            b = float(net(torch.zeros_like(G_x), G_ei)[G_v, c])
        return abs(float((G_x * gx).sum()) + b - f1x) / max(abs(f1x), 1e-12)
    model64 = None
    tl0 = time.time()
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
        it = dict(node=int(v), cls=c, p0=p0, cand_edges=int(cand.numel()), sub_nodes=int(G_x.size(0)))
        if k < 3:
            compl32.append(completeness(G_x, G_ei, G_v, c, model))
            if model64 is None:
                model64 = copy.deepcopy(model).double()
            compl.append(completeness(G_x.double(), G_ei, G_v, c, model64))
        if a.mode == 'ceiling':
            keep = torch.ones(GE, dtype=torch.bool, device=dev)
            keep[cand] = False
            pe = prob_at(G_x, G_ei[:, keep])
            it.update(p_empty=pe, ceiling=p0 - pe)
            items.append(it)
            continue
        (gw, f1, fw, _) = frozen_grad(G_x, G_ei, G_v, c, 'w', model)
        ident = max(ident, abs(f1 - ref_c), abs(fw - ref_c))
        out_mask = torch.ones(GE, dtype=torch.bool, device=dev)
        out_mask[cand] = False
        chk_e = max(chk_e, float(gw[out_mask].abs().max()) if out_mask.any() else 0.0)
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
            return {'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [u - q for (u, q) in zip(plus, minus)]}
        scores = {'ours': gw[cand].cpu().numpy().astype(np.float64), 'rand': rrng.permutation(cand.numel()).astype(float)}
        if 'saliency' in names:

            def flog(wv):
                P.w = wv
                with P:
                    return model(G_x, G_ei)[G_v, c]
            scores['saliency'] = np.asarray(EX.run('saliency', flog, None, GE, cand, dev), np.float64)
        for e in names:
            cv = ecurve(scores[e])
            cur[e].append(cv)
            it['fid_plus_' + e] = MT.fid_auc(MT.aggregate_curves([cv]), 'fid_plus', lo=0.2)
            it['fid_minus_' + e] = MT.fid_auc(MT.aggregate_curves([cv]), 'fid_minus', lo=0.2)
        items.append(it)
    I = pd.DataFrame(items)
    r = dict(run=a.mode, dataset=cfg['name'], backbone=a.backbone, variant=variant, n=n_, B=B_, seed=seed, checkpoint=ckname, test_acc=acc, test_acc_stored=stored, acc_match=abs(acc - stored) < 0.0001, nodes=len(items), nodes_fullgraph=full_nodes, identity_err=ident, check_edge_grad_outside=chk_e, read_out='frozen', device=str(dev), compl_frozen_max=float(max(compl)) if compl else float('nan'), compl_frozen_f32_max=float(max(compl32)) if compl32 else float('nan'))
    for e in names:
        nm = {'ours': 'edge', 'rand': 'edge_rand', 'saliency': 'saliency'}[e]
        ag = MT.aggregate_curves(cur[e])
        r['fid_plus_' + nm] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
        r['fid_minus_' + nm] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
    if a.mode == 'ceiling':
        r.update(ceiling_mean=float(I.ceiling.mean()), ceiling_median=float(I.ceiling.median()), frac_ceiling_lt_0p05=float((I.ceiling < 0.05).mean()), p0_mean=float(I.p0.mean()))
    r['compl_ok'] = bool(r['compl_frozen_max'] < 1e-05)
    r['check_ok'] = bool(r['acc_match'] and ident < 0.001 and (chk_e < 1e-06) and r['compl_ok'])
    r['gpu_peak_mb'] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    r['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    r['sec'] = time.time() - t0
    (r['sec_setup'], r['sec_items']) = (tl0 - t0, time.time() - tl0)
    base = '%s_%s_%s_%s_s%d%s%s' % (a.mode, a.dataset, a.backbone, a.variant, seed, '_n%g_B%g' % (n_, B_) if a.mode == 'bab' else '', '_' + a.tag if a.tag else '')
    pd.DataFrame([r]).to_csv(os.path.join(a.out, base + '.csv'), index=False)
    I.to_csv(os.path.join(a.out, 'items_' + base + '.csv'), index=False)
    print('  %s  acc %.4f (stored %.4f %s)  compl64 %.1e  %s  nodes %d  peak %.2f GB  %.0f s  %s' % (base, acc, stored, 'ok' if r['acc_match'] else 'MISMATCH', r['compl_frozen_max'], 'Fid+ %.4f Fid- %.4f rand %.4f' % (r['fid_plus_edge'], r['fid_minus_edge'], r['fid_plus_edge_rand']) if 'ours' in names else 'ceiling %.4f (<0.05: %.2f)' % (r['ceiling_mean'], r['frac_ceiling_lt_0p05']), len(items), r['peak_rss_gb'], r['sec'], 'check ok' if r['check_ok'] else 'check FAILED'), flush=True)
if __name__ == '__main__':
    main()
