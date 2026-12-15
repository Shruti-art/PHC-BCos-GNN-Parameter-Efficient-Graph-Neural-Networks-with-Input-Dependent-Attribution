# ogbl-collab edge fidelity of the exact split, Saliency, IG and GNNExplainer on positive test links.

import argparse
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

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--pairs', type=int, default=200)
    ap.add_argument('--gnn-pairs', type=int, default=50)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'ogbl_collab_fid'))
    a = ap.parse_args()
    torch.set_num_threads(2)
    import pandas as pd
    import phc_eval.metrics as MT
    import edge_explainers as EX
    import step51_node_fid as S51
    import step52_link_fid as S52
    import step69_ogbl_collab as S87
    from ogb.linkproppred import Evaluator
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), torch.cuda.current_device())
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    fin = pd.read_csv(os.path.join(H, 'experiments', 'ogbl_collab', 'final_all.csv'))
    rr = fin[(fin.backbone == a.backbone) & (fin.variant == a.variant) & (fin.seed == a.seed)].iloc[0]
    mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', S87.SCRIPT[a.backbone]), 'colfid_' + a.backbone)
    D = S87.load_data(os.path.join(H, 'data', 'ogb'), dev)
    nrm = lambda x: None if x != x or x == -1 else x
    mod.set_seed(a.seed)
    (model, _cfg) = S87.build(mod, a.backbone, a.variant, nrm(rr.n), nrm(rr.B), D['x'].size(1))
    st = torch.load(os.path.join(H, 'experiments', 'ogbl_collab', a.backbone, 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
    model.load_state_dict(st['model_state_dict'])
    model = model.to(dev).eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    ev = Evaluator(name=S87.DS)
    tm = S87.metrics(model, D, 'test', ev)
    gate = abs(tm['hits50'] - float(rr.test_hits50)) < 0.0001
    ei = D['msg']
    E = ei.size(1)
    pos = D['test'][0]
    pick = np.random.default_rng(a.seed).choice(pos.size(1), size=min(a.pairs, pos.size(1)), replace=False)
    P = S52.Patch(mod)
    XE = ('ours', 'saliency', 'ig', 'gnnexp')
    rec = {e: [] for e in XE + ('rand',)}
    tms = {e: [] for e in XE}
    (ident, rrng) = (0.0, np.random.default_rng(a.seed + 7))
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
        for e in XE:
            if e == 'gnnexp' and j >= a.gnn_pairs:
                continue
            t1 = time.perf_counter()
            sc = np.asarray(EX.run(e, lambda wv: logit(ei, wv), lambda wv: F.logsigmoid(logit(ei, wv)), E, cand, dev, seed=a.seed * 100003 + int(idx)), np.float64)
            tms[e].append(1000.0 * (time.perf_counter() - t1))
            rec[e].append((j, curve(sc)))
        rec['rand'].append((j, curve(rrng.permutation(cand.numel()).astype(float))))
    row = dict(dataset=S87.DS, backbone=a.backbone, variant=a.variant, n=rr.n, B=rr.B, seed=a.seed, params=sum((p_.numel() for p_ in model.parameters())), test_hits50_stored=float(rr.test_hits50), test_hits50_recomputed=tm['hits50'], test_auc=tm['auc'], gate_ok=gate, identity_err=ident, pairs=len(pick), gnn_pairs=min(a.gnn_pairs, len(pick)), cand_median=None, device=str(dev), gpu_peak_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan'))
    for e in XE + ('rand',):
        for (suf, keep) in (('', lambda j: True), ('_sub', lambda j: j < a.gnn_pairs)):
            cs = [c for (j, c) in rec[e] if keep(j)]
            if not cs:
                continue
            ag = MT.aggregate_curves(cs)
            nm = 'edge' if e == 'ours' else 'edge_rand' if e == 'rand' else e
            row['fid_plus_%s%s' % (nm, suf)] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
            row['fid_minus_%s%s' % (nm, suf)] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
        if e in tms and tms[e]:
            row['ms_' + e] = float(np.mean(tms[e]))
    row['check_ok'] = bool(gate and ident < 0.0001)
    row['sec'] = time.time() - t0
    path = os.path.join(a.out, 'collab_fid_%s_%s_s%d.csv' % (a.backbone, a.variant, a.seed))
    pd.DataFrame([row]).to_csv(path, index=False)
    print('  %s %s seed %d  Hits@50 %.4f (stored %.4f %s)  ident %.1e  edge Fid+ %.4f Fid- %.4f (rand %.4f) | sal %.4f IG %.4f GNNExp(sub) %.4f  peak %.0f MB  %.0f s  %s' % (a.backbone, a.variant, a.seed, tm['hits50'], rr.test_hits50, 'ok' if gate else 'MISMATCH', ident, row['fid_plus_edge'], row['fid_minus_edge'], row['fid_plus_edge_rand'], row.get('fid_plus_saliency', np.nan), row.get('fid_plus_ig', np.nan), row.get('fid_plus_gnnexp_sub', np.nan), row['gpu_peak_mb'], row['sec'], 'check ok' if row['check_ok'] else 'check FAILED'), flush=True)
if __name__ == '__main__':
    main()
