# Flickr edge and feature fidelity on GPU (base of the large node fidelity scripts).

from __future__ import print_function
import argparse
import csv
import os
import sys
import time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step51_node_fid as S
import step68_ogbn_arxiv as A
import step88_flickr as A2
import edge_explainers as EX
DSN = 'Flickr'
H = os.environ['PHC_ROOT']
SP = S.SPARSITY
VPRE = {'Baseline': 'Baseline-', 'PHC': 'PHC-', 'BCOS': 'BCOS-', 'PHC-BCOS': 'PHC-BCOS-'}

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--variant', required=True, choices=list(VPRE))
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'node'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data', 'Flickr'))
    ap.add_argument('--ckpt-root', default=os.path.join(H, 'experiments', 'flickr'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'flickr_fid'))
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--seeds', default='all', help='e.g. 7,11 or all')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='', help='suffix of the CSV name, so jobs split by seeds do not write the same file')
    ap.add_argument('--device', default='cuda', help='cuda / cpu (step84 = step71 + device)')
    ap.add_argument('--mem-gb', type=float, default=0, help='per-process GPU memory cap (GB)')
    ap.add_argument('--check-dump', default='', help='smoke: re-explain the first 3 nodes of this finished CPU dump and report max |diff| (no files written)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.utils import k_hop_subgraph
    variant = VPRE[a.variant] + A.VNAME[a.backbone]
    fin = pd.read_csv(os.path.join(a.ckpt_root, 'final_all.csv'))
    fin = fin[(fin.backbone == a.backbone) & (fin.variant == variant)]
    if a.seeds != 'all':
        fin = fin[fin.seed.isin([int(s) for s in a.seeds.split(',')])]
    if a.smoke:
        fin = fin.sort_values('seed').head(1)
    if not len(fin):
        raise SystemExit('no checkpoints listed for %s %s' % (a.backbone, variant))
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, 'arxiv_fid_%s_%s%s%s.csv' % (a.backbone, a.variant, '_' + a.tag if a.tag else '', '_smoke' if a.smoke else ''))
    rows = []
    if os.path.isfile(base) and (not a.smoke):
        rows = pd.read_csv(base).to_dict('records')
    done = {int(r['seed']) for r in rows}
    mod = S.load_defs(os.path.join(a.code_dir, A.SCRIPT[a.backbone]), 'afid_' + a.backbone)
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / tot), dev.index if dev.index is not None else torch.cuda.current_device())
    chk = None
    if a.check_dump:
        chk = torch.load(a.check_dump, weights_only=False)
        fin = fin[fin.seed == int(chk['meta']['seed'])]
        a.smoke = True
    (data, ncls) = A2.load_data(a.data_root, dev)
    (N, E) = (data.num_nodes, data.edge_index.size(1))
    ei_all = data.edge_index
    ei_und = ei_all
    tidx = torch.nonzero(data.test_mask).view(-1).cpu().numpy()
    print('step71 ogbn-arxiv Fid  %s %s  %d checkpoints  (%d nodes, %d edges)' % (a.backbone, variant, len(fin), N, E))
    for (_, rr) in fin.sort_values('seed').iterrows():
        seed = int(rr.seed)
        if seed in done:
            continue
        ck = os.path.join(a.ckpt_root, a.backbone, 'checkpoints', rr.checkpoint)
        if not os.path.isfile(ck):
            print('  seed %d: checkpoint missing %s' % (seed, ck))
            continue
        t0 = time.time()
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model = mod.build_model(variant, data.num_features, A.CFG['hid'], ncls, int(rr.n), float(rr.B), A.CFG['dropout'], DSN)
        model.load_state_dict(st['model_state_dict'], strict=True)
        model = model.to(dev)
        model.eval()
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
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(tidx, size=3 if a.smoke else a.nodes, replace=False))
        if chk is not None:
            pick = np.asarray([d['node'] for d in chk['nodes'][:3]])
            np.random.default_rng(seed).choice(tidx, size=a.nodes, replace=False)
        rrng = np.random.default_rng(seed + 7)
        XE = ('saliency', 'ig', 'gnnexp')
        cur = {k: [] for k in ('edge', 'edge_rand', 'feat', 'feat_rand') + tuple(('edge_' + e for e in XE))}
        ms_x = {e: [] for e in XE}
        (ms_e, ms_f, ident, chk_e, chk_fp, chk_fg) = ([], [], 0.0, 0.0, 0.0, 0.0)
        (full_nodes, sub_n, dnodes, own) = (0, [], [], [])
        for v in pick.tolist():
            c = int(logits[v].argmax())
            p0 = float(probs[v, c])
            (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, ei_und, num_nodes=N)
            nin = torch.zeros(N, dtype=torch.bool, device=dev)
            nin[subset] = True
            eid = torch.nonzero(nin[ei_all[0]] & nin[ei_all[1]]).view(-1)
            relab = torch.full((N,), -1, dtype=torch.long, device=dev)
            relab[subset] = torch.arange(subset.numel(), device=dev)
            (G_ei, G_x, G_v, gmap) = (relab[ei_all[:, eid]], data.x[subset], int(relab[v]), subset)
            with torch.no_grad():
                ls = model(G_x, G_ei)[G_v]
            ref_c = float(ls[c])
            if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
                full_nodes += 1
                (G_ei, G_x, G_v, gmap) = (ei_all, data.x, int(v), torch.arange(N, device=dev))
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
            w = torch.ones(GE, requires_grad=True, device=dev)
            P.w = w
            with P:
                lw = model(G_x, G_ei)[G_v, c]
            (gw,) = torch.autograd.grad(lw, w)
            ms_e.append(1000.0 * (time.perf_counter() - t1))
            ident = max(ident, abs(float(lw.detach()) - ref_c))
            out_mask = torch.ones(GE, dtype=torch.bool, device=dev)
            out_mask[cand] = False
            chk_e = max(chk_e, float(gw[out_mask].abs().max()) if out_mask.any() else 0.0)
            esc = gw[cand].cpu().numpy().astype(np.float64)
            (gid, _) = MT.edge_pair_groups(ei_all[:, eid[cand]].cpu().numpy())

            def flog(wv):
                P.w = wv
                with P:
                    return model(G_x, G_ei)[G_v, c]

            def flogp(wv):
                P.w = wv
                with P:
                    return torch.log_softmax(model(G_x, G_ei)[G_v], 0)[c]
            xsc = {}
            for e_ in XE:
                t2 = time.perf_counter()
                xsc[e_] = np.asarray(EX.run(e_, flog, flogp, GE, cand, dev, seed=seed * 100003 + int(v)), np.float64)
                ms_x[e_].append(1000.0 * (time.perf_counter() - t2))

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
            cmask = (G_x != 0) & rmask.unsqueeze(1)
            ci = torch.nonzero(cmask)
            t1 = time.perf_counter()
            x = G_x.clone().requires_grad_(True)
            out = model(x, G_ei)[G_v, c]
            (g,) = torch.autograd.grad(out, x)
            att = x.detach() * g
            fsc = att[ci[:, 0], ci[:, 1]].cpu().numpy().astype(np.float64)
            ms_f.append(1000.0 * (time.perf_counter() - t1))
            tot = float(np.abs(fsc).sum())
            own.append(float(np.abs(fsc[(ci[:, 0] == G_v).cpu().numpy()]).sum() / tot) if tot > 0 else float('nan'))
            xa = G_x.clone()
            xa[ci[:, 0], ci[:, 1]] = 0
            chk_fp = max(chk_fp, abs(prob_at(xa, G_ei) - prob_at(torch.zeros_like(G_x), G_ei)))
            go = g.clone()
            go[ci[:, 0], ci[:, 1]] = 0
            go[G_x == 0] = 0
            chk_fg = max(chk_fg, float((go * G_x).abs().max()))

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
            res = {'edge': ecurve(esc), 'edge_rand': ecurve(rrng.permutation(len(esc)).astype(float)), 'feat': fcurve(fsc), 'feat_rand': fcurve(rrng.permutation(len(fsc)).astype(float))}
            for e_ in XE:
                res['edge_' + e_] = ecurve(xsc[e_])
            for (k_, (pl, mi)) in res.items():
                cur[k_].append({'sparsity': list(SP), 'fid_plus': pl, 'fid_minus': mi, 'fid_delta': [u - q for (u, q) in zip(pl, mi)]})
            node_contrib = np.zeros(G_x.size(0))
            np.add.at(node_contrib, ci[:, 0].cpu().numpy(), fsc)
            nz = np.nonzero(node_contrib)[0]
            dnodes.append(dict(node=int(v), cls=c, p0=p0, cand_eid=eid[cand].cpu().numpy().astype(np.int64), edge_score=esc.astype(np.float32), feat_node=gmap.cpu()[nz].numpy().astype(np.int64), feat_node_contrib=node_contrib[nz].astype(np.float32), own_share=own[-1], sub_nodes=int(G_x.size(0)), curves={k_: (np.asarray(q[0], np.float32), np.asarray(q[1], np.float32)) for (k_, q) in res.items()}))
        if not cur['edge']:
            print('  seed %d: no node explained' % seed)
            continue
        r = dict(dataset=DSN, backbone=a.backbone, variant=variant, n=int(rr.n), B=float(rr.B), seed=seed, params=int(rr.params), test_acc=acc, test_acc_ckpt=acc_ck, acc_match=abs(acc - acc_ck) < 0.0001, nodes=len(cur['edge']), nodes_fullgraph=full_nodes, sub_nodes_median=float(np.median(sub_n)), identity_err=ident, check_edge_grad_outside=chk_e, check_feat_prob_err=chk_fp, check_feat_grad_outside=chk_fg, own_share=float(np.nanmean(own)), ms_edge=float(np.mean(ms_e)), ms_feat=float(np.mean(ms_f)), **{'ms_' + e_: float(np.mean(ms_x[e_])) for e_ in XE}, device=str(dev), gpu_peak_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan'), sec_per_node=None)
        for k_ in cur:
            ag = MT.aggregate_curves(cur[k_])
            r['fid_plus_' + k_] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
            r['fid_minus_' + k_] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
        r['check_ok'] = bool(r['acc_match'] and ident < 0.001 and (chk_e < 1e-06) and (chk_fp < 1e-05) and (chk_fg < 1e-06))
        r['sec'] = time.time() - t0
        r['sec_per_node'] = r['sec'] / max(r['nodes'], 1)
        if chk is not None:
            dmax = 0.0
            for (dg, dc) in zip(dnodes, chk['nodes'][:3]):
                assert dg['node'] == dc['node']
                dmax = max(dmax, float(np.abs(dg['edge_score'] - dc['edge_score']).max()))
                for k_ in dg['curves']:
                    for j in (0, 1):
                        dmax = max(dmax, float(np.abs(np.asarray(dg['curves'][k_][j]) - np.asarray(dc['curves'][k_][j])).max()))
            print('  CHECK vs CPU dump %s: nodes %s  max |diff| (edge scores + all Fid curves) = %.3e  -> %s  | GPU peak %.0f MB  %.1f s/node' % (a.check_dump, [d['node'] for d in dnodes], dmax, 'OK (< 1e-4)' if dmax < 0.0001 else 'DIFFERENT', r['gpu_peak_mb'], r['sec_per_node']))
        if not a.smoke:
            dd = os.path.join(a.out, 'per_seed', a.backbone, a.variant)
            os.makedirs(dd, exist_ok=True)
            torch.save(dict(meta=dict(r, sparsity=list(SP), flow=flow, checkpoint=ck), nodes=dnodes), os.path.join(dd, 'seed%d.pt' % seed))
            rows.append(r)
            keys = []
            for q in rows:
                keys += [k for k in q if k not in keys]
            with open(base, 'w') as fh:
                wr = csv.DictWriter(fh, fieldnames=keys, restval='')
                wr.writeheader()
                for q in rows:
                    wr.writerow(q)
        print('  seed %-5d acc %.4f (ckpt %.4f %s)  edge Fid+ %.4f Fid- %.4f (rand %.4f)  feat Fid+ %.4f Fid- %.4f (rand %.4f)  nodes %d  sub %.0f  check %s  %.0fs' % (seed, acc, acc_ck, 'ok' if r['acc_match'] else 'MISMATCH', r['fid_plus_edge'], r['fid_minus_edge'], r['fid_plus_edge_rand'], r['fid_plus_feat'], r['fid_minus_feat'], r['fid_plus_feat_rand'], r['nodes'], r['sub_nodes_median'], 'ok' if r['check_ok'] else 'FAILED (ident %.1e edge %.1e feat %.1e/%.1e)' % (ident, chk_e, chk_fp, chk_fg), r['sec']))
    print('written', base)
    return 0
if __name__ == '__main__':
    sys.exit(main())
