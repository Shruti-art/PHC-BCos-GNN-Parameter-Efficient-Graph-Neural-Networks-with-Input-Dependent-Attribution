# Node classification feature fidelity with the exact split.

from __future__ import print_function
import argparse
import csv
import os
import sys
import time
import numpy as np
import frozen36 as FRZ
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step51_node_fid as S
H = os.environ['PHC_ROOT']
SPARSITY = S.SPARSITY

def dump_path(a, ds, variant, seed, split):
    return os.path.join(a.dump, 'node', a.backbone, ds, variant, 'seed%d_split%d.pt' % (int(seed), int(split)))

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='Cornell,Texas')
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'node'))
    ap.add_argument('--orig', default=os.path.join(H, 'small_benchmarks', 'Node-classification'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'feature_fid'))
    ap.add_argument('--dump', default=os.path.join(H, 'experiments', 'per_seed_feature'))
    ap.add_argument('--configs', default=os.path.join(H, 'paper_node_configs.csv'))
    ap.add_argument('--nodes', type=int, default=100)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + a.tag if a.tag else '')))
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.datasets import Planetoid, WebKB
    from torch_geometric.utils import k_hop_subgraph
    os.makedirs(a.out, exist_ok=True)
    mod = S.load_defs(os.path.join(a.code_dir, S.SCRIPT[a.backbone]), 'feat_%s' % a.backbone)
    resdir = os.path.join(a.orig, S.RESDIR[a.backbone])
    best = pd.read_csv(a.configs)
    best = best[best.backbone == a.backbone]
    base = os.path.join(a.out, 'feature_fid_%s%s%s' % (a.backbone, '_smoke' if a.smoke else '', '_' + a.tag if a.tag else ''))
    print('step62 feature Fid  backbone %s' % a.backbone)
    (rows, done) = ([], set())

    def key(ds, variant, seed, split):
        return (ds, variant, int(seed), int(split))
    if os.path.isfile(base + '_partial.csv') and (not a.smoke):
        rows = pd.read_csv(base + '_partial.csv').to_dict('records')
        rows = [r for r in rows if os.path.isfile(dump_path(a, r['dataset'], r['variant'], r['seed'], r['split']))]
        done = {key(r['dataset'], r['variant'], r['seed'], r['split']) for r in rows}
        print('resuming: %d runs done' % len(done))

    def write(path):
        if not rows:
            return
        keys = []
        for rr in rows:
            keys += [k for k in rr if k not in keys]
        with open(path, 'w') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval='')
            w.writeheader()
            for r in rows:
                w.writerow(r)
    for ds in [d.strip() for d in a.datasets.split(',') if d.strip()]:
        dset = Planetoid(os.path.join(a.data_root, 'Planetoid'), ds) if ds in ('Cora', 'CiteSeer', 'PubMed') else WebKB(a.data_root, ds)
        data = dset[0]
        cfg = mod.DATASET_CONFIG[ds]
        runs = mod.evaluation_runs(data)
        if a.smoke:
            runs = runs[:1]
        ei_all = data.edge_index
        ei_und = torch.cat([ei_all, ei_all.flip(0)], 1)
        for variant in S.VARIANTS[a.backbone]:
            b = best[(best.dataset == ds) & (best.variant == variant)]
            if not len(b):
                print('  %s %s: not in configs' % (ds, variant))
                continue
            (n, B) = (int(b.n.iloc[0]), float(b.B.iloc[0]))
            print('\n  %s / %s  n=%d B=%s  (%d runs)' % (ds, variant, n, B, len(runs)))
            for (seed, split) in runs:
                if key(ds, variant, seed, split) in done:
                    continue
                ck = os.path.join(resdir, 'checkpoints', ds, '%s_%s_n%d_B%s_seed%d_split%d.pt' % (ds, variant, n, mod.safe_name(B), seed, split))
                if not os.path.isfile(ck):
                    print('    seed %d split %d: checkpoint missing' % (seed, split))
                    continue
                t0 = time.time()
                st = torch.load(ck, map_location='cpu')
                model = mod.build_model(variant, dset.num_node_features, cfg['hid'], dset.num_classes, n, B, cfg.get('dropout', cfg.get('drop')), ds)
                model.load_state_dict(st['model_state_dict'], strict=True)
                model.eval()
                FRZ.set(model, mod, (ds, variant, seed, split))
                for p in model.parameters():
                    p.requires_grad_(False)
                test_mask = mod.get_mask(data.test_mask, split)
                with torch.no_grad():
                    logits = model(data.x, ei_all)
                acc = float((logits.argmax(1)[test_mask] == data.y[test_mask]).float().mean())
                acc_ck = float(st.get('test_acc', float('nan')))
                flow = S.flow_of(mod, model)
                probs = torch.softmax(logits, 1)
                tidx = torch.nonzero(test_mask).view(-1).numpy()
                rng = np.random.default_rng(seed)
                k = min(len(tidx), 5 if a.smoke else a.nodes)
                pick = np.sort(rng.choice(tidx, size=k, replace=False))
                rrng = np.random.default_rng(int(seed) + 7)
                cur = {'ours': [], 'random': []}
                (own, ncand, full_nodes, dnodes) = ([], [], 0, [])
                (chk, chk_g) = ([], [])
                tms = []
                for v in pick.tolist():
                    c = int(logits[v].argmax())
                    p0 = float(probs[v, c])
                    (subset, _e, _m, _em) = k_hop_subgraph(int(v), 3, ei_und, num_nodes=data.num_nodes)
                    nin = torch.zeros(data.num_nodes, dtype=torch.bool)
                    nin[subset] = True
                    eid = torch.nonzero(nin[ei_all[0]] & nin[ei_all[1]]).view(-1)
                    relab = torch.full((data.num_nodes,), -1, dtype=torch.long)
                    relab[subset] = torch.arange(subset.numel())
                    (G_ei, G_x, G_v) = (relab[ei_all[:, eid]], data.x[subset], int(relab[v]))
                    gmap = subset
                    with torch.no_grad():
                        ls = model(G_x, G_ei)[G_v]
                    if float((ls - logits[v]).abs().max()) > 0.0001 * max(1.0, float(logits[v].abs().max())):
                        full_nodes += 1
                        (G_ei, G_x, G_v) = (ei_all, data.x, int(v))
                        gmap = torch.arange(data.num_nodes)
                    (rn, _e, _m, _em) = k_hop_subgraph(G_v, 2, G_ei, num_nodes=G_x.size(0), flow=flow)
                    rmask = torch.zeros(G_x.size(0), dtype=torch.bool)
                    rmask[rn] = True
                    cmask = (G_x != 0) & rmask.unsqueeze(1)
                    ci = torch.nonzero(cmask)
                    if ci.size(0) < 1:
                        continue
                    t1 = time.perf_counter()
                    x = G_x.clone().requires_grad_(True)
                    g = FRZ.grad_x(lambda xx: model(xx, G_ei)[G_v, c], x)
                    FRZ.check(lambda xx: model(xx, G_ei)[G_v, c], G_x)
                    att = x.detach() * g
                    sc = att[ci[:, 0], ci[:, 1]].numpy().astype(np.float64)
                    tms.append(1000.0 * (time.perf_counter() - t1))
                    tot = float(np.abs(sc).sum())
                    own.append(float(np.abs(sc[(ci[:, 0] == G_v).numpy()]).sum() / tot) if tot > 0 else float('nan'))
                    ncand.append(int(ci.size(0)))
                    xa = G_x.clone()
                    xa[ci[:, 0], ci[:, 1]] = 0
                    with torch.no_grad():
                        chk.append(abs(float(torch.softmax(model(xa, G_ei), 1)[G_v, c]) - float(torch.softmax(model(torch.zeros_like(G_x), G_ei), 1)[G_v, c])))
                    gout = g.clone()
                    gout[ci[:, 0], ci[:, 1]] = 0
                    gout[G_x == 0] = 0
                    chk_g.append(float((gout * G_x).abs().max()))
                    scores = {'ours': sc, 'random': rrng.permutation(len(sc)).astype(float)}
                    curves_v = {}
                    for (en, s_) in scores.items():
                        (plus, minus) = ([], [])
                        for s in SPARSITY:
                            m = torch.as_tensor(MT.topk_mask(s_, s))
                            xp = G_x.clone()
                            sel = ci[m]
                            xp[sel[:, 0], sel[:, 1]] = 0
                            xm = G_x.clone()
                            sel = ci[~m]
                            xm[sel[:, 0], sel[:, 1]] = 0
                            with torch.no_grad():
                                pp = torch.softmax(model(xp, G_ei), 1)[G_v, c]
                                pm = torch.softmax(model(xm, G_ei), 1)[G_v, c]
                            plus.append(p0 - float(pp))
                            minus.append(p0 - float(pm))
                        cur[en].append({'sparsity': list(SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x_ - y_ for (x_, y_) in zip(plus, minus)]})
                        curves_v[en] = (np.asarray(plus, np.float32), np.asarray(minus, np.float32))
                    dnodes.append(dict(node=int(v), cls=c, p0=p0, cand_node=gmap[ci[:, 0]].numpy().astype(np.int64), cand_feat=ci[:, 1].numpy().astype(np.int64), score=sc.astype(np.float32), own_share=own[-1], curves=curves_v))
                if not cur['ours']:
                    continue
                r = dict(dataset=ds, backbone=a.backbone, variant=variant, n=n, B=B, seed=seed, split=split, params=sum((p.numel() for p in model.parameters())), test_acc=acc, test_acc_ckpt=acc_ck, acc_match=abs(acc - acc_ck) < 1e-06, nodes=len(cur['ours']), nodes_fullgraph=full_nodes, cand_median=float(np.median(ncand)), own_share=float(np.nanmean(own)), ms_ours=float(np.mean(tms)), check_prob_err=float(np.max(chk)), check_grad_outside=float(np.max(chk_g)))
                for en in ('ours', 'random'):
                    ag = MT.aggregate_curves(cur[en])
                    sfx = '' if en == 'ours' else '_random'
                    r['feat_fid_plus' + sfx] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                    r['feat_fid_minus' + sfx] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                r['sec'] = time.time() - t0
                if not a.smoke:
                    dp = dump_path(a, ds, variant, seed, split)
                    os.makedirs(os.path.dirname(dp), exist_ok=True)
                    r['checkpoint'] = ck
                    r['checkpoint_md5'] = S.md5(ck)
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY), flow=flow, explanation='x*dlogit_c(v)/dx', candidates='non-zero features of nodes reaching v in 2 layers'), nodes=dnodes), dp + '.tmp')
                    os.replace(dp + '.tmp', dp)
                rows.append(r)
                if not a.smoke:
                    write(base + '_partial.csv')
                print('    seed %-5d split %d  acc %.4f (ckpt %.4f %s)  featFid+ %.4f  featFid- %.4f  | random %.4f / %.4f  own %.2f  nodes %d  check %s  %.0fs' % (seed, split, acc, acc_ck, 'ok' if r['acc_match'] else 'MISMATCH', r['feat_fid_plus'], r['feat_fid_minus'], r['feat_fid_plus_random'], r['feat_fid_minus_random'], r['own_share'], r['nodes'], 'ok' if r['check_prob_err'] < 1e-05 and r['check_grad_outside'] < 1e-06 else 'FAILED %.1e/%.1e' % (r['check_prob_err'], r['check_grad_outside']), r['sec']))
    if not rows:
        print('no rows')
        return 1
    write(base + '.csv')
    df = pd.DataFrame(rows)
    print('\nSUMMARY (mean +- sd over runs)')
    for ((ds, v), g) in df.groupby(['dataset', 'variant'], sort=False):
        print('  %-8s %-20s acc %s  featFid+ %s  featFid- %s  random+ %s  own %.2f  ckpt-acc %d/%d' % (ds, v, S.ms(g.test_acc.tolist()), S.ms(g.feat_fid_plus.tolist()), S.ms(g.feat_fid_minus.tolist()), S.ms(g.feat_fid_plus_random.tolist()), g.own_share.mean(), int(g.acc_match.sum()), len(g)))
    print('\nwritten %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
