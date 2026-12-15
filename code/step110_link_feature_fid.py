# Link prediction feature fidelity with the exact split.

from __future__ import print_function
import argparse
import csv
import inspect
import os
import sys
import time
import numpy as np
import frozen36 as FRZ
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step52_link_fid as L
H = os.environ['PHC_ROOT']
SPARSITY = L.SPARSITY

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='PubMed,Roman-empire,Amazon-ratings')
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'link'))
    ap.add_argument('--ckpt-root', default=None)
    ap.add_argument('--configs', default=os.path.join(H, 'paper_link_configs.csv'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'link_feature_fid'))
    ap.add_argument('--dump', default=os.path.join(H, 'experiments', 'per_seed_link_feature'))
    ap.add_argument('--edges', type=int, default=100)
    ap.add_argument('--baselines', default='zero,mean')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    FRZ.autowrite(os.path.join(a.out, 'completeness_%s%s.csv' % (a.backbone, '_' + a.tag if a.tag else '')))
    torch.set_num_threads(a.threads)
    BASES = [b.strip() for b in a.baselines.split(',') if b.strip()]
    assert all((b in ('zero', 'mean') for b in BASES)), BASES
    import pandas as pd
    import phc_eval.metrics as MT
    from torch_geometric.datasets import Planetoid, HeterophilousGraphDataset
    from torch_geometric.utils import k_hop_subgraph
    os.makedirs(a.out, exist_ok=True)
    mod = L.load_defs(os.path.join(a.code_dir, L.SCRIPT[a.backbone]), 'lfeat_%s' % a.backbone)
    ckroot = a.ckpt_root or L.CKPT[a.backbone]
    cfgs = pd.read_csv(a.configs)
    cfgs = cfgs[cfgs.backbone == a.backbone]
    takes_dev = 'device' in inspect.signature(mod.make_split).parameters
    base = os.path.join(a.out, 'link_feature_fid_%s%s%s' % (a.backbone, '_smoke' if a.smoke else '', '_' + a.tag if a.tag else ''))
    print('step63 link feature Fid  backbone %s  baselines %s' % (a.backbone, BASES))

    def dpath(ds, variant, seed):
        return os.path.join(a.dump, 'link', a.backbone, ds, variant, 'seed%d.pt' % int(seed))

    def rkey(ds, v, seed):
        return (ds, v, int(seed))
    (rows, done) = ([], set())
    if os.path.isfile(base + '_partial.csv') and (not a.smoke):
        rows = [r for r in pd.read_csv(base + '_partial.csv').to_dict('records') if os.path.isfile(dpath(r['dataset'], r['variant'], r['seed']))]
        done = {rkey(r['dataset'], r['variant'], r['seed']) for r in rows}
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
        if ds == 'PubMed':
            dset = Planetoid(os.path.join(a.data_root, 'Planetoid'), ds)
        else:
            dset = HeterophilousGraphDataset(os.path.join(a.data_root, 'HeterophilousGraphDataset'), ds)
        data = dset[0]
        mu = data.x.float().mean(0)
        seeds = list(mod.SEEDS)[:1] if a.smoke else list(mod.SEEDS)
        splits = {s: mod.make_split(data, s, torch.device('cpu')) if takes_dev else mod.make_split(data, s) for s in seeds}
        for (_, c) in cfgs[cfgs.dataset == ds].iterrows():
            variant = c.variant
            n = None if pd.isna(c.n) else int(c.n)
            B = None if pd.isna(c.B) else float(c.B)
            print('\n  %s / %s  n=%s B=%s' % (ds, variant, n, B))
            for seed in seeds:
                if rkey(ds, variant, seed) in done:
                    continue
                ck = os.path.join(ckroot, ds, variant, '%s_%s_seed%d_B%s_n%s.pt' % (ds, variant, seed, L.tag(mod, B), L.tag(mod, n)))
                if not os.path.isfile(ck):
                    print('    seed %d: checkpoint missing %s' % (seed, os.path.basename(ck)))
                    continue
                t0 = time.time()
                st = torch.load(ck, map_location='cpu')
                cfg = dict(st['config'])
                if hasattr(mod, 'instantiate_model'):
                    model = mod.instantiate_model(variant, data.num_features, cfg, B=B, n=n)[0]
                else:
                    model = mod.build_model(variant, data.num_features, cfg['hid'], cfg['out'], cfg['drop'], n=n, B=B)
                model.load_state_dict(st['model_state_dict'], strict=True)
                model.eval()
                FRZ.set(model, mod, (ds, variant, seed))
                for p in model.parameters():
                    p.requires_grad_(False)
                (tr, va, te) = splits[seed]
                pm = cfg.get('primary_metric') or getattr(mod, 'PRIMARY_METRIC_BY_DATASET', {}).get(ds, 'auc')
                with torch.no_grad():
                    vm = mod.evaluate(model, va)
                    tm = mod.evaluate(model, te)
                stored = st.get('best_val_score', st.get('best_val'))
                val_ok = stored is not None and abs(float(vm[pm]) - float(stored)) < 1e-06
                ei = te.edge_index
                pos = te.edge_label_index[:, te.edge_label == 1]
                rng = np.random.default_rng(seed)
                k = min(pos.size(1), 5 if a.smoke else a.edges)
                pick = rng.choice(pos.size(1), size=k, replace=False)
                rrng = np.random.default_rng(int(seed) + 7)
                cur = {(b, e): [] for b in BASES for e in ('ours', 'random')}
                own = {b: [] for b in BASES}
                (chk_sub, chk_p, chk_g, ncand, tms, dpairs) = ([], [], [], [], [], [])
                for idx in pick.tolist():
                    (u, v) = (int(pos[0, idx]), int(pos[1, idx]))
                    (subset, sei, mp, _em) = k_hop_subgraph([u, v], 3, ei, relabel_nodes=True, num_nodes=te.num_nodes, flow='source_to_target')
                    xs = te.x[subset].float()
                    pair = mp.view(2, 1)

                    def logit(x_):
                        return model.decode(model.encode(x_, sei), pair)[0]
                    with torch.no_grad():
                        l0 = logit(xs)
                        if not chk_sub:
                            lf = model.decode(model.encode(te.x, ei), torch.tensor([[u], [v]]))[0]
                            chk_sub.append(float((l0 - lf).abs()))
                    p0 = float(torch.sigmoid(l0))
                    (rn, _e, _m, _em2) = k_hop_subgraph(mp, 2, sei, num_nodes=subset.numel(), flow='source_to_target')
                    rmask = torch.zeros(subset.numel(), dtype=torch.bool)
                    rmask[rn] = True
                    t1 = time.perf_counter()
                    x = xs.clone().requires_grad_(True)
                    g = FRZ.grad_x(logit, x)
                    FRZ.check(logit, xs, quadratic=True)
                    tms.append(1000.0 * (time.perf_counter() - t1))
                    rec = dict(u=u, v=v, test_pair=int(idx), p0=p0, sub_nodes=int(subset.numel()), base={})
                    for b in BASES:
                        ref = torch.zeros_like(xs) if b == 'zero' else mu.unsqueeze(0).expand_as(xs)
                        if b == 'zero':
                            cm = (xs != 0) & rmask.unsqueeze(1)
                        else:
                            cm = rmask.unsqueeze(1).expand_as(xs).clone()
                        ci = torch.nonzero(cm)
                        if ci.size(0) < 1:
                            continue
                        att = (xs - ref) * g
                        sc = att[ci[:, 0], ci[:, 1]].numpy().astype(np.float64)
                        tot = float(np.abs(sc).sum())
                        mine = torch.isin(ci[:, 0], mp).numpy()
                        own[b].append(float(np.abs(sc[mine]).sum() / tot) if tot > 0 else float('nan'))
                        if b == 'zero':
                            ncand.append(int(ci.size(0)))
                        xa = xs.clone()
                        xa[ci[:, 0], ci[:, 1]] = ref[ci[:, 0], ci[:, 1]]
                        with torch.no_grad():
                            chk_p.append(abs(float(torch.sigmoid(logit(xa))) - float(torch.sigmoid(logit(ref.clone())))))
                        go = (g * (xs - ref)).clone()
                        go[ci[:, 0], ci[:, 1]] = 0
                        chk_g.append(float(go.abs().max()))
                        scores = {'ours': sc, 'random': rrng.permutation(len(sc)).astype(float)}
                        rec['base'][b] = dict(cand_node=subset[ci[:, 0]].numpy().astype(np.int64), cand_feat=ci[:, 1].numpy().astype(np.int64), score=sc.astype(np.float32), own_share=own[b][-1], curves={})
                        for (en, s_) in scores.items():
                            (plus, minus) = ([], [])
                            for s in SPARSITY:
                                m = torch.as_tensor(MT.topk_mask(s_, s))
                                xp = xs.clone()
                                sel = ci[m]
                                xp[sel[:, 0], sel[:, 1]] = ref[sel[:, 0], sel[:, 1]]
                                xm = xs.clone()
                                sel = ci[~m]
                                xm[sel[:, 0], sel[:, 1]] = ref[sel[:, 0], sel[:, 1]]
                                with torch.no_grad():
                                    pp = float(torch.sigmoid(logit(xp)))
                                    pq = float(torch.sigmoid(logit(xm)))
                                plus.append(p0 - pp)
                                minus.append(p0 - pq)
                            cur[b, en].append({'sparsity': list(SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x_ - y_ for (x_, y_) in zip(plus, minus)]})
                            rec['base'][b]['curves'][en] = (np.asarray(plus, np.float32), np.asarray(minus, np.float32))
                    dpairs.append(rec)
                if not cur[BASES[0], 'ours']:
                    continue
                r = dict(dataset=ds, backbone=a.backbone, variant=variant, n=n, B=B, seed=seed, params=sum((p.numel() for p in model.parameters())), test_auc=tm['auc'], test_ap=tm['ap'], val_primary=vm[pm], val_stored=stored, val_match=val_ok, primary=pm, pairs=len(dpairs), cand_median=float(np.median(ncand)) if ncand else float('nan'), ms_ours=float(np.mean(tms)), check_sub=float(np.max(chk_sub)), check_prob_err=float(np.max(chk_p)), check_grad_outside=float(np.max(chk_g)))
                for b in BASES:
                    for en in ('ours', 'random'):
                        if not cur[b, en]:
                            continue
                        ag = MT.aggregate_curves(cur[b, en])
                        sfx = '_%s%s' % (b, '' if en == 'ours' else '_random')
                        r['feat_fid_plus' + sfx] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                        r['feat_fid_minus' + sfx] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                    r['own_share_' + b] = float(np.nanmean(own[b])) if own[b] else float('nan')
                r['sec'] = time.time() - t0
                ok = r['check_sub'] < 0.0001 and r['check_prob_err'] < 1e-05 and (r['check_grad_outside'] < 1e-06)
                r['check_ok'] = ok
                if not a.smoke:
                    dp = dpath(ds, variant, seed)
                    os.makedirs(os.path.dirname(dp), exist_ok=True)
                    (r['checkpoint'], r['checkpoint_md5']) = (ck, L.md5(ck))
                    torch.save(dict(meta=dict(r, sparsity=list(SPARSITY), baselines=BASES, explanation='(x-ref)*dlogit/dx', message_graph='test split edge_index'), pairs=dpairs), dp + '.tmp')
                    os.replace(dp + '.tmp', dp)
                rows.append(r)
                if not a.smoke:
                    write(base + '_partial.csv')
                print('    seed %d  val %s %s  test AUC %.4f  ' % (seed, pm, 'ok' if val_ok else 'MISMATCH', tm['auc']) + '  '.join(('%s featFid+ %.4f featFid- %.4f (random %.4f)' % (b, r.get('feat_fid_plus_' + b, np.nan), r.get('feat_fid_minus_' + b, np.nan), r.get('feat_fid_plus_%s_random' % b, np.nan)) for b in BASES)) + '  pairs %d  check %s  %.0fs' % (r['pairs'], 'ok' if ok else 'FAILED %.1e/%.1e/%.1e' % (r['check_sub'], r['check_prob_err'], r['check_grad_outside']), r['sec']))
    if not rows:
        print('no rows')
        return 1
    write(base + '.csv')
    df = pd.DataFrame(rows)
    print('\nSUMMARY (mean +- sd over seeds)')
    for ((ds, v), g) in df.groupby(['dataset', 'variant'], sort=False):
        print('  %-15s %-19s AUC %s  ' % (ds, v, L.ms(g.test_auc.tolist(), 1)) + '  '.join(('%s Fid+ %s Fid- %s' % (b, L.ms(g['feat_fid_plus_' + b].tolist(), 1), L.ms(g['feat_fid_minus_' + b].tolist(), 1)) for b in BASES if 'feat_fid_plus_' + b in g)) + '  val %d/%d  checks %d/%d' % (int(g.val_match.sum()), len(g), int(g.check_ok.sum()), len(g)))
    print('written %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
