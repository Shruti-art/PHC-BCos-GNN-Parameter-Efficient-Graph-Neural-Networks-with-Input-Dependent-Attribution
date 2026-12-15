# ogbn-arxiv node classification: data, the four variants for GCN, GraphSAGE and GAT, training (10 seeds) and the (n, B)
# search.

from __future__ import print_function
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
SCRIPT = {'GCN': 'gcn.py', 'SAGE': 'graphSAGE.py', 'GAT': 'gat.py'}
VNAME = {'GCN': 'GCN', 'SAGE': 'GraphSAGE', 'GAT': 'GAT'}
CFG = dict(hid=256, lr=0.005, wd=5e-05, dropout=0.3, smooth=0.02, epochs=500, patience=100)
NS = [2, 4, 8, 16]
BS = [1.0, 1.5, 2.0, 2.5]
SWEEP_SEEDS = 3
FINAL_SEEDS = 10
DS = 'ogbn-arxiv'

def grid(bb):
    v = VNAME[bb]
    out = [('Baseline-' + v, 1, 0.0)]
    out += [('BCOS-' + v, 1, B) for B in BS]
    out += [('PHC-' + v, n, 0.0) for n in NS]
    out += [('PHC-BCOS-' + v, n, B) for n in NS for B in BS]
    return out

# Loads the model definitions from a training script without running it.
def load_defs(path, name):
    import step51_node_fid as S
    return S.load_defs(path, name)

# Loads the data and its split.
def load_data(root, dev, debug_nodes=0):
    from ogb.nodeproppred import PygNodePropPredDataset
    from torch_geometric.utils import to_undirected
    ds = PygNodePropPredDataset(name=DS, root=root)
    data = ds[0]
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    data.y = data.y.view(-1)
    sp = ds.get_idx_split()
    for (k, nm) in (('train', 'train_mask'), ('valid', 'val_mask'), ('test', 'test_mask')):
        m = torch.zeros(data.num_nodes, dtype=torch.bool)
        m[sp[k]] = True
        setattr(data, nm, m)
    if debug_nodes:
        from torch_geometric.utils import subgraph
        keep = torch.arange(debug_nodes)
        (data.edge_index, _) = subgraph(keep, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
        for nm in ('x', 'y', 'train_mask', 'val_mask', 'test_mask'):
            setattr(data, nm, getattr(data, nm)[keep])
        data.num_nodes = debug_nodes
    return (data.to(dev), int(data.y.max()) + 1)

# Trains one variant with one (n, B) and seed; keeps the best validation checkpoint.
def run_one(mod, data, ncls, variant, n, B, seed, ckpt, dev, epochs=None):
    mod.set_seed(seed)
    model = mod.build_model(variant, data.num_features, CFG['hid'], ncls, n, B, CFG['dropout'], DS).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['wd'])
    E = epochs or CFG['epochs']
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    (best_val, best_ep, wait) = (-1.0, 0, 0)
    best_state = copy.deepcopy(model.state_dict())
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    ep = 0
    for ep in range(1, E + 1):
        mod.train_one_epoch(model, data, data.train_mask, opt, CFG['smooth'])
        sch.step()
        (va, _, _) = mod.evaluate(model, data, data.val_mask)
        if va > best_val:
            (best_val, best_ep, wait) = (va, ep, 0)
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= CFG['patience']:
                break
    train_s = time.time() - t0
    train_mb = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    model.load_state_dict(best_state)
    (te, te_loss, conf) = mod.evaluate(model, data, data.test_mask)
    (tr, _, _) = mod.evaluate(model, data, data.train_mask)
    (infer_ms, infer_mb) = mod.profile_inference(model, data, dev)
    params = sum((p.numel() for p in model.parameters()))
    row = dict(dataset=DS, variant=variant, n=n, B=B, seed=seed, val_acc=best_val, test_acc=te, train_acc=tr, test_loss=te_loss, confidence=conf, best_epoch=best_ep, epochs_run=ep, train_s=train_s, s_per_epoch=train_s / max(ep, 1), train_peak_mb=train_mb, infer_ms=infer_ms, infer_peak_mb=infer_mb, params=params, device=str(dev), checkpoint=os.path.basename(ckpt), **CFG)
    torch.save(dict(model_state_dict=model.state_dict(), cfg=CFG, **{k: row[k] for k in ('dataset', 'variant', 'n', 'B', 'seed', 'val_acc', 'test_acc', 'best_epoch', 'params')}), ckpt)
    return row

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['check', 'sweep', 'select', 'final', 'report'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'node'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data', 'ogb'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'ogbn_arxiv'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--part', default='0/1', help='k/K: this job runs every K-th run starting at k, so one backbone can be spread over several processes / GPUs')
    ap.add_argument('--debug-nodes', type=int, default=0, help='smoke test on the first N nodes only (never for results)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    sel_path = os.path.join(a.out, 'selected_configs.csv')
    if a.stage in ('select', 'report'):
        import glob
        sw = [pd.read_csv(f) for f in glob.glob(os.path.join(a.out, '*', 'sweep*.csv'))]
        if not sw:
            print('no sweep results yet')
            return 1
        sw = pd.concat(sw).drop_duplicates(subset=['backbone', 'variant', 'n', 'B', 'seed'])
        if a.stage == 'select':
            summ = sw.groupby(['backbone', 'variant', 'n', 'B'], as_index=False).agg(val_acc=('val_acc', 'mean'), val_sd=('val_acc', 'std'), test_acc=('test_acc', 'mean'), params=('params', 'first'), runs=('seed', 'count'))
            summ.to_csv(os.path.join(a.out, 'sweep_summary.csv'), index=False)
            pick = summ.loc[summ.groupby(['backbone', 'variant']).val_acc.idxmax()]
            pick.to_csv(sel_path, index=False)
            print('selection: best mean validation accuracy over the sweep (3 seeds), no budget\n')
            print(pick.round(4).to_string(index=False))
            return 0
        fin = [pd.read_csv(f) for f in glob.glob(os.path.join(a.out, '*', 'final*.csv'))]
        if not fin:
            print('no final results yet')
            return 1
        D = pd.concat(fin).drop_duplicates(subset=['backbone', 'variant', 'n', 'B', 'seed'])
        D.to_csv(os.path.join(a.out, 'final_all.csv'), index=False)
        from scipy import stats
        print('ogbn-arxiv, %d seeds per variant (mean +- sd, ddof=1)\n' % FINAL_SEEDS)
        for (bb, g) in D.groupby('backbone'):
            base = g[g.variant.str.startswith('Baseline')].params
            base = float(base.iloc[0]) if len(base) else float('nan')
            for v in ['Baseline', 'PHC', 'BCOS', 'PHC-BCOS']:
                q = g[g.variant == '%s-%s' % (v, VNAME[bb])]
                if not len(q):
                    print('  %-5s %-9s missing' % (bb, v))
                    continue
                print('  %-5s %-9s n=%-2d B=%-4s seeds %2d  test %.4f +- %.4f  val %.4f  params %7d (%3.0f%%)  %.2f s/epoch  infer %.1f ms  %.0f MB' % (bb, v, q.n.iloc[0], q.B.iloc[0], len(q), q.test_acc.mean(), q.test_acc.std(), q.val_acc.mean(), q.params.iloc[0], 100 * q.params.iloc[0] / base, q.s_per_epoch.mean(), q.infer_ms.mean(), q.train_peak_mb.mean()))
            p = g[g.variant == 'PHC-BCOS-' + VNAME[bb]].sort_values('seed')
            for v in ['Baseline', 'PHC', 'BCOS']:
                q = g[g.variant == '%s-%s' % (v, VNAME[bb])].sort_values('seed')
                if len(p) == len(q) and len(p) > 2:
                    (t, pv) = stats.ttest_rel(p.test_acc.values, q.test_acc.values)
                    print('     PHC-BCos vs %-8s diff %+.4f  p=%.3f' % (v, p.test_acc.mean() - q.test_acc.mean(), pv))
        return 0
    mod = load_defs(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'arxiv_' + a.backbone)
    print('step68 ogbn-arxiv  backbone %s  device %s' % (a.backbone, dev))
    (data, ncls) = load_data(a.data_root, dev, a.debug_nodes)
    if a.debug_nodes and a.stage != 'check':
        raise SystemExit('--debug-nodes is for --stage check only')
    print('  data: %d nodes, %d edges (undirected), %d features, %d classes; train/val/test %d/%d/%d' % (data.num_nodes, data.edge_index.size(1), data.num_features, ncls, int(data.train_mask.sum()), int(data.val_mask.sum()), int(data.test_mask.sum())))
    bdir = os.path.join(a.out, a.backbone)
    os.makedirs(os.path.join(bdir, 'checkpoints'), exist_ok=True)
    if a.stage == 'check':
        G = grid(a.backbone)
        for (v, n, B) in [G[0], G[1], G[5], G[9], G[-1]]:
            r = run_one(mod, data, ncls, v, n, B, 42, os.path.join(bdir, 'check.pt'), dev, epochs=2)
            print('  %-20s n=%-2d B=%-4s params %7d  %.2f s/epoch  peak %.0f MB' % (v, n, B, r['params'], r['s_per_epoch'], r['train_peak_mb']))
        os.remove(os.path.join(bdir, 'check.pt'))
        g = len(grid(a.backbone))
        print('\n  plan for %s: sweep %d configs x %d seeds = %d runs, final 4 x %d more = %d runs' % (a.backbone, g, SWEEP_SEEDS, g * SWEEP_SEEDS, FINAL_SEEDS - SWEEP_SEEDS, 4 * (FINAL_SEEDS - SWEEP_SEEDS)))
        return 0
    seeds = list(mod.SEEDS)
    if a.stage == 'sweep':
        jobs = [(v, n, B, s) for (v, n, B) in grid(a.backbone) for s in seeds[:SWEEP_SEEDS]]
        stem = 'sweep'
    else:
        if not os.path.isfile(sel_path):
            raise SystemExit('run --stage select first')
        sel = pd.read_csv(sel_path)
        sel = sel[sel.backbone == a.backbone]
        jobs = [(r.variant, int(r.n), float(r.B), s) for (_, r) in sel.iterrows() for s in seeds[:FINAL_SEEDS]]
        stem = 'final'
    import glob

    def key(r):
        return (r['variant'], int(r['n']), round(float(r['B']), 4), int(r['seed']))
    (pk, pK) = [int(x) for x in a.part.split('/')]
    csv_path = os.path.join(bdir, '%s.csv' % stem if pK == 1 else '%s_p%dof%d.csv' % (stem, pk, pK))
    rows = pd.read_csv(csv_path).to_dict('records') if os.path.isfile(csv_path) else []
    done = set()
    for f in glob.glob(os.path.join(bdir, '%s*.csv' % stem)):
        done |= {key(r) for r in pd.read_csv(f).to_dict('records')}
    sweep_rows = {}
    if a.stage == 'final':
        for f in glob.glob(os.path.join(bdir, 'sweep*.csv')):
            for r in pd.read_csv(f).to_dict('records'):
                sweep_rows[key(r)] = r
    todo = [j for (i, j) in enumerate(jobs) if i % pK == pk and (j[0], j[1], round(j[2], 4), j[3]) not in done]
    print('  %s: %d runs to do (%d total)' % (a.stage, len(todo), len(jobs)))
    t_start = time.time()
    for (i, (v, n, B, s)) in enumerate(todo, 1):
        k = (v, n, round(B, 4), s)
        ck = os.path.join(bdir, 'checkpoints', '%s_%s_n%d_B%s_seed%d.pt' % (DS, v, n, mod.safe_name(B), s))
        if k in sweep_rows and os.path.isfile(ck):
            r = dict(sweep_rows[k], source='sweep')
        else:
            r = run_one(mod, data, ncls, v, n, B, s, ck, dev)
            r['source'] = a.stage
        r['backbone'] = a.backbone
        rows.append(r)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        el = time.time() - t_start
        print('  [%d/%d] %-20s n=%-2d B=%-4s seed %-5d val %.4f test %.4f  params %7d  ep %3d  %.1f min  (~%.1f h left)' % (i, len(todo), v, n, B, s, r['val_acc'], r['test_acc'], r['params'], r['epochs_run'], r['train_s'] / 60, el / i * (len(todo) - i) / 3600))
    print('  written', csv_path)
    return 0
if __name__ == '__main__':
    sys.exit(main())
