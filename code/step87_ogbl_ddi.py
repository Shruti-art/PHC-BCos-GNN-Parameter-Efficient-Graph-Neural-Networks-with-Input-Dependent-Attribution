# ogbl-ddi link prediction: learned node embedding, the four variants with a linear decoder, training (Hits@20) and the
# (n, B) search.

from __future__ import print_function
import argparse
import glob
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
NS = [2, 4, 8, 16]
BS = [1.0, 1.5, 2.0, 2.5]
SWEEP_SEEDS = 3
FINAL_SEEDS = 10
EVAL_EVERY = 10
DS = 'ogbl-ddi'

def grid(bb):
    v = VNAME[bb]
    out = [(v, None, None)]
    out += [('BCOS-' + v, None, B) for B in BS]
    out += [('PHC-' + v, n, None) for n in NS]
    out += [('PHC-BCOS-' + v, n, B) for n in NS for B in BS]
    return out

def tagv(x):
    return 'NA' if x is None or x != x else str(x).replace('.', 'p')

# Loads the data and its split.
def load_data(root, dev, debug_nodes=0):
    from ogb.linkproppred import PygLinkPropPredDataset
    from torch_geometric.utils import to_undirected
    ds = PygLinkPropPredDataset(name=DS, root=root)
    data = ds[0]
    se = ds.get_edge_split()
    tr = se['train']['edge'].t()
    (va, van) = (se['valid']['edge'].t(), se['valid']['edge_neg'].t())
    (te, ten) = (se['test']['edge'].t(), se['test']['edge_neg'].t())
    N = int(data.num_nodes)
    if debug_nodes:
        keep = torch.zeros(N, dtype=torch.bool)
        keep[:debug_nodes] = True
        relab = torch.full((N,), -1, dtype=torch.long)
        relab[:debug_nodes] = torch.arange(debug_nodes)

        def cut(e):
            m = keep[e[0]] & keep[e[1]]
            return relab[e[:, m]]
        (tr, va, van, te, ten) = [cut(e) for e in (tr, va, van, te, ten)]
        N = debug_nodes
    tr_u = torch.unique(torch.sort(tr, 0).values, dim=1)
    msg = to_undirected(tr_u, num_nodes=N)
    return dict(x=torch.zeros(N, 0, device=dev), msg=msg.to(dev), train_pos=tr_u.to(dev), val=(va.to(dev), van.to(dev)), test=(te.to(dev), ten.to(dev)), N=N)

# ogbl-ddi has no node features: a learnable embedding (size hid) per node, created FIRST after seeding.
class EmbWrap(torch.nn.Module):

    def __init__(self, N, dim, inner):
        super(EmbWrap, self).__init__()
        self.emb = torch.nn.Embedding(N, dim)
        torch.nn.init.xavier_uniform_(self.emb.weight)
        self.inner = inner

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        return self.inner.encode(self.emb.weight, edge_index)

    # Link score from the two endpoint embeddings.
    def decode(self, z, pairs):
        return self.inner.decode(z, pairs)

    # Forward pass.
    def forward(self, x, edge_index, *a, **k):
        return self.inner(self.emb.weight, edge_index, *a, **k)

class Batch(object):
    pass

@torch.no_grad()
def scores(model, D, pairs, chunk=200000):
    model.eval()
    z = model.encode(D['x'], D['msg'])
    out = [model.decode(z, pairs[:, i:i + chunk]) for i in range(0, pairs.size(1), chunk)]
    return torch.cat(out).cpu()

def metrics(model, D, which, evaluator):
    from sklearn.metrics import roc_auc_score, average_precision_score
    (pos, neg) = D[which]
    (sp, sn) = (scores(model, D, pos), scores(model, D, neg))
    h = evaluator.eval({'y_pred_pos': sp, 'y_pred_neg': sn})['hits@20']
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s = np.r_[sp.numpy(), sn.numpy()]
    return dict(hits20=float(h), auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)))

def build(mod, bb, v, n, B, in_dim, N=None):
    cfg = dict(mod.CONFIG['PubMed'])
    cfg.update(hid=256, lr=0.005, drop=0.5, epochs=500)
    in_dim = cfg['hid']
    emb_first = None
    if N:
        emb_first = torch.nn.Embedding(N, cfg['hid'])
        torch.nn.init.xavier_uniform_(emb_first.weight)
    if hasattr(mod, 'instantiate_model'):
        (model, lr, drop, attn) = mod.instantiate_model(v, in_dim, cfg, B=B, n=n)
        cfg.update(lr=lr, drop=drop)
    else:
        if hasattr(mod, 'effective_cfg'):
            cfg = mod.effective_cfg(cfg, 'PubMed', v)
        model = mod.build_model(v, in_dim, cfg['hid'], cfg['out'], cfg['drop'], n=n, B=B)
    if N:
        w = EmbWrap(N, cfg['hid'], model)
        w.emb.weight.data.copy_(emb_first.weight.data)
        model = w
    return (model, cfg)

# Trains one variant with one (n, B) and seed; keeps the best validation checkpoint.
def run_one(mod, bb, D, evaluator, v, n, B, seed, ckpt, dev, epochs=None):
    from torch_geometric.utils import negative_sampling
    mod.set_seed(seed)
    (model, cfg) = build(mod, bb, v, n, B, D['x'].size(1), N=D['N'])
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    E = epochs or cfg['epochs']
    b = Batch()
    (b.x, b.edge_index) = (D['x'], D['msg'])
    P = D['train_pos'].size(1)
    (best, best_ep, best_state) = (-1.0, 0, None)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.time()
    for ep in range(1, E + 1):
        neg = negative_sampling(D['msg'], num_nodes=D['N'], num_neg_samples=P)
        b.edge_label_index = torch.cat([D['train_pos'], neg], 1)
        b.edge_label = torch.cat([torch.ones(P, device=dev), torch.zeros(neg.size(1), device=dev)])
        mod.train_one_epoch(model, b, opt)
        if ep % EVAL_EVERY == 0 or ep == E:
            vh = metrics(model, D, 'val', evaluator)['hits20']
            if vh > best or best_state is None:
                (best, best_ep) = (vh, ep)
                best_state = {k: t.detach().cpu().clone() for (k, t) in model.state_dict().items()}
    train_s = time.time() - t0
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan')
    model.load_state_dict(best_state)
    vm = metrics(model, D, 'val', evaluator)
    tm = metrics(model, D, 'test', evaluator)
    t1 = time.time()
    for _ in range(5):
        with torch.no_grad():
            model.eval()
            model.encode(D['x'], D['msg'])
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    infer_ms = (time.time() - t1) * 200.0
    params = sum((p.numel() for p in model.parameters()))
    params_model = params - model.emb.weight.numel()
    row = dict(dataset=DS, params_model=params_model, params_emb=model.emb.weight.numel(), backbone=bb, variant=v, n=n, B=B, seed=seed, val_hits20=vm['hits20'], val_auc=vm['auc'], test_hits20=tm['hits20'], test_auc=tm['auc'], test_ap=tm['ap'], best_epoch=best_ep, epochs_run=E, train_s=train_s, s_per_epoch=train_s / E, train_peak_mb=peak, infer_ms=infer_ms, params=params, device=str(dev), checkpoint=os.path.basename(ckpt), **{'cfg_' + k: val for (k, val) in cfg.items() if isinstance(val, (int, float, str))})
    torch.save(dict(model_state_dict=model.state_dict(), cfg=cfg, **{k: row[k] for k in ('dataset', 'variant', 'n', 'B', 'seed', 'val_hits20', 'test_hits20', 'params')}), ckpt)
    return row

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['check', 'sweep', 'select', 'final', 'report'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--code-dir', default=os.path.join(H, 'experiments', 'orig_code', 'link'))
    ap.add_argument('--data-root', default=os.path.join(H, 'data', 'ogb'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'ogbl_ddi'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--debug-nodes', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import pandas as pd
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    sel_path = os.path.join(a.out, 'selected_configs.csv')
    keys = ['backbone', 'variant', 'n', 'B', 'seed']

    def rd(pattern):
        fs = glob.glob(os.path.join(a.out, '*', pattern))
        return pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(subset=keys) if fs else None
    if a.stage == 'select':
        sw = rd('sweep*.csv')
        if sw is None:
            print('no sweep results')
            return 1
        sw = sw.fillna({'n': -1, 'B': -1})
        summ = sw.groupby(['backbone', 'variant', 'n', 'B'], as_index=False).agg(val_hits20=('val_hits20', 'mean'), val_sd=('val_hits20', 'std'), test_hits20=('test_hits20', 'mean'), params=('params', 'first'), runs=('seed', 'count'))
        summ.to_csv(os.path.join(a.out, 'sweep_summary.csv'), index=False)
        pick = summ.loc[summ.groupby(['backbone', 'variant']).val_hits20.idxmax()]
        pick.to_csv(sel_path, index=False)
        print('selection: best mean validation Hits@20 (sweep), no budget (n/B = -1: not used)\n')
        print(pick.round(4).to_string(index=False))
        return 0
    if a.stage == 'report':
        from scipy import stats
        D = rd('final*.csv')
        if D is None:
            print('no final results')
            return 1
        D.to_csv(os.path.join(a.out, 'final_all.csv'), index=False)
        print('ogbl-ddi (mean +- sd, ddof=1)\n')
        for (bb, g) in D.groupby('backbone'):
            v0 = VNAME[bb]
            names = [v0, 'PHC-' + v0, 'BCOS-' + v0, 'PHC-BCOS-' + v0]
            base = g[g.variant == v0].params
            base = float(base.iloc[0]) if len(base) else float('nan')
            for v in names:
                q = g[g.variant == v]
                if not len(q):
                    print('  %-5s %-20s missing' % (bb, v))
                    continue
                print('  %-5s %-20s n=%-4s B=%-4s seeds %2d  Hits@20 %.4f +- %.4f  AUC %.4f +- %.4f  AP %.4f  params %7d (%3.0f%%)  %.2f s/ep  %.0f MB' % (bb, v, q.n.iloc[0], q.B.iloc[0], len(q), q.test_hits20.mean(), q.test_hits20.std(), q.test_auc.mean(), q.test_auc.std(), q.test_ap.mean(), q.params.iloc[0], 100 * q.params.iloc[0] / base, q.s_per_epoch.mean(), q.train_peak_mb.mean()))
            p = g[g.variant == 'PHC-BCOS-' + v0].sort_values('seed')
            for v in names[:3]:
                q = g[g.variant == v].sort_values('seed')
                if len(p) == len(q) and len(p) > 2:
                    (t, pv) = stats.ttest_rel(p.test_hits20.values, q.test_hits20.values)
                    print('     PHC-BCos vs %-14s Hits@20 diff %+.4f  p=%.3f' % (v, p.test_hits20.mean() - q.test_hits20.mean(), pv))
        return 0
    import step51_node_fid as S51
    mod = S51.load_defs(os.path.join(a.code_dir, SCRIPT[a.backbone]), 'ddi_' + a.backbone)
    from ogb.linkproppred import Evaluator
    evaluator = Evaluator(name=DS)
    if a.debug_nodes and a.stage != 'check':
        raise SystemExit('--debug-nodes is for --stage check only')
    print('step87 ogbl-ddi  backbone %s  device %s' % (a.backbone, dev))
    D = load_data(a.data_root, dev, a.debug_nodes)
    print('  data: %d nodes, %d train pairs (%d message edges), val %d/%d, test %d/%d' % (D['N'], D['train_pos'].size(1), D['msg'].size(1), D['val'][0].size(1), D['val'][1].size(1), D['test'][0].size(1), D['test'][1].size(1)))
    bdir = os.path.join(a.out, a.backbone)
    os.makedirs(os.path.join(bdir, 'checkpoints'), exist_ok=True)
    if a.stage == 'check':
        G = grid(a.backbone)
        for (v, n, B) in [G[0], G[1], G[5], G[9], G[-1]]:
            r = run_one(mod, a.backbone, D, evaluator, v, n, B, 0, os.path.join(bdir, 'check.pt'), dev, epochs=EVAL_EVERY)
            print('  %-20s n=%-4s B=%-4s params %7d  %.2f s/epoch  peak %.0f MB  val Hits@20 %.4f' % (v, n, B, r['params'], r['s_per_epoch'], r['train_peak_mb'], r['val_hits20']))
        os.remove(os.path.join(bdir, 'check.pt'))
        print('\n  plan for %s: sweep %d configs x %d seeds, final 4 x %d more' % (a.backbone, len(G), SWEEP_SEEDS, FINAL_SEEDS - SWEEP_SEEDS))
        return 0
    seeds = list(mod.SEEDS)

    def norm(x):
        return None if x is None or (isinstance(x, float) and x != x) or x == -1 else x

    def key(v, n, B, s):
        (n, B) = (norm(n), norm(B))
        return (v, None if n is None else int(n), None if B is None else round(float(B), 4), int(s))
    if a.stage == 'sweep':
        jobs = [(v, n, B, s) for (v, n, B) in grid(a.backbone) for s in seeds[:SWEEP_SEEDS]]
        stem = 'sweep'
    else:
        if not os.path.isfile(sel_path):
            raise SystemExit('run --stage select first')
        sel = pd.read_csv(sel_path)
        sel = sel[sel.backbone == a.backbone]
        jobs = [(r.variant, norm(int(r.n)), norm(float(r.B)), s) for (_, r) in sel.iterrows() for s in seeds[:FINAL_SEEDS]]
        stem = 'final'
    (pk, pK) = [int(x) for x in a.part.split('/')]
    csv_path = os.path.join(bdir, '%s.csv' % stem if pK == 1 else '%s_p%dof%d.csv' % (stem, pk, pK))
    rows = pd.read_csv(csv_path).to_dict('records') if os.path.isfile(csv_path) else []
    done = set()
    for f in glob.glob(os.path.join(bdir, '%s*.csv' % stem)):
        done |= {key(r['variant'], r['n'], r['B'], r['seed']) for r in pd.read_csv(f).to_dict('records')}
    sweep_rows = {}
    if a.stage == 'final':
        for f in glob.glob(os.path.join(bdir, 'sweep*.csv')):
            for r in pd.read_csv(f).to_dict('records'):
                sweep_rows[key(r['variant'], r['n'], r['B'], r['seed'])] = r
    todo = [j for (i, j) in enumerate(jobs) if i % pK == pk and key(*j) not in done]
    print('  %s part %s: %d runs to do (%d total)' % (a.stage, a.part, len(todo), len(jobs)))
    t_start = time.time()
    for (i, (v, n, B, s)) in enumerate(todo, 1):
        ck = os.path.join(bdir, 'checkpoints', '%s_%s_n%s_B%s_seed%d.pt' % (DS, v, tagv(n), tagv(B), s))
        k = key(v, n, B, s)
        if k in sweep_rows and os.path.isfile(ck):
            r = dict(sweep_rows[k], source='sweep')
        else:
            r = run_one(mod, a.backbone, D, evaluator, v, n, B, s, ck, dev)
            r['source'] = a.stage
        rows.append(r)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        el = time.time() - t_start
        print('  [%d/%d] %-20s n=%-4s B=%-4s seed %d  val H@20 %.4f  test H@20 %.4f AUC %.4f  params %7d  %.1f min  (~%.1f h left)' % (i, len(todo), v, n, B, s, r['val_hits20'], r['test_hits20'], r['test_auc'], r['params'], r['train_s'] / 60, el / i * (len(todo) - i) / 3600))
    print('  written', csv_path)
    return 0
if __name__ == '__main__':
    sys.exit(main())
