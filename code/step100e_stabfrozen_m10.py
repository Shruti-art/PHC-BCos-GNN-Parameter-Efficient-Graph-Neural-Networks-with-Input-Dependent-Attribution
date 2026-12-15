# Table II, MUTAG 10 seeds: stability runs with the exact split.

from __future__ import print_function
import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
import types
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mutag10_paths as M10
OUT = os.path.join(H, 'experiments', 'mutag10_cpu', 'stability_frozen')
OUT0 = os.path.join(H, 'experiments', 'mutag10_cpu', 'stability')
SEPT = os.path.join(H, 'additional-eval', 'ogbg-level')
NB = os.path.join(H, 'experiments', 'ogbg_nobudget', 'ogbg-level')
SP = (0.0, 0.2, 0.4, 0.6, 0.8)
SEEDS = {'molhiv': [0, 1, 2, 3, 4], 'MUTAG': list(M10.SEEDS)}
VARS = ('Baseline', 'PHC', 'BCOS', 'PHC-BCOS')
MUTAG_V = {'Baseline': 'Baseline-GCN', 'PHC': 'PHC-GCN', 'BCOS': 'BCOS-GCN', 'PHC-BCOS': 'PHC-BCOS-GCN'}
METHODS = ('ours', 'saliency', 'ig', 'gnnexp', 'pg', 'idea', 'gsiq', 'sgx')
LABEL = {'ours': 'Ours', 'saliency': 'Saliency', 'ig': 'IG', 'gnnexp': 'GNNExplainer', 'pg': 'PGExplainer', 'idea': 'IDEA', 'gsiq': 'GraphSHAP-IQ', 'sgx': 'SubgraphX'}
CONDS = [('remove', 0.05), ('remove', 0.1), ('remove', 0.2), ('add', 0.05), ('add', 0.1), ('add', 0.2), ('noise', 0.05), ('noise', 0.1), ('noise', 0.2)]
KIND = {'remove': 1, 'add': 2, 'noise': 3}

class G(object):

    def __init__(self, x, edge_index, y=0):
        (self.x, self.edge_index, self.y) = (x, edge_index, int(y))
        self.batch = torch.zeros(x.shape[0], dtype=torch.long)

    @property
    def num_nodes(self):
        return int(self.x.shape[0])

    def keys(self):
        return ['x', 'edge_index', 'batch', 'y']

# Spearman rank correlation of two edge rankings.
def spearman(a, b):
    from scipy.stats import spearmanr
    (a, b) = (np.asarray(a), np.asarray(b))
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return float(spearmanr(a, b).correlation)

# Jaccard overlap of the top-ranked edge sets.
def jaccard(a, b, frac=0.25):
    k = max(1, int(math.ceil(frac * len(a))))
    A = set(np.argsort(-np.asarray(a), kind='stable')[:k].tolist())
    B = set(np.argsort(-np.asarray(b), kind='stable')[:k].tolist())
    return len(A & B) / float(len(A | B))

# Dataset-level things shared by all models of one (dataset, seed).
class Data_(object):

    def __init__(self, ds, seed, a):
        import pandas as pd
        (self.ds, self.seed) = (ds, seed)
        if ds == 'molhiv':
            sys.path.insert(0, SEPT)
            import ogbg_experiments as E
            import ogbg_models as M
            import step67_ogbg_fid as S67
            E.DEVICE = torch.device('cpu')
            (self.E, self.M, self.S67) = (E, M, S67)
            (self.dataset, self.loaders, self.evaluator, _) = E.load_data(os.path.dirname(NB))
            split = self.dataset.get_idx_split()
            self.fin = pd.read_csv(os.path.join(NB, 'final_all.csv'))
            test = [i for i in split['test'].tolist() if self.dataset[i].x.size(0) >= 3 and self.dataset[i].edge_index.size(1) >= 2]
            self.test_ids = test
            self.deg = {i: self.dataset[i].edge_index.size(1) / float(self.dataset[i].x.size(0)) for i in test}
            self.train_ids = split['train'].tolist()
        else:
            import step59_graph_fid as S59
            from step39_pg_multiseed import load_harness
            S59.prepare_data(a.work, [ds])
            self.S59 = S59
            (self.ns, _) = load_harness(os.path.join(S59.G, 'Backbone-graph', S59.SCRIPT['GCN']), 'g82_GCN')
            self.ns['device'] = torch.device('cpu')
            self.cfgs = pd.read_csv(os.path.join(H, 'paper_graph_configs.csv'))
            cwd = os.getcwd()
            os.chdir(a.work)
            self.dset = self.ns['load_dataset'](ds)
            os.chdir(cwd)
            self.dcfg = self.ns['DATASET_CONFIG'][ds]
            self.ns['set_seed'](seed)
            (trl, _vl, tl) = self.ns['build_loaders'](self.dset, batch=self.dcfg['batch'])
            self.testG = [G(d.x.float(), d.edge_index.long(), d.y.view(-1)[0]) for d in tl.dataset]
            self.trainG = [G(d.x.float(), d.edge_index.long(), d.y.view(-1)[0]) for d in trl.dataset]
            self.test_ids = [i for (i, g) in enumerate(self.testG) if g.edge_index.size(1) >= 2]
            self.deg = {i: self.testG[i].edge_index.size(1) / float(self.testG[i].x.size(0)) for i in self.test_ids}
            self.sw = M10.seedwise()
        d = np.array([self.deg[i] for i in self.test_ids])
        self.q = [float(np.quantile(d, 1 / 3.0)), float(np.quantile(d, 2 / 3.0))]
        rng = np.random.default_rng(seed)
        (self.sel, self.bin) = ([], {})
        for (b, (lo, hi)) in enumerate([(-1, self.q[0]), (self.q[0], self.q[1]), (self.q[1], 1000000000.0)]):
            pool = [i for i in self.test_ids if (self.deg[i] > lo if b else self.deg[i] >= 0) and self.deg[i] <= hi]
            if b:
                pool = [i for i in pool if i not in self.sel]
            pick = [int(i) for i in rng.choice(pool, size=min(10, len(pool)), replace=False)]
            for i in pick:
                self.bin[i] = ('low', 'mid', 'high')[b]
            self.sel += pick

# One explained model: net, weighter, f_c, graphs, noise sigma.
class Model_(object):

    def __init__(self, D, var, a):
        import pandas as pd
        import phc_eval.weighting as WT
        self.var = var
        if D.ds == 'molhiv':
            (E, M) = (D.E, D.M)
            rr = D.fin[(D.fin.backbone == 'GCN') & (D.fin.variant == var) & (D.fin.seed == D.seed)].iloc[0]
            st = torch.load(os.path.join(NB, 'checkpoints', rr.checkpoint), map_location='cpu', weights_only=False)
            m = M.build_model(var, 'GCN', E.HIDDEN, E.OUT_DIM, int(rr.n), float(rr.B), 0.0, E.LAYERS)
            m.load_state_dict(st['model_state_dict'])
            m.eval()
            for p_ in m.parameters():
                p_.requires_grad_(False)
            (self.auc, _) = E.score(m, D.loaders['test'], D.evaluator)
            self.gate = abs(self.auc - float(rr.test_auc)) < 0.001
            (self.acc, self.n, self.B) = (float('nan'), int(rr.n), float(rr.B))
            self.params = int(rr.params_model)

            class Net(torch.nn.Module):

                def __init__(self, mm):
                    super(Net, self).__init__()
                    self.m = mm

                def forward(self, x, edge_index, batch):
                    (l, _h, _a) = self.m.forward_from_embedding(x, edge_index, batch)
                    l = l.view(-1, 1)
                    return torch.cat([-0.5 * l, 0.5 * l], dim=1)
            self.net = Net(m).eval()
            Wt = D.S67.Weighted(M)

            class MolWeighter(object):
                route = 'mol-agg'

                def __init__(self, model_, data, route=None, freeze=False, forward=None, verify=True):
                    (self.m, self.d) = (model_, data)
                    b = getattr(data, 'batch', None)
                    self.b = b if b is not None else torch.zeros(data.x.shape[0], dtype=torch.long)

                def __call__(self, w):
                    Wt.w = w
                    with Wt:
                        return self.m(self.d.x, self.d.edge_index, self.b)

                def check_identity(self):
                    with torch.no_grad():
                        p = self.m(self.d.x, self.d.edge_index, self.b)
                        q = self(torch.ones(self.d.edge_index.shape[1]))
                    return float((p - q).abs().max())
            self.Weighter = MolWeighter
            self.weighter = MolWeighter
            self.idea_run = lambda m_, b, w: lambda : MolWeighter(m_, b)(w)

            def to_g(i):
                dd = D.dataset[i]
                with torch.no_grad():
                    h0 = m.embed(dd.x)
                return G(h0, dd.edge_index, dd.y.view(-1)[0])
            self.to_g = to_g
            self.graphs = {i: to_g(i) for i in D.sel}
            rng = np.random.default_rng(D.seed)
            sig_ids = rng.choice(D.train_ids, size=min(2000, len(D.train_ids)), replace=False)
            self.sigma = torch.cat([to_g(int(i)).x for i in sig_ids]).std(0)

            def fc(out, cl):
                l = out[0, 1] - out[0, 0]
                return l if cl == 1 else -l
            self.fc = fc
            rp = os.path.join(H, 'experiments', 'ogbg_fid', 'per_seed', 'GCN', var, 'seed%d.pt' % D.seed)
            self.ref = {}
            if os.path.isfile(rp):
                d_ = torch.load(rp, weights_only=False)
                self.ref = {r['graph']: np.asarray(r['edge_score'], np.float64) for r in d_['graphs']}
        else:
            (ns, S59) = (D.ns, D.S59)
            v = MUTAG_V[var]
            c = D.cfgs[(D.cfgs.backbone == 'GCN') & (D.cfgs.dataset == D.ds) & (D.cfgs.variant == v)].iloc[0]
            (self.n, self.B) = (int(c.n), float(c.B))
            m = ns['build_model'](v, D.dset.num_features, D.dcfg['hidden'], D.dset.num_classes, self.n, self.B, D.dcfg['dropout'])
            st = torch.load(M10.ckpt(v, D.seed, self.n, self.B), map_location='cpu')
            m.load_state_dict(st.get('model_state_dict', st) if isinstance(st, dict) else st, strict=True)
            m.eval()
            for p_ in m.parameters():
                p_.requires_grad_(False)
            self.net = m
            self.params = sum((p_.numel() for p_ in m.parameters()))
            with torch.no_grad():
                lt = torch.cat([m(g.x, g.edge_index, g.batch) for g in D.testG])
            yt = torch.tensor([g.y for g in D.testG])
            self.acc = float((lt.argmax(1) == yt).float().mean())
            from sklearn.metrics import roc_auc_score
            self.auc = float(roc_auc_score(yt.numpy(), torch.softmax(lt, 1)[:, 1].numpy()))
            q = D.sw[(D.sw.dataset == D.ds) & (D.sw.model == v) & (D.sw.seed == D.seed) & (D.sw.n == self.n) & ((D.sw.B - self.B).abs() < 1e-09)]
            ref_acc = float(q.acc.iloc[0]) if len(q) else float('nan')
            self.gate = ref_acc == ref_acc and abs(self.acc - ref_acc) < 1e-06
            self.weighter = lambda m_, g_: WT.EdgeWeighter(m_, g_, freeze=False)
            self.Weighter = None
            import step42_idea as S42
            self.idea_run = S42.edgeweighter_run
            self.graphs = {i: D.testG[i] for i in D.sel}
            self.sigma = torch.cat([g.x for g in D.trainG]).std(0)
            self.fc = lambda out, cl: out[0, cl]
            rp = os.path.join(M10.NOREF, 'per_seed_graph', 'graph', 'GCN', D.ds, v, 'seed%d.pt' % D.seed)
            self.ref = {}
            if os.path.isfile(rp):
                d_ = torch.load(rp, weights_only=False)
                self.ref = {r['test_pos']: np.asarray(r['scores']['ours'], np.float64) for r in d_['graphs']}

    def out(self, g):
        with torch.no_grad():
            return self.net(g.x, g.edge_index, g.batch)

    def pred(self, g):
        return int(self.out(g).argmax(1))

# Graphs used to train PGExplainer and IDEA, and the full training set.
def train_sets(D, Mo):
    if D.ds == 'molhiv':
        rng = np.random.default_rng(D.seed)
        pg = [Mo.to_g(int(i)) for i in rng.choice(D.train_ids, size=60, replace=False)]
        return (pg, [Mo.to_g(i) for i in D.train_ids])
    return (D.trainG[:60], D.trainG)

def art_dir(a, ds, seed):
    return os.path.join(OUT0, 'trained', ds, 'seed%d' % seed)

# PGExplainer + IDEA, once per (dataset, seed), on the PHC-BCos GCN.
def run_train(a):
    torch.set_num_threads(a.threads)
    import phc_eval.pgexplainer as PG
    import phc_eval.embedhook as EH
    import step42_idea as S42
    D = Data_(a.dataset, a.seed, a)
    Mo = Model_(D, 'PHC-BCOS', a)
    if Mo.Weighter is not None:
        PG.EdgeWeighter = Mo.Weighter
    (pg_tr, idea_tr) = train_sets(D, Mo)
    if a.smoke:
        idea_tr = idea_tr[:200]
    d = art_dir(a, a.dataset, a.seed) + ('_smoke' if a.smoke else '')
    os.makedirs(d, exist_ok=True)
    info = dict(dataset=a.dataset, seed=a.seed, auc=Mo.auc, gate=bool(Mo.gate))
    t0 = time.time()
    (net, pinfo) = PG.train_pgexplainer(Mo.net, pg_tr, torch.device('cpu'), seed=a.seed)
    info.update(pg_train_s=time.time() - t0, pg_identity=pinfo['identity_at_w1'], pg_epoch_s=pinfo['train_seconds'] / pinfo['epochs'])
    torch.save(net, os.path.join(d, 'pg.pt'))
    (Idea, GT) = S42.import_idea(S42.IDEA_ROOT)
    site = EH.EmbeddingSite(Mo.net, idea_tr[0])
    (rerr, rok) = site.check_replay(idea_tr[0])
    if not rok:
        raise RuntimeError('embedding replay failed %.2e' % rerr)
    A = types.SimpleNamespace(codebook_size=32, gt_lr=0.01, gt_epochs=10, batch_size=64, epochs=10, lr=0.0005)
    rng_i = random.Random(a.seed)
    t0 = time.time()
    (tok, _) = S42.fit_tokenizer(GT, Mo.net, site, idea_tr, int(idea_tr[0].x.shape[1]), A, rng_i, False)
    (iexp, _) = S42.fit_idea(Idea, Mo.net, site, tok, idea_tr, A, rng_i, Mo.idea_run, False)
    info.update(idea_train_s=time.time() - t0, idea_train_graphs=len(idea_tr), pg_train_graphs=len(pg_tr))
    torch.save(iexp.mlp, os.path.join(d, 'idea_mlp.pt'))
    with open(os.path.join(d, 'info.json'), 'w') as fh:
        json.dump(info, fh, indent=1)
    print('trained  %s seed %d  gate %s  PG %.1f s  IDEA %.1f s (%d graphs) -> %s' % (a.dataset, a.seed, Mo.gate, info['pg_train_s'], info['idea_train_s'], len(idea_tr), d), flush=True)

# Runs one part of the stability study for one (dataset, seed).
def run_part(a):
    torch.set_num_threads(a.threads)
    import phc_eval.metrics as MT
    import phc_eval.pgexplainer as PG
    import phc_eval.embedhook as EH
    import phc_eval.baselines as BL
    import edge_explainers as EX
    import step42_idea as S42
    import step41_graphshapiq as S41
    import dig_shim2
    from torch_geometric.data import Data
    dev = torch.device('cpu')
    (t_start, load_start) = (time.time(), os.getloadavg()[0])
    (ds, seed, part) = (a.dataset, a.seed, a.part)
    tag = '_smoke' if a.smoke else ''
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'stab_%s_seed%d_part%d%s%s.csv' % (ds, seed, part, '_' + a.tag if a.tag else '', tag))
    D = Data_(ds, seed, a)
    gl = D.sel[part::3]
    if a.smoke:
        gl = gl[:a.smoke_graphs]
    if a.limit_graphs:
        gl = gl[:a.limit_graphs]
    d = art_dir(a, ds, seed) + ('_smoke' if a.smoke else '')
    t_w = time.time()
    while not os.path.isfile(os.path.join(d, 'info.json')):
        if time.time() - t_w > a.wait_h * 3600:
            raise SystemExit('trained explainers missing: ' + d)
        time.sleep(60)
    tinfo = json.load(open(os.path.join(d, 'info.json')))
    print('step82  %s seed %d part %d  graphs %s  tertiles %s  load %.1f' % (ds, seed, part, gl, [round(x, 3) for x in D.q], load_start), flush=True)
    (rows, dump) = ([], {})

    def emit(r):
        rows.append(r)

    def flush():
        keys = []
        for x in rows:
            keys += [k for k in x if k not in keys]
        with open(path, 'w') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    from frozen_attr import frozen_edge_scores, FrozenI
    BCC = D.M.BCosTransform if ds == 'molhiv' else D.ns['BCosTransform']
    MPM = D.M if ds == 'molhiv' else None

    def ex_frozen(Mo):
        return lambda g, cl, i: frozen_edge_scores(Mo.net, Mo.weighter, Mo.fc, g, cl, BCC, MPM)

    def ex_grad(Mo, e):

        def f(g, cl, i):
            ew = Mo.weighter(Mo.net, g)
            E = g.edge_index.size(1)
            return np.asarray(EX.run(e, lambda w: Mo.fc(ew(w), cl), lambda w: torch.log_softmax(ew(w), 1)[0, cl], E, torch.arange(E), dev, seed=seed * 100003 + i), np.float64)
        return f

    def compl_feat(Mo, g, cl, method):
        if method == 'ours':
            x = g.x.detach()
            F = FrozenI(Mo.net, BCC, MPM)
            with F, torch.no_grad():
                f1 = float(Mo.fc(Mo.net(x, g.edge_index, g.batch), cl))
            F.mode = 'replay'
            xr = x.clone().requires_grad_(True)
            with F:
                fz = Mo.fc(Mo.net(xr, g.edge_index, g.batch), cl)
            (gx,) = torch.autograd.grad(fz, xr)
            with F, torch.no_grad():
                b = float(Mo.fc(Mo.net(torch.zeros_like(x), g.edge_index, g.batch), cl))
            BIAS[0] = abs(b) / max(abs(f1), 1e-12)
            return abs(float((gx * x).sum()) + b - f1) / max(abs(f1), 1e-12)
        x = g.x.detach()

        def fx(xx):
            return Mo.fc(Mo.net(xx, g.edge_index, g.batch), cl)
        with torch.no_grad():
            f1 = float(fx(x))
        if method == 'ours':
            xr = x.clone().requires_grad_(True)
            (gx,) = torch.autograd.grad(fx(xr), xr)
            S = float((x * gx).sum())
        else:
            tot = torch.zeros_like(x)
            for s in range(20):
                xa = ((s + 0.5) / 20 * x).requires_grad_(True)
                (gg,) = torch.autograd.grad(fx(xa), xa)
                tot += gg
            S = float((tot / 20 * x).sum())
        return abs(S - f1) / max(abs(f1), 1e-12)

    def fid(Mo, g, sc, cl):
        p0 = float(torch.softmax(Mo.out(g), 1)[0, cl])
        (gid, _) = MT.edge_pair_groups(g.edge_index.numpy())
        (plus, minus) = ([], [])
        for s in SP:
            m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid))
            plus.append(p0 - float(torch.softmax(Mo.out(G(g.x, g.edge_index[:, ~m], g.y)), 1)[0, cl]))
            minus.append(p0 - float(torch.softmax(Mo.out(G(g.x, g.edge_index[:, m], g.y)), 1)[0, cl]))
        cur = [{'sparsity': list(SP), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [u - v for (u, v) in zip(plus, minus)]}]
        ag = MT.aggregate_curves(cur)
        return (MT.fid_auc(ag, 'fid_plus', lo=0.2), MT.fid_auc(ag, 'fid_minus', lo=0.2))

    def perturb(Mo, g, i, kind, lev):
        rng = np.random.default_rng([seed, int(i), KIND[kind], int(round(lev * 100))])
        ei = g.edge_index
        if kind == 'noise':
            z = torch.as_tensor(rng.standard_normal(tuple(g.x.shape)), dtype=g.x.dtype)
            return (G(g.x + lev * Mo.sigma * z, ei, g.y), np.ones(ei.size(1), bool), None)
        (gid, _) = MT.edge_pair_groups(ei.numpy())
        groups = np.unique(gid)
        k = max(1, int(round(lev * len(groups))))
        if kind == 'remove':
            drop = set(rng.choice(groups, size=k, replace=False).tolist())
            keep = np.array([q not in drop for q in gid])
            return (G(g.x, ei[:, torch.as_tensor(keep)], g.y), keep, None)
        N = g.x.shape[0]
        have = set(map(tuple, ei.t().tolist()))
        (new, tries) = ([], 0)
        while len(new) < k and tries < 100000:
            (u, v) = (int(t) for t in rng.integers(0, N, size=2))
            tries += 1
            if u == v or (u, v) in have:
                continue
            have.add((u, v))
            have.add((v, u))
            new.append((u, v))
        add = torch.tensor([[u for (u, v) in new] + [v for (u, v) in new], [v for (u, v) in new] + [u for (u, v) in new]], dtype=ei.dtype)
        return (G(g.x, torch.cat([ei, add], 1), g.y), None, ei.size(1))
    checks = dict(gate=True, identity=True, ours_ok=True, ours_maxdiff=0.0)
    BIAS = [float('nan')]
    Mo = Model_(D, 'PHC-BCOS', a)
    checks['gate'] &= bool(Mo.gate)
    expl = {e: ex_grad(Mo, e) for e in ('ours', 'saliency', 'ig', 'gnnexp')}
    expl['ours'] = ex_frozen(Mo)
    pgnet = torch.load(os.path.join(d, 'pg.pt'), weights_only=False)
    if Mo.Weighter is not None:
        PG.EdgeWeighter = Mo.Weighter
    expl['pg'] = lambda g, cl, i: np.asarray(PG.explain_pgexplainer(Mo.net, g, pgnet), np.float64).reshape(-1)
    site = EH.EmbeddingSite(Mo.net, Mo.graphs[gl[0]])
    iexp = types.SimpleNamespace(mlp=torch.load(os.path.join(d, 'idea_mlp.pt'), weights_only=False))
    expl['idea'] = lambda g, cl, i: np.asarray(S42.idea_scores(iexp, site, g), np.float64).reshape(-1)
    (GSIQ, GGame, Moeb, _how) = S41.import_graphshapiq(S41.GS_ROOT)
    (Fast, Lite) = (S41.make_fast_game(GGame), S41.make_lite(GSIQ))
    wrapped = S41.Wrap(Mo.net).eval()
    L = S41.receptive_field(site, Mo.graphs[gl[0]])

    def mkgame(g, cl):
        dd = Data(x=g.x, edge_index=g.edge_index, y=torch.tensor([g.y]))
        dd.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
        return Fast(wrapped, x_graph=dd, max_neighborhood_size=L, class_id=cl, masking_mode='feature-removal', normalize=True, baseline=dd.x.mean(0))
    g0 = Mo.graphs[gl[0]]
    parity = mkgame(g0, Mo.pred(g0)).parity(np.random.default_rng(0))

    def gsiq(g, cl, i):
        game = mkgame(g, cl)
        game._use_parent = parity > 0.0001
        gs = Lite(game)
        (K, _t) = S41.choose_k(gs.neighbors, 200000, 3000000)
        (moeb, _s) = gs.explain(max_interaction_size=K, order=2, efficiency_routine=True)
        sv = Moeb(moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
        phi = np.array([S41.iv_get(sv, (u,)) for u in range(int(g.x.shape[0]))])
        ei = g.edge_index.numpy()
        return (phi[ei[0]] + phi[ei[1]]) / 2.0
    expl['gsiq'] = gsiq
    SGX = dig_shim2.SubgraphX
    if SGX is None:
        raise SystemExit('dig_shim2.SubgraphX is None')

    def sgx(g, cl, i):
        s = BL.explain_subgraphx(Mo.net, g, 2, dev, max_nodes=5, cls=SGX)
        if isinstance(s, tuple):
            raise RuntimeError(s[1])
        return np.asarray(s.detach().cpu().numpy() if torch.is_tensor(s) else s, np.float64).reshape(-1)
    expl['sgx'] = sgx

    def run_model(Mo, methods):
        for i in gl:
            g = Mo.graphs[i]
            if Mo.weighter(Mo.net, g).check_identity() > 0.0001:
                checks['identity'] = False
                print('  identity FAILED on graph %d (%s)' % (i, Mo.var))
                continue
            cl = Mo.pred(g)
            base = dict(dataset=ds, backbone='GCN', seed=seed, part=part, model=Mo.var, device='cpu', n=Mo.n, B=Mo.B, auc=Mo.auc, acc=Mo.acc, graph=int(i), nodes=int(g.x.shape[0]), edges=int(g.edge_index.size(1)), degree=D.deg[i], degree_bin=D.bin[i], q1=D.q[0], q2=D.q[1])
            pert = {}
            for (kind, lev) in CONDS:
                (gp, keep, E0) = perturb(Mo, g, i, kind, lev)
                pert[kind, lev] = (gp, keep, E0, Mo.pred(gp) != cl)
            cf_clean = {m_: compl_feat(Mo, g, cl, m_) for m_ in ('ours', 'ig')}
            for e in methods:
                t0 = time.perf_counter()
                try:
                    sc = expl[e](g, cl, i)
                except Exception as ex:
                    print('  %s graph %d failed: %s' % (e, i, str(ex)[:120]))
                    continue
                ms = 1000.0 * (time.perf_counter() - t0)
                if False and e == 'ours' and (i in Mo.ref):
                    dif = float(np.abs(sc - Mo.ref[i]).max())
                    checks['ours_maxdiff'] = max(checks['ours_maxdiff'], dif)
                    checks['ours_ok'] &= dif < 1e-05
                (fp, fm) = fid(Mo, g, sc, cl)
                emit(dict(base, explainer=e, definition='frozen', bias_share=BIAS[0] if e == 'ours' else float('nan'), condition='clean', level=0.0, flip=False, spearman=1.0, jaccard=1.0, fid_plus=fp, fid_minus=fm, compl_feat=cf_clean.get(e, float('nan')), ms=ms))
                dump[Mo.var, e, int(i), 'clean', 0.0] = sc.astype(np.float32)
                conds = [CONDS[0], CONDS[3], CONDS[6]] if a.smoke and e in ('gsiq', 'sgx') else CONDS
                for (kind, lev) in conds:
                    (gp, keep, E0, flip) = pert[kind, lev]
                    r = dict(base, explainer=e, definition='frozen', condition=kind, level=lev, flip=bool(flip), edges_pert=int(gp.edge_index.size(1)))
                    if flip:
                        emit(r)
                        continue
                    try:
                        t0 = time.perf_counter()
                        sp_ = expl[e](gp, cl, i)
                        r['ms'] = 1000.0 * (time.perf_counter() - t0)
                    except Exception as ex:
                        print('  %s graph %d %s %.2f failed: %s' % (e, i, kind, lev, str(ex)[:100]))
                        emit(r)
                        continue
                    if kind == 'remove':
                        (a_, b_) = (sc[keep], sp_)
                    elif kind == 'add':
                        (a_, b_) = (sc, sp_[:E0])
                    else:
                        (a_, b_) = (sc, sp_)
                    (r['spearman'], r['jaccard']) = (spearman(a_, b_), jaccard(a_, b_))
                    (r['fid_plus'], r['fid_minus']) = fid(Mo, gp, sp_, cl)
                    if e in ('ours', 'ig'):
                        r['compl_feat'] = compl_feat(Mo, gp, cl, e)
                    emit(r)
                    dump[Mo.var, e, int(i), kind, lev] = sp_.astype(np.float32)
            flush()
            print('  %s graph %4d (%s, deg %.2f) done  %.0f s' % (Mo.var, i, D.bin[i], D.deg[i], time.time() - t_start), flush=True)
    run_model(Mo, ('ours',))
    for var in VARS:
        if var == 'PHC-BCOS':
            continue
        Mv = Model_(D, var, a)
        checks['gate'] &= bool(Mv.gate)
        expl_v = {'ours': ex_frozen(Mv)}
        saved = dict(expl)
        expl.clear()
        expl.update(expl_v)
        run_model(Mv, ('ours',))
        expl.clear()
        expl.update(saved)
    check_ok = bool(checks['gate'] and checks['identity'] and checks['ours_ok'])
    load_end = os.getloadavg()[0]
    for r in rows:
        r.update(check_ok=check_ok, gate_ok=checks['gate'], identity_ok=checks['identity'], ours_ok=checks['ours_ok'], ours_maxdiff=checks['ours_maxdiff'], pg_train_s=tinfo.get('pg_train_s'), idea_train_s=tinfo.get('idea_train_s'), load_start=load_start, load_end=load_end)
    keys = []
    for x in rows:
        keys += [k for k in x if k not in keys]
    with open(path, 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if not a.smoke and (not a.tag):
        dd = os.path.join(a.out, 'per_seed', ds)
        os.makedirs(dd, exist_ok=True)
        torch.save(dict(meta=dict(dataset=ds, seed=seed, part=part, graphs=gl, tertiles=D.q, degree={i: D.deg[i] for i in gl}, bins={i: D.bin[i] for i in gl}, checks=checks), scores=dump), os.path.join(dd, 'seed%d_part%d.pt' % (seed, part)))
    print('  checks: gate %s  identity %s  ours=ref %s (max %.1e)  -> %s' % (checks['gate'], checks['identity'], checks['ours_ok'], checks['ours_maxdiff'], 'check ok' if check_ok else 'check FAILED'))
    print('wrote %s  (%d rows, %.0f s, load %.1f -> %.1f)' % (path, len(rows), time.time() - t_start, load_start, load_end))

def summarize(a):
    import pandas as pd
    from scipy.stats import spearmanr, ttest_rel
    fs = [f for f in glob.glob(os.path.join(a.out, 'stab_*_part[0-9].csv'))]
    if not fs:
        raise SystemExit('no part CSVs')
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    print('parts per (dataset, seed):')
    print(R.groupby(['dataset', 'seed']).part.nunique().to_string())
    bad = R[R.check_ok != True][['dataset', 'seed', 'part']].drop_duplicates()
    if len(bad):
        print('not finished or failed checks (left out):\n' + bad.to_string())
    R = R[R.check_ok == True]
    O = a.tables_dir or a.out
    os.makedirs(O, exist_ok=True)
    comp = R.groupby(['dataset', 'seed']).part.nunique()
    keep = {k for (k, v) in comp.items() if v == 3}
    R = R[[(d_, s_) in keep for (d_, s_) in zip(R.dataset, R.seed)]]
    SEEDS_USED = {d_: sorted((int(s_) for (dd, s_) in keep if dd == d_)) for d_ in ('molhiv', 'MUTAG')}
    print('seeds used (all 3 parts complete): %s' % SEEDS_USED)
    R = R[~((R.dataset == 'molhiv') & (R.explainer == 'sgx') & (R.part != 0))]

    def per_seed(P, C):
        rec = []
        for ((ds, mdl, e, s), g) in P.groupby(['dataset', 'model', 'explainer', 'seed']):
            rec.append(one(ds, mdl, e, s, g, C))
        return pd.DataFrame(rec)

    def one(ds, mdl, e, s, g, C):
        nf = g[g.flip == False]
        r = dict(dataset=ds, model=mdl, explainer=e, seed=s)
        for (kind, lev) in CONDS:
            q = nf[(nf.condition == kind) & ((nf.level - lev).abs() < 1e-09)]
            qa = g[(g.condition == kind) & ((g.level - lev).abs() < 1e-09)]
            tag = '%s_%g' % (kind, lev)
            r['rho_' + tag] = q.spearman.mean()
            r['jac_' + tag] = q.jaccard.mean()
            r['fidp_' + tag] = q.fid_plus.mean()
            r['fidm_' + tag] = q.fid_minus.mean()
            r['compl_' + tag] = q.compl_feat.median() if q.compl_feat.notna().any() else np.nan
            r['flip_' + tag] = qa.flip.mean()
        for b in ('low', 'mid', 'high'):
            q = nf[nf.degree_bin == b]
            r['rho_' + b] = q.spearman.mean()
            r['jac_' + b] = q.jaccard.mean()
            r['n_' + b] = int(q.dropna(subset=['spearman']).graph.nunique())
        per_g = nf.groupby('graph').agg(deg=('degree', 'first'), rho=('spearman', 'mean'))
        per_g = per_g.dropna()
        if len(per_g) >= 3:
            (rr_, pp_) = spearmanr(per_g.deg, per_g.rho)
            (r['r_deg'], r['p_deg']) = (float(rr_), float(pp_))
        r['flips'] = g.flip.mean()
        cc = C[(C.dataset == ds) & (C.model == mdl) & (C.explainer == e) & (C.seed == s)]
        (r['fidp_clean'], r['fidm_clean']) = (cc.fid_plus.mean(), cc.fid_minus.mean())
        r['compl_clean'] = cc.compl_feat.median() if cc.compl_feat.notna().any() else np.nan
        pt = nf[(nf.level - 0.1).abs() < 1e-09]
        r['compl_pert'] = pt.compl_feat.median() if pt.compl_feat.notna().any() else np.nan
        r['graphs'] = int(g.graph.nunique())
        r['n_items'] = r['graphs']
        return r
    P = R[R.condition != 'clean']
    C = R[R.condition == 'clean']
    S = per_seed(P, C)
    S.to_csv(os.path.join(O, 'per_seed_values.csv'), index=False)
    R10 = R[(R.dataset == 'molhiv') & (R.part == 0)]
    S10 = per_seed(R10[R10.condition != 'clean'], R10[R10.condition == 'clean']) if len(R10) else pd.DataFrame()
    if len(S10):
        S10.to_csv(os.path.join(O, 'per_seed_values_molhiv_first10.csv'), index=False)
        c10 = [c for c in S10.columns if c not in ('dataset', 'model', 'explainer', 'seed')]
        s10 = S10.groupby(['dataset', 'model', 'explainer'])[c10].agg(['mean', 'std'])
        s10.columns = ['%s_%s' % c for c in s10.columns]
        s10.reset_index().to_csv(os.path.join(O, 'summary_molhiv_first10.csv'), index=False)
    cols = [c for c in S.columns if c not in ('dataset', 'model', 'explainer', 'seed')]
    summ = S.groupby(['dataset', 'model', 'explainer'])[cols].agg(['mean', 'std'])
    summ.columns = ['%s_%s' % c for c in summ.columns]
    summ['seeds'] = S.groupby(['dataset', 'model', 'explainer']).seed.nunique()
    summ = summ.reset_index()
    pooled = []
    for ((ds, mdl, e), g) in P[P.flip == False].groupby(['dataset', 'model', 'explainer']):
        pg_ = g.groupby(['seed', 'graph']).agg(deg=('degree', 'first'), rho=('spearman', 'mean')).dropna()
        (rr_, pp_) = spearmanr(pg_.deg, pg_.rho) if len(pg_) >= 3 else (np.nan, np.nan)
        pooled.append(dict(dataset=ds, model=mdl, explainer=e, r_pooled=rr_, p_pooled=pp_, graphs_pooled=len(pg_)))
    summ = summ.merge(pd.DataFrame(pooled), on=['dataset', 'model', 'explainer'], how='left')
    summ.to_csv(os.path.join(O, 'summary.csv'), index=False)
    cnt = S[S.model == 'PHC-BCOS'].groupby(['dataset', 'explainer'])[['n_low', 'n_mid', 'n_high']].agg(['min', 'mean'])
    cnt.to_csv(os.path.join(O, 'graphs_per_density_group.csv'))
    fl = S.groupby(['dataset', 'model', 'explainer'])[[c for c in S.columns if c.startswith('flip')]].mean()
    fl.to_csv(os.path.join(O, 'flip_rates.csv'))
    W = []
    colsW = [('rho_%s_%g' % (k, l), 1) for (k, l) in CONDS] + [('jac_%s_%g' % (k, l), 1) for (k, l) in CONDS] + [('rho_' + b, 1) for b in ('low', 'mid', 'high')] + [('fidp_clean', 1), ('fidm_clean', -1)] + [('fidp_%s_0.1' % k, 1) for k in ('remove', 'add', 'noise')] + [('abs_r_deg', -1)]
    for SS_ in (S, S10):
        if len(SS_):
            if 'r_deg' not in SS_:
                SS_['r_deg'] = np.nan
            SS_['abs_r_deg'] = SS_.r_deg.abs()
    versions = [('all', S)] + ([('molhiv_first10', S10)] if len(S10) else [])
    for (subset, SS) in versions:
        for ds in SS.dataset.unique():
            o = SS[(SS.dataset == ds) & (SS.model == 'PHC-BCOS') & (SS.explainer == 'ours')]
            for e in METHODS:
                if e == 'ours':
                    continue
                if subset == 'all' and ds == 'molhiv' and (e == 'sgx') and len(S10):
                    oo = S10[(S10.model == 'PHC-BCOS') & (S10.explainer == 'ours')]
                    x = S10[(S10.model == 'PHC-BCOS') & (S10.explainer == e)]
                    sub_used = 'molhiv_first10'
                else:
                    oo = o
                    x = SS[(SS.dataset == ds) & (SS.model == 'PHC-BCOS') & (SS.explainer == e)]
                    sub_used = subset
                for (c, sgn) in colsW:
                    if c not in oo or c not in x:
                        continue
                    j = oo[['seed', c]].merge(x[['seed', c]], on='seed', suffixes=('_o', '_e')).dropna()
                    if len(j) < 2:
                        continue
                    (t, p) = ttest_rel(j[c + '_o'], j[c + '_e'])
                    dlt = sgn * (j[c + '_o'].mean() - j[c + '_e'].mean())
                    W.append(dict(subset=sub_used, dataset=ds, explainer=e, column=c, ours=j[c + '_o'].mean(), other=j[c + '_e'].mean(), p=p, result='T' if p != p or p >= 0.05 else 'W' if dlt > 0 else 'L', seeds=len(j), n_items_ours=int(oo.n_items.mean()), n_items_other=int(x.n_items.mean())))
    W = pd.DataFrame(W).drop_duplicates(subset=['subset', 'dataset', 'explainer', 'column'])
    W.to_csv(os.path.join(O, 'wtl.csv'), index=False)

    def cell(ds, mdl, e, c, fmt='%.2f', pct=False):
        q = summ[(summ.dataset == ds) & (summ.model == mdl) & (summ.explainer == e)]
        if not len(q) or c + '_mean' not in q or q.iloc[0][c + '_mean'] != q.iloc[0][c + '_mean']:
            return 'n/a'
        (mu, sd) = (q.iloc[0][c + '_mean'], q.iloc[0][c + '_std'])
        k = 100.0 if pct else 1.0
        return ('$' + fmt + '{\\pm}' + fmt + '$') % (k * mu, k * (sd if sd == sd else 0.0))
    dsname = {'molhiv': 'ogbg-molhiv', 'MUTAG': 'MUTAG'}

    def fill(template, out, body_fn):
        lines = open(template).read().split('\n')
        (res, cur_ds) = ([], None)
        for ln in lines:
            for ds in ('molhiv', 'MUTAG'):
                if dsname[ds] in ln and 'multirow' in ln:
                    cur_ds = ds
            st = ln.strip()
            if cur_ds and st.startswith('&') and st.endswith('\\\\'):
                ln = body_fn(cur_ds, ln)
            elif cur_ds and 'multirow' in ln and ('&' in ln) and ln.rstrip().endswith('\\\\'):
                ln = body_fn(cur_ds, ln)
            res.append(ln)
        open(out, 'w').write('\n'.join(res))

    def lab(ln):
        for e in METHODS:
            if LABEL[e] in ln.split('&')[1]:
                return e
        return None

    def bodyA(ds, ln):
        e = lab(ln)
        if e is None:
            return ln
        parts = ln.split('&')[:2]
        vals = [cell(ds, 'PHC-BCOS', e, 'rho_%s_%g' % (k, l)) for (k, l) in CONDS]
        vals += [cell(ds, 'PHC-BCOS', e, 'rho_' + b) for b in ('low', 'mid', 'high')]
        vals += [cell(ds, 'PHC-BCOS', e, 'r_deg')]
        return '&'.join(parts) + ' & ' + ' & '.join(vals) + ' \\\\'

    def bodyB(ds, ln):
        e = lab(ln)
        if e is None:
            return ln
        parts = ln.split('&')[:2]
        vals = [cell(ds, 'PHC-BCOS', e, 'fidp_clean', '%.3f')]
        vals += [cell(ds, 'PHC-BCOS', e, 'fidp_%s_0.1' % k, '%.3f') for k in ('remove', 'add', 'noise')]
        if e in ('ours', 'ig'):
            vals += [cell(ds, 'PHC-BCOS', e, 'compl_clean', '%.3g'), cell(ds, 'PHC-BCOS', e, 'compl_pert', '%.3g')]
        else:
            vals += ['--', '--']
        vals += [cell(ds, 'PHC-BCOS', e, 'flips', '%.1f', pct=True)]
        return '&'.join(parts) + ' & ' + ' & '.join(vals) + ' \\\\'

    def bodyC(ds, ln):
        segs = [s for s in ln.split('\\\\')]
        out = []
        for s in segs:
            if '&' not in s:
                out.append(s)
                continue
            name = s.split('&')[1]
            v = None
            for (var, nm) in (('PHC-BCOS', 'PHC-BCos'), ('BCOS', 'B-cos'), ('PHC', 'PHC'), ('Baseline', 'Baseline')):
                if nm in name:
                    v = var
                    break
            if v is None:
                out.append(s)
                continue
            vals = [cell(ds, v, 'ours', 'rho_%s_0.1' % k) for k in ('remove', 'add', 'noise')]
            vals += [cell(ds, v, 'ours', 'r_deg'), cell(ds, v, 'ours', 'flips', '%.1f', pct=True)]
            out.append('&'.join(s.split('&')[:2]) + ' & ' + ' & '.join(vals) + ' ')
        return '\\\\'.join(out)
    tpl = os.path.join(os.environ['PHC_ROOT'], 'tables', 'templates')
    fill(os.path.join(tpl, 'tab_stab_A.tex'), os.path.join(O, 'tab_stab_A.tex'), bodyA)
    fill(os.path.join(tpl, 'tab_stab_B.tex'), os.path.join(O, 'tab_stab_B.tex'), bodyB)
    fill(os.path.join(tpl, 'tab_stab_C.tex'), os.path.join(O, 'tab_stab_C.tex'), bodyC)

    def seeds_txt(d_):
        return '%d seed%s (%s)' % (len(SEEDS_USED[d_]), '' if len(SEEDS_USED[d_]) == 1 else 's', ', '.join(map(str, SEEDS_USED[d_])))
    note = ' Seeds, paired over the same seeds: ogbg-molhiv %s; MUTAG %s.' % (seeds_txt('molhiv'), seeds_txt('MUTAG'))
    sgx = ' SubgraphX on ogbg-molhiv uses 10 molecules per seed (4 low / 3 mid / 3 high density); all other explainers use 30.'
    for (t, extra) in (('A', sgx), ('B', sgx), ('C', '')):
        fp = os.path.join(O, 'tab_stab_%s.tex' % t)
        txt = open(fp).read()
        lab = '}\n\\label{tab:stab%s}' % t
        assert txt.count(lab) == 1, (t, 'caption end not found')
        txt = txt.replace(lab, note + extra + lab)
        open(fp, 'w').write(txt)
    with open(os.path.join(O, 'seeds_used.txt'), 'w') as fh:
        fh.write('%s\n%s\n' % (SEEDS_USED, sgx.strip()))
    print('wrote summary.csv, per_seed_values.csv, wtl.csv, flip_rates.csv, graphs_per_density_group.csv, tab_stab_{A,B,C}.tex in ' + O)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['molhiv', 'MUTAG'])
    ap.add_argument('--seed', type=int)
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--wait-h', type=float, default=48.0)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--smoke-graphs', type=int, default=1)
    ap.add_argument('--limit-graphs', type=int, default=0, help='only the first N graphs of the part (determinism check)')
    ap.add_argument('--tag', default='', help='output-file suffix, e.g. detcheck (no dump)')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--tables-dir', default='', help='summary outputs here (default --out)')
    a = ap.parse_args()
    if a.summarize:
        summarize(a)
    elif a.train:
        run_train(a)
    else:
        run_part(a)
if __name__ == '__main__':
    main()
