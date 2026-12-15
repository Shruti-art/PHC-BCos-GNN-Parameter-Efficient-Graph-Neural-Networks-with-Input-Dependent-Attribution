# B sweep: edge Fid of one ogbg-molhiv point (exact split, 200 molecules).

from __future__ import print_function
import argparse
import csv
import glob
import math
import os
import hashlib
CODE_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
import random
import sys
import time
import types
import numpy as np
sys.path.insert(0, os.environ['PHC_ROOT'])
import proteins10_paths as P10
import torch
HERE = os.environ['PHC_ROOT']
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
OUT = os.path.join(H, 'experiments', 'cost_widened_graph', 'cost')
SEPT = os.path.join(H, 'additional-eval', 'ogbg-level')
NB = os.path.join(H, 'experiments', 'ogbg_nobudget', 'ogbg-level')
SP = (0.0, 0.2, 0.4, 0.6, 0.8)
MODELS = ('Baseline', 'BCOS', 'PHC-BCOS', 'PHC-BCOS-W')
MUTAG_V = {'Baseline': 'Baseline-GCN', 'BCOS': 'BCOS-GCN', 'PHC-BCOS': 'PHC-BCOS-GCN', 'PHC-BCOS-W': 'PHC-BCOS-GCN'}
WIDE_DIRS = ('train10', 'train')

# cost_widened_graph: the widened PHC-BCos row (train CSV) of this dataset / seed.
def _wide(ds, seed):
    import pandas as _pd
    for sub in WIDE_DIRS:
        d = os.path.join(H, 'experiments', 'cost_widened_graph', sub, ds)
        if os.path.isfile(os.path.join(d, 'train_%s_s%d.csv' % (ds, seed))):
            break
    q = _pd.read_csv(os.path.join(d, 'train_%s_s%d.csv' % (ds, seed))).iloc[0]
    return (q, os.path.join(d, 'checkpoints', q.checkpoint))
SEEDS = {'molhiv': list(range(10)), 'MUTAG': [42, 7, 123, 999, 2024], 'PROTEINS': P10.SEEDS}
METHODS = ('ours', 'ours_frozen', 'random', 'saliency', 'ig', 'gnnexp', 'pg', 'idea', 'gsiq', 'sgx')
SLOW = ('gsiq', 'sgx')
LABEL = {'ours': 'Ours', 'ours_frozen': 'Ours (frozen)', 'random': 'Random', 'saliency': 'Saliency', 'ig': 'IG', 'gnnexp': 'GNNExplainer', 'pg': 'PGExplainer', 'idea': 'IDEA', 'gsiq': 'GraphSHAP-IQ', 'sgx': 'SubgraphX'}
MLABEL = {'Baseline': 'GCN', 'BCOS': 'B-cos GCN', 'PHC-BCOS': 'PHC-BCos GCN', 'PHC-BCOS-W': 'PHC-BCos GCN (widened)'}

class G(object):

    def __init__(self, x, edge_index, y=0):
        (self.x, self.edge_index, self.y) = (x, edge_index, int(y))
        self.batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

    @property
    def num_nodes(self):
        return int(self.x.shape[0])

    def keys(self):
        return ['x', 'edge_index', 'batch', 'y']

# Spearman rank correlation of two edge rankings.
def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float('nan')
    return float(spearmanr(a, b).correlation)

# Indices of the top-k ranked edges.
def topk_set(s, frac=0.25):
    k = max(1, int(math.ceil(frac * len(s))))
    return set(np.argsort(-np.asarray(s), kind='stable')[:k].tolist())

# Jaccard overlap of the top-ranked edge sets.
def jaccard(a, b):
    (A, B) = (topk_set(a), topk_set(b))
    return len(A & B) / float(len(A | B))

# Runs one job of the job list (dataset, seed, model) and writes its per-item results.
def run_job(a):
    torch.set_num_threads(a.threads)
    import pandas as pd
    import phc_eval.metrics as MT
    import phc_eval.weighting as WT
    import phc_eval.pgexplainer as PG
    import phc_eval.embedhook as EH
    import phc_eval.baselines as BL
    import edge_explainers as EX
    import step42_idea as S42

    def _batches_dev(graph_list, size, rng):
        order = list(range(len(graph_list)))
        rng.shuffle(order)
        for k in range(0, len(order), size):
            (xs, eis, bs, ys, off) = ([], [], [], [], 0)
            for (j, i) in enumerate(order[k:k + size]):
                g = graph_list[i]
                xs.append(g.x)
                eis.append(g.edge_index + off)
                bs.append(torch.full((g.x.shape[0],), j, dtype=torch.long, device=g.x.device))
                ys.append(g.y)
                off += g.x.shape[0]
            yield S42.Graph(torch.cat(xs), torch.cat(eis, dim=1), torch.cat(bs), torch.tensor(ys, dtype=torch.long, device=xs[0].device))
    S42.batches = _batches_dev

    def _idea_scores_dev(exp, site, g):
        with torch.no_grad():
            z = site.embedding(g, grad=False)
            inp = torch.cat([z[g.edge_index[0]], z[g.edge_index[1]]], dim=-1)
            return exp.mlp(inp).view(-1).detach().cpu().numpy().astype(np.float64)
    S42.idea_scores = _idea_scores_dev
    import step41_graphshapiq as S41
    import dig_shim2
    from torch_geometric.data import Data
    dev = torch.device(a.device)
    if dev.type == 'cuda' and a.mem_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2 ** 30 / torch.cuda.get_device_properties(dev).total_memory), torch.cuda.current_device())
    (ds, seed, mname) = (a.dataset, a.seed, a.model)
    t_start = time.time()
    load_start = os.getloadavg()[0]
    tag = '_smoke' if a.smoke else ''
    os.makedirs(a.out, exist_ok=True)
    jt = '_' + a.tag if a.tag else ''
    path = os.path.join(a.out, 'job_%s_seed%d_%s%s%s.csv' % (ds, seed, mname, jt, tag))
    if ds == 'molhiv':
        sys.path.insert(0, SEPT)
        import ogbg_experiments as E
        import ogbg_models as M
        import step67_ogbg_fid as S67
        E.DEVICE = dev
        (dataset, loaders, evaluator, _pw) = E.load_data(os.path.dirname(NB))
        split = dataset.get_idx_split()
        fin = pd.read_csv(os.path.join(NB, 'final_all.csv'))
        if mname == 'PHC-BCOS-W':
            (rr, _ckw) = _wide('molhiv', seed)
            _hid = int(rr.hidden)
        else:
            rr = fin[(fin.backbone == 'GCN') & (fin.variant == mname) & (fin.seed == seed)].iloc[0] if not a.ckpt else pd.Series(dict(n=a.n, B=a.B, test_auc=a.stored, params_model=a.params, checkpoint=os.path.basename(a.ckpt)))
            (_ckw, _hid) = (a.ckpt or os.path.join(NB, 'checkpoints', rr.checkpoint), E.HIDDEN)
        st = torch.load(_ckw, map_location='cpu', weights_only=False)
        model = M.build_model('PHC-BCOS' if mname == 'PHC-BCOS-W' else mname, 'GCN', _hid, E.OUT_DIM, int(rr.n), float(rr.B), 0.0, E.LAYERS)
        model.load_state_dict(st['model_state_dict'])
        model = model.to(dev).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        (auc, _) = E.score(model, loaders['test'], evaluator)
        gate = abs(auc - float(rr.test_auc)) < 0.001
        acc = float('nan')
        (n_, B_) = (int(rr.n), float(rr.B))
        params = int(rr.params_model)

        class Net(torch.nn.Module):

            def __init__(self, m):
                super(Net, self).__init__()
                self.m = m

            def forward(self, x, edge_index, batch):
                (l, _h, _al) = self.m.forward_from_embedding(x, edge_index, batch)
                l = l.view(-1, 1)
                return torch.cat([-0.5 * l, 0.5 * l], dim=1)
        net = Net(model).eval()
        Wt = S67.Weighted(M)

        class MolWeighter(object):
            route = 'mol-agg'

            def __init__(self, model_, data, route=None, freeze=False, forward=None, verify=True):
                (self.m, self.d) = (model_, data)
                b = getattr(data, 'batch', None)
                self.b = b if b is not None else torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)

            def __call__(self, w):
                Wt.w = w
                with Wt:
                    return self.m(self.d.x, self.d.edge_index, self.b)

            def check_identity(self):
                with torch.no_grad():
                    p = self.m(self.d.x, self.d.edge_index, self.b)
                    q = self(torch.ones(self.d.edge_index.shape[1], device=self.d.x.device))
                return float((p - q).abs().max())
        weighter = MolWeighter
        PG.EdgeWeighter = MolWeighter
        idea_run = lambda m_, b, w: lambda : MolWeighter(m_, b)(w)

        def to_g(i):
            d = dataset[i]
            with torch.no_grad():
                h0 = model.embed(d.x.to(dev))
            return G(h0, d.edge_index.to(dev), d.y.view(-1)[0])
        test_idx = split['test'].tolist()
        valid = [i for i in test_idx if dataset[i].x.size(0) >= 3 and dataset[i].edge_index.size(1) >= 2]
        rng = np.random.default_rng(seed)
        nsel = 4 if a.smoke else 200
        items = [int(i) for i in rng.choice(valid, size=nsel, replace=False)]
        graphs = {i: to_g(i) for i in items}
        tr = split['train'].tolist()
        pg_train = [to_g(int(i)) for i in rng.choice(tr, size=60, replace=False)]
        idea_train = [to_g(i) for i in (tr[:200] if a.smoke else tr)]
        nslow = 2 if a.smoke else 20

        def fc(out, cl):
            l = out[0, 1] - out[0, 0]
            return l if cl == 1 else -l
        ref_p = os.path.join(H, 'experiments', 'ogbg_fid', 'per_seed', 'GCN', mname, 'seed%d.pt' % seed)
        ref = {}
        if os.path.isfile(ref_p):
            d_ = torch.load(ref_p, weights_only=False)
            ref = {r['graph']: np.asarray(r['edge_score'], np.float64) for r in d_['graphs']}
        gnn_seed = lambda i: seed * 100003 + i
    else:
        import step59_graph_fid as S59
        import step60_graph_explainers as S60
        from step39_pg_multiseed import load_harness
        S59.prepare_data(a.work, [ds])
        (ns, _ag) = load_harness(os.path.join(S59.G, 'Backbone-graph', S59.SCRIPT['GCN']), 'g80_GCN')
        ns['device'] = dev
        cfgs = pd.read_csv(os.path.join(H, 'paper_graph_configs.csv'))
        v = MUTAG_V[mname]
        c = cfgs[(cfgs.backbone == 'GCN') & (cfgs.dataset == ds) & (cfgs.variant == v)].iloc[0]
        (n_, B_) = (int(c.n), float(c.B))
        cwd = os.getcwd()
        os.chdir(a.work)
        dset = ns['load_dataset'](ds)
        os.chdir(cwd)
        dcfg = ns['DATASET_CONFIG'][ds]
        ns['set_seed'](seed)
        (trl, _vl, tl) = ns['build_loaders'](dset, batch=dcfg['batch'])
        _wrow = _wide(ds, seed) if mname == 'PHC-BCOS-W' else None
        model = ns['build_model'](v, dset.num_features, int(_wrow[0].hidden) if _wrow is not None else dcfg['hidden'], dset.num_classes, n_, B_, dcfg['dropout'])
        st = torch.load(_wrow[1] if _wrow is not None else P10.ckpt(v, seed, n_, B_) if ds == 'PROTEINS' else S59.ckpt_path('GCN', ds, v, seed, n_, B_), map_location=dev)
        model.load_state_dict(st.get('model_state_dict', st) if isinstance(st, dict) else st, strict=True)
        model = model.to(dev).eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        net = model
        params = sum((p_.numel() for p_ in model.parameters()))
        test_G = [G(d.x.float().to(dev), d.edge_index.long().to(dev), d.y.view(-1)[0]) for d in tl.dataset]
        with torch.no_grad():
            lt = torch.cat([net(g.x, g.edge_index, g.batch) for g in test_G]).cpu()
        yt = torch.tensor([g.y for g in test_G])
        acc = float((lt.argmax(1) == yt).float().mean())
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(yt.numpy(), torch.softmax(lt, 1)[:, 1].numpy()))
        sw = P10.seedwise() if ds == 'PROTEINS' else pd.read_csv(os.path.join(S59.G, S59.RES['GCN'], 'seedwise_results.csv'))
        q = sw[(sw.dataset == ds) & (sw.model == v) & (sw.seed == seed) & (sw.n == n_) & ((sw.B - B_).abs() < 1e-09)]
        accref = float(q.acc.iloc[0]) if len(q) else float('nan')
        if _wrow is not None:
            accref = float(_wrow[0].test_acc)
        gate = accref == accref and abs(acc - accref) < 1e-06

        def weighter(m_, g_):
            if g_.x.device.type != 'cuda':
                return WT.EdgeWeighter(m_, g_, freeze=False)
            w_ = WT.EdgeWeighter(m_, g_, freeze=False, verify=False)
            vm = max([WT.verify_weighted_agg(o, WT.WEIGHTED[nm], g_.x, g_.edge_index) for (_, nm, o) in WT.find_aggs(m_)] + [0.0])
            if vm >= 1e-05:
                raise RuntimeError('weighted aggregation differs from the original at w = 1 by %.3e' % vm)
            w_.verify_max = vm
            return w_
        idea_run = S42.edgeweighter_run
        items = [i for (i, g) in enumerate(test_G) if g.edge_index.size(1) >= 2]
        if a.smoke:
            items = items[:3]
        graphs = {i: test_G[i] for i in items}
        trG = [G(d.x.float().to(dev), d.edge_index.long().to(dev), d.y.view(-1)[0]) for d in trl.dataset]
        pg_train = trG[:60]
        idea_train = trG
        nslow = 20 if ds == 'PROTEINS' else len(items)

        def fc(out, cl):
            return out[0, cl]
        ref_p = os.path.join(H, 'experiments', 'per_seed_graph', 'graph', 'GCN', ds, v, 'seed%d.pt' % seed)
        ref = {}
        if os.path.isfile(ref_p):
            d_ = torch.load(ref_p, weights_only=False)
            ref = {r['test_pos']: np.asarray(r['scores']['ours'], np.float64) for r in d_['graphs']}
        gnn_seed = lambda i: seed * 100003 + i
    print('step80  %s GCN %s seed %d  AUC %.4f  acc %s  gate %s  items %d (slow %d)  params %d  load %.1f' % (ds, mname, seed, auc, '%.4f' % acc if acc == acc else '-', 'ok' if gate else 'MISMATCH', len(items), nslow, params, load_start), flush=True)

    def out_of(g):
        with torch.no_grad():
            return net(g.x, g.edge_index, g.batch)

    def pred(g):
        return int(out_of(g).argmax(1))

    def prob(out, cl):
        return float(torch.softmax(out, 1)[0, cl])
    skipped = []
    for i in list(items):
        if weighter(net, graphs[i]).check_identity() > 0.0001:
            skipped.append(i)
    items = [i for i in items if i not in skipped]
    slow_items = items[:nslow]
    sub10 = slow_items[0::2] if ds == 'molhiv' else slow_items[:10] if ds == 'PROTEINS' else slow_items

    def grad_method(e):

        def f(g, cl, i):
            ew = weighter(net, g)
            E = g.edge_index.size(1)
            return np.asarray(EX.run(e, lambda w: fc(ew(w), cl), lambda w: torch.log_softmax(ew(w), 1)[0, cl], E, torch.arange(E), dev, seed=gnn_seed(i)), np.float64)
        return f
    expl = {e: grad_method(e) for e in ('ours', 'saliency', 'ig', 'gnnexp')}
    info = {}
    ok_pg = ok_idea = True
    SEL = [e for e in METHODS if e in a.methods.split(',')] if a.methods else list(METHODS)
    from frozen_attr import FrozenI

    def frozen_edge_scores(net_, weighter_, fc_, g, cl, bcos_cls, mpmod=None):
        E_ = int(g.edge_index.size(1))
        Fz = FrozenI(net_, bcos_cls, mpmod)
        with Fz, torch.no_grad():
            weighter_(net_, g)(torch.ones(E_, device=g.x.device))
        Fz.mode = 'replay'
        w_ = torch.ones(E_, device=g.x.device, requires_grad=True)
        with Fz:
            f_ = fc_(weighter_(net_, g)(w_), cl)
        (gw,) = torch.autograd.grad(f_, w_)
        return gw.detach().cpu().numpy().astype(np.float64)
    _bc = M.BCosTransform if ds == 'molhiv' else ns['BCosTransform']
    _mp = M if ds == 'molhiv' else None
    expl['ours_frozen'] = lambda g, cl, i: frozen_edge_scores(net, weighter, fc, g, cl, _bc, _mp)
    expl['random'] = lambda g, cl, i: np.random.default_rng([seed + 7, int(i)]).permutation(int(g.edge_index.size(1))).astype(np.float64)

    def frozen_compl(g, cl):
        E_ = int(g.edge_index.size(1))
        one = torch.ones(E_, device=g.x.device)
        Fz = FrozenI(net, _bc, _mp)
        with Fz, torch.no_grad():
            f_c = float(fc(weighter(net, g)(one), cl))
        Fz.mode = 'replay'
        xr = g.x.detach().clone().requires_grad_(True)
        with Fz:
            fz = fc(weighter(net, G(xr, g.edge_index, g.y))(one), cl)
        (gx,) = torch.autograd.grad(fz, xr)
        with Fz, torch.no_grad():
            b = float(fc(weighter(net, G(torch.zeros_like(g.x), g.edge_index, g.y))(one), cl))
        err = abs(float((gx * g.x.detach()).sum()) + b - f_c)
        return dict(cfz_abs=err, cfz_rel=err / max(abs(f_c), 1e-12), cfz_replay=abs(float(fz) - f_c), cfz_fc=f_c, cfz_b=b)

    class _Skip(Exception):
        pass
    try:
        if 'pg' not in SEL:
            raise _Skip()
        t0 = time.time()
        (pgnet, pinfo) = PG.train_pgexplainer(net, pg_train, dev, seed=seed)
        info['pg'] = dict(train_s=time.time() - t0, train_epoch_s=pinfo['train_seconds'] / pinfo['epochs'], pg_identity=pinfo['identity_at_w1'])
        expl['pg'] = lambda g, cl, i: np.asarray(PG.explain_pgexplainer(net, g, pgnet), np.float64).reshape(-1)
    except _Skip:
        pass
    except Exception as ex:
        ok_pg = False
        print('  PGExplainer FAILED: %s: %s' % (type(ex).__name__, str(ex)[:200]))
    try:
        if 'idea' not in SEL:
            raise _Skip()
        (Idea, GT) = S42.import_idea(S42.IDEA_ROOT)
        (_IdeaC, _GTC) = (Idea, GT)
        Idea = lambda *a_, **k_: _IdeaC(*a_, **k_).to(dev)
        GT = lambda *a_, **k_: _GTC(*a_, **k_).to(dev)
        site = EH.EmbeddingSite(net, idea_train[0])
        (rerr, rok) = site.check_replay(idea_train[0])
        if not rok:
            raise RuntimeError('embedding replay failed %.2e' % rerr)
        A = types.SimpleNamespace(codebook_size=32, gt_lr=0.01, gt_epochs=10, batch_size=64, epochs=10, lr=0.0005)
        rng_i = random.Random(seed)
        t0 = time.time()
        (tok, _i1) = S42.fit_tokenizer(GT, net, site, idea_train, int(idea_train[0].x.shape[1]), A, rng_i, False)
        (iexp, _i2) = S42.fit_idea(Idea, net, site, tok, idea_train, A, rng_i, idea_run, False)
        tt = time.time() - t0
        info['idea'] = dict(train_s=tt, train_epoch_s=tt / (A.gt_epochs + A.epochs))
        expl['idea'] = lambda g, cl, i: np.asarray((lambda t_: t_.detach().cpu() if torch.is_tensor(t_) else t_)(S42.idea_scores(iexp, site, g)), np.float64).reshape(-1)
    except _Skip:
        pass
    except Exception as ex:
        ok_idea = False
        print('  IDEA FAILED: %s: %s' % (type(ex).__name__, str(ex)[:200]))
    try:
        if 'gsiq' not in SEL:
            raise _Skip()
        (GSIQ, GGame, Moeb, _how) = S41.import_graphshapiq(S41.GS_ROOT)
        (Fast, Lite) = (S41.make_fast_game(GGame), S41.make_lite(GSIQ))

        class _WrapDev(torch.nn.Module):

            def __init__(self, m):
                super(_WrapDev, self).__init__()
                self.m = m

            def forward(self, x, edge_index, batch=None, **kw):
                if batch is None:
                    batch = torch.zeros(x.shape[0], dtype=torch.long)
                o = self.m(x.to(dev), edge_index.to(dev), batch.to(dev))
                o = o[0] if isinstance(o, (tuple, list)) else o
                return o.cpu()
        wrapped = _WrapDev(net).eval()
        g0 = graphs[slow_items[0]]
        site_g = EH.EmbeddingSite(net, g0)
        L = S41.receptive_field(site_g, g0)

        def mkgame(g, cl):
            data = Data(x=g.x.cpu(), edge_index=g.edge_index.cpu(), y=torch.tensor([g.y]))
            data.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
            return Fast(wrapped, x_graph=data, max_neighborhood_size=L, class_id=cl, masking_mode='feature-removal', normalize=True, baseline=data.x.mean(0))
        parity = mkgame(g0, pred(g0)).parity(np.random.default_rng(0))
        info['gsiq'] = dict(gsiq_parity=parity)

        def gsiq(g, cl, i):
            game = mkgame(g, cl)
            game._use_parent = parity > 0.0001
            gs = Lite(game)
            (K, _t) = S41.choose_k(gs.neighbors, 200000, 3000000)
            (moeb, _s) = gs.explain(max_interaction_size=K, order=2, efficiency_routine=True)
            sv = Moeb(moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
            phi = np.array([S41.iv_get(sv, (u,)) for u in range(int(g.x.shape[0]))])
            ei = g.edge_index.cpu().numpy()
            return (phi[ei[0]] + phi[ei[1]]) / 2.0
        expl['gsiq'] = gsiq
    except _Skip:
        pass
    except Exception as ex:
        print('  GraphSHAP-IQ setup FAILED: %s: %s' % (type(ex).__name__, str(ex)[:200]))
    SGX = dig_shim2.SubgraphX

    def sgx(g, cl, i):
        s = BL.explain_subgraphx(net, g, 2, dev, max_nodes=5, cls=SGX)
        if isinstance(s, tuple):
            raise RuntimeError(s[1])
        return np.asarray(s.detach().cpu().numpy() if torch.is_tensor(s) else s, np.float64).reshape(-1)
    if SGX is not None and 'sgx' in SEL:
        expl['sgx'] = sgx
    cache_info = {}
    if getattr(a, 'cached', False):

        def _arr(r):
            if isinstance(r, dict):
                r = r.get('score', r.get('scores', next(iter(r.values()))))
            if isinstance(r, (tuple, list)):
                r = r[0]
            if hasattr(r, 'detach'):
                r = r.detach().cpu().numpy()
            return np.asarray(r, dtype=np.float64)
        chk = list(items[:3])
        ref = {}
        for i in chk:
            g = graphs[i]
            cl = int(out_of(g).argmax(1))
            ref[i] = (_arr(expl['ours_frozen'](g, cl, i)), out_of(g).detach().clone())
        (n_c, cw, cf) = (0, 0, 0)
        t_b = time.perf_counter()
        for mod in net.modules():
            if hasattr(mod, 'compute_weight') and callable(getattr(mod, 'compute_weight')) and hasattr(mod, 'A'):
                W_ = mod.compute_weight().detach().clone()
                cf += sum((p_.numel() for (nm_, p_) in mod.named_parameters(recurse=False) if nm_ != 'bias'))
                mod.compute_weight = (lambda W0: lambda *a_, **k_: W0)(W_)
                n_c += 1
                cw += W_.numel()
        build_ms = 1000.0 * (time.perf_counter() - t_b)
        if n_c == 0 and 'PHC' in str(mname).upper():
            raise SystemExit('step111: --cached but no PHC layer with compute_weight() and A found')
        if n_c == 0:
            print('  step111 cache: %s has no PHC-style layer -> timed as is' % mname, flush=True)
        dmax = 0.0
        for i in chk:
            g = graphs[i]
            cl = int(out_of(g).argmax(1))
            dmax = max(dmax, float(np.abs(_arr(expl['ours_frozen'](g, cl, i)) - ref[i][0]).max()), float((out_of(g) - ref[i][1]).abs().max()))
        cache_info = dict(cached=True, n_cached_layers=n_c, cached_w_kib=cw * 4 / 1024.0, cached_factor_kib=cf * 4 / 1024.0, cache_build_ms=build_ms, cache_maxdiff=dmax, cache_ok=bool(dmax < 1e-06))
        print('  step111 cache: %d layers, cached W %.1f KiB (factors %.1f KiB), build %.2f ms, max |diff| %.1e -> %s' % (n_c, cw * 4 / 1024.0, cf * 4 / 1024.0, build_ms, dmax, 'ok' if dmax < 1e-06 else 'MISMATCH'), flush=True)
    else:
        cache_info = dict(cached=False, n_cached_layers=0, cached_w_kib=0.0, cached_factor_kib=0.0, cache_build_ms=0.0, cache_maxdiff=0.0, cache_ok=True)
    if a.timing_only:
        import ctypes
        import gc as _gc

        def _status(key):
            with open('/proc/self/status') as fh:
                for ln in fh:
                    if ln.startswith(key + ':'):
                        return int(ln.split()[1])
            return 0

        def mem_reset():
            _gc.collect()
            try:
                ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception:
                pass
            try:
                with open('/proc/self/clear_refs', 'w') as fh:
                    fh.write('5')
            except Exception:
                pass
            return _status('VmRSS')
        load0 = os.getloadavg()[0]
        gparams = sum((p_.numel() for p_ in net.parameters()))
        trows = []
        for e in METHODS:
            if e not in expl or e not in SEL:
                continue
            its = sub10 if e == 'sgx' else slow_items if e in SLOW else items
            g0 = graphs[its[0]]
            expl[e](g0, int(out_of(g0).argmax(1)), its[0])
            ms = []
            pk = its[:10]
            rss0 = mem_reset()
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            gbase = torch.cuda.memory_allocated(dev) if dev.type == 'cuda' else 0
            peak_gpu = float('nan')
            peak = float('nan')
            for (k_, i) in enumerate(its):
                g = graphs[i]
                cl = int(out_of(g).argmax(1))
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                t0_ = time.perf_counter()
                expl[e](g, cl, i)
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                ms.append(1000.0 * (time.perf_counter() - t0_))
                if k_ == len(pk) - 1:
                    peak = max(_status('VmHWM') - rss0, 0) / 1024.0
                    peak_gpu = (torch.cuda.max_memory_allocated(dev) - gbase) / 2 ** 20 if dev.type == 'cuda' else float('nan')
            ek = 0
            if e == 'pg' and hasattr(pgnet, 'parameters'):
                ek = sum((p_.numel() for p_ in pgnet.parameters()))
            if e == 'idea':
                ek = sum((p_.numel() for p_ in iexp.mlp.parameters()))
            ntot = len(items)
            tr = float(info.get(e, {}).get('train_s', 0.0)) if e in ('pg', 'idea') else 0.0
            per = float(np.mean(ms))
            amort = per + 1000.0 * tr / ntot
            trows.append(dict(dataset=ds, seed=seed, model=mname, method=e, n_timed=len(ms), n_total=ntot, explain_ms_mean=per, explain_ms_median=float(np.median(ms)), explain_ms_sd_items=float(np.std(ms)), train_s=tr, explain_ms_amortised=amort, total_s=amort * ntot / 1000.0, total_extrapolated=len(ms) < ntot, gnn_kib=gparams * 4 / 1024.0, expl_kib=ek * 4 / 1024.0, model_kib=(gparams + ek) * 4 / 1024.0, peak_mib=peak, peak_gpu_mib=peak_gpu, peak_items=len(pk), gate_ok=bool(gate), load_start=load0, device=str(dev), gpu=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else '', threads=torch.get_num_threads(), **cache_info))
            print('  %-12s timed %3d  %.2f ms/item (amortised %.2f)  peak %.1f MiB  load %.1f' % (e, len(ms), per, amort, peak, os.getloadavg()[0]), flush=True)
        for r_ in trows:
            r_['load_end'] = os.getloadavg()[0]
            r_['code_md5'] = CODE_MD5
        os.makedirs(a.out, exist_ok=True)
        tp = os.path.join(a.out, 'time_%s_seed%d_%s%s%s.csv' % (ds, seed, mname, '_' + a.tag if a.tag else '', '_smoke' if a.smoke else ''))
        pd.DataFrame(trows).to_csv(tp, index=False)
        print('wrote', tp, flush=True)
        return
    rec = {e: {} for e in METHODS}
    for e in METHODS:
        if e not in expl or e not in SEL:
            continue
        its = sub10 if e == 'sgx' else slow_items if e in SLOW else items
        te = time.time()
        for i in its:
            g = graphs[i]
            o0 = out_of(g)
            cl = int(o0.argmax(1))
            p0 = prob(o0, cl)
            try:
                t0 = time.perf_counter()
                sc = expl[e](g, cl, i)
                ms = 1000.0 * (time.perf_counter() - t0)
            except Exception as ex:
                print('  %s item %d failed: %s' % (e, i, str(ex)[:120]))
                continue
            E = g.edge_index.size(1)
            (gid, _) = MT.edge_pair_groups(g.edge_index.cpu().numpy())
            (plus, minus) = ([], [])
            for s in SP:
                m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid))
                plus.append(p0 - prob(out_of(G(g.x, g.edge_index[:, ~m], g.y)), cl))
                minus.append(p0 - prob(out_of(G(g.x, g.edge_index[:, m], g.y)), cl))
            f1 = float(fc(o0, cl))
            fe = float(fc(out_of(G(g.x, g.edge_index[:, :0], g.y)), cl))
            with torch.no_grad():
                fw0 = float(fc(weighter(net, g)(torch.zeros(E, device=g.x.device)), cl))
            S = float(np.sum(sc))
            compl = abs(S - (f1 - fe)) / max(abs(f1 - fe), 1e-12)
            compl_w0 = abs(S - (f1 - fw0)) / max(abs(f1 - fw0), 1e-12)
            rob = []
            groups = np.unique(gid)
            for dr in range(0 if ds == 'PROTEINS' and e == 'sgx' or e == 'random' else 3):
                rg = np.random.default_rng([seed, int(i), dr])
                k = max(1, int(round(0.1 * len(groups))))
                drop = set(rg.choice(groups, size=k, replace=False).tolist())
                keep = np.array([gg not in drop for gg in gid])
                gp = G(g.x, g.edge_index[:, torch.as_tensor(keep)], g.y)
                flip = pred(gp) != cl
                rho = jac = float('nan')
                if not flip and gp.edge_index.size(1) >= 2:
                    try:
                        sp_ = expl[e](gp, cl, i)
                        rho = spearman(sc[keep], sp_)
                        jac = jaccard(sc[keep], sp_)
                    except Exception as ex:
                        print('  %s robustness item %d failed: %s' % (e, i, str(ex)[:100]))
                rob.append((dr, bool(flip), rho, jac))
            rec[e][i] = dict(score=sc.astype(np.float32), ms=ms, plus=plus, minus=minus, compl=compl, compl_w0=compl_w0, rob=rob, delta=f1 - fe, f1=f1)
            if e == 'ours_frozen':
                rec[e][i].update(frozen_compl(g, cl))
        print('  %-9s items %3d  %.0f s' % (e, len(rec[e]), time.time() - te), flush=True)
    diffs = [float(np.abs(rec['ours'][i]['score'].astype(np.float64) - ref[i]).max()) for i in rec['ours'] if i in ref]
    ours_diff = max(diffs) if diffs and len(diffs) == len(rec['ours']) else float('nan')
    ours_ok = ours_diff == ours_diff and ours_diff < 1e-05 if 'ours' in SEL and mname != 'PHC-BCOS-W' and (ds != 'PROTEINS' or seed in P10.OLD) else True
    frz_ed = float('nan')
    _vraw = []
    if ds in ('MUTAG', 'PROTEINS') and 'ours_frozen' in SEL:
        import phc_eval.edges as ED
        _vorig = ED.verify_weighted_agg
        if dev.type == 'cuda':

            def _vtol(*a_, **k_):
                v_ = _vorig(*a_, **k_)
                _vraw.append(v_)
                return 0.0 if v_ < 1e-05 else v_
            ED.verify_weighted_agg = _vtol
        try:
            frz_ed = max((float(np.abs(rec['ours_frozen'][i]['score'].astype(np.float64) - ED.edge_attribution(net, graphs[i])['edge_attr'].detach().cpu().numpy()).max()) for i in list(rec['ours_frozen'])[:5]))
        finally:
            ED.verify_weighted_agg = _vorig
        ours_ok = ours_ok and frz_ed < 1e-05
        print('  frozen vs tab:gt edge_attribution (5 items): max |diff| %.2e' % frz_ed)
    ext_items = [] if ds == 'PROTEINS' else items[:nslow] if ds == 'molhiv' else items
    cf = {'compl_feat_ours': [], 'compl_feat_ig20': [], 'compl_feat_ig2048': [], 'compl_feat_ig20_ref0': [], 'compl_feat_ig2048_ref0': [], 'compl_feat_ours_ref0': [], 'compl_ig2048_edge': []}
    for i in ext_items:
        g = graphs[i]
        cl = pred(g)

        def fx(x):
            return fc(net(x, g.edge_index, g.batch), cl)
        x = g.x.detach()
        xr = x.clone().requires_grad_(True)
        f1 = fx(xr)
        (gx,) = torch.autograd.grad(f1, xr)
        f1 = float(f1)
        with torch.no_grad():
            f0 = float(fx(torch.zeros_like(x)))
        phi = float((x * gx).sum())
        cf['compl_feat_ours'].append(abs(phi - f1) / max(abs(f1), 1e-12))
        cf['compl_feat_ours_ref0'].append(abs(phi - (f1 - f0)) / max(abs(f1 - f0), 1e-12))
        for steps in (20, 2048):
            tot = torch.zeros_like(x)
            for s in range(steps):
                xa = ((s + 0.5) / steps * x).requires_grad_(True)
                (gg,) = torch.autograd.grad(fx(xa), xa)
                tot += gg
            S = float((tot / steps * x).sum())
            cf['compl_feat_ig%d' % steps].append(abs(S - f1) / max(abs(f1), 1e-12))
            cf['compl_feat_ig%d_ref0' % steps].append(abs(S - (f1 - f0)) / max(abs(f1 - f0), 1e-12))
        ew = weighter(net, g)
        E = g.edge_index.size(1)
        sc = EX.ig(lambda w: fc(ew(w), cl), E, torch.arange(E), dev, steps=2048)
        fe = float(fc(out_of(G(g.x, g.edge_index[:, :0], g.y)), cl))
        cf['compl_ig2048_edge'].append(abs(float(np.sum(sc)) - (f1 - fe)) / max(abs(f1 - fe), 1e-12))
    extras = {k: float(np.median(v)) for (k, v) in cf.items() if v}
    extras['extras_items'] = len(ext_items)

    def agg(e, its):
        R = [rec[e][i] for i in its if i in rec[e]]
        if not R:
            return {}
        cur = [{'sparsity': list(SP), 'fid_plus': r['plus'], 'fid_minus': r['minus'], 'fid_delta': [u - w for (u, w) in zip(r['plus'], r['minus'])]} for r in R]
        ag = MT.aggregate_curves(cur)
        rob = [x for r in R for x in r['rob']]
        nf = [x for x in rob if not x[1]]
        rho = [x[2] for x in nf if x[2] == x[2]]
        jac = [x[3] for x in nf if x[3] == x[3]]
        return dict(items=len(R), fid_plus=MT.fid_auc(ag, 'fid_plus', lo=0.2), fid_minus=MT.fid_auc(ag, 'fid_minus', lo=0.2), compl=float(np.median([r['compl'] for r in R])), compl_w0=float(np.median([r['compl_w0'] for r in R])), rho=float(np.mean(rho)) if rho else float('nan'), jac=float(np.mean(jac)) if jac else float('nan'), rob_n=len(rho), flip_rate=float(np.mean([x[1] for x in rob])), ms=float(np.mean([r['ms'] for r in R])), ms_median=float(np.median([r['ms'] for r in R])), **{'compl_frozen_abs_max': float(max((r['cfz_abs'] for r in R))), 'compl_frozen_rel_max': float(max((r['cfz_rel'] for r in R))), 'compl_frozen_rel_median': float(np.median([r['cfz_rel'] for r in R])), 'replay_err_max': float(max((r['cfz_replay'] for r in R)))} if 'cfz_abs' in R[0] else {})
    load_end = os.getloadavg()[0]
    rows = []
    for e in METHODS:
        if not rec[e]:
            continue
        main = agg(e, sub10 if e == 'sgx' else slow_items if e in SLOW else items)
        main['n_items'] = main.get('items', 0)
        r = dict(dataset=ds, backbone='GCN', seed=seed, model=mname, device=str(dev), job_tag=a.tag or 'full', explained=MLABEL[mname], n=n_, B=B_, method=e, label=LABEL[e], auc=auc, acc=acc, params=params, params_k=params / 1000.0, gate_ok=gate, skipped_identity=len(skipped))
        r.update(main)
        if ds in ('molhiv', 'PROTEINS'):
            r.update({k + '_20': v for (k, v) in agg(e, slow_items).items()})
            r.update({k + '_10': v for (k, v) in agg(e, sub10).items()})
            r['n_items_10'] = r.get('items_10', 0)
        r.update(info.get(e, {}))
        r.update(extras)
        r['frozen_vs_edgeattr_maxdiff'] = frz_ed
        r['edgeattr_wagg_verify_max'] = max(_vraw) if _vraw else float('nan')
        r.update(ours_maxdiff=ours_diff, ours_ok=ours_ok, pg_ok=ok_pg, idea_ok=ok_idea, load_start=load_start, load_end=load_end)
        rows.append(r)
    check_ok = bool(gate and ours_ok and ok_pg and ok_idea and (len(rows) == len(SEL)))
    for r in rows:
        r['check_ok'] = check_ok
        r['sec'] = time.time() - t_start
        r['code_md5'] = CODE_MD5
    keys = []
    for x in rows:
        keys += [k for k in x if k not in keys]
    with open(path, 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if not a.smoke:
        dd = os.path.join(a.out, 'per_seed', ds, mname)
        os.makedirs(dd, exist_ok=True)
        torch.save(dict(meta=dict(dataset=ds, seed=seed, model=mname, auc=auc, acc=acc, items=items, slow_items=slow_items, sub10=sub10, skipped=skipped, sparsity=list(SP)), items={e: rec[e] for e in METHODS}), os.path.join(dd, 'seed%d%s.pt' % (seed, jt)))
    for r in rows:
        print('  %-12s Fid+ %.4f Fid- %.4f compl %.3g rho %.3f jac %.3f flip %.2f ms %.1f%s' % (r['label'], r['fid_plus'], r['fid_minus'], r['compl'], r['rho'], r['jac'], r['flip_rate'], r['ms'], '  train %.1f s' % r['train_s'] if 'train_s' in r else ''))
    print('  extras %s' % {k: round(v, 4) for (k, v) in extras.items()})
    print('  checks: gate %s  ours=ref %s (max %.1e)  PG %s  IDEA %s  rows %d/%d  skipped %d -> %s' % (gate, ours_ok, ours_diff, ok_pg, ok_idea, len(rows), len(SEL), len(skipped), 'check ok' if check_ok else 'check FAILED'))
    print('wrote %s  (%.0f s, load %.1f -> %.1f)' % (path, time.time() - t_start, load_start, load_end))
HIB = {'auc': 1, 'fid_plus': 1, 'fid_minus': -1, 'compl': -1, 'rho': 1, 'jac': 1, 'ms': -1}

# The job's agg, from a per-seed dump: R = {item: record}.
def agg_dump(R, its):
    import phc_eval.metrics as MT
    R = [R[i] for i in its if i in R]
    if not R:
        return {}
    cur = [{'sparsity': list(SP), 'fid_plus': list(r['plus']), 'fid_minus': list(r['minus']), 'fid_delta': [u - w for (u, w) in zip(r['plus'], r['minus'])]} for r in R]
    ag = MT.aggregate_curves(cur)
    rob = [x for r in R for x in r['rob']]
    nf = [x for x in rob if not x[1]]
    rho = [x[2] for x in nf if x[2] == x[2]]
    jac = [x[3] for x in nf if x[3] == x[3]]
    return dict(items=len(R), fid_plus=MT.fid_auc(ag, 'fid_plus', lo=0.2), fid_minus=MT.fid_auc(ag, 'fid_minus', lo=0.2), compl=float(np.median([r['compl'] for r in R])), compl_w0=float(np.median([r['compl_w0'] for r in R])), rho=float(np.mean(rho)) if rho else float('nan'), jac=float(np.mean(jac)) if jac else float('nan'), rob_n=len(rho), flip_rate=float(np.mean([x[1] for x in rob])), ms=float(np.mean([r['ms'] for r in R])), ms_median=float(np.median([r['ms'] for r in R])))

# molhiv jobs started before the SubgraphX reduction: every method's metrics on positions 0,2,...,18 of the first 20.
def backfill_10(D, out):
    D = D.copy()
    for ((s, m), idx) in D[D.dataset == 'molhiv'].groupby(['seed', 'model']).groups.items():
        if 'fid_plus_10' in D and D.loc[idx, 'fid_plus_10'].notna().all():
            continue
        p = os.path.join(out, 'per_seed', 'molhiv', m, 'seed%d.pt' % s)
        if not os.path.isfile(p):
            print('  backfill: dump missing %s' % p)
            continue
        dmp = torch.load(p, weights_only=False)
        sub10 = dmp['meta'].get('sub10') or list(dmp['meta']['slow_items'])[0::2]
        for k in idx:
            e = D.at[k, 'method']
            res = agg_dump(dmp['items'].get(e, {}), sub10)
            for (c, v) in res.items():
                D.at[k, c + '_10'] = v
            D.at[k, 'n_items_10'] = res.get('items', 0)
            if e == 'sgx':
                for (c, v) in res.items():
                    D.at[k, c] = v
                D.at[k, 'n_items'] = res.get('items', 0)
    return D

def summarize(a):
    import pandas as pd
    from scipy.stats import ttest_rel
    fs = [f for f in glob.glob(os.path.join(a.out, 'job_*.csv')) if 'smoke' not in f]
    if not fs:
        raise SystemExit('no job CSVs')
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D['device'] = D['device'].fillna('cpu') if 'device' in D else 'cpu'
    D['job_tag'] = D['job_tag'].fillna('full') if 'job_tag' in D else 'full'
    D['_full'] = (D.job_tag != 'full').astype(int)
    D = D.sort_values('_full').drop_duplicates(['dataset', 'seed', 'model', 'method'], keep='first').drop(columns='_full')
    for ((ds, s), g) in D.groupby(['dataset', 'seed']):
        g.to_csv(os.path.join(a.out, 'two_ds_%s_seed%d.csv' % (ds, s)), index=False)
    status = []
    for ds in ('molhiv', 'MUTAG'):
        for m in MODELS:
            g = D[(D.dataset == ds) & (D.model == m)]
            okseeds = sorted(g[g.check_ok == True].seed.unique())
            bad = sorted(g[g.check_ok != True].seed.unique())
            status.append('%s %-8s seeds ok %d/%d%s' % (ds, m, len(okseeds), len(SEEDS[ds]), '  FAILED %s' % bad if bad else ''))
    print('\n'.join(status))
    D = D[D.check_ok == True]
    D = backfill_10(D, a.out)
    bm = D[(D.dataset == 'molhiv') & (D.model == 'Baseline')]
    base_seeds = sorted((s_ for (s_, g) in bm.groupby('seed') if g.method.nunique() >= 7))
    print('molhiv seeds used (Baseline finished): %s' % base_seeds)
    D = D[(D.dataset != 'molhiv') | D.seed.isin(base_seeds)]
    mets = ['auc', 'acc', 'params_k', 'fid_plus', 'fid_minus', 'compl', 'compl_w0', 'rho', 'jac', 'flip_rate', 'ms', 'train_s', 'train_epoch_s']
    mets += [m + suf for suf in ('_20', '_10') for m in ('fid_plus', 'fid_minus', 'compl', 'rho', 'jac', 'ms')]
    mets += ['n_items', 'n_items_10']
    mets += ['compl_feat_ours', 'compl_feat_ig20', 'compl_feat_ig2048', 'compl_feat_ours_ref0', 'compl_feat_ig20_ref0', 'compl_feat_ig2048_ref0', 'compl_ig2048_edge']
    mets = [m for m in mets if m in D]
    S = []
    for ((ds, e, m), g) in D.groupby(['dataset', 'method', 'model']):
        r = dict(dataset=ds, method=e, model=m, seeds=int(g.seed.nunique()))
        for c in mets:
            x = g[c].dropna()
            r[c + '_mean'] = float(x.mean()) if len(x) else float('nan')
            r[c + '_sd'] = float(x.std(ddof=1)) if len(x) > 1 else float('nan')
        S.append(r)
    S = pd.DataFrame(S)
    S.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
    W = []
    for ds in ('molhiv', 'MUTAG'):
        ours = D[(D.dataset == ds) & (D.method == 'ours') & (D.model == 'PHC-BCOS')]
        for ver in ('Baseline', 'PHC-BCOS'):
            for e in METHODS:
                if e == 'ours':
                    continue
                oth = D[(D.dataset == ds) & (D.method == e) & (D.model == ver)]
                for (met, sgn) in HIB.items():
                    if met == 'auc':
                        cols = ['auc']
                    elif ds == 'molhiv' and e == 'sgx':
                        cols = [met + '_10']
                    elif ds == 'molhiv':
                        cols = [met + '_10', met + '_20'] + ([met] if e not in SLOW else [])
                    else:
                        cols = [met]
                    for col in cols:
                        if col not in ours or col not in oth:
                            continue
                        j = ours[['seed', col]].merge(oth[['seed', col]], on='seed', suffixes=('_o', '_e')).dropna()
                        if len(j) < 2:
                            continue
                        (t, p) = ttest_rel(j[col + '_o'], j[col + '_e'])
                        d = sgn * (j[col + '_o'].mean() - j[col + '_e'].mean())
                        res = 'T' if p != p or p >= 0.05 else 'W' if d > 0 else 'L'
                        W.append(dict(dataset=ds, explainer_on=ver, explainer=e, metric=col, ours=j[col + '_o'].mean(), other=j[col + '_e'].mean(), p=p, result=res, seeds=len(j)))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(a.out, 'wtl.csv'), index=False)

    def cell(ds, e, m, c, fmt):
        q = S[(S.dataset == ds) & (S.method == e) & (S.model == m)]
        if not len(q) or q.iloc[0][c + '_mean'] != q.iloc[0][c + '_mean']:
            return '--'
        (mu, sd) = (q.iloc[0][c + '_mean'], q.iloc[0][c + '_sd'])
        return ('$' + fmt + '\\pm' + fmt + '$') % (mu, sd if sd == sd else 0.0)
    rowsdef = [(e, 'Baseline') for e in METHODS if e != 'ours'] + [('ours', 'BCOS'), ('ours', 'PHC-BCOS')]
    for (suffix, use20) in (('', False), ('_20', True)):
        L_ = ['% generated by step80_two_ds.py --summarize', '\\begin{tabular}{llrrrrrrrr}\\toprule', 'Dataset & Method (model) & AUC & Params (K) & Fid$^+\\uparrow$ & Fid$^-\\downarrow$ & Compl$\\downarrow$ & $\\rho\\uparrow$ & Jacc.$\\uparrow$ & Explain (ms)\\\\\\midrule']
        for ds in ('molhiv', 'MUTAG'):
            if use20 and ds != 'molhiv':
                continue
            for (e, m) in rowsdef:
                s20 = ('_10' if e == 'sgx' else '_20') if ds == 'molhiv' and (use20 or e in SLOW) else ''
                name = '%s (%s)' % (LABEL[e], MLABEL[m])
                if e == 'ours' and m == 'PHC-BCOS':
                    name = '\\textbf{Ours (PHC-BCos GCN)}'
                L_.append('%s & %s & %s & %s & %s & %s & %s & %s & %s & %s\\\\' % ('ogbg-molhiv' if ds == 'molhiv' else 'MUTAG', name, cell(ds, e, m, 'auc', '%.3f'), cell(ds, e, m, 'params_k', '%.1f'), cell(ds, e, m, 'fid_plus' + s20, '%.3f'), cell(ds, e, m, 'fid_minus' + s20, '%.3f'), cell(ds, e, m, 'compl' + s20, '%.2g'), cell(ds, e, m, 'rho' + s20, '%.2f'), cell(ds, e, m, 'jac' + s20, '%.2f'), cell(ds, e, m, 'ms' + s20, '%.1f')))
            L_.append('\\midrule')
        L_[-1] = '\\bottomrule\\end{tabular}'
        with open(os.path.join(a.out, 'tab_two_ds_long%s.tex' % suffix), 'w') as fh:
            fh.write('\n'.join(L_) + '\n')
    tpl = os.path.join(os.environ['PHC_ROOT'], 'tables', 'templates', 'tab_two_ds_template_v3.tex')
    if os.path.isfile(tpl):

        def pick(ln):
            f = [x.strip() for x in ln.split('&')]
            if len(f) != 18:
                return None
            if 'Ours' in f[0]:
                return ('ours', 'PHC-BCOS' if 'PHC-BCos' in f[1] else 'BCOS')
            for (e, lab) in LABEL.items():
                if e != 'ours' and f[0] == lab:
                    return (e, 'Baseline')
            return None
        (out, warn) = ([], [])
        for ln in open(tpl).read().split('\n'):
            k = pick(ln.rstrip().rstrip('\\').rstrip()) if ln.rstrip().endswith('\\\\') else None
            if k is None:
                out.append(ln)
                continue
            (e, m) = k
            f = ln.rstrip().rstrip('\\').rstrip().split('&')
            for (off, ds) in ((2, 'molhiv'), (10, 'MUTAG')):
                s20 = ('_10' if e == 'sgx' else '_20') if ds == 'molhiv' and e in SLOW else ''
                vals = [cell(ds, e, m, 'auc', '%.3f'), None, cell(ds, e, m, 'fid_plus' + s20, '%.3f'), cell(ds, e, m, 'fid_minus' + s20, '%.3f'), cell(ds, e, m, 'compl' + s20, '%.2g'), cell(ds, e, m, 'rho' + s20, '%.2f'), cell(ds, e, m, 'jac' + s20, '%.2f'), cell(ds, e, m, 'ms' + s20, '%.1f')]
                for (j, v) in enumerate(vals):
                    if v is not None:
                        f[off + j] = ' ' + v + ' '
                q = S[(S.dataset == ds) & (S.method == e) & (S.model == m)]
                if len(q):
                    got = q.iloc[0]['params_k_mean']
                    tp = float(f[off + 1].replace('\\textbf{', '').replace('}', ''))
                    if abs(got - tp) > 0.05:
                        warn.append('%s %s %s: template Params %.1f K, recomputed %.1f K' % (ds, e, m, tp, got))
            out.append('&'.join(f) + ' \\\\')
        with open(os.path.join(a.out, 'tab_two_ds.tex'), 'w') as fh:
            fh.write('\n'.join(out))
        print('filled template -> tab_two_ds.tex' + (''.join(('\n  PARAMS ' + w for w in warn)) if warn else '  (Params match)'))
    print('wrote summary.csv, wtl.csv, tab_two_ds.tex (template), tab_two_ds_long.tex, tab_two_ds_long_20.tex, two_ds_<ds>_seed<s>.csv')

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['molhiv', 'MUTAG', 'PROTEINS'])
    ap.add_argument('--model', choices=list(MODELS))
    ap.add_argument('--seed', type=int)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--methods', default='', help='comma list, e.g. ours (default: all)')
    ap.add_argument('--tag', default='', help='job-file suffix, e.g. oursonly')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--timing-only', action='store_true', help='step102: time every method, no Fid / robustness')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ckpt', default='', help='b_sweep_plot: molhiv checkpoint path (instead of the final_all.csv row)')
    ap.add_argument('--n', type=float, default=float('nan'))
    ap.add_argument('--B', type=float, default=float('nan'))
    ap.add_argument('--stored', type=float, default=float('nan'))
    ap.add_argument('--params', type=int, default=-1)
    ap.add_argument('--mem-gb', type=float, default=0)
    ap.add_argument('--cached', action='store_true', help='step111: PHC weights built once after loading')
    a = ap.parse_args()
    if a.summarize:
        summarize(a)
    else:
        run_job(a)
if __name__ == '__main__':
    main()
