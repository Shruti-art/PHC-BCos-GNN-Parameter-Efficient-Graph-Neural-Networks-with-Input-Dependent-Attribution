# MUTAG, PROTEINS: PGExplainer, SubgraphX, GraphSHAP-IQ and IDEA on the same checkpoints and fidelity protocol.

from __future__ import print_function
import argparse
import csv
import os
import random
import sys
import time
import types
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import step59_graph_fid as S59
from step39_pg_multiseed import load_harness, Graph
H = os.environ['PHC_ROOT']
ALL = ('pg', 'idea', 'sgx', 'gsiq')

def build(a, ns, dset, dcfg, v, n, B):
    if a.backbone == 'GCN':
        return ns['build_model'](v, dset.num_features, dcfg['hidden'], dset.num_classes, n, B, dcfg['dropout'])
    if a.backbone == 'SAGE':
        return ns['build_model'](v, dset.num_features, dcfg['hidden'], dcfg['mid'], dset.num_classes, n, B, dcfg['dropout'])
    return ns['build_model'](dset, dcfg, v, n, B)

def to_graph(d):
    x = d.x.float()
    return Graph(x, d.edge_index.long(), torch.zeros(x.shape[0], dtype=torch.long), int(d.y.view(-1)[0]))

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', required=True, choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--datasets', default='MUTAG,PROTEINS')
    ap.add_argument('--explainers', default='pg,idea,sgx,gsiq')
    ap.add_argument('--code-dir', default=os.path.join(S59.G, 'Backbone-graph'))
    ap.add_argument('--configs', default=os.path.join(H, 'paper_graph_configs.csv'))
    ap.add_argument('--out', default=os.path.join(H, 'experiments', 'graph_expl'))
    ap.add_argument('--dump', default='')
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--sgx-graphs', type=int, default=5)
    ap.add_argument('--gsiq-graphs', type=int, default=10)
    ap.add_argument('--pg-train-graphs', type=int, default=60)
    ap.add_argument('--max-calls', type=int, default=200000)
    ap.add_argument('--max-work', type=int, default=3000000)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    import pandas as pd
    import phc_eval.metrics as MT
    import phc_eval.weighting as WT
    import edge_explainers as EX
    EXPL = [e.strip() for e in a.explainers.split(',') if e.strip()]
    for e in EXPL:
        if e not in ALL:
            raise SystemExit('unknown explainer %s (have %s)' % (e, ALL))
    dev = torch.device('cpu')
    tools = {}
    if 'pg' in EXPL or 'idea' in EXPL:
        import phc_eval.pgexplainer as PG
        tools['PG'] = PG
    if 'idea' in EXPL:
        import step42_idea as S42
        import phc_eval.embedhook as EH
        (Idea, GraphTokenizer) = S42.import_idea(S42.IDEA_ROOT)
        tools.update(S42=S42, EH=EH, Idea=Idea, GT=GraphTokenizer)
    if 'sgx' in EXPL:
        import phc_eval.baselines as BL
        import dig_shim2
        if dig_shim2.SubgraphX is None:
            raise SystemExit('dig_shim2.SubgraphX is None -- DIG did not import')
        tools.update(BL=BL, SGX=dig_shim2.SubgraphX)
    if 'gsiq' in EXPL:
        import step41_graphshapiq as S41
        import phc_eval.embedhook as EH
        from torch_geometric.data import Data
        (GSIQ, GGame, Moeb, how) = S41.import_graphshapiq(S41.GS_ROOT)
        tools.update(S41=S41, EH=EH, Data=Data, Moeb=Moeb, Fast=S41.make_fast_game(GGame), Lite=S41.make_lite(GSIQ))
        print('  GraphSHAP-IQ import: %s' % how)
    if a.backbone == 'GAT':

        def _gw(model, data, route=None, freeze=False, forward=None, verify=True):
            return S59.GatWeighter(ns_holder[0], model, data)
        if 'PG' in tools:
            tools['PG'].EdgeWeighter = _gw
        if 'S42' in tools:

            def _run(model, b, w):
                ew = _gw(model, b)
                return lambda : ew(w)
            tools['S42'].edgeweighter_run = _run
    ns_holder = [None]
    os.makedirs(a.out, exist_ok=True)
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()]
    S59.prepare_data(a.work, datasets)
    (ns, aggs) = load_harness(os.path.join(a.code_dir, S59.SCRIPT[a.backbone]), 'g60_' + a.backbone)
    ns_holder[0] = ns
    cfgs = pd.read_csv(a.configs)
    cfgs = cfgs[cfgs.backbone == a.backbone]
    base = os.path.join(a.out, 'graph_expl_%s%s%s' % (a.backbone, '_smoke' if a.smoke else '', '_' + a.tag if a.tag else ''))
    print('step60  backbone %s  explainers %s' % (a.backbone, EXPL))
    rows = []
    cwd = os.getcwd()
    for ds in datasets:
        os.chdir(a.work)
        dset = ns['load_dataset'](ds)
        os.chdir(cwd)
        dcfg = ns['DATASET_CONFIG'][ds]
        out_dim = dset.num_classes
        for (_, c) in cfgs[cfgs.dataset == ds].iterrows():
            (v, n, B) = (c.variant, int(c.n), float(c.B))
            print('\n  %s / %s  n=%d B=%s' % (ds, v, n, B))
            for seed in S59.SEEDS[:1] if a.smoke else S59.SEEDS:
                ck = S59.ckpt_path(a.backbone, ds, v, seed, n, B)
                if not os.path.isfile(ck):
                    print('    seed %d: checkpoint missing' % seed)
                    continue
                if a.backbone == 'GAT':
                    (tr, va, te) = ns['make_split_indices'](len(dset), seed)
                    (train_ds, test_ds) = (dset[tr], dset[te])
                else:
                    ns['set_seed'](seed)
                    (trl, _vl, tl) = ns['build_loaders'](dset, batch=dcfg['batch'])
                    (train_ds, test_ds) = (trl.dataset, tl.dataset)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                model = build(a, ns, dset, dcfg, v, n, B)
                st = torch.load(ck, map_location=dev)
                sd = st.get('model_state_dict', st) if isinstance(st, dict) else st
                model.load_state_dict(sd, strict=True)
                model.eval()
                for p_ in model.parameters():
                    p_.requires_grad_(False)
                train_G = [to_graph(d) for d in train_ds]
                test_G = [to_graph(d) for d in test_ds]
                if a.smoke:
                    test_G = test_G[:3]
                    train_G = train_G[:40]

                def fwd(x, ei):
                    o = model(x, ei, torch.zeros(x.shape[0], dtype=torch.long))
                    return o[0] if isinstance(o, (tuple, list)) else o
                with torch.no_grad():
                    lt = torch.cat([fwd(g.x, g.edge_index) for g in test_G])
                acc = float((lt.argmax(1) == torch.tensor([g.y for g in test_G])).float().mean())
                ours_cache = {}

                def curve(g, sc):
                    with torch.no_grad():
                        lo = fwd(g.x, g.edge_index)
                    cl = int(lo.argmax(1))
                    p0 = float(torch.softmax(lo, 1)[0, cl])
                    (gid, _) = MT.edge_pair_groups(g.edge_index.numpy())
                    (plus, minus) = ([], [])
                    for s in S59.SPARSITY:
                        m = torch.as_tensor(MT.topk_mask(sc, s, groups=gid))
                        with torch.no_grad():
                            pp = torch.softmax(fwd(g.x, g.edge_index[:, ~m]), 1)
                            pm = torch.softmax(fwd(g.x, g.edge_index[:, m]), 1)
                        plus.append(p0 - float(pp[0, cl]))
                        minus.append(p0 - float(pm[0, cl]))
                    return {'sparsity': list(S59.SPARSITY), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [x - y for (x, y) in zip(plus, minus)]}

                def ours_curve(gi, g):
                    if gi not in ours_cache:
                        ew = S59.GatWeighter(ns, model, g) if a.backbone == 'GAT' else WT.EdgeWeighter(model, g, freeze=False)
                        with torch.no_grad():
                            cl = int(fwd(g.x, g.edge_index).argmax(1))
                        E = g.edge_index.shape[1]
                        sc = EX.ours(lambda w: ew(w)[0, cl], E, torch.arange(E), dev)
                        ours_cache[gi] = curve(g, np.asarray(sc, np.float64))
                    return ours_cache[gi]
                r = dict(dataset=ds, backbone=a.backbone, variant=v, n=n, B=B, seed=seed, params=sum((p_.numel() for p_ in model.parameters())), test_acc=acc, test_graphs=len(test_G), train_graphs=len(train_G))
                dump = {}
                for e in EXPL:
                    t_train = 0.0
                    (scorer, limit) = (None, len(test_G))
                    try:
                        if e == 'pg':
                            t0 = time.time()
                            (net, _i) = tools['PG'].train_pgexplainer(model, train_G[:a.pg_train_graphs], dev, seed=seed)
                            t_train = time.time() - t0
                            scorer = lambda g: tools['PG'].explain_pgexplainer(model, g, net)
                        elif e == 'idea':
                            site = tools['EH'].EmbeddingSite(model, train_G[0])
                            (rerr, ok) = site.check_replay(train_G[0])
                            if not ok:
                                raise RuntimeError('embedding replay failed %.2e' % rerr)
                            A = types.SimpleNamespace(codebook_size=32, gt_lr=0.01, gt_epochs=10, batch_size=64, epochs=10, lr=0.0005)
                            rng = random.Random(seed)
                            t0 = time.time()
                            (tok, _i1) = tools['S42'].fit_tokenizer(tools['GT'], model, site, train_G, int(train_G[0].x.shape[1]), A, rng, False)
                            (exp, _i2) = tools['S42'].fit_idea(tools['Idea'], model, site, tok, train_G, A, rng, tools['S42'].edgeweighter_run, False)
                            t_train = time.time() - t0
                            scorer = lambda g: tools['S42'].idea_scores(exp, site, g)
                        elif e == 'sgx':
                            limit = a.sgx_graphs

                            def scorer(g):
                                s = tools['BL'].explain_subgraphx(model, g, out_dim, dev, max_nodes=5, cls=tools['SGX'])
                                if isinstance(s, tuple):
                                    raise RuntimeError(s[1])
                                return s.detach().cpu().numpy()
                        elif e == 'gsiq':
                            limit = a.gsiq_graphs
                            S41 = tools['S41']
                            wrapped = S41.Wrap(model).eval()
                            site = tools['EH'].EmbeddingSite(model, test_G[0])
                            L = S41.receptive_field(site, test_G[0])
                            prng = np.random.default_rng(0)
                            state = {'first': True}

                            def scorer(g):
                                data = tools['Data'](x=g.x, edge_index=g.edge_index, y=torch.tensor([g.y]))
                                data.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
                                with torch.no_grad():
                                    pred = int(wrapped(g.x, g.edge_index, data.batch).view(-1).argmax())
                                game = tools['Fast'](wrapped, x_graph=data, max_neighborhood_size=L, class_id=pred, masking_mode='feature-removal', normalize=True, baseline=data.x.mean(0))
                                if state['first']:
                                    state['first'] = False
                                    if game.parity(prng) > 0.0001:
                                        game._use_parent = True
                                gs = tools['Lite'](game)
                                (K, _top) = S41.choose_k(gs.neighbors, a.max_calls, a.max_work)
                                (moeb, _si2) = gs.explain(max_interaction_size=K, order=2, efficiency_routine=True)
                                sv = tools['Moeb'](moebius_coefficients=moeb).moebius_to_shapley_interaction(order=1, index='k-SII')
                                nn_ = int(g.x.shape[0])
                                phi = np.array([S41.iv_get(sv, (i,)) for i in range(nn_)])
                                ei = g.edge_index.numpy()
                                return (phi[ei[0]] + phi[ei[1]]) / 2.0
                    except Exception as ex:
                        print('    seed %d %s setup failed: %s: %s' % (seed, e, type(ex).__name__, str(ex)[:120]))
                        scorer = None
                    (ce, co, tm, recs) = ([], [], [], [])
                    if scorer is not None:
                        for (gi, g) in enumerate(test_G[:limit]):
                            if g.edge_index.shape[1] < 2:
                                continue
                            try:
                                t0 = time.time()
                                sc = np.asarray(scorer(g), np.float64).reshape(-1)
                                tm.append(1000.0 * (time.time() - t0))
                            except Exception as ex:
                                print('    seed %d %s graph %d failed: %s' % (seed, e, gi, str(ex)[:100]))
                                continue
                            ce.append(curve(g, sc))
                            co.append(ours_curve(gi, g))
                            recs.append(dict(test_pos=gi, score=sc.astype(np.float32), fid_plus=np.asarray(ce[-1]['fid_plus'], np.float32), fid_minus=np.asarray(ce[-1]['fid_minus'], np.float32)))
                    for (key, cs) in ((e, ce), ('ours_on_' + e, co)):
                        if cs:
                            ag = MT.aggregate_curves(cs)
                            r['fid_plus_' + key] = MT.fid_auc(ag, 'fid_plus', lo=0.2)
                            r['fid_minus_' + key] = MT.fid_auc(ag, 'fid_minus', lo=0.2)
                        else:
                            r['fid_plus_' + key] = r['fid_minus_' + key] = float('nan')
                    r['n_' + e] = len(ce)
                    r['ms_' + e] = float(np.mean(tm)) if tm else float('nan')
                    r['train_s_' + e] = t_train
                    dump[e] = recs
                rows.append(r)
                print('    seed %-5d acc %.4f  %s' % (seed, acc, '  '.join(('%s %.3f/%.3f (ours %.3f/%.3f, n=%d)' % (e, r['fid_plus_' + e], r['fid_minus_' + e], r['fid_plus_ours_on_' + e], r['fid_minus_ours_on_' + e], r['n_' + e]) for e in EXPL))))
                if a.dump:
                    dd = os.path.join(a.dump, 'graph_expl', a.backbone, ds, v)
                    os.makedirs(dd, exist_ok=True)
                    torch.save(dict(meta=r, explainers=dump), os.path.join(dd, 'seed%d_%s.pt' % (seed, '_'.join(EXPL))))
                keys = []
                for rr in rows:
                    keys += [k for k in rr if k not in keys]
                with open(base + '.csv', 'w') as fh:
                    w_ = csv.DictWriter(fh, fieldnames=keys, restval='')
                    w_.writeheader()
                    for rr in rows:
                        w_.writerow(rr)
    print('\nwritten %s.csv' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
