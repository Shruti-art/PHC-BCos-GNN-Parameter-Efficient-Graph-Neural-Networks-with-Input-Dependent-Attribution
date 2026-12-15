# IDEA explainer (prototype-based mask generator, trained once per seed) on MUTAG, PROTEINS and ogbg-molhiv.

from __future__ import print_function
import argparse
import csv
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from step39_pg_multiseed import SEEDS, VARIANTS, BCOS, FILES, load_harness, Graph, paired, ms, bar
IDEA_ROOT = os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/third_party/IDEA')

# Imports idea.
def import_idea(root):
    for p in (root, os.path.join(root, 'explainer')):
        if p not in sys.path:
            sys.path.insert(0, p)
    missing = []
    for mod in ('geomloss', 'sklearn'):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        raise ImportError('IDEA needs %s.  Install into phc_explain WITHOUT touching torch:  pip install --no-deps %s' % (', '.join(missing), ' '.join(('scikit-learn' if m == 'sklearn' else m for m in missing))))
    from idea import Idea
    from graph_tokenizer import GraphTokenizer
    import idea as _i
    if not os.path.abspath(_i.__file__).startswith(os.path.abspath(root)):
        raise RuntimeError('imported idea.py from %s, not the repository' % _i.__file__)
    return (Idea, GraphTokenizer)

# Block-diagonal batches of Graph objects, reshuffled by the caller.
def batches(graph_list, size, rng):
    order = list(range(len(graph_list)))
    rng.shuffle(order)
    for k in range(0, len(order), size):
        (xs, eis, bs, ys, off) = ([], [], [], [], 0)
        for (j, i) in enumerate(order[k:k + size]):
            g = graph_list[i]
            xs.append(g.x)
            eis.append(g.edge_index + off)
            bs.append(torch.full((g.x.shape[0],), j, dtype=torch.long))
            ys.append(g.y)
            off += g.x.shape[0]
        yield Graph(torch.cat(xs), torch.cat(eis, dim=1), torch.cat(bs), torch.tensor(ys, dtype=torch.long))

def pool(z, batch):
    from torch_geometric.nn import global_mean_pool
    return global_mean_pool(z, batch)

# IDEA's stage 1: train the two codebooks on THIS model's embeddings.
def fit_tokenizer(GraphTokenizer, model, site, train_graphs, n_feat, a, rng, log):
    tok = GraphTokenizer(codebook_size=a.codebook_size, codebook_dims=site.dim, decoder_dims=n_feat)
    opt = torch.optim.Adam(tok.parameters(), lr=a.gt_lr, weight_decay=1e-05)
    ce = torch.nn.CrossEntropyLoss()
    t0 = time.time()
    last = None
    for ep in range(a.gt_epochs):
        tok.train()
        tot = cor = cnt = 0
        for b in batches(train_graphs, a.batch_size, rng):
            opt.zero_grad()
            with torch.no_grad():
                emb = site.embedding(b, grad=False)
            (xa, xb, tok_loss, _e, _n, _ed, _rq) = tok(emb, b.x, b.edge_index, use_sk=True)
            pa = site.prediction(b, xa, grad=True)
            pb = site.prediction(b, xb, grad=True)
            uni = torch.ones_like(pa) / pa.size(1)
            la = F.kl_div(F.log_softmax(pa, dim=1), uni, reduction='batchmean')
            lb = ce(pb, b.y)
            loss = tok_loss + la + lb
            loss.backward()
            opt.step()
            tot += float(loss)
            cor += int((pb.argmax(1) == b.y).sum())
            cnt += int(b.y.numel())
        last = (tot, cor / float(max(cnt, 1)))
        if log:
            print('      tokenizer epoch %2d  loss %.4f  codebook-B acc %.3f' % (ep + 1, tot, last[1]))
    return (tok, {'gt_train_s': time.time() - t0, 'gt_final_acc_b': last[1] if last else float('nan')})

# IDEA's stage 2, as Idea.train does it, with the mask routed through EdgeWeighter instead of PyG's set_masks.
def fit_idea(Idea, model, site, tok, train_graphs, a, rng, weighted_run, log):
    exp = Idea(epochs=a.epochs, lr=a.lr, codebook_size=a.codebook_size, codebook_channels=site.dim)
    exp.rv_emd_model.base_codebook.embedding.weight.data = tok.codebook_a.embedding.weight.data.clone()
    exp.rv_emd_model.exp_codebook.embedding.weight.data = tok.codebook_b.embedding.weight.data.clone()
    t0 = time.time()
    losses = []
    gate = None
    for ep in range(a.epochs):
        tot = 0.0
        for b in batches(train_graphs, a.batch_size, rng):
            with torch.no_grad():
                z = site.embedding(b, grad=False)
                target = pool(z, b.batch)
            exp.optimizer.zero_grad()
            temp = exp._get_temperature(ep)
            inp = torch.cat([z[b.edge_index[0]], z[b.edge_index[1]]], dim=-1)
            logits = exp.mlp(inp).view(-1)
            em = exp._concrete_sample(logits, temp)
            w = em.sigmoid()
            zm = site.embedding(b, grad=True, run=weighted_run(model, b, w))
            emd = pool(zm, b.batch)
            (loss, _d, _r) = exp.rv_emd_model(emd, target)
            loss = loss * exp.coeffs['emd']
            loss.backward()
            if gate is None:
                gm = [p.grad for p in exp.mlp.parameters() if p.grad is not None]
                gate = bool(gm) and any((bool((x != 0).any()) for x in gm))
                if not gate:
                    raise RuntimeError('the IDEA mask network received NO gradient on the first batch: the edge weight is not reaching the embedding.  Stopping rather than training on noise (this exact failure mode cost five rounds on PGExplainer).')
            exp.optimizer.step()
            tot += float(loss)
        losses.append(tot)
        if log:
            print('      IDEA epoch %2d  temp %.2f  rqvae loss %.4f' % (ep + 1, exp._get_temperature(ep), tot))
    exp.mlp.eval()
    exp.rv_emd_model.eval()
    return (exp, {'idea_train_s': time.time() - t0, 'idea_loss_first': losses[0] if losses else float('nan'), 'idea_loss_last': losses[-1] if losses else float('nan')})

# Idea.forward: logits of the mask MLP on [z_u || z_v].
def idea_scores(exp, site, g):
    with torch.no_grad():
        z = site.embedding(g, grad=False)
        inp = torch.cat([z[g.edge_index[0]], z[g.edge_index[1]]], dim=-1)
        return exp.mlp(inp).view(-1).numpy().astype(np.float64)

# A forward of `model` on batch b with edge weight w, via EdgeWeighter.
def edgeweighter_run(model, b, w):
    import phc_eval.weighting as WT
    ew = WT.EdgeWeighter(model, b, freeze=False)
    return lambda : ew(w)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='Mutagenicity', choices=['BA2Motif', 'Mutagenicity'])
    ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
    ap.add_argument('--seeds', default=','.join((str(s) for s in SEEDS)))
    ap.add_argument('--bcos-only', action='store_true')
    ap.add_argument('--graphs', type=int, default=40)
    ap.add_argument('--train-graphs', type=int, default=0, help='0 = the whole training split, as IDEA does')
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=0.0005)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--codebook-size', type=int, default=32)
    ap.add_argument('--gt-lr', type=float, default=0.01)
    ap.add_argument('--gt-epochs', type=int, default=10)
    ap.add_argument('--pg-train-graphs', type=int, default=60)
    ap.add_argument('--idea-root', default=IDEA_ROOT)
    ap.add_argument('--root', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/data'))
    ap.add_argument('--out', default=os.path.join(os.environ['PHC_ROOT'], 'experiments'))
    ap.add_argument('--base', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks/Graph-classification/Backbone-graph'))
    ap.add_argument('--convention', default='narrow')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--mid', type=int, default=32)
    ap.add_argument('--dropout', type=float, default=0.5)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--B', type=float, default=1.5)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    (Idea, GraphTokenizer) = import_idea(a.idea_root)
    import phc_eval.edges as ED
    import phc_eval.metrics as MT
    import phc_eval.datasets as DS
    import phc_eval.pgexplainer as PG
    import phc_eval.embedhook as EH
    print('step42   IDEA from %s   pgexplainer v%s   embedhook v%s' % (a.idea_root, PG.__version__, EH.__version__))
    dev = torch.device('cpu')
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    import torch_geometric.datasets as D
    if a.dataset == 'BA2Motif':
        ds = D.BA2MotifDataset(os.path.join(a.root, 'BA2Motif'))
        (gtname, build_feat, tag, bad) = ('ba2motif', True, '', set())
    else:
        ds = D.TUDataset(os.path.join(a.root, 'TU'), name='Mutagenicity')
        (gtname, build_feat, tag) = ('mutagenicity', False, 'fixsplit')
        bad = set((int(i) for i in DS.malformed_index().tolist()))
    y = DS.class_labels(ds)
    out_dim = int(y.max()) + 1
    feat = 'degfeat' if build_feat else 'rawfeat'
    suf = '__' + tag if tag else ''

    def split(seed):
        if a.dataset == 'BA2Motif':
            idx = DS.stratified_index(ds, y, seed=seed)
            ntr = int(0.8 * idx.size)
            return (idx[:ntr], idx[ntr:])
        return DS.stratified_split(ds, y, seed=seed, train_frac=0.8, exclude=sorted(bad))
    cache = {}

    def graph(gi):
        gi = int(gi)
        if gi not in cache:
            g = ds[gi]
            x = (DS.degree_onehot(g) if build_feat else g.x).float()
            cache[gi] = Graph(x, g.edge_index.long(), torch.zeros(x.shape[0], dtype=torch.long), int(g.y.view(-1)[0]))
        return cache[gi]
    in_dim = int(graph(0).x.shape[1])
    (ns, aggs) = load_harness(os.path.join(a.base, FILES[a.backbone]), 's42_%s_%s' % (a.dataset, a.backbone))

    def build(variant):
        bm = ns['build_model']
        if a.backbone == 'GCN':
            return bm(variant, in_dim, a.hidden, out_dim, a.n, a.B, a.dropout)
        if a.backbone == 'SAGE':
            return bm(variant, in_dim, a.hidden, a.mid, out_dim, a.n, a.B, a.dropout)
        cfg = {'hid': a.hidden, 'pool': 'mean', 'dropout': a.dropout}

        class _DS(object):
            num_features = in_dim
            num_classes = out_dim
        return bm(_DS(), cfg, variant, a.n, a.B)
    variants = [v for v in VARIANTS[a.backbone] if not a.bcos_only or v in BCOS]
    rows = []
    for variant in variants:
        bar('%s / %s / %s   IDEA (over PGExplainer)' % (a.dataset, a.backbone, variant))
        hdr = False
        for seed in seeds:
            ck = os.path.join(a.out, 'checkpoints', '%s_%s__%s__%s__n%d__seed%d%s.pt' % (a.dataset, feat, a.backbone, variant, a.n, seed, suf))
            if not os.path.isfile(ck):
                print('  %-6d checkpoint missing' % seed)
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = build(variant)
            model.load_state_dict(torch.load(ck, map_location=dev))
            model = model.to(dev).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            (tr, te) = split(seed)
            trl = tr.tolist() if a.train_graphs <= 0 else tr.tolist()[:a.train_graphs]
            train_graphs = [graph(i) for i in trl]
            site = EH.EmbeddingSite(model, train_graphs[0])
            (rerr, ok) = site.check_replay(train_graphs[0])
            if not ok:
                print("  %-6d embedding replay FAILED (%.2e): the output does not depend on the input only through %s -- IDEA's model.prediction() cannot be provided faithfully; skipping this variant." % (seed, rerr, site))
                break
            if not hdr:
                print('  embedding site %s, replay error %.1e' % (site, rerr))
                print('  %-6s %-15s %-15s %-15s %-4s %s' % ('seed', 'IDEA ROC  AP', 'PG ROC  AP', 'ours ROC  AP', 'n', 'train s (tok+idea)'))
                print('  ' + '-' * 74)
                hdr = True
            rng = random.Random(seed)
            try:
                (tok, i1) = fit_tokenizer(GraphTokenizer, model, site, train_graphs, in_dim, a, rng, a.verbose)
                (exp, i2) = fit_idea(Idea, model, site, tok, train_graphs, a, rng, edgeweighter_run, a.verbose)
            except Exception as e:
                print('  %-6d IDEA failed: %s: %s' % (seed, type(e).__name__, str(e)[:160]))
                continue
            try:
                (pgnet, _pinfo) = PG.train_pgexplainer(model, train_graphs[:a.pg_train_graphs], dev, seed=seed)
            except Exception as e:
                pgnet = None
                print('  %-6d PGExplainer failed: %s' % (seed, type(e).__name__))
            res = {k: ([], []) for k in ('idea', 'pg', 'ours')}
            nok = 0
            for gi in te.tolist():
                if nok >= a.graphs:
                    break
                g = graph(gi)
                try:
                    gt = DS.load_edge_groundtruth(gtname, gi, convention=a.convention)
                except Exception:
                    continue
                if gt.size != int(g.edge_index.shape[1]) or gt.sum() == 0:
                    continue
                (gid, _) = MT.edge_pair_groups(g.edge_index.numpy())
                sc = {'idea': idea_scores(exp, site, g)}
                if pgnet is not None:
                    sc['pg'] = PG.explain_pgexplainer(model, g, pgnet)
                if variant in BCOS:
                    try:
                        sc['ours'] = ED.edge_attribution(model, g)['edge_attr'].detach().numpy()
                    except Exception:
                        pass
                (ev, defined) = ({}, True)
                for (k, s) in sc.items():
                    r = MT.explanation_auc(s, gt, groups=gid)
                    if not r.get('defined', True):
                        defined = False
                        break
                    ev[k] = (float(r['roc_auc']), float(r['average_precision']))
                if not defined:
                    continue
                for (k, (roc, apv)) in ev.items():
                    res[k][0].append(roc)
                    res[k][1].append(apv)
                nok += 1
            row = {'dataset': a.dataset, 'backbone': a.backbone, 'variant': variant, 'seed': seed, 'graphs': nok, 'train_graphs': len(train_graphs), 'embed_site': repr(site), 'replay_err': rerr}
            row.update(i1)
            row.update(i2)
            for k in ('idea', 'pg', 'ours'):
                (v0, v1) = res[k]
                row['%s_roc' % k] = float(np.mean(v0)) if v0 else float('nan')
                row['%s_ap' % k] = float(np.mean(v1)) if v1 else float('nan')
                row['%s_absdev' % k] = float(np.mean([abs(x - 0.5) for x in v0])) if v0 else float('nan')
            rows.append(row)

            def f2(k):
                return '%.4f %.4f' % (row['%s_roc' % k], row['%s_ap' % k]) if res[k][0] else '   -      -  '
            print('  %-6d %-15s %-15s %-15s %-4d %.0f+%.0f' % (seed, f2('idea'), f2('pg'), f2('ours'), nok, row['gt_train_s'], row['idea_train_s']))
    if not rows:
        print('no rows -- nothing written')
        return 1
    base = os.path.join(a.out, 'multiseed_idea_%s_%s' % (a.dataset, a.backbone))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(base + '.csv', 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    bar('SUMMARY  mean +- sd over seeds')
    tex = []
    for variant in variants:
        rs = [r for r in rows if r['variant'] == variant]
        if not rs:
            continue
        print('  %s' % variant)
        for (k, lab) in (('ours', 'Ours'), ('idea', 'IDEA'), ('pg', 'PGExplainer')):
            roc = [r['%s_roc' % k] for r in rs]
            if all((v != v for v in roc)):
                continue
            above = sum((1 for v in roc if v == v and v > 0.5))
            nn = sum((1 for v in roc if v == v))
            print('    %-12s ROC %-17s AP %-17s |dev| %-17s sign %d/%d' % (lab, ms(roc), ms([r['%s_ap' % k] for r in rs]), ms([r['%s_absdev' % k] for r in rs]), above, nn))
            tex.append((variant, lab, ms(roc), ms([r['%s_ap' % k] for r in rs]), above, nn))
        pairs = [('idea', 'pg', 'IDEA - PGExplainer (its base)')]
        if variant in BCOS:
            pairs = [('ours', 'idea', 'Ours - IDEA')] + pairs
        for (x, z, lab) in pairs:
            for metric in ('roc', 'ap'):
                st = paired([r['%s_%s' % (x, metric)] for r in rs], [r['%s_%s' % (z, metric)] for r in rs])
                if st:
                    print('    %-30s %-4s %+.4f +- %.4f  CI [%+.4f, %+.4f]  t=%.2f p=%.2g  wins %d/%d' % (lab, metric, st['mean'], st['sd'], st['lo'], st['hi'], st['t'], st['p'], st['wins'], st['n']))
        print('    one-off training cost (CPU): tokenizer %s s, IDEA %s s' % (ms([r['gt_train_s'] for r in rs]), ms([r['idea_train_s'] for r in rs])))
    with open(base + '.tex', 'w') as fh:
        fh.write('%% %s / %s, IDEA (official code; masks via EdgeWeighter; trained on the codebook loss only, as released), mean $\\pm$ std over seeds\n' % (a.dataset, a.backbone))
        fh.write('\\begin{tabular}{llrrr}\n\\toprule\nVariant & Explainer & ROC-AUC & AvgPrec & sign \\\\\n\\midrule\n')
        for (variant, lab, roc, apv, above, nn) in tex:
            fh.write('%s & %s & %s & %s & %d/%d \\\\\n' % (variant, lab, roc.replace('+-', '$\\pm$'), apv.replace('+-', '$\\pm$'), above, nn))
        fh.write('\\bottomrule\n\\end{tabular}\n')
    print('\n  written %s.csv / .tex' % os.path.basename(base))
    return 0
if __name__ == '__main__':
    sys.exit(main())
