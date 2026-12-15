# ogbg-molhiv graph classification: scaffold split, training (ROC-AUC, 10 seeds) and the (n, B) search.

import os
import sys
import time
import glob
import json
import random
import argparse
from contextlib import contextmanager
import numpy as np
import pandas as pd
TRAPZ = getattr(np, 'trapezoid', None) or np.trapz
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ogbg_models as M
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FORBIDDEN = os.path.abspath(os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks'))
DATASET = 'ogbg-molhiv'
BACKBONES = ['GCN', 'GAT', 'GraphSAGE']
N_VALUES = [2, 4, 8, 16]
B_VALUES = [1.0, 1.5, 2.0, 2.5]
HIDDEN = 128
OUT_DIM = 64
LAYERS = 3
DROPOUT = 0.2
BATCH = 64
LR = 0.001
WEIGHT_DECAY = 0.0001
MAX_EPOCHS = 100
PATIENCE = 20
SWEEP_SEEDS = 3
FINAL_SEEDS = 10
BUDGET_FRACTIONS = [0.1, 0.25, 0.5]
HEADLINE_BUDGET = 0.25
AUDIT_GRAPHS = 25
EXPLAIN_GRAPHS = 30
DELETION_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
EXACT_THRESHOLD = 0.001

def out_dir(args):
    path = os.path.abspath(os.path.join(args.root, 'ogbg-level'))
    if path == FORBIDDEN or path.startswith(FORBIDDEN + os.sep):
        raise SystemExit('REFUSING to write inside the original project: %s' % path)
    os.makedirs(path, exist_ok=True)
    for sub in ['checkpoints', 'tables', 'plots']:
        os.makedirs(os.path.join(path, sub), exist_ok=True)
    return path

# Sets the random seeds (python, numpy, torch).
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# The (n, B) grid for one variant.
def configs_for(variant):
    if variant == 'Baseline':
        return [(1, 1.0)]
    if variant == 'BCOS':
        return [(1, B) for B in B_VALUES]
    if variant == 'PHC':
        return [(n, 1.0) for n in N_VALUES]
    return [(n, B) for n in N_VALUES for B in B_VALUES]

def all_configs():
    return [(v, n, B) for v in M.VARIANTS for (n, B) in configs_for(v)]

# Merges csv.
def merge_csv(table, path, keys):
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        previous = pd.read_csv(path)
        if all((k in previous.columns for k in keys)):
            table = pd.concat([previous, table], ignore_index=True)
            table = table.drop_duplicates(subset=keys, keep='last')
    table.to_csv(path, index=False)
    return table
_CACHE = {}

# Dataset, official scaffold split, loaders, evaluator, pos_weight.
def load_data(root):
    if 'data' in _CACHE:
        return _CACHE['data']
    from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
    from torch_geometric.loader import DataLoader
    dataset = PygGraphPropPredDataset(name=DATASET, root=os.path.join(root, 'ogbg-level', 'data'))
    split = dataset.get_idx_split()
    train_set = dataset[split['train']]
    y = train_set.y
    pos = float(y.sum().item())
    neg = float(len(y) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=DEVICE)
    loaders = dict(train=DataLoader(train_set, batch_size=BATCH, shuffle=True), valid=DataLoader(dataset[split['valid']], batch_size=BATCH), test=DataLoader(dataset[split['test']], batch_size=BATCH))
    _CACHE['data'] = (dataset, loaders, Evaluator(name=DATASET), pos_weight)
    return _CACHE['data']

# Runs epoch.
def run_epoch(model, loader, optimiser, pos_weight):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(DEVICE)
        optimiser.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.binary_cross_entropy_with_logits(out, data.y.float().view(-1), pos_weight=pos_weight)
        loss.backward()
        optimiser.step()
        total += loss.item()
    return total / max(len(loader), 1)

@torch.no_grad()
def score(model, loader, evaluator):
    from sklearn.metrics import average_precision_score
    model.eval()
    (y_true, y_pred) = ([], [])
    for data in loader:
        data = data.to(DEVICE)
        out = model(data.x, data.edge_index, data.batch)
        y_pred.append(torch.sigmoid(out).view(-1, 1).cpu())
        y_true.append(data.y.view(-1, 1).cpu())
    y_true = torch.cat(y_true)
    y_pred = torch.cat(y_pred)
    auc = evaluator.eval({'y_true': y_true, 'y_pred': y_pred})['rocauc']
    ap = float(average_precision_score(y_true.numpy(), y_pred.numpy()))
    return (auc, ap)

# Train one model.
def train_one(variant, backbone, n, B, seed, loaders, evaluator, pos_weight, checkpoint_path=None, max_epochs=MAX_EPOCHS, quiet=False):
    set_seed(seed)
    model = M.build_model(variant, backbone, HIDDEN, OUT_DIM, n, B, DROPOUT, LAYERS).to(DEVICE)
    counts = model.parameter_counts()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    (best_val, best_state, best_epoch, waited) = (-1.0, None, 0, 0)
    started = time.time()
    for epoch in range(1, max_epochs + 1):
        run_epoch(model, loaders['train'], optimiser, pos_weight)
        (val_auc, _) = score(model, loaders['valid'], evaluator)
        if val_auc > best_val:
            (best_val, best_epoch, waited) = (val_auc, epoch, 0)
            best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    (test_auc, test_ap) = score(model, loaders['test'], evaluator)
    elapsed = time.time() - started
    if checkpoint_path:
        torch.save(dict(model_state_dict=best_state, variant=variant, backbone=backbone, n=n, B=B, seed=seed, hidden=HIDDEN, out_dim=OUT_DIM, layers=LAYERS, dropout=DROPOUT, val_auc=best_val, test_auc=test_auc), checkpoint_path)
    row = dict(backbone=backbone, variant=variant, n=n, B=B, seed=seed, val_auc=best_val, test_auc=test_auc, test_ap=test_ap, best_epoch=best_epoch, epochs_run=epoch, seconds=elapsed, hidden=model.hid, out_width=model.out, **counts, checkpoint=os.path.basename(checkpoint_path) if checkpoint_path else '')
    if not quiet:
        print('  %-9s n=%-3d B=%-4.1f seed %d  val %.4f  test %.4f  params %6d (+%d enc)  %3d ep  %5.1fs' % (variant, n, B, seed, best_val, test_auc, counts['params_model'], counts['params_encoder'], epoch, elapsed))
    return row

# Stage: check.
def stage_check(args):
    ok = True

    def report(label, good, detail=''):
        nonlocal ok
        ok = ok and bool(good)
        print('  [%s] %-44s %s' % ('OK' if good else '--', label, detail))
    print('\nENVIRONMENT')
    try:
        import ogb
        report('ogb', True, ogb.__version__)
    except Exception as error:
        report('ogb', False, str(error))
        return False
    report('cuda', torch.cuda.is_available(), str(DEVICE))
    report('visible devices', True, os.environ.get('CUDA_VISIBLE_DEVICES', '(all)'))
    path = out_dir(args)
    report('output dir', True, path)
    report('outside the original project', not path.startswith(FORBIDDEN), FORBIDDEN)
    print('\nDATA')
    started = time.time()
    (dataset, loaders, evaluator, pos_weight) = load_data(args.root)
    report('ogbg-molhiv loaded', True, '%d graphs, %.1fs' % (len(dataset), time.time() - started))
    report('split sizes', True, 'train %d  valid %d  test %d' % (len(loaders['train'].dataset), len(loaders['valid'].dataset), len(loaders['test'].dataset)))
    report('pos_weight from train split', True, '%.2f' % pos_weight.item())
    print('\nMODELS  (build, forward, parameter counts)')
    batch = next(iter(loaders['valid'])).to(DEVICE)
    rows = []
    for backbone in args.backbones:
        for (variant, n, B) in all_configs():
            if B != configs_for(variant)[0][1]:
                continue
            try:
                model = M.build_model(variant, backbone, HIDDEN, OUT_DIM, n, B, DROPOUT, LAYERS).to(DEVICE).eval()
                with torch.no_grad():
                    out = model(batch.x, batch.edge_index, batch.batch)
                counts = model.parameter_counts()
                good = out.shape[0] == int(batch.batch.max()) + 1 and bool(torch.isfinite(out).all())
                rows.append(dict(backbone=backbone, variant=variant, n=n, **counts))
                report('%s %s n=%d' % (backbone, variant, n), good, 'params %d (+%d encoder)' % (counts['params_model'], counts['params_encoder']))
                del model
            except Exception as error:
                report('%s %s' % (backbone, variant), False, str(error)[:60])
    if rows:
        table = pd.DataFrame(rows)
        print('\n  compression against the Baseline of the same backbone')
        for (backbone, group) in table.groupby('backbone'):
            base = group[group.variant == 'Baseline'].params_model.iloc[0]
            for (_, r) in group.sort_values(['variant', 'n']).iterrows():
                pct = 100.0 * r.params_model / base
                flag = '  <- fits 25%' if pct <= 25.0 else ''
                print('    %-10s %-9s n=%-3d %7d  %5.1f%% of baseline%s' % (backbone, r.variant, r.n, r.params_model, pct, flag))
            best = group[group.variant == 'PHC-BCOS']
            if len(best):
                b = best.loc[best.params_model.idxmin()]
                print('    %-10s best PHC-BCos compression: n=%d at %.1f%%' % (backbone, b.n, 100.0 * b.params_model / base))
    print('\nSMOKE TRAIN  (%d steps each - does the loss move?)' % args.smoke)
    for backbone in args.backbones:
        for variant in M.VARIANTS:
            (n, B) = configs_for(variant)[-1]
            try:
                set_seed(0)
                model = M.build_model(variant, backbone, HIDDEN, OUT_DIM, n, B, DROPOUT, LAYERS).to(DEVICE)
                opt = torch.optim.Adam(model.parameters(), lr=LR)
                losses = []
                model.train()
                for (i, data) in enumerate(loaders['train']):
                    if i >= args.smoke:
                        break
                    data = data.to(DEVICE)
                    opt.zero_grad()
                    out = model(data.x, data.edge_index, data.batch)
                    loss = F.binary_cross_entropy_with_logits(out, data.y.float().view(-1), pos_weight=pos_weight)
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                first = float(np.mean(losses[:5]))
                last = float(np.mean(losses[-5:]))
                moved = np.isfinite(last) and last < first
                report('%s %s smoke' % (backbone, variant), moved, 'loss %.4f -> %.4f' % (first, last))
                del model
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
            except Exception as error:
                report('%s %s smoke' % (backbone, variant), False, str(error)[:60])
    print('\nEXPLANATION MODE  (value-identical rewrite, completeness)')
    for backbone in args.backbones:
        (variant, n, B) = ('PHC-BCOS', N_VALUES[1], B_VALUES[2])
        set_seed(0)
        model = M.build_model(variant, backbone, HIDDEN, OUT_DIM, n, B, 0.0, LAYERS).to(DEVICE).eval()
        (drift, comp) = completeness_of(model, batch)
        report('%s rewrite value-identical' % backbone, drift < 0.0001, '%.2e' % drift)
        report('%s completeness' % backbone, comp < EXACT_THRESHOLD, '%.2e' % comp)
        del model
    print('\nPLAN')
    per_backbone = len(all_configs())
    print('    configs per backbone : %d' % per_backbone)
    for v in M.VARIANTS:
        print('      %-9s %d' % (v, len(configs_for(v))))
    print('    sweep  : %d configs x %d seeds = %d runs' % (per_backbone, args.seeds, per_backbone * args.seeds))
    print('    final  : %d variants x %d seeds = %d runs' % (len(M.VARIANTS), FINAL_SEEDS, len(M.VARIANTS) * FINAL_SEEDS))
    total = per_backbone * args.seeds + len(M.VARIANTS) * FINAL_SEEDS
    print('    total per backbone   : %d runs' % total)
    print('    at 3 / 5 / 8 min per run : %.1f / %.1f / %.1f hours' % (total * 3 / 60, total * 5 / 60, total * 8 / 60))
    print('    three backbones on three GPUs run in parallel, so wall clock')
    print('    is one backbone, not three.')
    print('\n%s' % ('READY' if ok else 'NOT READY - fix the lines marked --'))
    return ok

# ||h|| sign(cos) |cos|^B == (h W^T / ||W||) * |cos|^(B-1).
def bcos_rewrite(self, h, W):
    z = h @ W.t()
    hn = h.norm(dim=1, keepdim=True) + self.eps
    wn = W.norm(dim=1, keepdim=True).t() + self.eps
    cos = torch.clamp(z / (hn * wn), -1 + 1e-06, 1 - 1e-06)
    return z / wn * cos.abs().pow(self.B - 1).detach()

# LayerNorm with sigma detached, so the layer is linear in z.
class LinearNorm(nn.Module):

    def __init__(self, ln, drop_beta=True):
        super().__init__()
        self.eps = ln.eps
        self.affine = ln.elementwise_affine
        self.drop_beta = drop_beta
        self.w = ln.weight if ln.elementwise_affine else None
        self.b = ln.bias if ln.elementwise_affine else None

    # Forward pass.
    def forward(self, z):
        mu = z.mean(-1, keepdim=True)
        sigma = (z.var(-1, unbiased=False, keepdim=True) + self.eps).sqrt()
        out = (z - mu) / sigma.detach()
        if self.affine:
            out = out * self.w
            if not self.drop_beta:
                out = out + self.b
        return out

@contextmanager
def explanation_mode(model, drop_beta=True):
    saved = M.BCosTransform.forward
    M.BCosTransform.forward = bcos_rewrite
    targets = [(mod, name, child) for mod in model.modules() for (name, child) in list(mod.named_children()) if isinstance(child, nn.LayerNorm)]
    for (mod, name, child) in targets:
        setattr(mod, name, LinearNorm(child, drop_beta))
    bias = None
    if drop_beta and model.classifier.bias is not None:
        bias = model.classifier.bias.data.clone()
        model.classifier.bias.data.zero_()
    try:
        yield
    finally:
        M.BCosTransform.forward = saved
        for (mod, name, child) in targets:
            setattr(mod, name, child)
        if bias is not None:
            model.classifier.bias.data.copy_(bias)

# Node-feature attribution of the graph score, and the score itself.
def attribution_for(model, data, drop_beta=True):
    with explanation_mode(model, drop_beta):
        h = model.embed(data.x).detach().requires_grad_(True)
        (out, _, _) = model.forward_from_embedding(h, data.edge_index, data.batch)
        total = out.sum()
        grad = torch.autograd.grad(total, h)[0]
    return (h.detach() * grad, out.detach())

# (value drift of the rewrite, relative completeness error).
def completeness_of(model, data, drop_beta=True):
    model.eval()
    with torch.no_grad():
        plain = model(data.x, data.edge_index, data.batch)
    with explanation_mode(model, drop_beta=False):
        with torch.no_grad():
            h = model.embed(data.x)
            (rewritten, _, _) = model.forward_from_embedding(h, data.edge_index, data.batch)
    drift = float((plain - rewritten).abs().max())
    (attribution, out) = attribution_for(model, data, drop_beta)
    num_graphs = int(data.batch.max()) + 1
    sums = torch.zeros(num_graphs, device=attribution.device)
    sums.index_add_(0, data.batch, attribution.sum(1))
    scale = out.abs().clamp_min(1e-08)
    comp = float(((sums - out).abs() / scale).mean())
    return (drift, comp)

# Stage: train.
def stage_train(args, final=False):
    path = out_dir(args)
    (dataset, loaders, evaluator, pos_weight) = load_data(args.root)
    for backbone in args.backbones:
        csv_path = os.path.join(path, '%s_%s.csv' % ('final' if final else 'sweep', backbone))
        done = set()
        if os.path.isfile(csv_path):
            previous = pd.read_csv(csv_path)
            done = {(r.variant, int(r.n), float(r.B), int(r.seed)) for (_, r) in previous.iterrows()}
            print('%s: %d runs already done, resuming' % (backbone, len(done)))
        if final:
            picks = selected_configs(path, backbone)
            if not picks:
                print('  run --stage reselect first')
                continue
            jobs = [(v, n, B, s) for (v, n, B) in picks for s in range(FINAL_SEEDS)]
        else:
            jobs = [(v, n, B, s) for (v, n, B) in all_configs() for s in range(args.seeds)]
        todo = [j for j in jobs if (j[0], j[1], float(j[2]), j[3]) not in done]
        print('\n=== %s : %d runs to do (%d total) ===' % (backbone, len(todo), len(jobs)))
        (rows, started) = ([], time.time())
        for (index, (variant, n, B, seed)) in enumerate(todo, 1):
            tag = '%s_%s_n%d_B%s_s%d' % (backbone, variant, n, str(B).replace('.', 'p'), seed)
            ckpt = os.path.join(path, 'checkpoints', tag + '.pt')
            try:
                row = train_one(variant, backbone, n, B, seed, loaders, evaluator, pos_weight, ckpt, max_epochs=args.epochs)
            except RuntimeError as error:
                print('  FAILED %s: %s' % (tag, error))
                continue
            rows.append(row)
            if len(rows) % 5 == 0 or index == len(todo):
                merge_csv(pd.DataFrame(rows), csv_path, ['backbone', 'variant', 'n', 'B', 'seed'])
                rows = []
                rate = (time.time() - started) / index
                print('    [%d/%d]  %.1f min/run, ~%.1f h remaining' % (index, len(todo), rate / 60, rate * (len(todo) - index) / 3600))
        if rows:
            merge_csv(pd.DataFrame(rows), csv_path, ['backbone', 'variant', 'n', 'B', 'seed'])
        print('  written:', csv_path)

def sweep_table(path, backbone=None):
    files = sorted(glob.glob(os.path.join(path, 'sweep_*.csv')))
    if not files:
        return None
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if backbone:
        table = table[table.backbone == backbone]
    return table if len(table) else None

# Stage: reselect.
def stage_reselect(args):
    path = out_dir(args)
    table = sweep_table(path)
    if table is None:
        print('  no sweep results - run --stage train first')
        return
    summary = table.groupby(['backbone', 'variant', 'n', 'B'], as_index=False).agg(val_auc=('val_auc', 'mean'), test_auc=('test_auc', 'mean'), test_ap=('test_ap', 'mean'), test_sd=('test_auc', 'std'), params_model=('params_model', 'first'), params_total=('params_total', 'first'), runs=('seed', 'count'))
    summary.to_csv(os.path.join(path, 'summary_by_config.csv'), index=False)
    picked_all = []
    for fraction in BUDGET_FRACTIONS:
        rows = []
        for (backbone, group) in summary.groupby('backbone'):
            base = group[group.variant == 'Baseline']
            if not len(base):
                continue
            base_params = float(base.params_model.iloc[0])
            budget = fraction * base_params
            for (variant, block) in group.groupby('variant'):
                if variant == 'Baseline':
                    best = base.iloc[0]
                    rows.append(dict(backbone=backbone, variant=variant, n=int(best.n), B=float(best.B), val_auc=best.val_auc, test_auc=best.test_auc, test_sd=best.test_sd, params_model=best.params_model, params_pct=100.0, status='reference'))
                    continue
                fits = block[block.params_model <= budget]
                if not len(fits):
                    rows.append(dict(backbone=backbone, variant=variant, n=None, B=None, val_auc=None, test_auc=None, test_sd=None, params_model=block.params_model.min(), params_pct=None, status='cannot meet budget'))
                    continue
                best = fits.loc[fits.val_auc.idxmax()]
                rows.append(dict(backbone=backbone, variant=variant, n=int(best.n), B=float(best.B), val_auc=best.val_auc, test_auc=best.test_auc, test_sd=best.test_sd, params_model=best.params_model, params_pct=100.0 * best.params_model / base_params, status='selected'))
        frame = pd.DataFrame(rows)
        frame.to_csv(os.path.join(path, 'budget_selection_%02d.csv' % int(fraction * 100)), index=False)
        picked_all.append((fraction, frame))
        eligible = frame[frame.status == 'selected']
        print('\nbudget <= %3d%%   %d of %d non-baseline cells admissible' % (int(fraction * 100), len(eligible), len(frame) - frame.status.eq('reference').sum()))
    headline = [f for (fr, f) in picked_all if fr == HEADLINE_BUDGET][0]
    headline.to_csv(os.path.join(path, 'TABLE_ogbg_budget.csv'), index=False)
    chosen = headline[headline.status.isin(['selected', 'reference'])]
    chosen[['backbone', 'variant', 'n', 'B']].to_csv(os.path.join(path, 'reselected_configs.csv'), index=False)
    with pd.option_context('display.width', 200):
        print('\nHEADLINE (budget <= %d%%)' % int(HEADLINE_BUDGET * 100))
        print(headline.round(4).to_string(index=False))
    print('\n  written to', path)

def selected_configs(path, backbone):
    csv_path = os.path.join(path, 'reselected_configs.csv')
    if not os.path.isfile(csv_path):
        return []
    table = pd.read_csv(csv_path)
    table = table[table.backbone == backbone]
    return [(r.variant, int(r.n), float(r.B)) for (_, r) in table.iterrows() if not pd.isna(r.n)]

# Rebuild each selected model from its checkpoint.
def selected_models(args, path, backbone, seeds=None):
    picks = selected_configs(path, backbone)
    entries = []
    for (variant, n, B) in picks:
        for seed in range(seeds or args.seeds):
            tag = '%s_%s_n%d_B%s_s%d' % (backbone, variant, n, str(B).replace('.', 'p'), seed)
            ckpt = os.path.join(path, 'checkpoints', tag + '.pt')
            if not os.path.isfile(ckpt):
                continue
            entries.append(dict(backbone=backbone, variant=variant, n=n, B=B, seed=seed, checkpoint=ckpt))
    return entries

# Loads entry.
def load_entry(entry):
    state = torch.load(entry['checkpoint'], map_location=DEVICE)
    model = M.build_model(entry['variant'], entry['backbone'], HIDDEN, OUT_DIM, entry['n'], entry['B'], 0.0, LAYERS).to(DEVICE)
    model.load_state_dict(state['model_state_dict'])
    model.eval()
    return model

# Checks batches.
def audit_batches(loaders, limit):
    (out, seen) = ([], 0)
    for data in loaders['test']:
        out.append(data)
        seen += int(data.batch.max()) + 1
        if seen >= limit:
            break
    return out

# Stage: audit.
def stage_audit(args):
    path = out_dir(args)
    (_, loaders, _, _) = load_data(args.root)
    batches = audit_batches(loaders, AUDIT_GRAPHS)
    for backbone in args.backbones:
        entries = selected_models(args, path, backbone)
        print('\n%s : %d checkpoints' % (backbone, len(entries)))
        rows = []
        for entry in entries:
            model = load_entry(entry)
            (drifts, with_beta, no_beta) = ([], [], [])
            for data in batches:
                data = data.to(DEVICE)
                (d, c_no) = completeness_of(model, data, drop_beta=True)
                (_, c_with) = completeness_of(model, data, drop_beta=False)
                drifts.append(d)
                no_beta.append(c_no)
                with_beta.append(c_with)
            row = dict(**{k: entry[k] for k in ['backbone', 'variant', 'n', 'B', 'seed']}, value_drift=float(np.mean(drifts)), completeness_no_beta=float(np.mean(no_beta)), completeness_with_beta=float(np.mean(with_beta)), offset_fraction=float(np.mean(with_beta) - np.mean(no_beta)), graphs=AUDIT_GRAPHS)
            rows.append(row)
            print('  %-9s n=%-3d B=%-4.1f seed %d  drift %.2e  completeness %.3e (with beta %.3e)' % (entry['variant'], entry['n'], entry['B'], entry['seed'], row['value_drift'], row['completeness_no_beta'], row['completeness_with_beta']))
            del model
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
        if rows:
            table = pd.DataFrame(rows)
            merge_csv(table, os.path.join(path, 'audit_%s.csv' % backbone), ['backbone', 'variant', 'n', 'B', 'seed'])
            print('\n  summary')
            print(table.groupby('variant')[['completeness_no_beta', 'completeness_with_beta', 'offset_fraction']].mean().to_string())

# Stage: alignment.
def stage_alignment(args):
    path = out_dir(args)
    (_, loaders, _, _) = load_data(args.root)
    batches = audit_batches(loaders, EXPLAIN_GRAPHS)
    for backbone in args.backbones:
        entries = selected_models(args, path, backbone)
        print('\n%s : %d checkpoints' % (backbone, len(entries)))
        rows = []
        for entry in entries:
            model = load_entry(entry)
            (vectors, labels) = ([], [])
            for data in batches:
                data = data.to(DEVICE)
                (attribution, _) = attribution_for(model, data)
                num = int(data.batch.max()) + 1
                per_graph = torch.zeros(num, attribution.size(1), device=attribution.device)
                per_graph.index_add_(0, data.batch, attribution)
                vectors.append(per_graph.detach().cpu())
                labels.append(data.y.float().view(-1).cpu())
            A = torch.cat(vectors)
            y = torch.cat(labels)
            raw = float(F.cosine_similarity(A, A.mean(0, keepdim=True).expand_as(A), dim=1).mean())
            disc = float('nan')
            if (y > 0.5).any() and (y <= 0.5).any():
                pos_dir = A[y > 0.5].mean(0, keepdim=True)
                neg_dir = A[y <= 0.5].mean(0, keepdim=True)
                own = torch.where((y > 0.5).unsqueeze(1), pos_dir.expand_as(A), neg_dir.expand_as(A))
                other = torch.where((y > 0.5).unsqueeze(1), neg_dir.expand_as(A), pos_dir.expand_as(A))
                disc = float((F.cosine_similarity(A, own, dim=1) - F.cosine_similarity(A, other, dim=1)).mean())
            rows.append(dict(**{k: entry[k] for k in ['backbone', 'variant', 'n', 'B', 'seed']}, align_raw=raw, align_discriminative=disc, graphs=int(A.size(0)), positives=int((y > 0.5).sum())))
            print('  %-9s seed %d  raw %.4f   discriminative %.4f  (%d graphs, %d positive)' % (entry['variant'], entry['seed'], raw, disc, rows[-1]['graphs'], rows[-1]['positives']))
            del model
        if rows:
            table = pd.DataFrame(rows)
            merge_csv(table, os.path.join(path, 'alignment_%s.csv' % backbone), ['backbone', 'variant', 'n', 'B', 'seed'])
            print('\n  summary')
            print(table.groupby('variant')[['align_raw', 'align_discriminative']].mean().to_string())

def saliency_attribution(model, data):
    h = model.embed(data.x).detach().requires_grad_(True)
    (out, _, _) = model.forward_from_embedding(h, data.edge_index, data.batch)
    grad = torch.autograd.grad(out.sum(), h)[0]
    return grad.abs()

# Mask the highest (or lowest) scoring nodes and watch the score move.
def deletion_curve(model, data, scores, descending):
    order = torch.argsort(scores, descending=descending)
    num_nodes = scores.numel()
    results = []
    with torch.no_grad():
        base = model(data.x, data.edge_index, data.batch)
    for level in DELETION_LEVELS:
        keep = torch.ones(num_nodes, dtype=torch.bool, device=scores.device)
        cut = int(level * num_nodes)
        if cut:
            keep[order[:cut]] = False
        with torch.no_grad():
            h = model.embed(data.x) * keep.unsqueeze(1)
            (out, _, _) = model.forward_from_embedding(h, data.edge_index, data.batch)
        results.append(float((out - base).abs().mean()))
    return results

# Stage: evaluate.
def stage_evaluate(args):
    path = out_dir(args)
    (_, loaders, _, _) = load_data(args.root)
    batches = audit_batches(loaders, EXPLAIN_GRAPHS)
    for backbone in args.backbones:
        entries = selected_models(args, path, backbone)
        print('\n%s : %d checkpoints' % (backbone, len(entries)))
        rows = []
        for entry in entries:
            model = load_entry(entry)
            for method in ['operator', 'saliency', 'random']:
                (morf, lerf) = ([], [])
                for data in batches:
                    data = data.to(DEVICE)
                    if method == 'operator':
                        (attribution, _) = attribution_for(model, data)
                        scores = attribution.sum(1).abs()
                    elif method == 'saliency':
                        scores = saliency_attribution(model, data).sum(1)
                    else:
                        scores = torch.rand(data.x.size(0), device=DEVICE)
                    morf.append(deletion_curve(model, data, scores, True))
                    lerf.append(deletion_curve(model, data, scores, False))
                morf = np.mean(morf, axis=0)
                lerf = np.mean(lerf, axis=0)
                rows.append(dict(**{k: entry[k] for k in ['backbone', 'variant', 'n', 'B', 'seed']}, method=method, morf_auc=float(TRAPZ(morf, DELETION_LEVELS)), lerf_auc=float(TRAPZ(lerf, DELETION_LEVELS)), gap=float(TRAPZ(morf, DELETION_LEVELS) - TRAPZ(lerf, DELETION_LEVELS)), **{'d%02d' % int(l * 100): float(v) for (l, v) in zip(DELETION_LEVELS, morf)}))
                print('  %-9s seed %d  %-9s MoRF %.4f  LeRF %.4f  gap %+.4f' % (entry['variant'], entry['seed'], method, rows[-1]['morf_auc'], rows[-1]['lerf_auc'], rows[-1]['gap']))
            del model
        if rows:
            merge_csv(pd.DataFrame(rows), os.path.join(path, 'evaluate_%s.csv' % backbone), ['backbone', 'variant', 'n', 'B', 'seed', 'method'])

# Stage: efficiency.
def stage_efficiency(args):
    path = out_dir(args)
    (_, loaders, _, _) = load_data(args.root)
    batch = next(iter(loaders['test'])).to(DEVICE)
    for backbone in args.backbones:
        entries = selected_models(args, path, backbone, seeds=1)
        print('\n%s : %d checkpoints  (nothing else should be on this GPU)' % (backbone, len(entries)))
        rows = []
        for entry in entries:
            model = load_entry(entry)
            with torch.no_grad():
                for _ in range(5):
                    model(batch.x, batch.edge_index, batch.batch)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                start = time.time()
                for _ in range(30):
                    model(batch.x, batch.edge_index, batch.batch)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                forward_ms = (time.time() - start) * 1000.0 / 30
            start = time.time()
            for _ in range(10):
                attribution_for(model, batch)
            explain_ms = (time.time() - start) * 100.0
            peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if DEVICE.type == 'cuda' else 0.0
            counts = model.parameter_counts()
            rows.append(dict(**{k: entry[k] for k in ['backbone', 'variant', 'n', 'B', 'seed']}, forward_ms=forward_ms, explain_ms=explain_ms, peak_mb=peak, weight_mb=counts['params_total'] * 4 / 1024 ** 2, **counts))
            print('  %-9s %7.3f ms   explain %7.2f ms   %6.1f MB   %d params' % (entry['variant'], forward_ms, explain_ms, peak, counts['params_model']))
            del model
        if rows:
            merge_csv(pd.DataFrame(rows), os.path.join(path, 'efficiency_%s.csv' % backbone), ['backbone', 'variant', 'n', 'B', 'seed'])

# Paired t-test over seeds.
def paired_test(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return dict(n=n, mean_diff=float(np.mean(d)) if n else 0.0, sd=0.0, t=float('nan'), wins=int((d > 0).sum()))
    sd = float(np.std(d, ddof=1))
    t = float(np.mean(d) / (sd / np.sqrt(n))) if sd > 0 else float('inf')
    return dict(n=n, mean_diff=float(np.mean(d)), sd=sd, t=t, wins=int((d > 0).sum()))

# Critical t value for a confidence interval.
def t_critical(n):
    table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201}
    return table.get(n - 1, 1.96)

# Stage: stats.
def stage_stats(args):
    path = out_dir(args)
    frames = []
    for stem in ['final', 'sweep']:
        files = sorted(glob.glob(os.path.join(path, '%s_*.csv' % stem)))
        if files:
            frames = [pd.read_csv(f) for f in files]
            break
    if not frames:
        print('  no results')
        return
    data = pd.concat(frames, ignore_index=True)
    picks = pd.read_csv(os.path.join(path, 'reselected_configs.csv'))
    rows = []
    for (backbone, group) in picks.groupby('backbone'):
        ours = group[group.variant == 'PHC-BCOS']
        if not len(ours):
            continue
        ours = ours.iloc[0]
        mine = data[(data.backbone == backbone) & (data.variant == 'PHC-BCOS') & (data.n == ours.n) & np.isclose(data.B, ours.B)]
        for (_, other) in group.iterrows():
            if other.variant == 'PHC-BCOS':
                continue
            theirs = data[(data.backbone == backbone) & (data.variant == other.variant) & (data.n == other.n) & np.isclose(data.B, other.B)]
            merged = mine[['seed', 'test_auc']].merge(theirs[['seed', 'test_auc']], on='seed', suffixes=('_ours', '_other'))
            if len(merged) < 2:
                continue
            test = paired_test(merged.test_auc_ours.values, merged.test_auc_other.values)
            rows.append(dict(backbone=backbone, ours='PHC-BCOS', other=other.variant, significant=bool(abs(test['t']) > t_critical(test['n'])), **test))
    if not rows:
        print('  nothing to compare - either PHC-BCos was not admissible under')
        print('  the budget in any cell, or fewer than two seeds share a config.')
        print('  Check reselected_configs.csv and the final_*.csv seed counts.')
        return
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(path, 'significance.csv'), index=False)
    with pd.option_context('display.width', 200):
        print(table.round(5).to_string(index=False))
    wins = int((table.significant & (table.mean_diff > 0)).sum())
    losses = int((table.significant & (table.mean_diff < 0)).sum())
    print('\n  significant wins for PHC-BCos : %d of %d' % (wins, len(table)))
    print('  significant losses            : %d' % losses)
    print('  inside the noise              : %d' % (len(table) - wins - losses))

# Stage: tables.
def stage_tables(args):
    path = out_dir(args)
    tables = os.path.join(path, 'tables')

    def read_many(pattern):
        files = sorted(glob.glob(os.path.join(path, pattern)))
        if not files:
            return None
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    budget = None
    if os.path.isfile(os.path.join(path, 'TABLE_ogbg_budget.csv')):
        budget = pd.read_csv(os.path.join(path, 'TABLE_ogbg_budget.csv'))
        print('\nT1  BUDGET-MATCHED ACCURACY  (budget <= %d%%)' % int(HEADLINE_BUDGET * 100))
        with pd.option_context('display.width', 200):
            print(budget.round(4).to_string(index=False))
        budget.to_csv(os.path.join(tables, 'T1_budget.csv'), index=False)
    audit = read_many('audit_*.csv')
    if audit is not None:
        exact = audit.groupby(['backbone', 'variant']).agg(completeness=('completeness_no_beta', 'mean'), worst=('completeness_no_beta', 'max'), with_beta=('completeness_with_beta', 'mean'), drift=('value_drift', 'max')).reset_index()
        exact['exact'] = exact.worst < EXACT_THRESHOLD
        print('\nT2  EXACT ATTRIBUTION  (completeness below %g)' % EXACT_THRESHOLD)
        print(exact.round(9).to_string(index=False))
        exact.to_csv(os.path.join(tables, 'T2_exactness.csv'), index=False)
    align = read_many('alignment_*.csv')
    if align is not None:
        summary = align.groupby(['backbone', 'variant'])[['align_raw', 'align_discriminative']].mean().reset_index()
        print('\nT3  ALIGNMENT')
        print(summary.round(4).to_string(index=False))
        summary.to_csv(os.path.join(tables, 'T3_alignment.csv'), index=False)
    ev = read_many('evaluate_*.csv')
    if ev is not None:
        summary = ev.groupby(['backbone', 'variant', 'method'])[['morf_auc', 'lerf_auc', 'gap']].mean().reset_index()
        print('\nT4  FIDELITY')
        print(summary.round(4).to_string(index=False))
        summary.to_csv(os.path.join(tables, 'T4_fidelity.csv'), index=False)
    eff = read_many('efficiency_*.csv')
    if eff is not None:
        summary = eff.groupby(['backbone', 'variant'])[['params_model', 'params_total', 'forward_ms', 'explain_ms', 'peak_mb']].mean().reset_index()
        print('\nT5  EFFICIENCY')
        print(summary.round(3).to_string(index=False))
        summary.to_csv(os.path.join(tables, 'T5_efficiency.csv'), index=False)
    sig_path = os.path.join(path, 'significance.csv')
    if os.path.isfile(sig_path):
        sig = pd.read_csv(sig_path)
        print('\nT6  SIGNIFICANCE')
        print(sig.round(5).to_string(index=False))
        sig.to_csv(os.path.join(tables, 'T6_significance.csv'), index=False)
    print('\nAll tables in', tables)

# Stage: plots.
def stage_plots(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = out_dir(args)
    plots = os.path.join(path, 'plots')
    colours = {'Baseline': '#555555', 'BCOS': '#c0803a', 'PHC': '#3a7ac0', 'PHC-BCOS': '#1c6b59'}
    summary_path = os.path.join(path, 'summary_by_config.csv')
    if os.path.isfile(summary_path):
        s = pd.read_csv(summary_path)
        backbones = sorted(s.backbone.unique())
        (fig, axes) = plt.subplots(1, len(backbones), figsize=(4.2 * len(backbones), 3.6), sharey=True)
        axes = np.atleast_1d(axes)
        for (ax, backbone) in zip(axes, backbones):
            block = s[s.backbone == backbone]
            for (variant, g) in block.groupby('variant'):
                ax.scatter(g.params_model, g.test_auc, s=26, alpha=0.85, label=variant, color=colours.get(variant))
            base = block[block.variant == 'Baseline']
            if len(base):
                ax.axvline(0.25 * float(base.params_model.iloc[0]), ls='--', lw=1, color='#999999')
                ax.text(0.25 * float(base.params_model.iloc[0]), ax.get_ylim()[0], ' 25% budget', fontsize=7, color='#777777', rotation=90, va='bottom')
            ax.set_xscale('log')
            ax.set_title(backbone, fontsize=10)
            ax.set_xlabel('parameters (excl. AtomEncoder)')
            ax.grid(alpha=0.25, lw=0.5)
        axes[0].set_ylabel('test ROC-AUC')
        axes[-1].legend(fontsize=7, frameon=False)
        fig.suptitle('ogbg-molhiv: accuracy against parameter count', fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(plots, 'pareto.pdf'))
        plt.close(fig)
        print('  pareto.pdf')
    files = sorted(glob.glob(os.path.join(path, 'audit_*.csv')))
    if files:
        a = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        g = a.groupby(['backbone', 'variant']).completeness_no_beta.mean().reset_index()
        (fig, ax) = plt.subplots(figsize=(6.2, 3.4))
        backbones = sorted(g.backbone.unique())
        width = 0.8 / max(len(M.VARIANTS), 1)
        for (i, variant) in enumerate(M.VARIANTS):
            (vals, xs) = ([], [])
            for (j, backbone) in enumerate(backbones):
                row = g[(g.backbone == backbone) & (g.variant == variant)]
                if len(row):
                    vals.append(max(float(row.completeness_no_beta.iloc[0]), 1e-16))
                    xs.append(j + i * width)
            if vals:
                ax.bar(xs, vals, width=width, label=variant, color=colours.get(variant))
        ax.set_yscale('log')
        ax.axhline(EXACT_THRESHOLD, ls='--', lw=1, color='#c04040')
        ax.text(0, EXACT_THRESHOLD * 1.4, 'exactness threshold', fontsize=7, color='#c04040')
        ax.set_xticks([j + 1.5 * width for j in range(len(backbones))])
        ax.set_xticklabels(backbones)
        ax.set_ylabel('completeness error')
        ax.set_title('ogbg-molhiv: attribution completeness', fontsize=11)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.25, lw=0.5, axis='y')
        fig.tight_layout()
        fig.savefig(os.path.join(plots, 'completeness.pdf'))
        plt.close(fig)
        print('  completeness.pdf')
    rows = []
    for fraction in BUDGET_FRACTIONS:
        f = os.path.join(path, 'budget_selection_%02d.csv' % int(fraction * 100))
        if os.path.isfile(f):
            t = pd.read_csv(f)
            t['budget'] = fraction
            rows.append(t)
    if rows:
        b = pd.concat(rows, ignore_index=True)
        sel = b[b.status == 'selected']
        (fig, ax) = plt.subplots(figsize=(6.2, 3.4))
        for (variant, g) in sel.groupby('variant'):
            m = g.groupby('budget').test_auc.mean()
            ax.plot(m.index * 100, m.values, marker='o', label=variant, color=colours.get(variant))
        ax.set_xlabel('parameter budget (% of baseline)')
        ax.set_ylabel('test ROC-AUC')
        ax.set_title('ogbg-molhiv: sensitivity to the budget', fontsize=11)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, frameon=False)
        ax.grid(alpha=0.25, lw=0.5)
        fig.tight_layout()
        fig.savefig(os.path.join(plots, 'budget_sensitivity.pdf'))
        plt.close(fig)
        print('  budget_sensitivity.pdf')
    files = sorted(glob.glob(os.path.join(path, 'evaluate_*.csv')))
    if files:
        e = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        cols = [c for c in e.columns if c.startswith('d') and c[1:].isdigit()]
        if cols:
            (fig, ax) = plt.subplots(figsize=(6.2, 3.4))
            for (method, g) in e[e.variant == 'PHC-BCOS'].groupby('method'):
                ax.plot([int(c[1:]) for c in cols], g[cols].mean().values, marker='o', label=method)
            ax.set_xlabel('% of nodes removed, most important first')
            ax.set_ylabel('|change in score|')
            ax.set_title('ogbg-molhiv: deletion curves, PHC-BCos', fontsize=11)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False)
            ax.grid(alpha=0.25, lw=0.5)
            fig.tight_layout()
            fig.savefig(os.path.join(plots, 'deletion.pdf'))
            plt.close(fig)
            print('  deletion.pdf')
    print('\nAll plots in', plots)

# Command-line entry point.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['check', 'train', 'final', 'reselect', 'audit', 'alignment', 'evaluate', 'efficiency', 'stats', 'tables', 'plots'])
    parser.add_argument('--backbone', default='all', choices=BACKBONES + ['all'])
    parser.add_argument('--seeds', type=int, default=SWEEP_SEEDS)
    parser.add_argument('--epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--smoke', type=int, default=40)
    parser.add_argument('--root', default=os.path.expanduser(os.environ['PHC_ROOT'] + '/additional-eval'))
    args = parser.parse_args()
    args.backbones = BACKBONES if args.backbone == 'all' else [args.backbone]
    print('=' * 76)
    print('OGBG-MOLHIV   stage=%s  backbone=%s  device=%s' % (args.stage, args.backbone, DEVICE))
    print('writing to :', os.path.join(args.root, 'ogbg-level'))
    print('=' * 76)
    dispatch = {'check': stage_check, 'reselect': stage_reselect, 'audit': stage_audit, 'alignment': stage_alignment, 'evaluate': stage_evaluate, 'efficiency': stage_efficiency, 'stats': stage_stats, 'tables': stage_tables, 'plots': stage_plots}
    if args.stage == 'train':
        stage_train(args, final=False)
    elif args.stage == 'final':
        stage_train(args, final=True)
    else:
        dispatch[args.stage](args)
    print('\ndone')
if __name__ == '__main__':
    main()
