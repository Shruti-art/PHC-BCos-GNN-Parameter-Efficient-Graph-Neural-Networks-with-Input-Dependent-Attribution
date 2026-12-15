# Link prediction (PubMed, Roman-empire, Amazon-ratings), GAT backbone: trains the four variants over the (n, B) grid
# with the model code of gat.py.

import os
import sys
import copy
import time
import argparse
import importlib.util
import numpy as np
import pandas as pd
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks')
OUT = os.path.join(HERE, 'gat-result')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS = ['GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']

# Never write inside the original tree.
def guard(path):
    target = os.path.realpath(path)
    root = os.path.realpath(OLD)
    try:
        if os.path.commonpath([target, root]) == root:
            print('ABORT: output would land inside ' + root)
            sys.exit(2)
    except ValueError:
        pass
    os.makedirs(path, exist_ok=True)

# Loads code.
def load_code(path):
    if not os.path.isfile(path):
        print('ERROR: cannot find the link GAT code at ' + path)
        print('       copy gat.py into this folder, or pass --code')
        sys.exit(1)
    spec = importlib.util.spec_from_file_location('link_gat', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Point every output path inside the module at our own folder.
def redirect_outputs(GAT):
    GAT.OUT_DIR = OUT
    GAT.CKPT_DIR = os.path.join(OUT, 'checkpoints')
    GAT.PLOT_DIR = os.path.join(OUT, 'plots')
    GAT.VIZ_DIR = os.path.join(GAT.PLOT_DIR, 'link_visualizations')
    for folder in [GAT.OUT_DIR, GAT.CKPT_DIR]:
        guard(folder)

# Edge representation.
def edge_representation(model, data):
    z = model.encode(data.x, data.edge_index)
    (src, dst) = data.edge_label_index
    return z[src] * z[dst]

def decoder_weight(GAT, model):
    decoder = model.decoder
    if isinstance(decoder, torch.nn.Linear):
        return decoder.weight
    if hasattr(decoder, 'compute_weight'):
        return decoder.compute_weight()
    raise TypeError('unsupported decoder: %s' % type(decoder))

# GAlign_rowwise, GAlign_pos, GAlign_neg, DecoderCancel - the same formulas the GCN and GraphSAGE link runs used.
@torch.no_grad()
def alignment_extras(GAT, model, data):
    model.eval()
    h = edge_representation(model, data)
    W = decoder_weight(GAT, model)
    h_norm = h.norm(dim=1, keepdim=True) + 1e-08
    row_norm = W.norm(dim=1, keepdim=True).t() + 1e-08
    rowwise = (h @ W.t() / (h_norm * row_norm)).abs().mean().item()
    w_eff = W.sum(dim=0, keepdim=True)
    cos = (h @ w_eff.t() / (h_norm * (w_eff.norm(dim=1, keepdim=True) + 1e-08))).abs().view(-1)
    labels = data.edge_label.bool()
    cancel = (W.sum(dim=0).norm() / (W.norm(dim=1).sum() + 1e-08)).item()
    return {'GAlign_rowwise': rowwise, 'GAlign_pos': cos[labels].mean().item() if labels.any() else float('nan'), 'GAlign_neg': cos[~labels].mean().item() if (~labels).any() else float('nan'), 'DecoderCancel': cancel}

# Reload each checkpoint just written and fill in the columns the other two backbones have.
def add_consistency_columns(GAT, rows, dataset_name, dataset, data, model_name, B, n):
    for row in rows:
        row['best_val_score'] = row.get('best_val_primary')
        row['primary_score'] = row.get(row.get('primary_metric'), float('nan'))
        path = row.get('checkpoint')
        if not path or not os.path.isfile(path):
            continue
        try:
            cfg = dict(GAT.CONFIG[dataset_name])
            (model, _, _, _) = GAT.instantiate_model(model_name, dataset.num_features, cfg, B=B, n=n)
            model = model.to(DEVICE)
            model.load_state_dict(torch.load(path, map_location=DEVICE)['model_state_dict'])
            model.eval()
            (_, _, test_data) = GAT.make_split(data, int(row['seed']))
            row.update(alignment_extras(GAT, model, test_data.to(DEVICE)))
            del model
        except Exception as error:
            print('       could not add alignment extras (%s)' % error)
            break
    return rows

def checkpoint_path(GAT, dataset, model_name, seed, B, n):
    return os.path.join(GAT.CKPT_DIR, dataset, model_name, '%s_%s_seed%d_B%s_n%s.pt' % (dataset, model_name, seed, GAT.safe_tag(B), GAT.safe_tag(n)))

# The same grid gat.py runs: Baseline once, PHC over n, BCos over B, PHC-BCos over both.
def config_grid(GAT, models, b_values, n_values):
    plan = []
    for model_name in models:
        if model_name == 'GAT':
            plan.append((model_name, None, None))
        elif model_name == 'PHC-GAT':
            for n in n_values:
                plan.append((model_name, None, n))
        elif model_name == 'BCOS-GAT':
            for B in b_values:
                plan.append((model_name, B, None))
        else:
            for B in b_values:
                for n in n_values:
                    plan.append((model_name, B, n))
    return plan

# Stage: check.
def stage_check(GAT, args):
    problems = []

    def report(label, ok, detail=''):
        print(('   ok      ' if ok else '   FAIL    ') + label + ('  ' + detail if detail else ''))
        if not ok:
            problems.append(label)
    print('\n1. code')
    for name in ['run_config', 'instantiate_model', 'make_split', 'evaluate', 'load_dataset', 'set_seed', 'save_checkpoint', 'param_stats', 'geometric_alignment', 'CONFIG', 'SEEDS', 'NS', 'BS']:
        report(name, hasattr(GAT, name))
    print('\n2. output folder')
    report(OUT, os.path.isdir(OUT))
    probe = os.path.join(OUT, 'write_test.tmp')
    try:
        open(probe, 'w').write('x')
        os.remove(probe)
        report('writable', True)
    except Exception as error:
        report('writable', False, str(error))
    print('\n3. datasets and one short run')
    total = 0
    for dataset_name in args.datasets:
        try:
            dataset = GAT.load_dataset(dataset_name)
            data = dataset[0]
            report(dataset_name, True, '%d nodes, %d features' % (data.num_nodes, dataset.num_features))
        except Exception as error:
            report(dataset_name, False, str(error))
            continue
        cfg = dict(GAT.CONFIG[dataset_name])
        for model_name in args.models:
            try:
                (model, lr, drop, attn) = GAT.instantiate_model(model_name, dataset.num_features, cfg, B=2.0 if 'BCOS' in model_name else None, n=4 if 'PHC' in model_name else None)
                report('  build ' + model_name, True, '%d params' % GAT.count_params(model))
                del model
            except Exception as error:
                report('  build ' + model_name, False, str(error))
        plan = config_grid(GAT, args.models, args.bvals, args.nvals)
        runs = len(plan) * len(args.seeds)
        total += runs
        print('     %d configs x %d seeds = %d trainings, %d epochs each' % (len(plan), len(args.seeds), runs, cfg['epochs']))
    print('\n   total trainings planned: %d' % total)
    print('\n' + '=' * 60)
    if problems:
        print('NOT READY:')
        for item in problems:
            print('   ' + item)
        sys.exit(1)
    print('READY. Nothing was trained.')

# Stage: train.
def stage_train(GAT, args):
    rows_path = os.path.join(OUT, 'all_results.csv')
    done = load_done(rows_path)
    all_rows = []
    for dataset_name in args.datasets:
        dataset = GAT.load_dataset(dataset_name)
        data = dataset[0]
        cfg = dict(GAT.CONFIG[dataset_name])
        print('\n%s  %d features, %d epochs per run' % (dataset_name, dataset.num_features, cfg['epochs']))
        for (model_name, B, n) in config_grid(GAT, args.models, args.bvals, args.nvals):
            missing = []
            for seed in args.seeds:
                key = (dataset_name, model_name, tag(B), tag(n), seed)
                if key in done and (not args.retrain):
                    continue
                if os.path.isfile(checkpoint_path(GAT, dataset_name, model_name, seed, B, n)) and (not args.retrain):
                    continue
                missing.append(seed)
            if not missing:
                print('  %-14s B=%-5s n=%-4s  already done' % (model_name, B, n))
                continue
            print('  %-14s B=%-5s n=%-4s  training seeds %s' % (model_name, B, n, missing))
            start = time.time()
            original_seeds = GAT.SEEDS
            try:
                GAT.SEEDS = missing
                rows = GAT.run_config(dataset_name, dataset, data, model_name, cfg, DEVICE, B=B, n=n)
            finally:
                GAT.SEEDS = original_seeds
            for row in rows:
                row['train_seconds'] = (time.time() - start) / max(len(rows), 1)
            rows = add_consistency_columns(GAT, rows, dataset_name, dataset, data, model_name, B, n)
            all_rows.extend(rows)
            save(all_rows, rows_path)
            frame = pd.DataFrame(rows)
            primary = frame['primary_metric'].iloc[0]
            print('       %s %.4f +- %.4f   AUC %.4f   params %dK   %.0fs' % (primary.upper(), frame[primary].mean(), frame[primary].std(), frame['auc'].mean(), frame['params'].mean() / 1000, time.time() - start))
    save(all_rows, rows_path, final=True)

def tag(value):
    return 'NA' if value is None or (isinstance(value, float) and np.isnan(value)) else '%g' % float(value)

# Loads done.
def load_done(path):
    done = set()
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            table = pd.read_csv(path)
            for (_, row) in table.iterrows():
                done.add((row['dataset'], row['model'], tag(row.get('B')), tag(row.get('n')), int(row['seed'])))
        except Exception as error:
            print('  could not read previous results (%s)' % error)
    return done

def save(rows, path, final=False):
    if not rows:
        return
    table = pd.DataFrame(rows)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        try:
            previous = pd.read_csv(path)
            table = pd.concat([previous, table], ignore_index=True)
            table = table.drop_duplicates(subset=['dataset', 'model', 'B', 'n', 'seed'], keep='last')
        except Exception as error:
            print('  could not merge (%s), writing fresh' % error)
    table.to_csv(path, index=False)
    if final:
        print('\nTRAIN DONE ->', path, '  %d rows' % len(table))

# Stage: tables.
def stage_tables(GAT, args):
    path = os.path.join(OUT, 'all_results.csv')
    if not os.path.isfile(path):
        print('nothing trained yet')
        return
    table = pd.read_csv(path)
    keys = ['dataset', 'model', 'B', 'n']
    summary = table.groupby(keys, dropna=False, as_index=False).agg(primary_metric=('primary_metric', 'first'), auc=('auc', 'mean'), auc_std=('auc', 'std'), ap=('ap', 'mean'), hits50=('hits50', 'mean'), best_val=('best_val_primary', 'mean'), GAlign=('GAlign', 'mean'), DAlign=('DAlign', 'mean'), params=('params', 'mean'), runs=('auc', 'count'))
    summary.to_csv(os.path.join(OUT, 'summary_all_configs.csv'), index=False)
    print('\nbest config per model and dataset, chosen on VALIDATION')
    best_rows = []
    for ((dataset_name, model_name), group) in summary.groupby(['dataset', 'model']):
        best = group.loc[group.best_val.idxmax()]
        best_rows.append(best)
    best = pd.DataFrame(best_rows)
    best.to_csv(os.path.join(OUT, 'best_per_model_dataset.csv'), index=False)
    with pd.option_context('display.width', 200):
        print(best[['dataset', 'model', 'n', 'B', 'auc', 'ap', 'hits50', 'params', 'runs']].round(4).to_string(index=False))
    print('\n  written:', os.path.join(OUT, 'summary_all_configs.csv'))

# Command-line entry point.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True, choices=['check', 'train', 'tables'])
    parser.add_argument('--code', default=os.path.join(HERE, 'gat.py'), help='link-prediction gat.py')
    parser.add_argument('--datasets', default='PubMed,Roman-empire,Amazon-ratings')
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--seeds', default='')
    parser.add_argument('--bvals', type=float, nargs='*', default=None)
    parser.add_argument('--nvals', type=int, nargs='*', default=None)
    parser.add_argument('--retrain', action='store_true')
    args = parser.parse_args()
    GAT = load_code(args.code)
    redirect_outputs(GAT)
    args.datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    args.models = [m.strip() for m in args.models.split(',') if m.strip()]
    args.seeds = [int(s) for s in args.seeds.split(',') if s.strip()] if args.seeds else list(GAT.SEEDS)
    args.bvals = args.bvals if args.bvals else list(GAT.BS)
    args.nvals = args.nvals if args.nvals else list(GAT.NS)
    print('=' * 76)
    print('LINK GAT   stage=%s   device=%s' % (args.stage, DEVICE))
    print('code    :', args.code)
    print('outputs :', OUT)
    print('datasets:', ', '.join(args.datasets))
    print('=' * 76)
    if args.stage == 'check':
        stage_check(GAT, args)
    elif args.stage == 'train':
        stage_train(GAT, args)
    else:
        stage_tables(GAT, args)
if __name__ == '__main__':
    main()
