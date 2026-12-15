# PROTEINS, GCN: trains Baseline, B-cos and PHC-BCos for the 10-seed runs with the selected configurations.

import argparse
import copy
import csv
import os
import sys
import time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
H = os.environ['PHC_ROOT']
OUT = os.path.join(H, 'experiments', 'proteins_seeds10')
CFG = {'Baseline': ('Baseline-GCN', 1, 1.0), 'BCOS': ('BCOS-GCN', 1, 1.0), 'PHC-BCOS': ('PHC-BCOS-GCN', 3, 1.2), 'PHC': ('PHC-GCN', 8, 1.0)}

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(CFG))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--work', default=os.path.join(H, 'experiments', 'graph_work'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', default=OUT, help='output folder (checkpoints/ + train_*.csv)')
    a = ap.parse_args()
    out = a.out
    torch.set_num_threads(2)
    import pandas as pd
    import step59_graph_fid as S59
    from step39_pg_multiseed import load_harness
    dev = torch.device(a.device)
    (v, n, B) = CFG[a.model]
    S59.prepare_data(a.work, ['PROTEINS'])
    (ns, _) = load_harness(os.path.join(S59.G, 'Backbone-graph', S59.SCRIPT['GCN']), 'h99_gcn')
    ns['device'] = dev
    cwd = os.getcwd()
    os.chdir(a.work)
    dset = ns['load_dataset']('PROTEINS')
    os.chdir(cwd)
    cfg = ns['DATASET_CONFIG']['PROTEINS']
    t0 = time.time()
    ns['set_seed'](a.seed)
    (trl, vl, tl) = ns['build_loaders'](dset, batch=cfg['batch'])
    model = ns['build_model'](v, dset.num_features, cfg['hidden'], dset.num_classes, n, B, cfg['dropout']).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=0.0005)
    (best_val, best_test, best_ep, best_state) = (-1.0, 0.0, 0, None)
    for ep in range(1, cfg['epochs'] + 1):
        ns['train'](model, trl, opt)
        (val, tst) = (ns['evaluate'](model, vl), ns['evaluate'](model, tl))
        val = val[0] if isinstance(val, (tuple, list)) else val
        tst = tst[0] if isinstance(tst, (tuple, list)) else tst
        if val >= best_val:
            (best_val, best_test, best_ep) = (val, tst, ep)
            best_state = copy.deepcopy(model.state_dict())
    r = dict(dataset='PROTEINS', model=v, n=n, B=B, seed=a.seed, val_acc=best_val, test_acc=best_test, best_epoch=best_ep, epochs=cfg['epochs'], params=sum((p.numel() for p in model.parameters())), seconds=time.time() - t0, device=str(dev), torch=torch.__version__)
    if a.verify:
        ref = torch.load(S59.ckpt_path('GCN', 'PROTEINS', v, a.seed, n, B), map_location='cpu')
        ref = ref.get('model_state_dict', ref)
        r['verify_param_maxdiff'] = max((float((best_state[k].float().cpu() - ref[k].float().cpu()).abs().max()) for k in ref))
        sw = pd.read_csv(os.path.join(S59.G, S59.RES['GCN'], 'seedwise_results.csv'))
        q = sw[(sw.dataset == 'PROTEINS') & (sw.model == v) & (sw.seed == a.seed) & (sw.n == n) & (abs(sw.B - B) < 1e-09)]
        acc_col = [c for c in ('test_acc', 'acc', 'accuracy') if c in sw.columns][0]
        r['verify_tableV_test_acc'] = float(q[acc_col].iloc[0]) if len(q) else float('nan')
        r['verify_acc_match'] = abs(r['verify_tableV_test_acc'] - best_test) < 1e-06
        path = os.path.join(out, 'verify_%s_seed%d%s.csv' % (a.model, a.seed, '_' + a.tag if a.tag else ''))
    else:
        d = os.path.join(out, 'checkpoints')
        os.makedirs(d, exist_ok=True)
        ck = os.path.join(d, os.path.basename(S59.ckpt_path('GCN', 'PROTEINS', v, a.seed, n, B)))
        if os.path.exists(ck):
            raise SystemExit('checkpoint exists, not overwritten: ' + ck)
        torch.save(best_state, ck)
        r['checkpoint'] = ck
        path = os.path.join(out, 'train_%s_seed%d.csv' % (a.model, a.seed))
    os.makedirs(out, exist_ok=True)
    with open(path, 'w') as fh:
        w = csv.DictWriter(fh, fieldnames=list(r.keys()))
        w.writeheader()
        w.writerow(r)
    print(r)
if __name__ == '__main__':
    main()
