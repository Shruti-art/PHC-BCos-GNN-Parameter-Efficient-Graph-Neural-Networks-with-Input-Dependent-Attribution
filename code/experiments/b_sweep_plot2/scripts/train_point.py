# B sweep (Fig. S2): trains one point on ogbn-arxiv, Flickr, ogbl-collab or ogbl-ddi.

import argparse, hashlib, os, sys, time
import pandas as pd
import torch
H = os.environ['PHC_ROOT']
sys.path.insert(0, H)
CODE_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=['molhiv', 'flickr', 'collab', 'arxiv', 'ddi'])
ap.add_argument('--backbone', default='GCN', choices=['GCN', 'SAGE', 'GAT'])
ap.add_argument('--model', required=True, choices=['BCOS', 'PHC-BCOS'])
ap.add_argument('--n', type=float, default=float('nan'), help='main-table n (NaN = none: link B-cos)')
ap.add_argument('--B', type=float, required=True)
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--device', default='cuda')
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--epochs', type=int, default=0, help='smoke only')
ap.add_argument('--out', default=os.path.join(H, 'experiments', 'b_sweep_plot2', 'train'))
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device(a.device)
bdir = os.path.join(a.out, a.dataset, a.backbone)
os.makedirs(os.path.join(bdir, 'checkpoints'), exist_ok=True)
os.makedirs(os.path.join(bdir, 'rows'), exist_ok=True)
t0 = time.time()
if a.dataset in ('flickr', 'arxiv'):
    import step88_flickr as T
    if a.dataset == 'arxiv':
        import step68_ogbn_arxiv as T
    mod = T.load_defs(os.path.join(H, 'experiments', 'orig_code', 'node', T.SCRIPT[a.backbone]), 'arxiv_' + a.backbone)
    (data, ncls) = T.load_data(os.path.join(H, 'data', 'Flickr' if a.dataset == 'flickr' else 'ogb'), dev)
    v = '%s-%s' % (a.model, T.VNAME[a.backbone])
    n = int(a.n)
    ck = os.path.join(bdir, 'checkpoints', '%s_%s_n%d_B%s_seed%d.pt' % (T.DS, v, n, mod.safe_name(a.B), a.seed))
    if os.path.exists(ck):
        raise SystemExit('checkpoint exists, not overwritten: ' + ck)
    r = T.run_one(mod, data, ncls, v, n, a.B, a.seed, ck, dev, epochs=a.epochs or None)
    metric = 'test_acc'
elif a.dataset in ('collab', 'ddi'):
    import step69_ogbl_collab as T
    if a.dataset == 'ddi':
        import step87_ogbl_ddi as T
    import step51_node_fid as S51
    from ogb.linkproppred import Evaluator
    mod = S51.load_defs(os.path.join(H, 'experiments', 'orig_code', 'link', T.SCRIPT[a.backbone]), a.dataset + '_' + a.backbone)
    D = T.load_data(os.path.join(H, 'data', 'ogb'), dev)
    v = '%s-%s' % (a.model, T.VNAME[a.backbone])
    n = None if a.n != a.n else int(a.n)
    ck = os.path.join(bdir, 'checkpoints', '%s_%s_n%s_B%s_seed%d.pt' % (T.DS, v, T.tagv(n), T.tagv(a.B), a.seed))
    if os.path.exists(ck):
        raise SystemExit('checkpoint exists, not overwritten: ' + ck)
    r = T.run_one(mod, a.backbone, D, Evaluator(name=T.DS), v, n, a.B, a.seed, ck, dev, epochs=a.epochs or None)
    metric = 'test_hits50' if a.dataset == 'collab' else 'test_hits20'
else:
    SEPT = os.path.join(H, 'additional-eval', 'ogbg-level')
    sys.path.insert(0, SEPT)
    import ogbg_experiments as E
    E.DEVICE = dev
    (dataset, loaders, evaluator, pos_weight) = E.load_data(os.path.join(H, 'experiments', 'ogbg_nobudget'))
    n = int(a.n)
    ck = os.path.join(bdir, 'checkpoints', 'GCN_%s_n%d_B%s_s%d.pt' % (a.model, n, str(a.B).replace('.', 'p'), a.seed))
    if os.path.exists(ck):
        raise SystemExit('checkpoint exists, not overwritten: ' + ck)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    r = E.train_one(a.model, 'GCN', n, a.B, a.seed, loaders, evaluator, pos_weight, ck, max_epochs=a.epochs or E.MAX_EPOCHS)
    r = dict(r, backbone='GCN', variant=a.model, n=n, B=a.B, seed=a.seed, checkpoint=os.path.basename(ck), gpu_peak_mb=torch.cuda.max_memory_allocated(dev) / 2 ** 20 if dev.type == 'cuda' else float('nan'))
    metric = 'test_auc'
r = dict(r, dataset_key=a.dataset, backbone=a.backbone, model=a.model, B=a.B, seed=a.seed, checkpoint_path=ck, metric=metric, stored_test=r[metric], wall_s=time.time() - t0, smoke_epochs=a.epochs, code_md5=CODE_MD5)
pd.DataFrame([r]).to_csv(os.path.join(bdir, 'rows', os.path.basename(ck).replace('.pt', '.csv')), index=False)
print({k: r.get(k) for k in ('dataset_key', 'backbone', 'model', 'n', 'B', 'seed', metric, 'wall_s', 'code_md5')}, flush=True)
