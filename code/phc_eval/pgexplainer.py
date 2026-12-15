# PGExplainer (edge-mask network trained once per seed) on the PHC and B-cos models.

from __future__ import print_function
import time
import torch
from .weighting import EdgeWeighter
__version__ = '1.1-logit-scores'
COEFFS = {'edge_size': 0.05, 'edge_ent': 1.0, 'temp': (5.0, 2.0), 'bias': 0.01, 'EPS': 1e-15}
EPOCHS = 30
LR = 0.003
HID = 64

# The last per-node representation the model computes, via forward hooks.
def node_embeddings(model, data, forward=None):
    n = int(data.x.shape[0])
    found = []
    handles = []

    def hook(_m, _i, out):
        o = out[0] if isinstance(out, (tuple, list)) else out
        if torch.is_tensor(o) and o.dim() == 2 and (o.shape[0] == n) and (o.shape[1] > 0):
            found.append(o)
    for m in model.modules():
        if m is model:
            continue
        handles.append(m.register_forward_hook(hook))
    try:
        batch = getattr(data, 'batch', None)
        if batch is None:
            batch = torch.zeros(n, dtype=torch.long, device=data.x.device)
        fwd = forward or (lambda x, ei, b: model(x, ei, b))
        with torch.no_grad():
            fwd(data.x, data.edge_index, batch)
    finally:
        for h in handles:
            h.remove()
    if not found:
        return (data.x.detach(), 0)
    return (found[-1].detach(), len(found))

# PGExplainer's mask network: [z_u || z_v] -> hidden -> 1 logit.
class PGNet(torch.nn.Module):

    def __init__(self, d_node, hid=HID):
        super(PGNet, self).__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * d_node, hid), torch.nn.ReLU(), torch.nn.Linear(hid, 1))
        self.d_node = int(d_node)

    # Forward pass.
    def forward(self, z, edge_index):
        f = torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=-1)
        return self.net(f).view(-1)

# PyG's _concrete_sample, so the relaxation matches the reference.
def _concrete(logits, temp, bias, training=True):
    if not training:
        return torch.sigmoid(logits)
    eps = (1.0 - 2.0 * bias) * torch.rand_like(logits) + bias
    return torch.sigmoid((eps.log() - (-eps + 1.0).log() + logits) / temp)

# Size + entropy, exactly PyG's two regularisers.
def _mask_penalties(mask, coeffs):
    eps = coeffs['EPS']
    size = mask.sum() * coeffs['edge_size']
    ent = -mask * (mask + eps).log() - (1.0 - mask) * (1.0 - mask + eps).log()
    return size + coeffs['edge_ent'] * ent.mean()

# Fit the mask network across `graphs`, with the GNN held fixed.
def train_pgexplainer(model, graphs, device, epochs=EPOCHS, lr=LR, coeffs=None, hid=HID, seed=0, route=None, forward=None, verbose=False):
    co = dict(COEFFS)
    co.update(coeffs or {})
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    torch.manual_seed(int(seed))
    (prepared, d_node, ident) = ([], None, 0.0)
    for data in graphs:
        (z, nfound) = node_embeddings(model, data, forward=forward)
        if d_node is None:
            d_node = int(z.shape[1])
        elif int(z.shape[1]) != d_node:
            raise RuntimeError('embedding width changed between graphs (%d vs %d)' % (z.shape[1], d_node))
        ew = EdgeWeighter(model, data, route=route, freeze=False, forward=forward)
        ident = max(ident, ew.check_identity())
        with torch.no_grad():
            out = ew(torch.ones(data.edge_index.shape[1], dtype=data.x.dtype, device=data.x.device))
            tgt = int(out.view(-1).argmax())
        prepared.append((data, z, ew, tgt, nfound))
    if ident > 0.0001:
        raise RuntimeError('the weighting route does not reproduce the model at w = 1 (max |diff| %.3e); a mask trained through it would be explaining the wrong function.' % ident)
    net = PGNet(d_node, hid=hid).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    was = [(p, p.requires_grad) for p in model.parameters()]
    for (p, _) in was:
        p.requires_grad_(False)
    losses = []
    t0 = time.time()
    try:
        for ep in range(int(epochs)):
            temp = co['temp'][0] * (co['temp'][1] / co['temp'][0]) ** (float(ep) / max(int(epochs) - 1, 1))
            order = torch.randperm(len(prepared), generator=g).tolist()
            tot = 0.0
            for i in order:
                (data, z, ew, tgt, _) = prepared[i]
                opt.zero_grad()
                logits = net(z, data.edge_index)
                w = _concrete(logits, temp, co['bias'], training=True)
                out = ew(w).view(1, -1)
                loss = torch.nn.functional.cross_entropy(out, torch.tensor([tgt], device=out.device))
                loss = loss + _mask_penalties(w, co)
                loss.backward()
                opt.step()
                tot += float(loss.item())
            losses.append(tot / max(len(prepared), 1))
            if verbose and (ep % 5 == 0 or ep == int(epochs) - 1):
                print('    pg epoch %3d  temp %.2f  loss %.4f' % (ep, temp, losses[-1]))
    finally:
        for (p, r) in was:
            p.requires_grad_(r)
    net.eval()
    info = {'epochs': int(epochs), 'losses': losses, 'train_seconds': time.time() - t0, 'graphs_trained_on': len(prepared), 'identity_at_w1': ident, 'd_node': d_node, 'embedding_candidates': prepared[0][4] if prepared else 0, 'loss_first': losses[0] if losses else None, 'loss_last': losses[-1] if losses else None, 'route': prepared[0][2].route if prepared else None}
    return (net, info)

# Per-directed-edge scores for one graph: a single forward pass.
def explain_pgexplainer(model, data, net, forward=None, as_logits=True):
    import numpy as np
    (z, _) = node_embeddings(model, data, forward=forward)
    with torch.no_grad():
        logits = net(z, data.edge_index)
        s = logits if as_logits else torch.sigmoid(logits)
    return s.detach().cpu().numpy().astype(np.float64)

# Inference-only cost, which is the number PGExplainer should be judged on.
def time_explanation(model, data, net, repeats=5, forward=None):
    explain_pgexplainer(model, data, net, forward=forward)
    t0 = time.time()
    for _ in range(int(repeats)):
        explain_pgexplainer(model, data, net, forward=forward)
    return 1000.0 * (time.time() - t0) / float(max(int(repeats), 1))

# This implementation vs PyG's PGExplainer on a GCNConv model PyG can actually explain.
def parity_with_pyg(dataset, device, graphs=8, hid=32, seed=0, train_epochs=30, pg_epochs=EPOCHS, train_graphs=60):
    import numpy as np
    from scipy.stats import spearmanr
    from .gnnexplainer import _RefGCN, _train_ref
    ds = dataset
    in_dim = int(ds[0].x.shape[1])
    out_dim = int(max((int(ds[i].y.view(-1)[0]) for i in range(len(ds))))) + 1
    torch.manual_seed(int(seed))
    ref = _RefGCN(in_dim, hid, out_dim).to(device)
    acc = _train_ref(ref, ds, device, epochs=train_epochs)
    tr = [ds[i].to(device) for i in range(train_graphs)]
    te = [ds[i].to(device) for i in range(train_graphs, train_graphs + graphs)]
    (ours, info) = train_pgexplainer(ref, tr, device, epochs=pg_epochs, seed=seed)

    def pyg_scores(s):
        from torch_geometric.explain import Explainer, PGExplainer
        from torch_geometric.loader import DataLoader
        torch.manual_seed(int(s))
        alg = PGExplainer(epochs=pg_epochs, lr=LR).to(device)
        ex = Explainer(model=ref, algorithm=alg, explanation_type='phenomenon', edge_mask_type='object', model_config=dict(mode='multiclass_classification', task_level='graph', return_type='raw'))
        for ep in range(pg_epochs):
            for d in DataLoader(ds[:train_graphs], batch_size=1, shuffle=True):
                d = d.to(device)
                alg.train(ep, ref, d.x, d.edge_index, target=d.y, batch=d.batch)
        out = []
        for d in te:
            e = ex(d.x, d.edge_index, target=d.y, batch=getattr(d, 'batch', None))
            out.append(e.edge_mask.detach().cpu().numpy().astype(np.float64))
        return out
    try:
        theirs = pyg_scores(seed)
        theirs2 = pyg_scores(seed + 1)
    except Exception as e:
        return ([], {'ref_train_acc': acc, 'ours_info': info, 'pyg_error': '%s: %s' % (type(e).__name__, str(e)[:200]), 'note': "PyG's PGExplainer could not be run here, so no parity number exists.  Our implementation is then reported with its objective and coefficients stated, and WITHOUT a parity claim."})

    def cmp(a, b):
        if a.size < 3:
            return (float('nan'), float('nan'))
        rc = spearmanr(a, b).correlation
        k = max(1, int(round(0.2 * a.size)))
        ta = set(np.argsort(-a)[:k].tolist())
        tb = set(np.argsort(-b)[:k].tolist())
        j = len(ta & tb) / float(len(ta | tb))
        return (float(rc), float(j))
    rows = []
    for (i, d) in enumerate(te):
        o = explain_pgexplainer(ref, d, ours)
        (rc, j) = cmp(o, theirs[i])
        (rc2, j2) = cmp(theirs[i], theirs2[i])
        rows.append({'graph': train_graphs + i, 'edges': int(d.edge_index.shape[1]), 'ours_vs_pyg_rank': rc, 'ours_vs_pyg_jaccard': j, 'pyg_vs_pyg_rank': rc2, 'pyg_vs_pyg_jaccard': j2})

    def mean(key):
        v = [r[key] for r in rows if r[key] == r[key]]
        return float(np.mean(v)) if v else float('nan')
    note = {'ref_train_acc': acc, 'ours_info': info, 'ours_vs_pyg_rank': mean('ours_vs_pyg_rank'), 'ours_vs_pyg_jaccard': mean('ours_vs_pyg_jaccard'), 'pyg_vs_pyg_rank': mean('pyg_vs_pyg_rank'), 'pyg_vs_pyg_jaccard': mean('pyg_vs_pyg_jaccard')}
    note['verdict'] = 'ours agrees with PyG at least as well as PyG agrees with itself' if note['ours_vs_pyg_rank'] >= note['pyg_vs_pyg_rank'] - 0.05 else "ours agrees LESS than PyG's own seed-to-seed agreement -- do not ship this column without explaining the gap"
    return (rows, note)
