# GNNExplainer objective on the PHC and B-cos models (edge mask, size and entropy terms).

from __future__ import print_function
import math
import torch
from .weighting import EdgeWeighter
__version__ = '1.2-self-consistency-control'
COEFFS = {'edge_size': 0.005, 'edge_ent': 1.0, 'EPS': 1e-15}
EPOCHS = 100
LR = 0.01

# PyG's initialisation: randn * gain('relu') * sqrt(2 / (2N)).
def _init_mask(num_edges, device, dtype):
    std = torch.nn.init.calculate_gain('relu') * math.sqrt(2.0 / (2 * num_edges))
    return (torch.randn(num_edges, device=device, dtype=dtype) * std).requires_grad_(True)

# Learn an edge mask by the GNNExplainer objective.
def explain_gnnexplainer(model, data, target=None, epochs=EPOCHS, lr=LR, coeffs=None, route=None, seed=0, forward=None, return_history=False):
    c = dict(COEFFS)
    if coeffs:
        c.update(coeffs)
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    torch.manual_seed(int(seed))
    ew = EdgeWeighter(model, data, route=route, freeze=False, forward=forward)
    ident = ew.check_identity()
    E = data.edge_index.shape[1]
    mask = _init_mask(E, data.x.device, data.x.dtype)
    opt = torch.optim.Adam([mask], lr=lr)
    if target is None:
        with torch.no_grad():
            o = ew(torch.ones(E, device=data.x.device, dtype=data.x.dtype))
            target = o.argmax(dim=1)
    target = target.to(data.x.device).view(-1)
    hist = []
    for _ in range(int(epochs)):
        opt.zero_grad()
        m = mask.sigmoid()
        out = ew(m)
        loss = torch.nn.functional.cross_entropy(out, target)
        loss = loss + c['edge_size'] * m.sum()
        ent = -m * torch.log(m + c['EPS']) - (1 - m) * torch.log(1 - m + c['EPS'])
        loss = loss + c['edge_ent'] * ent.mean()
        loss.backward()
        opt.step()
        if return_history:
            hist.append(float(loss.item()))
    out = {'edge_attr': mask.detach().sigmoid(), 'route': ew.route, 'identity_at_w1': ident, 'frozen': ew.route == 'attention', 'epochs': int(epochs), 'verify_max': ew.verify_max}
    if return_history:
        out['loss_history'] = hist
    return out

# A standard GCNConv classifier: MessagePassing, so PyG can explain it.
class _RefGCN(torch.nn.Module):

    def __init__(self, in_dim, hid, out_dim):
        super(_RefGCN, self).__init__()
        from torch_geometric.nn import GCNConv
        self.c1 = GCNConv(in_dim, hid, normalize=False)
        self.c2 = GCNConv(hid, hid, normalize=False)
        self.lin = torch.nn.Linear(hid, out_dim)

    # Forward pass.
    def forward(self, x, edge_index, batch, edge_weight=None):
        from torch_geometric.nn import global_mean_pool
        h = torch.relu(self.c1(x, edge_index, edge_weight))
        h = torch.relu(self.c2(h, edge_index, edge_weight))
        return self.lin(global_mean_pool(h, batch))

# Briefly train the reference model.
def _train_ref(model, dataset, device, epochs=30, graphs=120, lr=0.01):
    from torch_geometric.loader import DataLoader
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    loader = DataLoader(dataset[:graphs], batch_size=16, shuffle=True)
    for _ in range(int(epochs)):
        for d in loader:
            d = d.to(device)
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(d.x, d.edge_index, d.batch), d.y)
            loss.backward()
            opt.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for d in DataLoader(dataset[:graphs], batch_size=64, shuffle=False):
            d = d.to(device)
            pred = model(d.x, d.edge_index, d.batch).argmax(dim=1)
            correct += int((pred == d.y).sum())
            total += int(d.y.numel())
    return correct / float(max(total, 1))

# This implementation vs PyG's GNNExplainer on a standard GCN, per graph.
def parity_with_pyg(dataset, device, graphs=6, epochs=100, hid=32, seed=0, train_epochs=30):
    from torch_geometric.loader import DataLoader
    from .metrics import rank_correlation, topk_jaccard
    torch.manual_seed(int(seed))
    model = _RefGCN(int(dataset.num_features), hid, int(dataset.num_classes)).to(device)
    acc = _train_ref(model, dataset, device, epochs=train_epochs)
    try:
        from torch_geometric.explain import Explainer
        from torch_geometric.explain.config import ModelConfig
        from torch_geometric.explain.algorithm import GNNExplainer
        ref = Explainer(model=model, algorithm=GNNExplainer(epochs=epochs, lr=LR), explanation_type='model', edge_mask_type='object', node_mask_type=None, model_config=ModelConfig(mode='multiclass_classification', task_level='graph', return_type='raw'))
    except Exception as e:
        return ([], "could not build PyG's explainer: %s: %s" % (type(e).__name__, str(e)[:140]))
    rows = []
    for (i, d) in enumerate(DataLoader(dataset[:graphs], batch_size=1, shuffle=False)):
        d = d.to(device)
        if d.edge_index.shape[1] < 6:
            continue
        masks = {}
        try:
            for (tag, sd) in (('theirs_a', seed), ('theirs_b', seed + 1000)):
                torch.manual_seed(sd)
                e = ref(d.x, d.edge_index, batch=d.batch)
                masks[tag] = e.edge_mask.detach().float().cpu().numpy()
        except Exception as e:
            rows.append({'graph': i, 'error': 'PyG: %s: %s' % (type(e).__name__, str(e)[:100])})
            continue
        try:
            for (tag, sd) in (('mine_a', seed), ('mine_b', seed + 1000)):
                masks[tag] = explain_gnnexplainer(model, d, epochs=epochs, seed=sd)['edge_attr'].detach().float().cpu().numpy()
        except Exception as e:
            rows.append({'graph': i, 'error': 'ours: %s: %s' % (type(e).__name__, str(e)[:100])})
            continue
        n = masks['mine_a'].size
        k = max(2, int(round(0.2 * n)))
        rows.append({'graph': i, 'edges': int(n), 'rank_corr': rank_correlation(masks['theirs_a'], masks['mine_a']), 'jaccard_top20pct': topk_jaccard(masks['theirs_a'], masks['mine_a'], k=k), 'theirs_self_rank': rank_correlation(masks['theirs_a'], masks['theirs_b']), 'theirs_self_jaccard': topk_jaccard(masks['theirs_a'], masks['theirs_b'], k=k), 'ours_self_rank': rank_correlation(masks['mine_a'], masks['mine_b']), 'ours_self_jaccard': topk_jaccard(masks['mine_a'], masks['mine_b'], k=k)})
    return (rows, 'GCNConv(normalize=False), trained to %.3f train acc, %d explainer epochs' % (acc, epochs))
