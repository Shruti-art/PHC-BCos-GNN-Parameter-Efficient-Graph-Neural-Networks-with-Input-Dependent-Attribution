# Post-hoc explainers on one interface (Saliency, IG, GNNExplainer, PGExplainer, SubgraphX), returning edge scores.

from __future__ import print_function
import time
import torch
__version__ = '1.3-coalition-extraction'

# Wrap a model so it returns softmax probabilities for one graph.
def probability_predictor(model, forward=None):
    fwd = forward or (lambda x, ei, b: model(x, ei, b))

    def predict(data):
        batch = getattr(data, 'batch', None)
        if batch is None:
            batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        with torch.no_grad():
            out = fwd(data.x, data.edge_index, batch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            p = torch.softmax(out, dim=-1)
        return p.view(-1).detach().cpu().numpy()
    return predict

# A shallow copy of `data` with edges selected by `mask`.
def apply_edge_mask(data, mask, keep):
    import copy
    m = torch.as_tensor(mask, dtype=torch.bool, device=data.edge_index.device)
    sel = m if keep else ~m
    out = copy.copy(data)
    out.edge_index = data.edge_index[:, sel]
    for attr in ('edge_attr', 'edge_weight'):
        v = getattr(data, attr, None)
        if v is not None and v.shape[0] == m.shape[0]:
            setattr(out, attr, v[sel])
    return out

def _pyg_explainer(model, method, target=None):
    from torch_geometric.explain import Explainer
    from torch_geometric.explain.config import ModelConfig
    if method == 'GNNExplainer':
        from torch_geometric.explain.algorithm import GNNExplainer
        algorithm = GNNExplainer(epochs=100, lr=0.01)
        explanation_type = 'model'
    elif method == 'PGExplainer':
        from torch_geometric.explain.algorithm import PGExplainer
        algorithm = PGExplainer(epochs=30, lr=0.003)
        explanation_type = 'phenomenon'
    else:
        raise ValueError('unknown PyG method: %s' % method)
    return Explainer(model=model, algorithm=algorithm, explanation_type=explanation_type, edge_mask_type='object', node_mask_type=None, model_config=ModelConfig(mode='multiclass_classification', task_level='graph', return_type='raw'))

# Edge scores from GNNExplainer or PGExplainer.
def explain_pyg(model, data, method, target=None, explainer=None):
    try:
        batch = getattr(data, 'batch', None)
        if batch is None:
            batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        ex = explainer or _pyg_explainer(model, method)
        if ex.explanation_type.value == 'phenomenon' or str(ex.explanation_type).endswith('phenomenon'):
            if target is None:
                with torch.no_grad():
                    o = model(data.x, data.edge_index, batch)
                    if isinstance(o, (tuple, list)):
                        o = o[0]
                    target = o.argmax(dim=1)
            expl = ex(data.x, data.edge_index, target=target, batch=batch)
        else:
            expl = ex(data.x, data.edge_index, batch=batch)
        em = getattr(expl, 'edge_mask', None)
        return None if em is None else em.detach()
    except Exception as e:
        return ('FAILED', '%s: %s' % (type(e).__name__, str(e)[:160]))

# PGExplainer owns a trainable mask predictor and must be trained first.
def train_pgexplainer(model, dataset, device, epochs=30, graphs=64):
    try:
        from torch_geometric.loader import DataLoader
        ex = _pyg_explainer(model, 'PGExplainer')
        alg = ex.algorithm
        loader = DataLoader(dataset[:graphs], batch_size=1, shuffle=False)
        for epoch in range(int(epochs)):
            for d in loader:
                d = d.to(device)
                with torch.no_grad():
                    o = model(d.x, d.edge_index, d.batch)
                    if isinstance(o, (tuple, list)):
                        o = o[0]
                    tgt = o.argmax(dim=1)
                alg.train(epoch, model, d.x, d.edge_index, target=tgt, batch=d.batch)
        return (ex, 'trained %d epochs on %d graphs' % (epochs, graphs))
    except Exception as e:
        return (None, 'could not train: %s: %s' % (type(e).__name__, str(e)[:160]))

# Edge scores from SubgraphX, as the induced edge set of its coalition.
def explain_subgraphx(model, data, num_classes, device, max_nodes=5, rollout=20, cls=None):
    try:
        if cls is None:
            import dig_shim2
            cls = dig_shim2.SubgraphX
            if cls is None:
                return ('FAILED', 'SubgraphX unavailable from dig_shim2')

        class _Shim(torch.nn.Module):

            def __init__(self, inner):
                super(_Shim, self).__init__()
                self.inner = inner
                self.seen = []

            def forward(self, *args, **kw):
                x = ei = bt = None
                if args and hasattr(args[0], 'x'):
                    d = args[0]
                    (x, ei) = (d.x, d.edge_index)
                    bt = getattr(d, 'batch', None)
                    self.seen.append('positional data object')
                elif 'data' in kw and hasattr(kw['data'], 'x'):
                    d = kw['data']
                    (x, ei) = (d.x, d.edge_index)
                    bt = getattr(d, 'batch', None)
                    self.seen.append('data= keyword')
                elif len(args) >= 2:
                    (x, ei) = (args[0], args[1])
                    bt = args[2] if len(args) > 2 else kw.get('batch')
                    self.seen.append('positional x, edge_index')
                else:
                    x = kw.get('x')
                    ei = kw.get('edge_index')
                    bt = kw.get('batch')
                    self.seen.append('x=/edge_index= keywords')
                if x is None or ei is None:
                    raise TypeError('dig called the model in a form the shim does not cover: args=%r kwargs=%r' % ([type(v).__name__ for v in args], sorted(kw)))
                if bt is None:
                    bt = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
                o = self.inner(x, ei, bt)
                return o[0] if isinstance(o, (tuple, list)) else o
        model = _Shim(model).to(device).eval()
        with torch.no_grad():
            o = model(data.x, data.edge_index, torch.zeros(data.x.shape[0], dtype=torch.long, device=device))
            if isinstance(o, (tuple, list)):
                o = o[0]
            label = int(o.argmax(dim=1)[0])
        sx = cls(model, num_classes=num_classes, device=device, explain_graph=True, rollout=rollout, vis=False)
        (_r, nodelists, _info) = sx(data.x, data.edge_index, max_nodes=max_nodes, label=label)

        def _coalition_of(obj):
            if isinstance(obj, dict):
                for k in ('coalition', 'nodes', 'node_idx'):
                    if obj.get(k):
                        return list(obj[k])
                return None
            c = getattr(obj, 'coalition', None)
            return list(c) if c else None

        def _search(obj, depth=0):
            if depth > 3 or obj is None:
                return None
            c = _coalition_of(obj)
            if c:
                return c
            if isinstance(obj, (list, tuple)):
                for item in obj:
                    c = _search(item, depth + 1)
                    if c:
                        return c
            return None
        coalition = None
        if isinstance(nodelists, (list, tuple)) and len(nodelists) > label:
            coalition = _search(nodelists[label])
        if coalition is None:
            coalition = _search(nodelists)
        if coalition is None:
            shape = type(nodelists).__name__
            if isinstance(nodelists, (list, tuple)):
                shape += '[%d] of %s' % (len(nodelists), type(nodelists[0]).__name__ if nodelists else 'empty')
                if nodelists and (not isinstance(nodelists[0], dict)):
                    shape += ' attrs=%s' % ([k for k in dir(nodelists[0]) if not k.startswith('_')][:8],)
            return ('FAILED', 'no coalition found; got %s' % shape)
        keep = torch.zeros(data.x.shape[0], dtype=torch.bool, device=device)
        keep[torch.tensor(coalition, dtype=torch.long, device=device)] = True
        (row, col) = data.edge_index
        return (keep[row] & keep[col]).to(data.x.dtype)
    except Exception as e:
        return ('FAILED', '%s: %s' % (type(e).__name__, str(e)[:160]))

# Their pyg_explainer_edge_score vs this wrapper, same model, same batch.
def verify_parity_with_theirs(their_fn, model, data, method, device):
    out = {'method': method}
    try:
        theirs = their_fn(model, data, method, device)
    except Exception as e:
        out['theirs'] = 'raised %s: %s' % (type(e).__name__, str(e)[:100])
        theirs = None
    mine = explain_pyg(model, data, method)
    if isinstance(mine, tuple):
        out['mine'] = mine[1]
        mine = None
    if theirs is None or mine is None:
        out['comparable'] = False
        out['theirs_none'] = theirs is None
        out['mine_none'] = mine is None
        return out
    a = theirs.detach().float().view(-1).cpu().numpy()
    b = mine.detach().float().view(-1).cpu().numpy()
    n = min(a.size, b.size)
    from .metrics import rank_correlation
    out.update(comparable=True, n=n, max_abs_diff=float(abs(a[:n] - b[:n]).max()), rank_corr=rank_correlation(a[:n], b[:n]))
    return out

# Median wall-clock seconds for one explanation, warm-up discarded.
def time_explanation(fn, repeats=5, warmup=1):
    for _ in range(int(warmup)):
        fn()
    ts = []
    for _ in range(int(repeats)):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.time()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.time() - t0)
    ts.sort()
    return (ts[len(ts) // 2], ts)

# Parameter count and bytes 'memory' per the agreed convention.
def model_size(model):
    n = sum((p.numel() for p in model.parameters()))
    b = sum((p.numel() * p.element_size() for p in model.parameters()))
    return {'params': int(n), 'bytes': int(b), 'mb': b / 1024.0 ** 2}
