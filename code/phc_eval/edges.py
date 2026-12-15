# Edge attribution from the exact split: edge scores as derivatives of the replayed logit with respect to edge weights.

from __future__ import print_function
import torch
from .operator import Scalings, dynamic_linear
from .weighting import gcn_agg_w, sage_agg_w, WEIGHTED, find_aggs, verify_weighted_agg, _AggPatch
__version__ = '1.2-shared-weighting'

# gcn_agg with a per-edge weight.
def gcn_agg_w(x, edge_index, w):
    (row, col) = edge_index
    degv = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
    degv.index_add_(0, row, torch.ones(row.numel(), dtype=x.dtype, device=x.device))
    inv = (degv + 1e-06).pow(-0.5)
    norm = inv[row] * inv[col]
    out = torch.zeros_like(x)
    out.index_add_(0, row, (norm * w).unsqueeze(1) * x[col])
    return out

# sage_agg with a per-edge weight.
def sage_agg_w(x, edge_index, w):
    (row, col) = edge_index
    out = torch.zeros_like(x)
    out.index_add_(0, row, w.unsqueeze(1) * x[col])
    degv = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
    degv.index_add_(0, row, torch.ones(row.numel(), dtype=x.dtype, device=x.device))
    out = out / (degv + 1e-06).view(-1, 1)
    return out
WEIGHTED = {'gcn_agg': gcn_agg_w, 'sage_agg': sage_agg_w}

# At w = 1 the transcription must be bit-identical.
def verify_weighted_agg(original, weighted, x, edge_index):
    w = torch.ones(edge_index.shape[1], dtype=x.dtype, device=x.device)
    a = original(x, edge_index)
    b = weighted(x, edge_index, w)
    if a.shape != b.shape:
        raise RuntimeError('weighted agg changed the output shape: %s vs %s' % (tuple(a.shape), tuple(b.shape)))
    return float((a - b).abs().max().item())

# Aggregation functions in the module that defines this model.
def find_aggs(model):
    import sys
    own = sys.modules.get(type(model).__module__)
    out = []
    if own is None:
        return out
    for name in dir(own):
        if not name.endswith('_agg'):
            continue
        f = getattr(own, name, None)
        if callable(f) and name in WEIGHTED:
            out.append((own, name, f))
    return out

# Swap agg(x, ei) for agg_w(x, ei, w) with w supplied from outside.
class _AggPatch(object):

    def __init__(self, model, w):
        self.w = w
        self.targets = find_aggs(model)
        self.undo = []
        self.calls = [0]

    def __enter__(self):
        for (holder, name, orig) in self.targets:
            wf = WEIGHTED[name]
            counter = self.calls
            wref = self

            def patched(x, edge_index, _wf=wf, _c=counter, _s=wref):
                _c[0] += 1
                return _wf(x, edge_index, _s.w)
            setattr(holder, name, patched)
            self.undo.append((holder, name, orig))
        return self

    def __exit__(self, *exc):
        for (holder, name, orig) in self.undo:
            setattr(holder, name, orig)
        return False

# Operator attribution onto edges: w * dlogit/dw at w = 1.
def edge_attribution(model, data, target=None, patch_norm=True, detach_attention=True, forward=None, route=None):
    model.eval()
    fwd = forward or (lambda x, ei, b: model(x, ei, b))
    x = data.x.detach()
    ei = data.edge_index
    batch = getattr(data, 'batch', None)
    if batch is None:
        batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    aggs = find_aggs(model)
    if route is None:
        route = 'agg' if aggs else 'attention'
    vmax = 0.0
    if route == 'agg':
        for (holder, name, orig) in aggs:
            vmax = max(vmax, verify_weighted_agg(orig, WEIGHTED[name], x, ei))
        if vmax != 0.0:
            raise RuntimeError('weighted aggregation does not reproduce the original at w = 1 (max diff %.3e).  The weighted forward is wrong; the edge scores would be meaningless.' % vmax)
    w = torch.ones(ei.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    sc = Scalings(Scalings.RECORD)
    ew = w if route == 'attention' else None

    class _Null(object):
        calls = [0]

        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False
    ctx = _AggPatch(model, w) if route == 'agg' else _Null()
    with ctx as ap:
        with dynamic_linear(model, patch_norm=patch_norm, scalings=sc, detach_attention=detach_attention, edge_weight=ew) as info:
            out = fwd(x, ei, batch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            tgt = out.argmax(dim=1) if target is None else target
            tgt = tgt.to(out.device).view(-1)
            logit = out.gather(1, tgt.view(-1, 1)).squeeze(1)
            (grad,) = torch.autograd.grad(logit.sum(), w, allow_unused=True)
            _w_unused = grad is None
            if _w_unused:
                grad = torch.zeros_like(w)
    (weighted, mismatched) = info['edge_weight_applied']
    if route == 'attention' and weighted == 0:
        raise RuntimeError("route='attention' but no softmax output matched the edge count (%d softmax calls, %d shape mismatches).  The edge weight never reached the aggregation, so these scores would be all zero and meaningless." % (info['softmax_calls'][0], mismatched))
    if _w_unused:
        raise RuntimeError("the edge weight did not take part in the forward pass (route=%r, agg_calls=%d, softmax_calls=%d, edges_weighted=%d, shape_mismatched=%d).  Every score would be zero.  With route='agg' this means find_aggs() matched nothing to patch; with route='attention' it means the softmax outputs do not have one entry per edge." % (route, ap.calls[0], info['softmax_calls'][0], weighted, mismatched))
    return {'edge_attr': w.detach() * grad.detach(), 'logit': logit.detach(), 'target': tgt.detach(), 'route': route, 'agg_calls': ap.calls[0], 'softmax_calls': info['softmax_calls'][0], 'edges_weighted': weighted, 'shape_mismatched': mismatched, 'verify_max': vmax}

# The targeted logit with only `keep` edges present.
def _logit_with_edges(model, data, keep, tgt, forward=None):
    fwd = forward or (lambda x, ei, b: model(x, ei, b))
    batch = getattr(data, 'batch', None)
    if batch is None:
        batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
    with torch.no_grad():
        out = fwd(data.x, data.edge_index[:, keep], batch)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.gather(1, tgt.view(-1, 1)).squeeze(1)

# Delete the top-k edges, and k random edges, and compare the damage.
def topk_vs_random(model, data, edge_attr, tgt, fractions=(0.05, 0.1, 0.2), draws=5, seed=0, forward=None):
    E = edge_attr.shape[0]
    base = _logit_with_edges(model, data, torch.arange(E, device=edge_attr.device), tgt, forward)
    order = torch.argsort(edge_attr, descending=True)
    g = torch.Generator(device='cpu').manual_seed(seed)
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * E)))
        drop = order[:k]
        keep = torch.ones(E, dtype=torch.bool, device=edge_attr.device)
        keep[drop] = False
        top = _logit_with_edges(model, data, keep.nonzero().view(-1), tgt, forward)
        rnd = []
        for d in range(draws):
            perm = torch.randperm(E, generator=g).to(edge_attr.device)
            keep_r = torch.ones(E, dtype=torch.bool, device=edge_attr.device)
            keep_r[perm[:k]] = False
            rnd.append(_logit_with_edges(model, data, keep_r.nonzero().view(-1), tgt, forward))
        rnd = torch.stack(rnd)
        rows.append({'fraction': frac, 'k': k, 'base_logit': float(base.mean()), 'drop_topk': float((base - top).mean()), 'drop_random': float((base.unsqueeze(0) - rnd).mean()), 'drop_random_sd': float((base.unsqueeze(0) - rnd).mean(dim=1).std() if draws > 1 else 0.0)})
        sd = max(rows[-1]['drop_random_sd'], 1e-09)
        rows[-1]['margin'] = rows[-1]['drop_topk'] - rows[-1]['drop_random']
        rows[-1]['margin_sd_units'] = rows[-1]['margin'] / sd
    return rows
