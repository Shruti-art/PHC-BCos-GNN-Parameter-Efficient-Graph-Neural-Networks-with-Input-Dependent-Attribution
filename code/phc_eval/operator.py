# Exact B-cos dynamic linear operator: feature contributions and offset of a prediction.

from __future__ import print_function
import contextlib
import torch
__version__ = '2.2-edge-weights-via-attention'

# Records the input-dependent scale factors, then replays them.
class Scalings(object):
    (RECORD, REPLAY, OFF) = ('record', 'replay', 'off')

    def __init__(self, mode='record'):
        self.mode = mode
        self.vals = []
        self.i = 0

    def rewind(self, mode='replay'):
        self.mode = mode
        self.i = 0
        return self

    def take(self, value):
        if self.mode == self.RECORD:
            self.vals.append(value)
            return value
        if self.mode == self.REPLAY:
            if self.i >= len(self.vals):
                raise RuntimeError('Scalings.replay ran past the end (%d recorded): the two forward passes did not execute the same layers in the same order.' % len(self.vals))
            v = self.vals[self.i]
            self.i += 1
            return v
        return value

# Return a forward(h, W) equal in value to mod's, linear in gradient.
def _bcos_detached(mod, sc=None):
    eps = getattr(mod, 'eps', 1e-06)
    B = getattr(mod, 'B', 1.0)

    def forward(h, W):
        z = h @ W.t()
        wn = W.norm(dim=1, keepdim=True).t() + eps
        if sc is not None and sc.mode == Scalings.REPLAY:
            s = sc.take(None)
        else:
            hn = h.norm(dim=1, keepdim=True) + eps
            cos = torch.clamp(z / (hn * wn), -1 + 1e-06, 1 - 1e-06)
            s = (cos.abs().pow(B - 1.0) / wn).detach()
            if sc is not None:
                sc.take(s)
        return s * z
    return forward

# LayerNorm as dynamic linear: centre exactly, hold 1/sigma fixed.
def _norm_detached(mod, sc=None):
    eps = getattr(mod, 'eps', 1e-05)
    weight = getattr(mod, 'weight', None)
    bias = getattr(mod, 'bias', None)

    def forward(x):
        if sc is not None and sc.mode == Scalings.REPLAY:
            inv = sc.take(None)
        else:
            var = x.var(dim=-1, unbiased=False, keepdim=True)
            inv = torch.rsqrt(var + eps).detach()
            if sc is not None:
                sc.take(inv)
        mu = x.mean(dim=-1, keepdim=True)
        out = (x - mu) * inv
        if weight is not None:
            out = out * weight
        if bias is not None:
            out = out + bias
        return out
    return forward
_BCOS_NAMES = ('BCosTransform',)
_NORM_TYPES = (torch.nn.LayerNorm,)

# The actual function objects that produce attention coefficients.
def _softmax_originals():
    out = []
    try:
        import torch.nn.functional as F
        out.append(F.softmax)
    except Exception:
        pass
    for name in ('torch_geometric.utils', 'torch_geometric.utils.softmax'):
        import sys
        m = sys.modules.get(name)
        f = getattr(m, 'softmax', None) if m is not None else None
        if callable(f):
            out.append(f)
    return out

# Every (namespace, attribute) a softmax could be reached through.
def _softmax_targets(model):
    import sys
    originals = _softmax_originals()
    ids = set((id(f) for f in originals))
    (out, seen) = ([], set())
    names = ['torch.nn.functional', 'torch_geometric.utils', type(model).__module__]
    names.append(type(model).__module__.rsplit('.', 1)[0])
    for modname in names:
        m = sys.modules.get(modname)
        if m is None:
            continue
        for attr in dir(m):
            try:
                v = getattr(m, attr)
            except Exception:
                continue
            if id(v) in ids and (id(m), attr) not in seen:
                seen.add((id(m), attr))
                out.append((m, attr))
    return out

# Freeze attention coefficients, recording them for replay.
def _patch_softmax(model, sc, count, edge_weight=None, applied=None):
    undo = []
    for (holder, name) in _softmax_targets(model):
        orig = getattr(holder, name)
        if getattr(orig, '_relabel_frozen', False):
            continue

        def patched(*args, _o=orig, **kw):
            if sc is not None and sc.mode == Scalings.REPLAY:
                out = sc.take(None)
            else:
                out = _o(*args, **kw)
                if torch.is_tensor(out):
                    out = out.detach()
                if sc is not None:
                    sc.take(out)
            count[0] += 1
            if edge_weight is not None and torch.is_tensor(out):
                if out.shape[0] == edge_weight.shape[0]:
                    w = edge_weight
                    while w.dim() < out.dim():
                        w = w.unsqueeze(-1)
                    if applied is not None:
                        applied[0] += 1
                    return out * w
                if applied is not None:
                    applied[1] += 1
            return out
        patched._relabel_frozen = True
        setattr(holder, name, patched)
        undo.append((holder, name, orig))
    return undo

# Hold every input-dependent scaling fixed, for the duration of a block.
@contextlib.contextmanager
def dynamic_linear(model, patch_norm=True, scalings=None, detach_attention=True, edge_weight=None):
    undo = []
    sm_count = [0]
    sm_applied = [0, 0]
    info = {'bcos': 0, 'norm': 0, 'bcos_B': [], 'norm_types': [], 'scalings': scalings, 'softmax_calls': sm_count, 'edge_weight_applied': sm_applied}
    for m in model.modules():
        if type(m).__name__ in _BCOS_NAMES:
            undo.append((m, m.forward))
            m.forward = _bcos_detached(m, scalings)
            info['bcos'] += 1
            info['bcos_B'].append(float(getattr(m, 'B', float('nan'))))
        elif patch_norm and isinstance(m, _NORM_TYPES):
            undo.append((m, m.forward))
            m.forward = _norm_detached(m, scalings)
            info['norm'] += 1
            info['norm_types'].append(type(m).__name__)
    sm_undo = _patch_softmax(model, scalings, sm_count, edge_weight=edge_weight, applied=sm_applied) if detach_attention else []
    try:
        yield info
    finally:
        for (holder, name, orig) in sm_undo:
            setattr(holder, name, orig)
        for (m, f) in undo:
            try:
                m.forward = f
            except Exception:
                del m.forward

# Every additive parameter that can cost us completeness.
def find_biases(model, tol=0.0):
    (names, total) = ([], 0.0)
    for (n, p) in model.named_parameters():
        leaf = n.rsplit('.', 1)[-1]
        if leaf not in ('bias', 'beta'):
            continue
        a = float(p.detach().abs().sum().item())
        if a > tol:
            names.append((n, tuple(p.shape), a))
            total += a
    return (names, total)

# Exact B-cos operator attribution onto input node features.
def operator_attribution(model, data, target=None, patch_norm=True, forward=None, measure_bias=True, detach_attention=True):
    model.eval()
    fwd = forward or (lambda x, ei, b: model(x, ei, b))
    x = data.x.detach().clone().requires_grad_(True)
    batch = getattr(data, 'batch', None)
    if batch is None:
        batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    sc = Scalings(Scalings.RECORD) if measure_bias else None
    with dynamic_linear(model, patch_norm=patch_norm, scalings=sc, detach_attention=detach_attention) as patched:
        out = fwd(x, data.edge_index, batch)
        if isinstance(out, (tuple, list)):
            out = out[0]
        tgt = out.argmax(dim=1) if target is None else target
        tgt = tgt.to(out.device).view(-1)
        logit = out.gather(1, tgt.view(-1, 1)).squeeze(1)
        (grad,) = torch.autograd.grad(logit.sum(), x, retain_graph=False)
    attr = x.detach() * grad.detach()
    ng = int(batch.max().item()) + 1
    per_node = attr.sum(dim=1)
    attr_sum = torch.zeros(ng, device=attr.device, dtype=attr.dtype)
    attr_sum.index_add_(0, batch, per_node)
    L = logit.detach()
    if measure_bias:
        with torch.no_grad():
            with dynamic_linear(model, patch_norm=patch_norm, scalings=sc.rewind(Scalings.REPLAY), detach_attention=detach_attention):
                out0 = fwd(torch.zeros_like(x), data.edge_index, batch)
                if isinstance(out0, (tuple, list)):
                    out0 = out0[0]
            bias = out0.gather(1, tgt.view(-1, 1)).squeeze(1).detach()
    else:
        bias = torch.zeros_like(L)
    denom = L.abs().clamp_min(1e-12)
    comp = (attr_sum - L).abs() / denom
    resid = (attr_sum + bias - L).abs() / denom
    return {'attribution': attr, 'logit': L, 'attr_sum': attr_sum, 'bias': bias, 'residual': resid, 'residual_max': float(resid.max().item()) if ng else float('nan'), 'bias_share': bias.abs() / denom, 'completeness': comp, 'completeness_max': float(comp.max().item()) if ng else float('nan'), 'target': tgt.detach(), 'patched': patched}

# Collapse [num_nodes, num_features] to one score per node.
def node_importance(attr, signed=False):
    return attr.sum(dim=1) if signed else attr.abs().sum(dim=1)
