# Differentiable edge weights for message passing (GCN, GraphSAGE, GAT).

from __future__ import print_function
import inspect
import torch
from .operator import Scalings, dynamic_linear
__version__ = '1.1-pyg-route'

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
    return out / (degv + 1e-06).view(-1, 1)
WEIGHTED = {'gcn_agg': gcn_agg_w, 'sage_agg': sage_agg_w}

# At w = 1 the transcription must be bit-identical.
def verify_weighted_agg(original, weighted, x, edge_index):
    w = torch.ones(edge_index.shape[1], dtype=x.dtype, device=x.device)
    a = original(x, edge_index)
    b = weighted(x, edge_index, w)
    if a.shape != b.shape:
        raise RuntimeError('weighted agg changed the output shape: %s vs %s' % (tuple(a.shape), tuple(b.shape)))
    return float((a - b).abs().max().item())

# Weightable aggregation functions in the module that defines this model.
def find_aggs(model):
    import sys
    own = sys.modules.get(type(model).__module__)
    if own is None:
        return []
    out = []
    for name in dir(own):
        if name in WEIGHTED and callable(getattr(own, name, None)):
            out.append((own, name, getattr(own, name)))
    return out

# Does this model's forward already take an edge_weight?.
def accepts_edge_weight(model):
    try:
        sig = inspect.signature(model.forward)
    except Exception:
        return False
    return any((p in sig.parameters for p in ('edge_weight', 'edge_attr_weight', 'w')))

# PyG MessagePassing submodules (GCNConv, ...), [] if PyG is absent.
def message_passing_modules(model):
    try:
        from torch_geometric.nn.conv import MessagePassing
    except Exception:
        return []
    return [m for m in model.modules() if isinstance(m, MessagePassing)]

# PyG's own explain hook: every MessagePassing layer multiplies its messages by w.
class _PygMask(object):

    def __init__(self, model, w, edge_index):
        (self.model, self.w, self.ei) = (model, w, edge_index)

    def __enter__(self):
        from torch_geometric.explain.algorithm.utils import set_masks
        for m in message_passing_modules(self.model):
            if '_edge_mask' in m._parameters:
                del m._parameters['_edge_mask']
        set_masks(self.model, self.w, self.ei, apply_sigmoid=False)
        return self

    def __exit__(self, *exc):
        from torch_geometric.explain.algorithm.utils import clear_masks
        clear_masks(self.model)
        return False

# pyg if the model is built of MessagePassing layers, else agg where a transcribable aggregation exists, else kwarg.
def choose_route(model):
    if message_passing_modules(model):
        return 'pyg'
    if find_aggs(model):
        return 'agg'
    if accepts_edge_weight(model):
        return 'kwarg'
    return 'attention'

# Swap agg(x, ei) for agg_w(x, ei, w), w supplied from outside.
class _AggPatch(object):

    def __init__(self, model, holder_w):
        self.holder = holder_w
        self.targets = find_aggs(model)
        self.undo = []
        self.calls = [0]

    def __enter__(self):
        for (holder, name, orig) in self.targets:
            wf = WEIGHTED[name]

            def patched(x, edge_index, _wf=wf, _s=self):
                _s.calls[0] += 1
                return _wf(x, edge_index, _s.holder[0])
            setattr(holder, name, patched)
            self.undo.append((holder, name, orig))
        return self

    def __exit__(self, *exc):
        for (holder, name, orig) in self.undo:
            setattr(holder, name, orig)
        return False

# Evaluate a model with a differentiable weight on every edge.
class EdgeWeighter(object):

    def __init__(self, model, data, route=None, freeze=False, forward=None, verify=True):
        self.model = model
        self.data = data
        self.freeze = freeze
        self.route = route or choose_route(model)
        self.fwd = forward or (lambda x, ei, b, **kw: model(x, ei, b, **kw))
        self.verify_max = 0.0
        self.calls = 0
        self._holder = [None]
        self.batch = getattr(data, 'batch', None)
        if self.batch is None:
            self.batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
        if self.route == 'agg' and verify:
            for (holder, name, orig) in find_aggs(model):
                self.verify_max = max(self.verify_max, verify_weighted_agg(orig, WEIGHTED[name], data.x, data.edge_index))
            if self.verify_max != 0.0:
                raise RuntimeError('weighted aggregation does not reproduce the original at w = 1 (max diff %.3e); the scores would be measuring a transcription error.' % self.verify_max)

    def __call__(self, w):
        (x, ei) = (self.data.x, self.data.edge_index)
        self._holder[0] = w
        self.calls += 1
        if self.route == 'kwarg':
            out = self.model(x, ei, self.batch, edge_weight=w)
            return out[0] if isinstance(out, (tuple, list)) else out
        if self.route == 'pyg':
            with _PygMask(self.model, w, ei):
                out = self.fwd(x, ei, self.batch)
            return out[0] if isinstance(out, (tuple, list)) else out
        if self.route == 'agg':
            with _AggPatch(self.model, self._holder):
                if self.freeze:
                    with dynamic_linear(self.model, scalings=Scalings(Scalings.RECORD)):
                        out = self.fwd(x, ei, self.batch)
                else:
                    out = self.fwd(x, ei, self.batch)
            return out[0] if isinstance(out, (tuple, list)) else out
        with dynamic_linear(self.model, scalings=Scalings(Scalings.RECORD), edge_weight=w) as info:
            out = self.fwd(x, ei, self.batch)
        self.last_info = info
        return out[0] if isinstance(out, (tuple, list)) else out

    # At w = 1, does the weighted path match a plain forward?.
    def check_identity(self):
        (x, ei) = (self.data.x, self.data.edge_index)
        with torch.no_grad():
            plain = self.model(x, ei, self.batch)
            if isinstance(plain, (tuple, list)):
                plain = plain[0]
            w = torch.ones(ei.shape[1], dtype=x.dtype, device=x.device)
            got = self(w)
        return float((plain - got).abs().max().item())

    # (reaches, nonzero, total): does d logit / d w exist on every edge?.
    def grad_reaches(self, seed=0):
        (x, ei) = (self.data.x, self.data.edge_index)
        g = torch.Generator(device='cpu').manual_seed(int(seed))
        w = (0.5 + 0.5 * torch.rand(ei.shape[1], generator=g)).to(x.device, x.dtype)
        w.requires_grad_(True)
        out = self(w)
        gr = torch.autograd.grad(out.sum(), w, allow_unused=True)[0]
        if gr is None:
            return (False, 0, int(ei.shape[1]))
        nz = int((gr.abs() > 0).sum())
        return (nz > 0, nz, int(ei.shape[1]))
