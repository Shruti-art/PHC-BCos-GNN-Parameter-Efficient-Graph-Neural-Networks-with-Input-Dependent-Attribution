# Adds embedding() and prediction() to the trained models for the explainers.

from __future__ import print_function
import torch
__version__ = '1.0-embedhook'

def _first(o):
    return o[0] if isinstance(o, (tuple, list)) else o

def batch_of(data):
    b = getattr(data, 'batch', None)
    if b is None:
        b = torch.zeros(data.x.shape[0], dtype=torch.long, device=data.x.device)
    return b

def _forward(model, data, forward=None):
    fwd = forward or (lambda x, ei, b: model(x, ei, b))
    return _first(fwd(data.x, data.edge_index, batch_of(data)))

# Where the final per-node representation is produced: (module, call k).
class EmbeddingSite(object):

    def __init__(self, model, data, forward=None):
        n = int(data.x.shape[0])
        (seen, counts, handles) = ([], {}, [])

        def mk(m):

            def h(_m, _i, out):
                counts[id(m)] = counts.get(id(m), 0) + 1
                o = _first(out)
                if torch.is_tensor(o) and o.dim() == 2 and (o.shape[0] == n) and (o.shape[1] > 0):
                    seen.append((m, counts[id(m)], int(o.shape[1])))
            return h
        for m in model.modules():
            if m is not model:
                handles.append(m.register_forward_hook(mk(m)))
        try:
            with torch.no_grad():
                _forward(model, data, forward)
        finally:
            for h in handles:
                h.remove()
        if not seen:
            raise RuntimeError('no submodule produced a [num_nodes, d] tensor; this model has no hookable node embedding')
        (self.module, self.call, self.dim) = seen[-1]
        self.kind = type(self.module).__name__
        self.candidates = len(seen)
        self.model = model
        self.forward = forward

    def __repr__(self):
        return 'EmbeddingSite(%s, call %d, dim %d, of %d candidates)' % (self.kind, self.call, self.dim, self.candidates)

    # Run one forward.
    def _hooked(self, data, replace=None, grad=True, run=None):
        box = {'k': 0, 'z': None}

        def h(_m, _i, out):
            box['k'] += 1
            if box['k'] != self.call:
                return None
            if replace is not None:
                box['z'] = replace
                if isinstance(out, tuple):
                    return (replace,) + tuple(out[1:])
                if isinstance(out, list):
                    return [replace] + list(out[1:])
                return replace
            box['z'] = _first(out)
            return None
        hd = self.module.register_forward_hook(h)
        try:
            if grad:
                o = run() if run is not None else _forward(self.model, data, self.forward)
            else:
                with torch.no_grad():
                    o = run() if run is not None else _forward(self.model, data, self.forward)
        finally:
            hd.remove()
        return (_first(o), box['z'])

    # Per-node embedding.
    def embedding(self, data, grad=False, run=None):
        (_o, z) = self._hooked(data, replace=None, grad=grad, run=run)
        if z is None:
            raise RuntimeError('the embedding site was not reached')
        return z

    # Logits with the node embedding replaced by z.
    def prediction(self, data, z, grad=True):
        (o, _) = self._hooked(data, replace=z, grad=grad)
        return o

    # prediction(embedding(x'), run on x) must equal model(x').
    def check_replay(self, data, scale=0.3, seed=0, tol=0.0001):
        g = torch.Generator(device='cpu').manual_seed(int(seed))
        noise = torch.randn(data.x.shape, generator=g).to(data.x.device, data.x.dtype)
        x2 = data.x + scale * noise * (data.x.abs().mean() + 0.001)

        class _D(object):
            pass
        d2 = _D()
        (d2.x, d2.edge_index, d2.batch) = (x2, data.edge_index, batch_of(data))
        with torch.no_grad():
            ref = _forward(self.model, d2, self.forward)
            z2 = self.embedding(d2, grad=False)
            got = self.prediction(data, z2, grad=False)
        err = float((ref - got).abs().max())
        return (err, err <= tol * max(1.0, float(ref.abs().max())))
