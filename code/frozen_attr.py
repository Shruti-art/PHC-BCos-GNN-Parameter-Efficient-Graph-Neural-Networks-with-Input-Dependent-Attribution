# Exact split for graph classification: B-cos gates, LayerNorm scales and the max-pooling choice held fixed.

import numpy as np
import torch

class FrozenI(object):

    def __init__(self, net, bcos_cls, mpmod=None):
        (self.net, self.bc, self.MP) = (net, bcos_cls, mpmod)
        (self.mode, self.rb, self.rl, self.rm) = ('record', [], [], [])

    def __enter__(self):
        S = self
        S.kb = S.kl = S.km = 0
        self.saved = []

        def bcos_fwd(m):
            orig = type(m).forward

            def f(h, W):
                z = h @ W.t()
                if S.mode == 'record':
                    out = orig(m, h, W)
                    S.rb.append(torch.where(z != 0, out / z, torch.zeros_like(z)).detach())
                    return out
                r = S.rb[S.kb]
                S.kb += 1
                return z * r
            return f

        def ln_fwd(m):
            orig = type(m).forward

            def f(y):
                if S.mode == 'record':
                    S.rl.append(torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + m.eps).detach())
                    return orig(m, y)
                inv = S.rl[S.kl]
                S.kl += 1
                o = (y - y.mean(-1, keepdim=True)) * inv
                if m.elementwise_affine:
                    o = o * m.weight
                    if m.bias is not None:
                        o = o + m.bias
                return o
            return f
        for m in self.net.modules():
            mk = bcos_fwd if isinstance(m, self.bc) else ln_fwd if isinstance(m, torch.nn.LayerNorm) else None
            if mk is not None:
                self.saved.append((m, m.__dict__.get('forward', None)))
                m.forward = mk(m)
        if self.MP is not None:
            self.om = self.MP.global_max_pool
            om = self.om

            def mp(h, batch):
                if S.mode == 'record':
                    S.rm.append(h.argmax(0).detach())
                    return om(h, batch)
                idx = S.rm[S.km]
                S.km += 1
                return h[idx, torch.arange(h.size(1))].unsqueeze(0)
            self.MP.global_max_pool = mp
        return self

    def __exit__(self, *a):
        for (m, prev) in self.saved:
            if prev is None:
                m.__dict__.pop('forward', None)
            else:
                m.forward = prev
        if self.MP is not None:
            self.MP.global_max_pool = self.om
        return False

# Edge scores of 'ours (frozen)' for graph g and class cl.
def frozen_edge_scores(net, weighter, fc, g, cl, bcos_cls, mpmod=None):
    E = int(g.edge_index.size(1))
    F = FrozenI(net, bcos_cls, mpmod)
    with F, torch.no_grad():
        weighter(net, g)(torch.ones(E))
    F.mode = 'replay'
    w = torch.ones(E, requires_grad=True)
    with F:
        f = fc(weighter(net, g)(w), cl)
    (gw,) = torch.autograd.grad(f, w)
    return (gw * 1.0).detach().numpy().astype(np.float64)
