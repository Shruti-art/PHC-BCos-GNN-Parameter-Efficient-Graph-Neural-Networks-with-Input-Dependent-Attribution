# Edge explainers on an edge-weight function (Saliency, Integrated Gradients, GNNExplainer, random ranking).

from __future__ import print_function
import math
import numpy as np
import torch
NAMES = ('ours', 'saliency', 'ig', 'gnnexp')

def _grad(f, w):
    w = w.detach().clone().requires_grad_(True)
    out = f(w)
    (g,) = torch.autograd.grad(out, w)
    return g.detach()

# Edge scores of the exact split.
def ours(f, E, cand, dev, **k):
    w = torch.ones(E, device=dev)
    return (w * _grad(f, w))[cand].cpu().numpy()

# Saliency edge scores (gradient).
def saliency(f, E, cand, dev, **k):
    w = torch.ones(E, device=dev)
    return _grad(f, w).abs()[cand].cpu().numpy()

def ig(f, E, cand, dev, steps=20, **k):
    base = torch.ones(E, device=dev)
    base[cand] = 0.0
    tot = torch.zeros(E, device=dev)
    for i in range(steps):
        a = (i + 0.5) / steps
        w = base + a * (1.0 - base)
        tot += _grad(f, w)
    return (tot / steps * (1.0 - base))[cand].cpu().numpy()

# GNNExplainer edge mask.
def gnnexp(f_logp, E, cand, dev, seed=0, epochs=100, lr=0.01, size=0.005, ent=1.0, **k):
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    n = int(cand.numel())
    std = torch.nn.init.calculate_gain('relu') * math.sqrt(2.0 / (2 * max(n, 1)))
    m = (torch.randn(n, generator=gen) * std).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([m], lr=lr)
    eps = 1e-15
    for _ in range(epochs):
        opt.zero_grad()
        s = m.sigmoid()
        w = torch.ones(E, device=dev).index_put((cand,), s)
        loss = -f_logp(w)
        loss = loss + size * s.sum()
        h = -s * torch.log(s + eps) - (1 - s) * torch.log(1 - s + eps)
        loss = loss + ent * h.mean()
        loss.backward()
        opt.step()
    return m.detach().sigmoid().cpu().numpy()

def run(name, f_logit, f_logp, E, cand, dev, seed=0):
    if name == 'ours':
        return ours(f_logit, E, cand, dev)
    if name == 'saliency':
        return saliency(f_logit, E, cand, dev)
    if name == 'ig':
        return ig(f_logit, E, cand, dev)
    if name == 'gnnexp':
        return gnnexp(f_logp, E, cand, dev, seed=seed)
    raise ValueError(name)
