# Exact split for the small-dataset fidelity runs (node, link, graph): wraps frozen_full for every variant.

import atexit
import os
import numpy as np
import torch
import torch.nn.functional as F
import edge_explainers as EX
import frozen_full as FZ
S = dict(net=None, mod=None, bc=None, key=None, rows={}, path=None)

class _Holder(object):
    pass

def _modobj(mod):
    if mod is None or (hasattr(mod, '__dict__') and (not isinstance(mod, dict))):
        return mod
    h = _Holder()
    h.__dict__ = mod
    return h

def set(net, mod, key, bcos_cls=None):
    (S['net'], S['mod'], S['key']) = (net, _modobj(mod), tuple(key))
    md = S['mod'].__dict__ if S['mod'] is not None else {}
    S['bc'] = bcos_cls or md.get('BCosTransform')
    if S['bc'] is None:
        S['bc'] = type('NoBCos', (torch.nn.Module,), {})
    S['rows'].setdefault(S['key'], dict(n=0, compl32=[], compl=[], n64=0, edge_vs_gt=[]))

# FreezeFull + F.cosine_similarity (+ phc_eval.weighting.softmax if present) held fixed.
class Freeze36(FZ.FreezeFull):

    def __init__(self):
        super(Freeze36, self).__init__(S['net'], S['bc'], S['mod'], None)
        self.rec['s'] = []

    def __enter__(self):
        super(Freeze36, self).__enter__()
        self.i['s'] = 0
        me = self
        self.ocos = F.cosine_similarity

        def cs(x1, x2, dim=1, eps=1e-08):
            v = me.ocos(x1, x2, dim=dim, eps=eps).detach() if me.mode == 'record' else None
            return me._t('s', v)
        torch.nn.functional.cosine_similarity = cs
        return self

    def __exit__(self, *a):
        torch.nn.functional.cosine_similarity = self.ocos
        return super(Freeze36, self).__exit__(*a)

# d f / d x with every dynamic scaling recorded at x and held fixed.
def frozen_grad(f, x):
    Fz = Freeze36()
    with Fz, torch.no_grad():
        f(x.detach())
    Fz.mode = 'replay'
    xr = x.detach().clone().requires_grad_(True)
    with Fz:
        out = f(xr)
    (g,) = torch.autograd.grad(out, xr)
    return (g, Fz)

def run(en, f_logit, f_logp, E, cand, dev, seed=0):
    if en != 'ours':
        return EX.run(en, f_logit, f_logp, E, cand, dev, seed=seed)
    w1 = torch.ones(E, device=dev)
    (g, _) = frozen_grad(f_logit, w1)
    return g[cand].detach().cpu().numpy()

def grad_x(f, x):
    (g, _) = frozen_grad(f, x)
    return g

def _compl(f, x, quadratic):
    (g, Fz) = frozen_grad(f, x)
    with Fz, torch.no_grad():
        f0 = float(f(torch.zeros_like(x)))
    with torch.no_grad():
        f1 = float(f(x.detach()))
    Sx = float((g * x.detach()).sum())
    if quadratic:
        x0 = torch.zeros_like(x).requires_grad_(True)
        with Fz:
            (g0,) = torch.autograd.grad(f(x0), x0)
        r = f0 + 0.5 * (Sx + float((g0 * x.detach()).sum())) - f1
    else:
        r = Sx + f0 - f1
    return abs(r) / max(abs(f1), 1e-12)

# Completeness of the frozen read-out on the first 3 items of the current key (float32, float64 re-check).
def check(f, x, quadratic=False):
    R = S['rows'][S['key']]
    if R['n'] >= 3:
        return
    R['n'] += 1
    c32 = _compl(f, x, quadratic)
    R['compl32'].append(c32)
    if c32 < 1e-05:
        R['compl'].append(c32)
        return
    net = S['net']
    try:
        net.double()
        R['compl'].append(_compl(lambda xx: f(xx), x.double(), quadratic))
        R['n64'] += 1
    except Exception as ex:
        R['compl'].append(c32)
        R.setdefault('f64_error', str(ex)[:120])
    finally:
        net.float()

# Checks edges.
def check_edges(mine, ref):
    R = S['rows'][S['key']]
    if len(R['edge_vs_gt']) < 3:
        R['edge_vs_gt'].append(float(np.abs(np.asarray(mine, np.float64) - np.asarray(ref, np.float64)).max()))

def write(path):
    import pandas as pd
    rows = []
    for (k, R) in S['rows'].items():
        rows.append(dict(key='|'.join(map(str, k)), items_checked=R['n'], compl_frozen_max=max(R['compl']) if R['compl'] else float('nan'), compl_frozen_f32_max=max(R['compl32']) if R['compl32'] else float('nan'), compl_f64_rechecks=R['n64'], f64_error=R.get('f64_error', ''), edge_vs_tabgt_max=max(R['edge_vs_gt']) if R['edge_vs_gt'] else float('nan'), compl_ok=bool(R['compl'] and max(R['compl']) < 1e-05)))
    if rows:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)

def autowrite(path):
    S['path'] = path
    atexit.register(lambda : write(path))
