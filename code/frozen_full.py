# Exact split for all backbones: records B-cos gates, LayerNorm scales, ReLU masks, L2 norms and attention on the
# observed input and replays them fixed.

import torch
import torch.nn.functional as F

# Exact split: records the input-dependent values and replays them fixed.
class FreezeFull(object):

    def __init__(self, net, bcos_cls, mod=None, patch=None):
        (self.net, self.bc, self.mod, self.P, self.mode) = (net, bcos_cls, mod, patch, 'record')
        self.rec = {'b': [], 'l': [], 'n': [], 'r': [], 'a': [], 'c': []}

    def _t(self, k, val):
        if self.mode == 'record':
            self.rec[k].append(val)
            return val
        v = self.rec[k][self.i[k]]
        self.i[k] += 1
        return v

    def counts(self):
        return {k: len(v) for (k, v) in self.rec.items()}

    def __enter__(self):
        S = self
        S.i = {k: 0 for k in S.rec}
        (self.saved, self.msaved) = ([], [])
        for m in self.net.modules():
            if isinstance(m, self.bc):

                def bf(h, W, _m=m):
                    z = h @ W.t()
                    r = torch.where(z != 0, type(_m).forward(_m, h, W) / z, torch.zeros_like(z)).detach() if S.mode == 'record' else None
                    return z * S._t('b', r)
                self.saved.append((m, m.__dict__.get('forward')))
                m.forward = bf
            elif isinstance(m, torch.nn.LayerNorm):

                def lf(y, _m=m):
                    inv = torch.rsqrt(y.var(-1, unbiased=False, keepdim=True) + _m.eps).detach() if S.mode == 'record' else None
                    o = (y - y.mean(-1, keepdim=True)) * S._t('l', inv)
                    if _m.elementwise_affine:
                        o = o * _m.weight
                        if _m.bias is not None:
                            o = o + _m.bias
                    return o
                self.saved.append((m, m.__dict__.get('forward')))
                m.forward = lf
        (self.onorm, self.orelu) = (F.normalize, F.relu)

        def rf(y, inplace=False):
            m_ = (y > 0).to(y.dtype).detach() if S.mode == 'record' else None
            return y * S._t('r', m_)
        torch.nn.functional.relu = rf

        def nf(x, p=2.0, dim=1, eps=1e-12, out=None):
            d = x.norm(p=p, dim=dim, keepdim=True).clamp_min(eps).detach() if S.mode == 'record' else None
            return x / S._t('n', d)
        torch.nn.functional.normalize = nf
        md = self.mod.__dict__ if self.mod is not None else {}
        if 'softmax' in md:
            osm = md['softmax']

            def sm(src, *a, **k):
                v = osm(src, *a, **k).detach() if S.mode == 'record' else None
                return S._t('a', v)
            self.msaved.append(('softmax', osm))
            md['softmax'] = sm
        if 'bcos_attention_aggregate' in md and self.P is not None:
            (P, asl) = (self.P, md['add_self_loops'])

            def bcos_att_frozen(h, edge_index, B, dropout_layer=None):
                (ei, _) = asl(edge_index, num_nodes=h.size(0))
                (row, col) = ei
                if S.mode == 'record':
                    cos = F.cosine_similarity(h[row], h[col], dim=1, eps=1e-08)
                    score = torch.abs(cos).pow(B)
                    denom = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
                    denom.index_add_(0, row, score)
                    al = (score / (denom[row] + 1e-08)).detach()
                else:
                    al = None
                alpha = S._t('c', al)
                if dropout_layer is not None:
                    alpha = dropout_layer(alpha)
                wf = P._wfull(h.size(0), ei.size(1), h.device, alpha.dtype)
                out = torch.zeros_like(h)
                out.index_add_(0, row, (alpha * wf).unsqueeze(1) * h[col])
                return out
            self.msaved.append(('bcos_attention_aggregate', md['bcos_attention_aggregate']))
            md['bcos_attention_aggregate'] = bcos_att_frozen
        return self

    def __exit__(self, *a):
        for (m, prev) in self.saved:
            if prev is None:
                m.__dict__.pop('forward', None)
            else:
                m.forward = prev
        torch.nn.functional.normalize = self.onorm
        torch.nn.functional.relu = self.orelu
        for (name, prev) in reversed(self.msaved):
            self.mod.__dict__[name] = prev
        if self.mode == 'replay':
            used = self.i
            left = {k: len(v) - used[k] for (k, v) in self.rec.items() if len(v) != used[k]}
            if left and a[0] is None:
                raise RuntimeError('frozen replay used a different number of recorded values: %s' % left)
        return False
