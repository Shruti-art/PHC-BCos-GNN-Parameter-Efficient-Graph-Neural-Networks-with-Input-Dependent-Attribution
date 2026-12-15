# ogbg-molhiv: the four variants for GCN, GraphSAGE and GAT with atom encoder and mean + max pooling.

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.utils import softmax, degree
from ogb.graphproppred.mol_encoder import AtomEncoder

# Verbatim from graph-level gcn-graph.py / graphSAGE1.py.
class BCosTransform(nn.Module):

    def __init__(self, B=2.0):
        super().__init__()
        self.B = B
        self.eps = 1e-06

    # Forward pass.
    def forward(self, h, W):
        z = h @ W.t()
        hn = h.norm(dim=1, keepdim=True) + self.eps
        wn = W.norm(dim=1, keepdim=True).t() + self.eps
        cos = z / (hn * wn)
        cos = torch.clamp(cos, -1 + 1e-06, 1 - 1e-06)
        return hn * torch.sign(cos) * torch.abs(cos).pow(self.B)

# Verbatim from graph-level graphSAGE1.py.
class PHMLinear(nn.Module):

    def __init__(self, in_dim, out_dim, n, bias=True):
        super().__init__()
        assert in_dim % n == 0, 'in_dim=%d must be divisible by n=%d' % (in_dim, n)
        assert out_dim % n == 0, 'out_dim=%d must be divisible by n=%d' % (out_dim, n)
        self.n = n
        di = in_dim // n
        do = out_dim // n
        self.A = nn.Parameter(torch.randn(n, n, n) * 0.02)
        self.S = nn.Parameter(torch.randn(n, do, di) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

    # PHM weight W = sum_i A_i (kron) S_i.
    def compute_weight(self):
        W = 0
        for i in range(self.n):
            W = W + torch.kron(self.A[i], self.S[i])
        return W

    # Forward pass.
    def forward(self, x):
        W = self.compute_weight()
        out = x @ W.t()
        if self.bias is not None:
            out = out + self.bias
        return out

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(dim, n):
    return int(np.ceil(dim / n) * n)

# Symmetric degree normalisation, as in ogbg-gcn.py.
def gcn_aggregate(h, edge_index):
    (src, dst) = edge_index
    deg = degree(dst, h.size(0), dtype=h.dtype)
    deg_inv_sqrt = (deg + 1e-06).pow(-0.5)
    norm = deg_inv_sqrt[src] * deg_inv_sqrt[dst]
    out = torch.zeros_like(h)
    out.index_add_(0, dst, norm.unsqueeze(1) * h[src])
    return out

# Mean over neighbours - the aggregation graphSAGE1.py uses.
def sage_aggregate(h, edge_index):
    (src, dst) = edge_index
    out = torch.zeros_like(h)
    out.index_add_(0, dst, h[src])
    counts = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
    counts.index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
    return out / counts.clamp_min(1.0).unsqueeze(1)

# Cosine attention then softmax over incoming edges, as in ogbg-gat.py.
def gat_aggregate(h, edge_index):
    (src, dst) = edge_index
    hn = h.norm(dim=1, keepdim=True) + 1e-06
    cos_ij = (h[src] * h[dst]).sum(dim=1, keepdim=True) / (hn[src] * hn[dst])
    cos_ij = torch.clamp(cos_ij, -1, 1)
    alpha = softmax(cos_ij, dst)
    out = torch.zeros_like(h)
    out.index_add_(0, dst, alpha * h[src])
    return (out, alpha)

# A single message-passing layer for any backbone and any variant.
class Layer(nn.Module):

    def __init__(self, backbone, in_dim, out_dim, n, B, use_bcos, dropout, affine_norm=True):
        super().__init__()
        self.backbone = backbone
        self.use_bcos = use_bcos
        self.n = n
        self.dropout = dropout
        bias = not use_bcos
        self.msg = PHMLinear(in_dim, out_dim, n, bias=bias)
        if backbone == 'GraphSAGE':
            self.self_msg = PHMLinear(in_dim, out_dim, n, bias=bias)
        else:
            self.self_msg = None
        self.skip = nn.Identity() if in_dim == out_dim else PHMLinear(in_dim, out_dim, n, bias=False)
        self.bcos = BCosTransform(B) if use_bcos else None
        self.norm = nn.LayerNorm(out_dim, elementwise_affine=affine_norm)

    def transform(self, h, module):
        if self.use_bcos:
            return self.bcos(h, module.compute_weight())
        return module(h)

    # Forward pass.
    def forward(self, x, edge_index, want_cos=False):
        alpha = None
        if self.backbone == 'GraphSAGE':
            neigh = sage_aggregate(x, edge_index)
            h = self.transform(x, self.self_msg) + self.transform(neigh, self.msg)
        elif self.backbone == 'GCN':
            u = self.transform(x, self.msg)
            h = gcn_aggregate(u, edge_index)
        else:
            u = self.transform(x, self.msg)
            (h, alpha) = gat_aggregate(u, edge_index)
        if not self.use_bcos:
            h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.norm(self.skip(x) + h)
        if not want_cos:
            return (out, alpha)
        with torch.no_grad():
            W = self.msg.compute_weight()
            z = h @ W.t() if h.size(1) == W.size(1) else None
        return (out, alpha)

# Three message-passing layers, AtomEncoder in front, mean+max pooling.
class OGBGModel(nn.Module):

    def __init__(self, backbone, hidden, out_dim, n, B, use_bcos, dropout, layers=3, affine_norm=True):
        super().__init__()
        self.backbone = backbone
        self.n = n
        self.B = B
        self.use_bcos = use_bcos
        hid = make_divisible(hidden, n)
        out = make_divisible(out_dim, n)
        (self.hid, self.out) = (hid, out)
        self.atom_encoder = AtomEncoder(hid)
        dims = [hid] * (layers - 1) + [out]
        self.convs = nn.ModuleList()
        prev = hid
        for d in dims:
            self.convs.append(Layer(backbone, prev, d, n, B, use_bcos, dropout, affine_norm))
            prev = d
        self.classifier = nn.Linear(out, 1)

    def parameter_counts(self):
        total = sum((p.numel() for p in self.parameters() if p.requires_grad))
        encoder = sum((p.numel() for p in self.atom_encoder.parameters() if p.requires_grad))
        return dict(params_total=total, params_encoder=encoder, params_model=total - encoder)

    # Atom features -> the first continuous representation.
    def embed(self, x):
        return self.atom_encoder(x)

    # Forward pass from embedding.
    def forward_from_embedding(self, h, edge_index, batch):
        alpha = None
        for conv in self.convs:
            (h, alpha) = conv(h, edge_index)
        g = global_mean_pool(h, batch) + global_max_pool(h, batch)
        return (self.classifier(g).view(-1), h, alpha)

    # Forward pass.
    def forward(self, x, edge_index, batch):
        h = self.embed(x)
        (out, _, _) = self.forward_from_embedding(h, edge_index, batch)
        return out
VARIANTS = ['Baseline', 'BCOS', 'PHC', 'PHC-BCOS']

def model_name(variant, backbone):
    return '%s-%s' % (variant, backbone)

# n is ignored for Baseline and BCOS - both are dense (n = 1).
def build_model(variant, backbone, hidden, out_dim, n, B, dropout, layers=3, affine_norm=True):
    if variant == 'Baseline':
        return OGBGModel(backbone, hidden, out_dim, 1, 1.0, False, dropout, layers, affine_norm)
    if variant == 'BCOS':
        return OGBGModel(backbone, hidden, out_dim, 1, B, True, dropout, layers, affine_norm)
    if variant == 'PHC':
        return OGBGModel(backbone, hidden, out_dim, n, 1.0, False, dropout, layers, affine_norm)
    if variant == 'PHC-BCOS':
        return OGBGModel(backbone, hidden, out_dim, n, B, True, dropout, layers, affine_norm)
    raise ValueError('unknown variant %s' % variant)

# Number of trainable parameters.
def count_params(model):
    return sum((p.numel() for p in model.parameters() if p.requires_grad))
