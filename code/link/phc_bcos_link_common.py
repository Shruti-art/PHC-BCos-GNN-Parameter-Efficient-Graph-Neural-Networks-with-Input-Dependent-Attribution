#!/usr/bin/env python3
# Link prediction (PubMed, Roman-empire, Amazon-ratings): shared GCN link models (four variants), data split, training
# loop and evaluation.

import copy
import math
import random
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.datasets import Planetoid, HeterophilousGraphDataset
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import add_self_loops, negative_sampling, softmax
try:
    from ogb.linkproppred import PygLinkPropPredDataset, Evaluator
except Exception:
    PygLinkPropPredDataset = None
    Evaluator = None
BCOS_EPS = 1e-08
MIN_BCOS_B = 1.0
MAX_TRAIN_POS_EDGES = 100000
MAX_EVAL_POS_EDGES = 20000
MAX_FIDELITY_POS_EDGES = 5000
MAX_OGBL_MESSAGE_EDGES = 10000
BCOS_CHUNK_SIZE = 4096
ATTN_CHUNK_SIZE = 200000

class SimpleLinkData:
    pass

# Sets the random seeds (python, numpy, torch).
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x: int, n: int) -> int:
    return int(math.ceil(x / n) * n)

# Number of trainable parameters.
def count_params(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def is_bad_params(model: nn.Module) -> bool:
    return any((p.requires_grad and (not torch.isfinite(p).all()) for p in model.parameters()))

# Frees cuda.
def cleanup_cuda(device: Optional[torch.device]=None) -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        try:
            if device is not None and device.type == 'cuda':
                torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

# Loads a dataset and its split.
def load_dataset(name: str):
    if name == 'PubMed':
        return Planetoid(root='data', name='PubMed')
    if name == 'Roman-empire':
        return HeterophilousGraphDataset(root='data', name='Roman-empire')
    if name == 'ogbl-collab':
        if PygLinkPropPredDataset is None:
            raise ImportError('Install OGB first: pip install ogb')
        return PygLinkPropPredDataset(name='ogbl-collab', root='data')
    raise ValueError(f'Unknown dataset: {name}')

# Returns num features.
def get_num_features(dataset) -> int:
    data = dataset[0]
    if data.x is None:
        raise ValueError('data.x is None; this script expects node features.')
    return int(data.x.size(-1))

# Edge pairs to index.
def edge_pairs_to_index(edge_pairs: torch.Tensor) -> torch.Tensor:
    if edge_pairs.dim() == 3:
        edge_pairs = edge_pairs.reshape(-1, 2)
    return edge_pairs.t().contiguous()

# Samples rows.
def sample_rows(x: torch.Tensor, max_rows: int, seed: int) -> torch.Tensor:
    if x.size(0) <= max_rows:
        return x
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    idx = torch.randperm(x.size(0), generator=g, device=x.device)[:max_rows]
    return x[idx]

# Makes classic split.
def make_classic_split(data, seed: int, device: torch.device):
    set_seed(seed)
    transform = RandomLinkSplit(num_val=0.05, num_test=0.1, is_undirected=True, add_negative_train_samples=True, neg_sampling_ratio=1.0)
    (train_data, val_data, test_data) = transform(data)
    val_data.edge_index = train_data.edge_index
    test_data.edge_index = train_data.edge_index
    return (train_data.to(device), val_data.to(device), test_data.to(device))

# Memory-safe ogbl-collab split construction.
def make_ogbl_splits(dataset, seed: int, device: torch.device, backbone: Optional[str]=None):
    set_seed(seed)
    data = dataset[0]
    split = dataset.get_edge_split()
    x_cpu = data.x.float()
    train_pos_cpu = split['train']['edge']
    valid_pos_cpu = split['valid']['edge']
    test_pos_cpu = split['test']['edge']
    valid_neg_cpu = split['valid']['edge_neg']
    test_neg_cpu = split['test']['edge_neg']
    if backbone == 'GAT' and train_pos_cpu.size(0) > MAX_OGBL_MESSAGE_EDGES:
        g = torch.Generator(device='cpu')
        g.manual_seed(seed)
        idx = torch.randperm(train_pos_cpu.size(0), generator=g)[:MAX_OGBL_MESSAGE_EDGES]
        mp_pos_cpu = train_pos_cpu[idx]
    else:
        mp_pos_cpu = train_pos_cpu
    train_edge_index_cpu = mp_pos_cpu.t().contiguous()
    print(f'[INFO] ogbl-collab split | backbone={backbone} | message_edges={train_edge_index_cpu.size(1)} / train_pos={train_pos_cpu.size(0)} | eval_edges_on_cpu=True', flush=True)
    x_gpu = x_cpu.to(device)
    edge_index_gpu = train_edge_index_cpu.to(device)
    train = SimpleLinkData()
    train.x = x_gpu
    train.edge_index = edge_index_gpu
    train.train_pos_edge = train_pos_cpu
    train.num_nodes = int(data.num_nodes)

    def make_eval(pos_cpu, neg_cpu):
        d = SimpleLinkData()
        d.x = x_gpu
        d.edge_index = edge_index_gpu
        d.pos_edge = pos_cpu
        d.neg_edge = neg_cpu
        d.edge_label_index = None
        d.edge_label = None
        d.num_nodes = int(data.num_nodes)
        return d
    return (train, make_eval(valid_pos_cpu, valid_neg_cpu), make_eval(test_pos_cpu, test_neg_cpu))

class DenseLinear(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, bias: bool=True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    # Forward pass.
    def forward(self, x):
        return self.lin(x)

    # PHM weight W = sum_i A_i (kron) S_i.
    def compute_weight(self):
        return self.lin.weight

# PHM linear layer: W = sum_i C_i kron F_i with n mixing and n component matrices.
class PHMLinear(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, n: int, bias: bool=True):
        super().__init__()
        assert in_dim % n == 0 and out_dim % n == 0
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n = n
        self.d_in = in_dim // n
        self.d_out = out_dim // n
        self.A = nn.Parameter(torch.randn(n, n, n) * 0.02)
        self.S = nn.Parameter(torch.randn(n, self.d_out, self.d_in) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter('bias', None)

    # PHM weight W = sum_i A_i (kron) S_i.
    def compute_weight(self):
        W = 0
        for i in range(self.n):
            W = W + torch.kron(self.A[i], self.S[i])
        return W

    # Forward pass.
    def forward(self, x):
        out = x @ self.compute_weight().t()
        if self.bias is not None:
            out = out + self.bias
        return out

# Corrected BCos transform: B=1 gives ordinary linear response.
class BCosTransform(nn.Module):

    def __init__(self, B: float=2.0, eps: float=BCOS_EPS, chunk_size: int=BCOS_CHUNK_SIZE):
        super().__init__()
        self.B = float(B)
        self.eps = float(eps)
        self.chunk_size = int(chunk_size)
        if self.B < MIN_BCOS_B:
            raise ValueError(f'BCos B must be >= {MIN_BCOS_B}. Got B={self.B}.')

    # Forward pass chunk.
    def _forward_chunk(self, h, W):
        z = h @ W.t()
        h_norm = h.norm(dim=1, keepdim=True).clamp_min(self.eps)
        w_norm = W.norm(dim=1, keepdim=True).t().clamp_min(self.eps)
        cos = z / (h_norm * w_norm)
        cos = torch.nan_to_num(cos, nan=0.0, posinf=1.0, neginf=-1.0)
        cos = cos.clamp(-1.0 + self.eps, 1.0 - self.eps)
        out = z * cos.abs().clamp_min(self.eps).pow(self.B - 1.0)
        return torch.nan_to_num(out, nan=0.0, posinf=10000.0, neginf=-10000.0)

    # Forward pass.
    def forward(self, h, W):
        h = torch.nan_to_num(h, nan=0.0, posinf=10000.0, neginf=-10000.0)
        W = torch.nan_to_num(W, nan=0.0, posinf=10000.0, neginf=-10000.0)

        def run_chunk(hh, ww):
            return self._forward_chunk(hh, ww)
        outs = []
        for start in range(0, h.size(0), self.chunk_size):
            end = min(start + self.chunk_size, h.size(0))
            h_chunk = h[start:end]
            if self.training and (h_chunk.requires_grad or W.requires_grad):
                outs.append(checkpoint(run_chunk, h_chunk, W, use_reentrant=False))
            else:
                outs.append(run_chunk(h_chunk, W))
        return torch.cat(outs, dim=0)

# Scalar learnable gated skip connection.
class ResidualGate(nn.Module):

    def __init__(self, init_alpha: float=0.7):
        super().__init__()
        init_alpha = float(init_alpha)
        init_alpha = min(max(init_alpha, 0.0001), 1.0 - 0.0001)
        logit = math.log(init_alpha / (1.0 - init_alpha))
        self.logit_alpha = nn.Parameter(torch.tensor(logit, dtype=torch.float32))

    # Forward pass.
    def forward(self, transformed, residual):
        alpha = torch.sigmoid(self.logit_alpha)
        return alpha * transformed + (1.0 - alpha) * residual

    def alpha_value(self):
        return float(torch.sigmoid(self.logit_alpha).detach().cpu())

# Lightweight learnable decoder for PHC-BCos link prediction.
class DiagonalLinkDecoder(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(1))

    # Forward pass.
    def forward(self, edge_feat):
        return (edge_feat * self.weight).sum(dim=1) + self.bias

    def effective_weight(self):
        return self.weight

def gcn_aggregate(x, edge_index):
    (edge_index, _) = add_self_loops(edge_index, num_nodes=x.size(0))
    (row, col) = edge_index
    deg = torch.bincount(col, minlength=x.size(0)).float()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    agg = torch.zeros_like(x)
    agg.index_add_(0, col, x[row] * norm.unsqueeze(1))
    return agg

def sage_mean_agg(x, edge_index):
    (edge_index, _) = add_self_loops(edge_index, num_nodes=x.size(0))
    (row, col) = edge_index
    deg = torch.bincount(col, minlength=x.size(0)).float().clamp(min=1)
    agg = torch.zeros_like(x)
    agg.index_add_(0, col, x[row])
    return agg / deg.unsqueeze(1)

# Cosine attention for the B-cos GAT layers.
class CosineAttention(nn.Module):

    def __init__(self, tau: float=1.5, drop: float=0.0, chunk_size: int=ATTN_CHUNK_SIZE):
        super().__init__()
        self.tau = float(tau)
        self.drop = nn.Dropout(drop)
        self.eps = 1e-06
        self.chunk_size = int(chunk_size)
        self.last_alpha = None
        self.last_score = None

    # Forward pass.
    def forward(self, h, edge_index):
        h = torch.nan_to_num(h, nan=0.0, posinf=10000.0, neginf=-10000.0)
        (edge_index, _) = add_self_loops(edge_index, num_nodes=h.size(0))
        (src, dst) = edge_index
        hn = h.norm(dim=1, keepdim=True).clamp_min(self.eps).squeeze(1)
        score_chunks = []
        for start in range(0, src.numel(), self.chunk_size):
            end = min(start + self.chunk_size, src.numel())
            s = src[start:end]
            d = dst[start:end]
            sc = (h[s] * h[d]).sum(dim=1)
            sc = sc / (hn[s] * hn[d])
            sc = self.tau * sc.clamp(-1 + 1e-06, 1 - 1e-06)
            score_chunks.append(sc)
        score = torch.cat(score_chunks, dim=0)
        alpha = softmax(score, dst, num_nodes=h.size(0))
        alpha = self.drop(torch.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0))
        out = torch.zeros_like(h)
        for start in range(0, src.numel(), self.chunk_size):
            end = min(start + self.chunk_size, src.numel())
            s = src[start:end]
            d = dst[start:end]
            msg = alpha[start:end].unsqueeze(1) * h[s]
            out.index_add_(0, d, msg)
        self.last_alpha = None
        self.last_score = None
        return torch.nan_to_num(out, nan=0.0, posinf=10000.0, neginf=-10000.0)

# Dense GCN layer.
class DenseGCNLayer(nn.Module):

    def __init__(self, dim, drop, n=None):
        super().__init__()
        self.lin = DenseLinear(dim, dim, True) if n is None else PHMLinear(dim, dim, n, True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, edge_index):
        return self.drop(F.relu(self.lin(self.norm(gcn_aggregate(x, edge_index)))))

# B-cos GCN layer.
class BCosGCNLayer(nn.Module):

    def __init__(self, dim, B, drop, n=None, use_gate=False, gate_alpha=0.9):
        super().__init__()
        self.lin = DenseLinear(dim, dim, False) if n is None else PHMLinear(dim, dim, n, False)
        self.bcos = BCosTransform(B)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.use_gate = bool(use_gate)
        self.gate = ResidualGate(init_alpha=gate_alpha) if self.use_gate else None

    # Forward pass.
    def forward(self, x, edge_index):
        residual = x
        h = self.norm(x)
        agg = gcn_aggregate(h, edge_index)
        out = self.bcos(agg, self.lin.compute_weight())
        out = self.drop(out)
        if self.use_gate:
            out = self.gate(out, residual)
        return torch.nan_to_num(out, nan=0.0, posinf=10000.0, neginf=-10000.0)

# Dense GraphSAGE layer.
class DenseSAGELayer(nn.Module):

    def __init__(self, dim, drop, n=None):
        super().__init__()
        L = DenseLinear if n is None else lambda i, o, bias=True: PHMLinear(i, o, n, bias)
        self.self_lin = L(dim, dim, True)
        self.neigh_lin = L(dim, dim, True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, edge_index):
        h = self.norm(x)
        agg = sage_mean_agg(h, edge_index)
        return self.drop(F.relu(self.self_lin(h) + self.neigh_lin(agg)))

# B-cos GraphSAGE layer.
class BCosSAGELayer(nn.Module):

    def __init__(self, dim, B, drop, n=None, use_gate=False, gate_alpha=0.9):
        super().__init__()
        L = DenseLinear if n is None else lambda i, o, bias=False: PHMLinear(i, o, n, bias)
        self.self_lin = L(dim, dim, False)
        self.neigh_lin = L(dim, dim, False)
        self.bcos = BCosTransform(B)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.use_gate = bool(use_gate)
        self.gate = ResidualGate(init_alpha=gate_alpha) if self.use_gate else None

    # Forward pass.
    def forward(self, x, edge_index):
        residual = x
        h = self.norm(x)
        agg = sage_mean_agg(h, edge_index)
        out = self.bcos(h, self.self_lin.compute_weight()) + self.bcos(agg, self.neigh_lin.compute_weight())
        out = self.drop(out)
        if self.use_gate:
            out = self.gate(out, residual)
        return torch.nan_to_num(out, nan=0.0, posinf=10000.0, neginf=-10000.0)

# Dense GAT layer.
class DenseGATLayer(nn.Module):

    def __init__(self, in_dim, out_dim, tau, drop, n=None):
        super().__init__()
        self.lin = DenseLinear(in_dim, out_dim, True) if n is None else PHMLinear(in_dim, out_dim, n, True)
        self.attn = CosineAttention(tau, drop)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, edge_index):
        return self.drop(self.attn(F.relu(self.lin(x)), edge_index))

# B-cos GAT layer.
class BCosGATLayer(nn.Module):

    def __init__(self, in_dim, out_dim, tau, B, drop, n=None, use_gate=False, gate_alpha=0.9):
        super().__init__()
        self.lin = DenseLinear(in_dim, out_dim, False) if n is None else PHMLinear(in_dim, out_dim, n, False)
        self.bcos = BCosTransform(B)
        self.attn = CosineAttention(tau, drop)
        self.drop = nn.Dropout(drop)
        self.use_gate = bool(use_gate)
        if in_dim == out_dim:
            self.res_proj = nn.Identity()
        else:
            self.res_proj = DenseLinear(in_dim, out_dim, False) if n is None else PHMLinear(in_dim, out_dim, n, False)
        self.gate = ResidualGate(init_alpha=gate_alpha) if self.use_gate else None

    # Forward pass.
    def forward(self, x, edge_index):
        residual = self.res_proj(x)
        h = self.bcos(x, self.lin.compute_weight())
        out = self.attn(h, edge_index)
        out = self.drop(out)
        if self.use_gate:
            out = self.gate(out, residual)
        return torch.nan_to_num(out, nan=0.0, posinf=10000.0, neginf=-10000.0)

# Link prediction model: encoder and linear decoder on z_u * z_v.
class LinkModel(nn.Module):

    def __init__(self, backbone, variant, in_dim, hid, out_dim, drop, n=None, B=None, tau=1.5):
        super().__init__()
        self.backbone = backbone
        self.variant = variant
        self.n = n
        self.B = B
        is_phc = variant in ['PHC', 'PHC-BCos']
        is_bcos = variant in ['BCos', 'PHC-BCos']
        self.in_raw = in_dim
        self.in_dim = make_divisible(in_dim, n) if is_phc else in_dim
        self.hid = make_divisible(hid, n) if is_phc else hid
        self.out_dim = make_divisible(out_dim, n) if is_phc else out_dim
        phm_n = n if is_phc else None
        if is_bcos:
            self.bcos = BCosTransform(B)
            self.input_proj = DenseLinear(self.in_dim, self.hid, False) if not is_phc else PHMLinear(self.in_dim, self.hid, n, False)
        else:
            self.input_proj = DenseLinear(self.in_dim, self.hid, True) if not is_phc else PHMLinear(self.in_dim, self.hid, n, True)
        use_light_gate = variant == 'PHC-BCos'
        gate_alpha = 0.9
        if backbone == 'GCN':
            self.conv1 = BCosGCNLayer(self.hid, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseGCNLayer(self.hid, drop, phm_n)
            self.conv2 = BCosGCNLayer(self.hid, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseGCNLayer(self.hid, drop, phm_n)
        elif backbone == 'GraphSAGE':
            self.conv1 = BCosSAGELayer(self.hid, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseSAGELayer(self.hid, drop, phm_n)
            self.conv2 = BCosSAGELayer(self.hid, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseSAGELayer(self.hid, drop, phm_n)
        elif backbone == 'GAT':
            self.conv1 = BCosGATLayer(self.hid, self.hid, tau, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseGATLayer(self.hid, self.hid, tau, drop, phm_n)
            self.conv2 = BCosGATLayer(self.hid, self.out_dim, tau, B, drop, phm_n, use_gate=use_light_gate, gate_alpha=gate_alpha) if is_bcos else DenseGATLayer(self.hid, self.out_dim, tau, drop, phm_n)
            self.skip2 = DenseLinear(self.hid, self.out_dim, not is_bcos) if not is_phc else PHMLinear(self.hid, self.out_dim, n, not is_bcos)
        else:
            raise ValueError(backbone)
        if variant == 'PHC-BCos':
            decoder_dim = self.out_dim if backbone == 'GAT' else self.hid
            self.decoder = DiagonalLinkDecoder(decoder_dim)
        elif backbone == 'GAT':
            self.decoder = None
        elif variant == 'PHC':
            self.decoder = PHMLinear(self.hid, self.out_dim, n, True)
        elif variant == 'BCos':
            self.decoder = DenseLinear(self.hid, self.out_dim, False)
            self.decoder_bcos = BCosTransform(B)
        else:
            self.decoder = DenseLinear(self.hid, self.out_dim, True)

    @property
    def model_name(self):
        return self.backbone if self.variant == 'Base' else f'{self.variant}-{self.backbone}'

    # Pads x.
    def pad_x(self, x):
        x = x.float()
        if x.size(1) == self.in_dim:
            return x
        return F.pad(x, (0, self.in_dim - x.size(1)), value=0.0)

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        x = self.pad_x(x)
        if self.variant in ['BCos', 'PHC-BCos']:
            h = self.bcos(x, self.input_proj.compute_weight())
        else:
            h = F.relu(self.input_proj(x))
        if self.backbone == 'GAT':
            h0 = F.normalize(torch.nan_to_num(h, nan=0.0, posinf=10000.0, neginf=-10000.0), dim=1)
            if self.variant == 'PHC-BCos':
                h1 = self.conv1(h0, edge_index)
                h2 = self.conv2(h1, edge_index)
            elif self.variant == 'BCos':
                h1 = self.conv1(h0, edge_index)
                h2 = self.conv2(h1, edge_index)
            else:
                h1 = self.conv1(h0, edge_index) + h0
                h2 = self.conv2(h1, edge_index) + self.skip2(h1)
            return F.normalize(torch.nan_to_num(h2, nan=0.0, posinf=10000.0, neginf=-10000.0), dim=1)
        if self.variant == 'PHC':
            h1 = self.conv1(h, edge_index) + h
            h2 = self.conv2(h1, edge_index) + h1
            h = h2
        else:
            h = self.conv1(h, edge_index)
            h = self.conv2(h, edge_index)
        return F.normalize(torch.nan_to_num(h, nan=0.0, posinf=10000.0, neginf=-10000.0), dim=1)

    # Decodes from edge feat.
    def decode_from_edge_feat(self, edge_feat):
        edge_feat = torch.nan_to_num(edge_feat, nan=0.0, posinf=10000.0, neginf=-10000.0)
        if self.variant == 'PHC-BCos':
            logits = self.decoder(edge_feat)
        elif self.backbone == 'GAT':
            logits = edge_feat.sum(dim=1)
        elif self.variant == 'BCos':
            logits = self.decoder_bcos(edge_feat, self.decoder.compute_weight()).sum(dim=1)
        else:
            logits = self.decoder(edge_feat).sum(dim=1)
        return torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)

    # Link score from the two endpoint embeddings.
    def decode(self, z, edge_label_index):
        (src, dst) = edge_label_index
        return self.decode_from_edge_feat(z[src] * z[dst])

    def decoder_effective_weight(self):
        if self.variant == 'PHC-BCos':
            return self.decoder.effective_weight()
        if self.backbone == 'GAT':
            return torch.ones(self.out_dim, device=next(self.parameters()).device)
        return self.decoder.compute_weight().sum(dim=0)

# Builds a model for the given variant, backbone and (n, B).
def build_model(backbone, model_name, in_dim, cfg, n=None, B=None):
    if model_name.startswith('PHC-BCos'):
        variant = 'PHC-BCos'
    elif model_name.startswith('PHC-'):
        variant = 'PHC'
    elif model_name.startswith('BCos-'):
        variant = 'BCos'
    else:
        variant = 'Base'
    return LinkModel(backbone, variant, in_dim, int(cfg['hid']), int(cfg['out']), float(cfg['drop']), n, B, float(cfg.get('tau', 1.5)))

def config_grid(backbone, NS, BS):
    grid = []
    for n in NS:
        for B in BS:
            grid.append({'model': f'PHC-BCos-{backbone}', 'n': n, 'B': B})
    return grid

# One training epoch.
def train_one_epoch(model, data, opt, dataset_name, seed):
    model.train()
    opt.zero_grad(set_to_none=True)
    z = model.encode(data.x, data.edge_index)
    if dataset_name == 'ogbl-collab':
        pos_edge = sample_rows(data.train_pos_edge, MAX_TRAIN_POS_EDGES, seed).to(z.device)
        pos_idx = pos_edge.t().contiguous()
        neg_idx = negative_sampling(data.edge_index, num_nodes=data.num_nodes, num_neg_samples=pos_idx.size(1), method='sparse')
        edge_label_index = torch.cat([pos_idx, neg_idx], dim=1)
        edge_label = torch.cat([torch.ones(pos_idx.size(1), device=z.device), torch.zeros(neg_idx.size(1), device=z.device)])
    else:
        edge_label_index = data.edge_label_index
        edge_label = data.edge_label.float()
    logits = model.decode(z, edge_label_index)
    loss = F.binary_cross_entropy_with_logits(logits, edge_label)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if is_bad_params(model):
        raise FloatingPointError('Non-finite model parameters.')
    return float(loss.item())

# Scores edges.
@torch.no_grad()
def score_edges(model, z, edges, batch_size=16384):
    orig_shape = edges.shape[:-1] if edges.dim() == 3 else (edges.size(0),)
    flat = edges.reshape(-1, 2) if edges.dim() == 3 else edges
    outs = []
    device = z.device
    for i in range(0, flat.size(0), batch_size):
        edge_batch = flat[i:i + batch_size].to(device)
        outs.append(model.decode(z, edge_batch.t().contiguous()).detach().cpu())
    return torch.cat(outs, dim=0).view(*orig_shape)

# Evaluates classic.
@torch.no_grad()
def evaluate_classic(model, data):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    prob = torch.sigmoid(logits).detach().cpu().numpy()
    y = data.edge_label.detach().cpu().numpy()
    return {'auc': roc_auc_score(y, prob), 'ap': average_precision_score(y, prob), 'hits20': np.nan, 'hits50': np.nan, 'hits100': np.nan, 'primary': roc_auc_score(y, prob)}

# Evaluates ogbl.
@torch.no_grad()
def evaluate_ogbl(model, data, evaluator, seed):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    pos = sample_rows(data.pos_edge, MAX_EVAL_POS_EDGES, seed)
    if data.neg_edge.dim() == 3 and data.neg_edge.size(0) == data.pos_edge.size(0):
        if data.pos_edge.size(0) > MAX_EVAL_POS_EDGES:
            g = torch.Generator(device='cpu')
            g.manual_seed(seed)
            idx = torch.randperm(data.pos_edge.size(0), generator=g)[:MAX_EVAL_POS_EDGES]
            pos = data.pos_edge[idx]
            neg = data.neg_edge[idx]
        else:
            neg = data.neg_edge
    else:
        neg = data.neg_edge if data.neg_edge.dim() == 3 else sample_rows(data.neg_edge, MAX_EVAL_POS_EDGES * 10, seed + 1)
    y_pos = torch.nan_to_num(score_edges(model, z, pos), nan=0.0, posinf=30.0, neginf=-30.0)
    y_neg = torch.nan_to_num(score_edges(model, z, neg), nan=0.0, posinf=30.0, neginf=-30.0)
    res = {}
    for K in [20, 50, 100]:
        evaluator.K = K
        y_pred_pos = y_pos.view(-1)
        y_pred_neg = y_neg if y_neg.dim() == 2 else y_neg.view(-1)
        try:
            res[f'hits{K}'] = float(evaluator.eval({'y_pred_pos': y_pred_pos, 'y_pred_neg': y_pred_neg})[f'hits@{K}'])
        except Exception:
            res[f'hits{K}'] = float(evaluator.eval({'y_pred_pos': y_pred_pos, 'y_pred_neg': y_neg.view(-1)})[f'hits@{K}'])
    pos_np = torch.sigmoid(y_pos.view(-1)).cpu().numpy()
    neg_np = torch.sigmoid(y_neg.view(-1)).cpu().numpy()
    if len(neg_np) > len(pos_np) * 10:
        rng = np.random.default_rng(seed)
        neg_np = neg_np[rng.choice(len(neg_np), size=len(pos_np) * 10, replace=False)]
    y = np.r_[np.ones(len(pos_np)), np.zeros(len(neg_np))]
    p = np.r_[pos_np, neg_np]
    res['auc'] = roc_auc_score(y, p)
    res['ap'] = average_precision_score(y, p)
    res['primary'] = res['hits50']
    del z, y_pos, y_neg
    return res

# Test metric of a model.
@torch.no_grad()
def evaluate(model, data, dataset_name, evaluator=None, seed=0):
    return evaluate_ogbl(model, data, evaluator, seed) if dataset_name == 'ogbl-collab' else evaluate_classic(model, data)

# Alignment between inputs and B-cos weight rows.
@torch.no_grad()
def geometric_alignment(model, data, dataset_name):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    if dataset_name == 'ogbl-collab':
        edge_idx = edge_pairs_to_index(data.pos_edge[:MAX_FIDELITY_POS_EDGES]).to(z.device)
    else:
        edge_idx = data.edge_label_index[:, :min(data.edge_label_index.size(1), MAX_FIDELITY_POS_EDGES)]
    (src, dst) = edge_idx
    edge_feat = z[src] * z[dst]
    w = model.decoder_effective_weight()
    if w.numel() != edge_feat.size(1):
        w = torch.ones(edge_feat.size(1), device=edge_feat.device)
    w = w / w.norm().clamp_min(1e-08)
    cos = edge_feat @ w / edge_feat.norm(dim=1).clamp_min(1e-08)
    val = torch.nan_to_num(cos.abs(), nan=0.0).mean().item()
    del z, edge_idx, edge_feat
    return val

# Alignment of the explanation with the decision.
@torch.no_grad()
def decision_alignment(model, data, dataset_name):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    if dataset_name == 'ogbl-collab':
        edge_idx = edge_pairs_to_index(data.pos_edge[:MAX_FIDELITY_POS_EDGES * 2]).to(z.device)
    else:
        edge_idx = data.edge_label_index[:, :min(data.edge_label_index.size(1), MAX_FIDELITY_POS_EDGES * 2)]
    logits = model.decode(z, edge_idx)
    prob = torch.sigmoid(logits)
    val = (torch.abs(prob - 0.5) * 2.0).mean().item()
    del z, edge_idx, logits, prob
    return val

# Measures forward memory.
@torch.no_grad()
def measure_forward_memory(model, data, device, dataset_name, repeats):
    model.eval()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    if dataset_name == 'ogbl-collab':
        edge_cpu = sample_rows(data.pos_edge, MAX_FIDELITY_POS_EDGES * 2, 999)
        edge_idx = edge_pairs_to_index(edge_cpu).to(device)
    else:
        edge_idx = data.edge_label_index[:, :min(data.edge_label_index.size(1), MAX_FIDELITY_POS_EDGES * 2)]
    for _ in range(3):
        z = model.encode(data.x, data.edge_index)
        _ = model.decode(z, edge_idx)
        del z
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(repeats):
        z = model.encode(data.x, data.edge_index)
        _ = model.decode(z, edge_idx)
        del z
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - t0) * 1000.0 / repeats
    mem = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == 'cuda' else np.nan
    del edge_idx
    return (ms, mem)

# Fid+ and Fid- at each sparsity level.
@torch.no_grad()
def fidelity_sparsity_curve(model, data, dataset_name, evaluator=None, seed=0, sparsities=None):
    if sparsities is None:
        sparsities = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    model.eval()
    z = model.encode(data.x, data.edge_index)
    if dataset_name == 'ogbl-collab':
        pos = sample_rows(data.pos_edge, MAX_FIDELITY_POS_EDGES, seed)
        neg = data.neg_edge[:pos.size(0)] if data.neg_edge.dim() == 3 else sample_rows(data.neg_edge, MAX_FIDELITY_POS_EDGES, seed + 1)
        pos_idx = edge_pairs_to_index(pos).to(z.device)
        neg_idx = edge_pairs_to_index(neg).to(z.device)
        edge_idx = torch.cat([pos_idx, neg_idx], dim=1)
        y = np.r_[np.ones(pos_idx.size(1)), np.zeros(neg_idx.size(1))]
    else:
        edge_idx = data.edge_label_index
        y = data.edge_label.detach().cpu().numpy()
    (src, dst) = edge_idx
    edge_feat = z[src] * z[dst]
    w = model.decoder_effective_weight().detach().abs().view(1, -1)
    if w.numel() != edge_feat.size(1):
        w = torch.ones(1, edge_feat.size(1), device=edge_feat.device)
    contrib = edge_feat.detach().abs() * w
    d = edge_feat.size(1)
    curves = []
    for s in sparsities:
        keep = max(1, int(round((1.0 - s) * d)))
        idx = torch.topk(contrib, k=keep, dim=1).indices
        mask = torch.zeros_like(edge_feat)
        mask.scatter_(1, idx, 1.0)
        logits = model.decode_from_edge_feat(edge_feat * mask)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
        ap = average_precision_score(y, p) if len(np.unique(y)) == 2 else np.nan
        hits50 = np.nan
        if dataset_name == 'ogbl-collab' and evaluator is not None:
            evaluator.K = 50
            pos_logits = logits[:pos_idx.size(1)]
            neg_logits = logits[pos_idx.size(1):]
            if neg.dim() == 3:
                neg_logits = neg_logits.view(pos_idx.size(1), -1)
            else:
                neg_logits = neg_logits.view(1, -1).repeat(pos_idx.size(1), 1)
            hits50 = float(evaluator.eval({'y_pred_pos': pos_logits.view(-1), 'y_pred_neg': neg_logits.view(-1)})['hits@50'])
        curves.append({'sparsity': s, 'fid_auc': auc, 'fid_ap': ap, 'fid_hits50': hits50})
    return curves

def checkpoint_path(CKPT_DIR, dataset_name, model_name, seed, n, B):
    sub = CKPT_DIR / dataset_name / model_name
    sub.mkdir(parents=True, exist_ok=True)
    return sub / f"seed{seed}_n{(n if n is not None else 'NA')}_B{(B if B is not None else 'NA')}.pt"

# Runs single.
def run_single(backbone, dataset_name, dataset, cfg, combo, seed, device, CKPT_DIR, evaluator=None):
    model = None
    opt = None
    train_data = None
    val_data = None
    test_data = None
    try:
        set_seed(seed)
        if dataset_name == 'ogbl-collab':
            (train_data, val_data, test_data) = make_ogbl_splits(dataset, seed, device, backbone)
            in_dim = get_num_features(dataset)
        else:
            (train_data, val_data, test_data) = make_classic_split(dataset[0], seed, device)
            in_dim = dataset.num_features
        model = build_model(backbone, combo['model'], in_dim, cfg, combo['n'], combo['B']).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg['wd']))
        best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        best_val = -1e+18
        train_times = []
        for epoch in range(int(cfg['epochs'])):
            t0 = time.perf_counter()
            train_one_epoch(model, train_data, opt, dataset_name, seed + epoch)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            train_times.append(time.perf_counter() - t0)
            if (epoch + 1) % int(cfg.get('eval_every', 10)) == 0 or epoch == int(cfg['epochs']) - 1:
                val = evaluate(model, val_data, dataset_name, evaluator, seed)
                if np.isfinite(val['primary']) and val['primary'] > best_val:
                    best_val = val['primary']
                    best_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        model.load_state_dict(best_state)
        test = evaluate(model, test_data, dataset_name, evaluator, seed)
        g = geometric_alignment(model, test_data, dataset_name)
        d = decision_alignment(model, test_data, dataset_name)
        (f_ms, mem) = measure_forward_memory(model, test_data, device, dataset_name, int(cfg.get('timing_repeats', 10)))
        if dataset_name == 'ogbl-collab':
            explain_ms = np.nan
        else:
            t0 = time.perf_counter()
            _ = fidelity_sparsity_curve(model, test_data, dataset_name, evaluator, seed)
            explain_ms = (time.perf_counter() - t0) * 1000
        params = count_params(model)
        dense_ref = float(cfg.get('dense_ref_params', params))
        row = {'dataset': dataset_name, 'backbone': backbone, 'model': combo['model'], 'n': combo['n'], 'B': combo['B'], 'seed': seed, 'auc': test.get('auc', np.nan), 'ap': test.get('ap', np.nan), 'hits20': test.get('hits20', np.nan), 'hits50': test.get('hits50', np.nan), 'hits100': test.get('hits100', np.nan), 'primary_metric': 'hits50' if dataset_name == 'ogbl-collab' else 'auc', 'primary_value': test['primary'], 'geom_align': g, 'dec_align': d, 'params': params, 'dense_equiv_params': dense_ref, 'reduction': dense_ref / max(params, 1), 'train_epoch_sec': float(np.mean(train_times)), 'forward_ms': f_ms, 'inference_ms': f_ms, 'explain_ms': explain_ms, 'memory_mb': mem, 'best_val_primary': best_val}
        save_state = {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}
        torch.save({'model_state_dict': save_state, 'row': row, 'cfg': cfg, 'combo': combo}, checkpoint_path(CKPT_DIR, dataset_name, combo['model'], seed, combo['n'], combo['B']))
        return row
    finally:
        del model, opt, train_data, val_data, test_data
        cleanup_cuda(device)

# Summarises results.
def summarize_results(seed_df):
    group = ['dataset', 'backbone', 'model', 'n', 'B', 'primary_metric']
    agg = {c: ['mean', 'std'] for c in ['auc', 'ap', 'hits20', 'hits50', 'hits100', 'primary_value', 'geom_align', 'dec_align']}
    agg.update({c: ['mean', 'min'] for c in ['train_epoch_sec', 'forward_ms', 'inference_ms', 'explain_ms', 'memory_mb']})
    agg.update({'params': ['mean'], 'dense_equiv_params': ['mean'], 'reduction': ['mean']})
    out = seed_df.groupby(group, dropna=False).agg(agg).reset_index()
    out.columns = ['_'.join([x for x in col if x]).rstrip('_') for col in out.columns]
    return out

# Selects configs.
def select_configs(summary, backbone, dataset_mode):
    rows = []
    metric = 'hits50_mean' if dataset_mode == 'ogbl' else 'auc_mean'
    for dataset in summary['dataset'].unique():
        ddf = summary[summary['dataset'] == dataset]
        for model_name in [backbone, f'PHC-{backbone}', f'BCos-{backbone}', f'PHC-BCos-{backbone}']:
            sub = ddf[ddf['model'] == model_name].copy()
            if sub.empty:
                continue
            best = sub[metric].max()
            margin = 0.005 if dataset == 'ogbl-collab' else 0.01
            cand = sub[sub[metric] >= best - margin].copy()
            cand = cand.sort_values(['params_mean', 'geom_align_mean', metric], ascending=[True, False, False])
            rows.append(cand.iloc[0])
    return pd.DataFrame(rows)

# Makes time table.
def make_time_table(selected, CSV_DIR):
    rows = []
    for (_, r) in selected.iterrows():
        metric_val = r['hits50_mean'] if r['dataset'] == 'ogbl-collab' else r['auc_mean']
        rows.append({'Dataset': r['dataset'], 'Backbone': r['backbone'], 'Model': r['model'], 'n': r['n'], 'B': r['B'], 'Metric': r['primary_metric'], 'Metric_mean': metric_val, 'AP_mean': r['ap_mean'], 'Params_K': r['params_mean'] / 1000.0, 'GAlign': r['geom_align_mean'], 'DAlign': r['dec_align_mean'], 'Forward_ms_mean': r['forward_ms_mean'], 'Forward_ms_min': r['forward_ms_min'], 'Train_epoch_s_mean': r['train_epoch_sec_mean'], 'Train_epoch_s_min': r['train_epoch_sec_min'], 'Explain_ms_mean': r['explain_ms_mean'], 'Explain_ms_min': r['explain_ms_min'], 'Memory_MB_mean': r['memory_mb_mean'], 'Memory_MB_min': r['memory_mb_min']})
    table = pd.DataFrame(rows)
    table.to_csv(CSV_DIR / 'selected_time_memory_table.csv', index=False)
    return table

# Plots line.
def plot_line(summary, dataset, model, x, y, title, ylabel, fname):
    sub = summary[(summary['dataset'] == dataset) & (summary['model'] == model)].copy()
    if sub.empty or y not in sub.columns:
        return
    plt.figure(figsize=(13, 8))
    group = 'n' if x == 'B' else 'B'
    for (key, g) in sub.groupby(group, dropna=False):
        if pd.isna(key):
            continue
        g = g.sort_values(x)
        plt.plot(g[x], g[y], marker='o', linewidth=4, markersize=8, label=f'{group}={key}')
    plt.xlabel(x, fontsize=30)
    plt.ylabel(ylabel, fontsize=30)
    plt.title(title, fontsize=30)
    plt.xticks(fontsize=24)
    plt.yticks(fontsize=24)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=20, ncol=2)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

# Plots heatmap.
def plot_heatmap(summary, dataset, model, metric, fname):
    sub = summary[(summary['dataset'] == dataset) & (summary['model'] == model)]
    if sub.empty or metric not in sub.columns:
        return
    pivot = sub.pivot_table(index='n', columns='B', values=metric)
    if pivot.empty:
        return
    plt.figure(figsize=(13, 8))
    im = plt.imshow(pivot.values, aspect='auto')
    cbar = plt.colorbar(im)
    cbar.set_label(metric.replace('_', ' '), fontsize=28)
    cbar.ax.tick_params(labelsize=22)
    plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], fontsize=22)
    plt.yticks(range(len(pivot.index)), [str(int(i)) for i in pivot.index], fontsize=22)
    plt.xlabel('B', fontsize=30)
    plt.ylabel('n', fontsize=30)
    plt.title(f'{model} {metric} on {dataset}', fontsize=30)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                plt.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=14)
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()

# Generates plots.
def generate_plots(summary, selected, PLOT_DIR, backbone, dataset_mode):
    metric = 'hits50_mean' if dataset_mode == 'ogbl' else 'auc_mean'
    metric_label = 'Hits@50' if dataset_mode == 'ogbl' else 'AUC'
    phb = f'PHC-BCos-{backbone}'
    for dataset in summary['dataset'].unique():
        plot_line(summary, dataset, phb, 'B', 'geom_align_mean', f'GAlign vs B on {dataset}', 'GAlign', PLOT_DIR / f'phbcos_galign_vs_B_{dataset}.png')
        plot_line(summary, dataset, phb, 'B', metric, f'{metric_label} vs B on {dataset}', metric_label, PLOT_DIR / f'phbcos_metric_vs_B_{dataset}.png')
        plot_line(summary, dataset, phb, 'n', metric, f'{metric_label} vs n on {dataset}', metric_label, PLOT_DIR / f'phbcos_metric_vs_n_{dataset}.png')
        plot_heatmap(summary, dataset, phb, metric, PLOT_DIR / f'heatmap_phbcos_metric_{dataset}.png')
        plot_heatmap(summary, dataset, phb, 'geom_align_mean', PLOT_DIR / f'heatmap_phbcos_galign_{dataset}.png')
        sub = selected[selected['dataset'] == dataset]
        labels = [m.replace(f'-{backbone}', '') if m != backbone else 'Baseline' for m in sub['model']]
        for (mcol, ylab) in [(metric, metric_label), ('geom_align_mean', 'GAlign'), ('params_mean', 'Parameters'), ('forward_ms_mean', 'Forward time (ms)'), ('train_epoch_sec_mean', 'Train/epoch (s)'), ('explain_ms_mean', 'Explain time (ms)'), ('memory_mb_mean', 'Memory (MB)')]:
            if mcol not in sub.columns:
                continue
            plt.figure(figsize=(13, 8))
            plt.bar(np.arange(len(labels)), sub[mcol].values)
            plt.ylabel(ylab, fontsize=30)
            plt.title(f'{ylab} comparison on {dataset}', fontsize=30)
            plt.xticks(np.arange(len(labels)), labels, rotation=20, ha='right', fontsize=24)
            plt.yticks(fontsize=24)
            plt.grid(True, axis='y', alpha=0.3)
            plt.tight_layout()
            plt.savefig(PLOT_DIR / f'selected_{mcol}_{dataset}.png', dpi=300)
            plt.close()
        plt.figure(figsize=(12, 8))
        x = sub['params_mean'] / 1000.0
        y = sub[metric]
        sizes = 300 + 1600 * sub['geom_align_mean'].fillna(0)
        plt.scatter(x, y, s=sizes, alpha=0.75)
        for (xi, yi, lab) in zip(x, y, labels):
            plt.annotate(lab, (xi, yi), fontsize=18, xytext=(6, 6), textcoords='offset points')
        plt.xlabel('Parameters (K)', fontsize=30)
        plt.ylabel(metric_label, fontsize=30)
        plt.title(f'Parameter efficiency on {dataset}', fontsize=30)
        plt.xticks(fontsize=24)
        plt.yticks(fontsize=24)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f'pareto_params_metric_{dataset}.png', dpi=300)
        plt.close()

# Runs fidelity selected.
def run_fidelity_selected(backbone, selected, dataset_cache, CONFIG, CKPT_DIR, CSV_DIR, PLOT_DIR, device, evaluator, dataset_mode):
    rows = []
    for (_, r) in selected.iterrows():
        dataset_name = r['dataset']
        dataset = dataset_cache[dataset_name]
        cfg = CONFIG[dataset_name]
        n = None if pd.isna(r['n']) else int(r['n'])
        B = None if pd.isna(r['B']) else float(r['B'])
        seed = 42
        if dataset_name == 'ogbl-collab':
            (_, _, test) = make_ogbl_splits(dataset, seed, device, backbone)
            in_dim = get_num_features(dataset)
        else:
            (_, _, test) = make_classic_split(dataset[0], seed, device)
            in_dim = dataset.num_features
        model = build_model(backbone, r['model'], in_dim, cfg, n, B).to(device)
        p = checkpoint_path(CKPT_DIR, dataset_name, r['model'], seed, n, B)
        if not p.exists():
            continue
        model.load_state_dict(torch.load(p, map_location=device)['model_state_dict'])
        for c in fidelity_sparsity_curve(model, test, dataset_name, evaluator, seed):
            c.update({'dataset': dataset_name, 'backbone': backbone, 'model': r['model'], 'n': n, 'B': B})
            rows.append(c)
    df = pd.DataFrame(rows)
    df.to_csv(CSV_DIR / 'fidelity_sparsity_selected.csv', index=False)
    if df.empty:
        return df
    y_col = 'fid_hits50' if dataset_mode == 'ogbl' else 'fid_auc'
    y_lab = 'Fidelity (Hits@50)' if dataset_mode == 'ogbl' else 'Fidelity (AUC)'
    for dataset in df['dataset'].unique():
        sub = df[df['dataset'] == dataset]
        plt.figure(figsize=(13, 8))
        for (model, g) in sub.groupby('model'):
            lab = model.replace(f'-{backbone}', '') if model != backbone else 'Baseline'
            g = g.sort_values('sparsity')
            plt.plot(g['sparsity'], g[y_col], marker='o', linewidth=5, markersize=9, label=lab)
        plt.xlabel('Sparsity', fontsize=30)
        plt.ylabel(y_lab, fontsize=30)
        plt.title(f'Fidelity vs sparsity on {dataset}', fontsize=30)
        plt.xticks(fontsize=24)
        plt.yticks(fontsize=24)
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=22)
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f'fidelity_sparsity_{dataset}.png', dpi=300)
        plt.close()
    return df

# Generates link visualization.
def generate_link_visualization(backbone, selected, dataset_cache, CONFIG, CKPT_DIR, PLOT_DIR, device):
    try:
        import networkx as nx
    except Exception:
        print('networkx not installed; skipping link visualization.')
        return
    phb = f'PHC-BCos-{backbone}'
    for (_, r) in selected[selected['model'] == phb].iterrows():
        dataset_name = r['dataset']
        dataset = dataset_cache[dataset_name]
        cfg = CONFIG[dataset_name]
        n = None if pd.isna(r['n']) else int(r['n'])
        B = None if pd.isna(r['B']) else float(r['B'])
        seed = 42
        if dataset_name == 'ogbl-collab':
            (_, _, test) = make_ogbl_splits(dataset, seed, device, backbone)
            in_dim = get_num_features(dataset)
            cand = test.pos_edge[:2000]
        else:
            (_, _, test) = make_classic_split(dataset[0], seed, device)
            in_dim = dataset.num_features
            y = test.edge_label.detach().cpu().numpy()
            edges_np = test.edge_label_index.detach().cpu().numpy().T
            cand = torch.tensor(edges_np[y == 1][:2000], device=device, dtype=torch.long)
        model = build_model(backbone, phb, in_dim, cfg, n, B).to(device)
        p = checkpoint_path(CKPT_DIR, dataset_name, phb, seed, n, B)
        if not p.exists():
            continue
        model.load_state_dict(torch.load(p, map_location=device)['model_state_dict'])
        model.eval()
        with torch.no_grad():
            z = model.encode(test.x, test.edge_index)
            probs = torch.sigmoid(score_edges(model, z, cand)).detach().cpu().numpy()
        edges = cand.detach().cpu().numpy()
        top = np.argsort(-probs)[:40]
        G = nx.Graph()
        for ((u, v), pv) in zip(edges[top], probs[top]):
            G.add_edge(int(u), int(v), weight=float(pv))
        if G.number_of_edges() == 0:
            continue
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=seed, k=0.7)
        weights = [1.0 + 5.0 * G[u][v]['weight'] for (u, v) in G.edges()]
        node_sizes = [160 + 25 * G.degree(n0) for n0 in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, alpha=0.9)
        nx.draw_networkx_edges(G, pos, width=weights, alpha=0.65)
        label_nodes = {n0: str(n0) for (n0, _) in sorted(G.degree, key=lambda x: x[1], reverse=True)[:12]}
        nx.draw_networkx_labels(G, pos, labels=label_nodes, font_size=9)
        plt.title(f'PHC-BCos predicted links: {dataset_name} (n={n}, B={B})', fontsize=20)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f'paper_link_visualization_phbcos_{dataset_name}_n{n}_B{B}.png', dpi=300)
        plt.close()

# Runs experiment.
def run_experiment(backbone: str, dataset_mode: str, result_dir: str, CONFIG: Dict[str, Dict[str, float]], DATASETS: List[str], SEEDS: List[int], NS: List[int], BS: List[float]):
    warnings.filterwarnings('ignore', category=UserWarning)
    RESULT_DIR = Path(result_dir)
    CKPT_DIR = RESULT_DIR / 'checkpoints'
    PLOT_DIR = RESULT_DIR / 'plots'
    CSV_DIR = RESULT_DIR / 'csv'
    for d in [RESULT_DIR, CKPT_DIR, PLOT_DIR, CSV_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Backbone: {backbone} | mode: {dataset_mode} | device: {device}', flush=True)
    dataset_cache = {name: load_dataset(name) for name in DATASETS}
    evaluator = Evaluator(name='ogbl-collab') if dataset_mode == 'ogbl' and Evaluator is not None else None
    rows = []
    grid = config_grid(backbone, NS, BS)
    for dataset_name in DATASETS:
        dataset = dataset_cache[dataset_name]
        cfg = CONFIG[dataset_name]
        print('\n' + '=' * 90)
        print(dataset_name)
        print(cfg)
        print(f'num_features={get_num_features(dataset)}')
        print('=' * 90)
        ref = build_model(backbone, backbone, get_num_features(dataset), cfg, None, None).to(device)
        cfg['dense_ref_params'] = count_params(ref)
        del ref
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        for combo in grid:
            tag = combo['model'] + (f" | n={combo['n']}" if combo['n'] is not None else '') + (f" | B={combo['B']}" if combo['B'] is not None else '')
            print(f'\n--- {tag} ---', flush=True)
            crows = []
            for seed in SEEDS:
                try:
                    row = run_single(backbone, dataset_name, dataset, cfg, combo, seed, device, CKPT_DIR, evaluator)
                    rows.append(row)
                    crows.append(row)
                except Exception as e:
                    print(f'[WARN] {tag} seed={seed} failed: {e}', flush=True)
                finally:
                    cleanup_cuda(device)
            if not crows:
                print('Summary | all seeds failed/skipped.', flush=True)
                cleanup_cuda(device)
                continue
            cdf = pd.DataFrame(crows)
            perf = f"Hits@50 {cdf['hits50'].mean():.4f}±{cdf['hits50'].std(ddof=0):.4f}" if dataset_name == 'ogbl-collab' else f"AUC {cdf['auc'].mean():.3f}±{cdf['auc'].std(ddof=0):.3f} | AP {cdf['ap'].mean():.3f}±{cdf['ap'].std(ddof=0):.3f}"
            print(f"Summary | {perf} | GAlign {cdf['geom_align'].mean():.3f} | DAlign {cdf['dec_align'].mean():.3f} | Params {cdf['params'].mean() / 1000.0:.1f}K | Forward {cdf['forward_ms'].mean():.2f} ms | Train/epoch {cdf['train_epoch_sec'].mean():.3f} s | Explain {cdf['explain_ms'].mean():.2f} ms | Memory(min) {cdf['memory_mb'].min():.1f} MB")
            pd.DataFrame(rows).to_csv(CSV_DIR / 'all_seed_results_partial.csv', index=False)
            cleanup_cuda(device)
    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(CSV_DIR / 'all_seed_results.csv', index=False)
    summary = summarize_results(seed_df)
    summary.to_csv(CSV_DIR / 'summary_by_config.csv', index=False)
    selected = select_configs(summary, backbone, dataset_mode)
    selected.to_csv(CSV_DIR / 'selected_configs.csv', index=False)
    time_table = make_time_table(selected, CSV_DIR)
    print('\nSelected configurations:')
    print(selected.to_string(index=False))
    print('\nTime/memory table:')
    print(time_table.to_string(index=False))
    generate_plots(summary, selected, PLOT_DIR, backbone, dataset_mode)
    run_fidelity_selected(backbone, selected, dataset_cache, CONFIG, CKPT_DIR, CSV_DIR, PLOT_DIR, device, evaluator, dataset_mode)
    generate_link_visualization(backbone, selected, dataset_cache, CONFIG, CKPT_DIR, PLOT_DIR, device)
    print(f'\nDone. Outputs saved to: {RESULT_DIR.resolve()}')
