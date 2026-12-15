#!/usr/bin/env python3
# Link prediction (PubMed, Roman-empire, Amazon-ratings), GAT backbone: the four variants with a linear decoder on z_u *
# z_v, training and model selection.

import os
import copy
import math
import random
import warnings
from typing import Dict, Optional, Tuple, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, HeterophilousGraphDataset
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import add_self_loops, softmax
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')
OUT_DIR = 'results-gat-link-merged-final-cosine-attn-checkpoints'
CKPT_DIR = os.path.join(OUT_DIR, 'checkpoints')
PLOT_DIR = os.path.join(OUT_DIR, 'plots')
VIZ_DIR = os.path.join(PLOT_DIR, 'link_visualizations')
PRIMARY_METRIC_BY_DATASET = {'PubMed': 'auc', 'Roman-empire': 'auc', 'Amazon-ratings': 'hits50'}
CONFIG = {'PubMed': {'hid': 128, 'out': 128, 'heads': 2, 'lr': 0.003, 'drop': 0.3, 'attn_drop': 0.2, 'epochs': 300, 'wd': 0.0001}, 'Roman-empire': {'hid': 256, 'out': 256, 'heads': 2, 'lr': 0.002, 'drop': 0.45, 'attn_drop': 0.25, 'epochs': 500, 'wd': 0.0005}, 'Amazon-ratings': {'hid': 256, 'out': 256, 'heads': 2, 'lr': 0.002, 'drop': 0.45, 'attn_drop': 0.25, 'epochs': 500, 'wd': 0.0005}}
DATASETS = ['PubMed', 'Roman-empire', 'Amazon-ratings']
SEEDS = list(range(10))
NS = [1, 2, 4, 8, 16]
BS = [1.0, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
USE_PHCB_STABILIZATION = True
PHCB_LR_MULT = 0.75
PHCB_DROP_DELTA = -0.05
PHCB_ATTN_DROP_DELTA = -0.05
plt.rcParams.update({'figure.figsize': (9.0, 6.2), 'font.size': 14, 'axes.titlesize': 17, 'axes.labelsize': 16, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 12, 'figure.titlesize': 18})

# Sets the random seeds (python, numpy, torch).
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x: int, n: int) -> int:
    return int(math.ceil(x / n) * n)

def safe_tag(x) -> str:
    if x is None:
        return 'NA'
    return str(x).replace('.', 'p').replace('-', 'm')

# Number of trainable parameters.
def count_params(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

# Creates the output folders.
def ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

# PHM linear layer: W = sum_i C_i kron F_i with n mixing and n component matrices.
class PHMLinear(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, n: int, bias: bool=False):
        super().__init__()
        assert in_dim % n == 0, f'in_dim={in_dim} must be divisible by n={n}'
        assert out_dim % n == 0, f'out_dim={out_dim} must be divisible by n={n}'
        self.n = n
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.d_in = in_dim // n
        self.d_out = out_dim // n
        self.A = nn.Parameter(torch.randn(n, n, n) * 0.02)
        self.S = nn.Parameter(torch.randn(n, self.d_out, self.d_in) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_dim))
        else:
            self.register_parameter('bias', None)

    # PHM weight W = sum_i A_i (kron) S_i.
    def compute_weight(self) -> torch.Tensor:
        W = 0
        for i in range(self.n):
            W = W + torch.kron(self.A[i], self.S[i])
        return W

    # Forward pass.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.compute_weight()
        out = x @ W.t()
        if self.bias is not None:
            out = out + self.bias
        return out

# B-cos transform: output of each row scaled by |cos(input, normalised row)|^(B-1).
class BCosTransform(nn.Module):

    def __init__(self, B: float=2.0):
        super().__init__()
        self.B = float(B)
        self.eps = 1e-06

    # Forward pass.
    def forward(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        z = h @ W.t()
        h_norm = h.norm(dim=1, keepdim=True) + self.eps
        w_norm = W.norm(dim=1, keepdim=True).t() + self.eps
        cos = z / (h_norm * w_norm)
        cos = torch.clamp(cos, -1.0 + 1e-06, 1.0 - 1e-06)
        return h_norm * torch.sign(cos) * torch.abs(cos).pow(self.B)

# Adds self loops once.
def add_self_loops_once(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    (edge_index, _) = add_self_loops(edge_index, num_nodes=num_nodes)
    return edge_index

# Additive GAT attention used by GAT and PHC-GAT.
def standard_gat_attention(x_src: torch.Tensor, x_dst: torch.Tensor, edge_index: torch.Tensor, att_src: torch.Tensor, att_dst: torch.Tensor, heads: int, head_dim: int, dropout_p: float, training: bool) -> torch.Tensor:
    (row, col) = edge_index
    xs = x_src.view(-1, heads, head_dim)
    xd = x_dst.view(-1, heads, head_dim)
    alpha = (xs[row] * att_src).sum(dim=-1) + (xd[col] * att_dst).sum(dim=-1)
    alpha = F.leaky_relu(alpha, negative_slope=0.2)
    alpha = softmax(alpha, col, num_nodes=x_dst.size(0))
    alpha = F.dropout(alpha, p=dropout_p, training=training)
    msg = xs[row] * alpha.unsqueeze(-1)
    out = torch.zeros(x_dst.size(0), heads, head_dim, device=x_src.device, dtype=x_src.dtype)
    out.index_add_(0, col, msg)
    return out.reshape(x_dst.size(0), heads * head_dim)

# Cosine attention used by BCOS-GAT and PHC-BCOS-GAT.
def cosine_attention(x_src: torch.Tensor, x_dst: torch.Tensor, edge_index: torch.Tensor, heads: int, head_dim: int, B: float, dropout_p: float, training: bool, temperature: float=1.0) -> torch.Tensor:
    (row, col) = edge_index
    xs = x_src.view(-1, heads, head_dim)
    xd = x_dst.view(-1, heads, head_dim)
    xs_e = xs[row]
    xd_e = xd[col]
    dot = (xs_e * xd_e).sum(dim=-1)
    denom = xs_e.norm(dim=-1) * xd_e.norm(dim=-1) + 1e-08
    cos = torch.clamp(dot / denom, -1.0 + 1e-06, 1.0 - 1e-06)
    score = torch.sign(cos) * torch.abs(cos).pow(float(B))
    score = score / max(float(temperature), 1e-06)
    alpha = softmax(score, col, num_nodes=x_dst.size(0))
    alpha = F.dropout(alpha, p=dropout_p, training=training)
    msg = xs_e * alpha.unsqueeze(-1)
    out = torch.zeros(x_dst.size(0), heads, head_dim, device=x_src.device, dtype=x_src.dtype)
    out.index_add_(0, col, msg)
    return out.reshape(x_dst.size(0), heads * head_dim)

# Dense GAT layer.
class DenseGATLayer(nn.Module):

    def __init__(self, dim: int, heads: int, attn_drop: float, bias: bool=True):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.lin = nn.Linear(dim, dim, bias=bias)
        self.att_src = nn.Parameter(torch.randn(1, heads, self.head_dim) * 0.02)
        self.att_dst = nn.Parameter(torch.randn(1, heads, self.head_dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn_drop = attn_drop

    # Forward pass.
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x0 = self.norm(x)
        edge_index = add_self_loops_once(edge_index, x0.size(0))
        h = self.lin(x0)
        return standard_gat_attention(h, h, edge_index, self.att_src, self.att_dst, self.heads, self.head_dim, self.attn_drop, self.training)

# PHC GAT layer.
class PHCGATLayer(nn.Module):

    def __init__(self, dim: int, n: int, heads: int, attn_drop: float, bias: bool=True):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.n = n
        self.heads = heads
        self.head_dim = dim // heads
        self.lin = PHMLinear(dim, dim, n, bias=bias)
        self.att_src = nn.Parameter(torch.randn(1, heads, self.head_dim) * 0.02)
        self.att_dst = nn.Parameter(torch.randn(1, heads, self.head_dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn_drop = attn_drop

    # Forward pass.
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x0 = self.norm(x)
        edge_index = add_self_loops_once(edge_index, x0.size(0))
        h = self.lin(x0)
        return standard_gat_attention(h, h, edge_index, self.att_src, self.att_dst, self.heads, self.head_dim, self.attn_drop, self.training)

# B-cos GAT layer.
class BCosGATLayer(nn.Module):

    def __init__(self, dim: int, heads: int, B: float, attn_drop: float, drop: float):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.lin = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.bcos = BCosTransform(B)
        self.B = B
        self.attn_drop = attn_drop
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x0 = self.norm(x)
        edge_index = add_self_loops_once(edge_index, x0.size(0))
        h = self.bcos(x0, self.lin.weight)
        out = cosine_attention(h, h, edge_index, self.heads, self.head_dim, self.B, self.attn_drop, self.training)
        return self.drop(out)

# PHC-BCos GAT layer.
class PHCBCosGATLayer(nn.Module):

    def __init__(self, dim: int, n: int, heads: int, B: float, attn_drop: float, drop: float):
        super().__init__()
        assert dim % heads == 0
        self.dim = dim
        self.n = n
        self.heads = heads
        self.head_dim = dim // heads
        self.lin = PHMLinear(dim, dim, n, bias=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.bcos = BCosTransform(B)
        self.B = B
        self.attn_drop = attn_drop
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x0 = self.norm(x)
        edge_index = add_self_loops_once(edge_index, x0.size(0))
        W = self.lin.compute_weight()
        h = self.bcos(x0, W)
        out = cosine_attention(h, h, edge_index, self.heads, self.head_dim, self.B, self.attn_drop, self.training)
        return self.drop(out)

class GAT_Link(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, heads: int, drop: float, attn_drop: float):
        super().__init__()
        hid = make_divisible(hid, heads)
        self.model_name = 'GAT'
        self.input_proj = nn.Linear(in_dim, hid, bias=True)
        self.conv1 = DenseGATLayer(hid, heads, attn_drop, bias=True)
        self.conv2 = DenseGATLayer(hid, heads, attn_drop, bias=True)
        self.decoder = nn.Linear(hid, out_dim, bias=False)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.relu(self.input_proj(x)))
        u = self.drop(F.relu(self.conv1(h, edge_index)))
        h = h + u
        u = self.drop(F.relu(self.conv2(h, edge_index)))
        h = h + u
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# PHC GAT link prediction model.
class PHCGAT_Link(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, n: int, heads: int, drop: float, attn_drop: float):
        super().__init__()
        hid = make_divisible(make_divisible(hid, heads), n)
        out_dim = make_divisible(out_dim, n)
        in2 = make_divisible(in_dim, n)
        self.pad = in2 - in_dim
        self.model_name = 'PHC-GAT'
        self.n = n
        self.input_proj = PHMLinear(in2, hid, n, bias=True)
        self.conv1 = PHCGATLayer(hid, n, heads, attn_drop, bias=True)
        self.conv2 = PHCGATLayer(hid, n, heads, attn_drop, bias=True)
        self.decoder = PHMLinear(hid, out_dim, n, bias=False)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.drop(F.relu(self.input_proj(x)))
        u = self.drop(F.relu(self.conv1(h, edge_index)))
        h = h + u
        u = self.drop(F.relu(self.conv2(h, edge_index)))
        h = h + u
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# B-cos GAT link prediction model.
class BCosGAT_Link(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, heads: int, B: float, drop: float, attn_drop: float):
        super().__init__()
        hid = make_divisible(hid, heads)
        self.model_name = 'BCOS-GAT'
        self.B = B
        self.input_proj = nn.Linear(in_dim, hid, bias=False)
        self.input_bcos = BCosTransform(B)
        self.input_norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.conv1 = BCosGATLayer(hid, heads, B, attn_drop, drop)
        self.conv2 = BCosGATLayer(hid, heads, B, attn_drop, drop)
        self.decoder = nn.Linear(hid, out_dim, bias=False)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.input_bcos(self.input_norm(x), self.input_proj.weight))
        h = h + self.conv1(h, edge_index)
        h = h + self.conv2(h, edge_index)
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# PHC-BCos GAT link prediction model.
class PHCBCosGAT_Link(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, n: int, heads: int, B: float, drop: float, attn_drop: float):
        super().__init__()
        hid = make_divisible(make_divisible(hid, heads), n)
        out_dim = make_divisible(out_dim, n)
        in2 = make_divisible(in_dim, n)
        self.pad = in2 - in_dim
        self.model_name = 'PHC-BCOS-GAT'
        self.n = n
        self.B = B
        self.input_proj = PHMLinear(in2, hid, n, bias=False)
        self.input_bcos = BCosTransform(B)
        self.input_norm = nn.LayerNorm(in2, elementwise_affine=False)
        self.conv1 = PHCBCosGATLayer(hid, n, heads, B, attn_drop, drop)
        self.conv2 = PHCBCosGATLayer(hid, n, heads, B, attn_drop, drop)
        self.decoder = PHMLinear(hid, out_dim, n, bias=False)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.drop(self.input_bcos(self.input_norm(x), self.input_proj.compute_weight()))
        h = h + self.conv1(h, edge_index)
        h = h + self.conv2(h, edge_index)
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# Checks no relu or bias for bcos.
def assert_no_relu_or_bias_for_bcos(model: nn.Module, model_name: str) -> None:
    if 'BCOS' not in model_name:
        return
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            raise RuntimeError(f'{model_name} must not contain nn.ReLU')
        if isinstance(m, nn.Linear) and m.bias is not None:
            raise RuntimeError(f'{model_name} contains Linear bias')
        if isinstance(m, PHMLinear) and m.bias is not None:
            raise RuntimeError(f'{model_name} contains PHM bias')
        if isinstance(m, nn.LayerNorm) and m.elementwise_affine:
            raise RuntimeError(f'{model_name} contains affine LayerNorm')

# Number of PHM parameters (n^3 + kd/n per layer).
def count_phm_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.A.numel() + m.S.numel()
            if m.bias is not None:
                total += m.bias.numel()
    return total

def linear_equivalent_phm_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.in_dim * m.out_dim
            if m.bias is not None:
                total += m.out_dim
    return total

def dense_equivalent_total_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.in_dim * m.out_dim
            if m.bias is not None:
                total += m.out_dim
        elif len(list(m.children())) == 0:
            for p in m.parameters(recurse=False):
                if p.requires_grad:
                    total += p.numel()
    phm_param_ids = set()
    for m in model.modules():
        if isinstance(m, PHMLinear):
            phm_param_ids.update((id(p) for p in m.parameters()))
    direct_total_ids = set()
    direct_extra = 0
    for (name, p) in model.named_parameters():
        if id(p) not in direct_total_ids:
            direct_total_ids.add(id(p))
            if id(p) in phm_param_ids:
                continue
            pass
    actual_non_phm = count_params(model) - count_phm_params(model)
    return actual_non_phm + linear_equivalent_phm_params(model)

def param_stats(model: nn.Module) -> Dict[str, float]:
    params = count_params(model)
    phm = count_phm_params(model)
    lin_eq = linear_equivalent_phm_params(model)
    dense_total = dense_equivalent_total_params(model)
    return {'params': params, 'phm_params': phm, 'linear_equiv_phm_params': lin_eq, 'dense_equiv_total_params': dense_total, 'phm_layer_reduction': lin_eq / phm if phm > 0 else 1.0, 'total_reduction': dense_total / params if params > 0 else 1.0}

# Hits@K of positive against negative link scores.
def hits_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    y = y.astype(bool)
    pos = scores[y]
    neg = scores[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    kk = min(k, len(neg))
    threshold = np.sort(neg)[::-1][kk - 1]
    return float((pos > threshold).mean())

# Test metric of a model.
@torch.no_grad()
def evaluate(model: nn.Module, data) -> Dict[str, float]:
    model.eval()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    prob = torch.sigmoid(logits).detach().cpu().numpy()
    y = data.edge_label.detach().cpu().numpy()
    return {'auc': float(roc_auc_score(y, prob)), 'ap': float(average_precision_score(y, prob)), 'hits10': hits_at_k(y, prob, 10), 'hits20': hits_at_k(y, prob, 20), 'hits50': hits_at_k(y, prob, 50), 'hits100': hits_at_k(y, prob, 100)}

def decoder_weight(model: nn.Module) -> torch.Tensor:
    if hasattr(model.decoder, 'weight'):
        return model.decoder.weight
    return model.decoder.compute_weight()

# Common GAlign for all variants.
@torch.no_grad()
def geometric_alignment(model: nn.Module, data) -> float:
    model.eval()
    z = model.encode(data.x, data.edge_index)
    (src, dst) = data.edge_label_index
    h = z[src] * z[dst]
    W = decoder_weight(model)
    w_eff = W.sum(dim=0, keepdim=True)
    cos = h @ w_eff.t() / ((h.norm(dim=1, keepdim=True) + 1e-08) * (w_eff.norm(dim=1, keepdim=True) + 1e-08))
    return float(cos.abs().mean().item())

# Alignment of the explanation with the decision.
@torch.no_grad()
def decision_alignment(model: nn.Module, data) -> float:
    model.eval()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    prob = torch.sigmoid(logits)
    return float((torch.abs(prob - 0.5) * 2.0).mean().item())

# One training epoch.
def train_one_epoch(model: nn.Module, data, opt: torch.optim.Optimizer) -> float:
    model.train()
    opt.zero_grad(set_to_none=True)
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    loss = F.binary_cross_entropy_with_logits(logits, data.edge_label.float())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    return float(loss.item())

# Saves a checkpoint.
def save_checkpoint(model: nn.Module, dataset: str, model_name: str, seed: int, best_val: float, cfg: Dict, B: Optional[float]=None, n: Optional[int]=None) -> str:
    subdir = os.path.join(CKPT_DIR, dataset, model_name)
    os.makedirs(subdir, exist_ok=True)
    path = os.path.join(subdir, f'{dataset}_{model_name}_seed{seed}_B{safe_tag(B)}_n{safe_tag(n)}.pt')
    torch.save({'model_state_dict': model.state_dict(), 'dataset': dataset, 'model': model_name, 'seed': seed, 'B': B, 'n': n, 'best_val': best_val, 'config': cfg}, path)
    return path

# Loads a dataset and its split.
def load_dataset(name: str):
    if name == 'PubMed':
        return Planetoid(root='data', name=name)
    return HeterophilousGraphDataset(root='data', name=name)

# Makes split.
def make_split(data, seed: int):
    set_seed(seed)
    transform = RandomLinkSplit(num_val=0.05, num_test=0.1, is_undirected=True, add_negative_train_samples=True)
    (train_data, val_data, test_data) = transform(data)
    val_data.edge_index = train_data.edge_index
    test_data.edge_index = train_data.edge_index
    return (train_data, val_data, test_data)

# Builds model.
def instantiate_model(model_name: str, in_dim: int, cfg: Dict, B: Optional[float]=None, n: Optional[int]=None) -> Tuple[nn.Module, float, float, float]:
    hid = cfg['hid']
    out_dim = cfg['out']
    heads = cfg['heads']
    lr = cfg['lr']
    drop = cfg['drop']
    attn_drop = cfg['attn_drop']
    if model_name == 'PHC-BCOS-GAT' and USE_PHCB_STABILIZATION:
        lr = lr * PHCB_LR_MULT
        drop = max(0.0, drop + PHCB_DROP_DELTA)
        attn_drop = max(0.0, attn_drop + PHCB_ATTN_DROP_DELTA)
    if model_name == 'GAT':
        model = GAT_Link(in_dim, hid, out_dim, heads, drop, attn_drop)
    elif model_name == 'PHC-GAT':
        model = PHCGAT_Link(in_dim, hid, out_dim, int(n), heads, drop, attn_drop)
    elif model_name == 'BCOS-GAT':
        model = BCosGAT_Link(in_dim, hid, out_dim, heads, float(B), drop, attn_drop)
    elif model_name == 'PHC-BCOS-GAT':
        model = PHCBCosGAT_Link(in_dim, hid, out_dim, int(n), heads, float(B), drop, attn_drop)
    else:
        raise ValueError(model_name)
    assert_no_relu_or_bias_for_bcos(model, model_name)
    return (model, lr, drop, attn_drop)

# Trains and evaluates one configuration of the (n, B) grid.
def run_config(dataset_name: str, dataset, data, model_name: str, cfg: Dict, device: torch.device, B: Optional[float]=None, n: Optional[int]=None) -> List[Dict]:
    rows = []
    primary_metric = PRIMARY_METRIC_BY_DATASET[dataset_name]
    for seed in SEEDS:
        set_seed(seed)
        (train_data, val_data, test_data) = make_split(data, seed)
        train_data = train_data.to(device)
        val_data = val_data.to(device)
        test_data = test_data.to(device)
        (model, lr, used_drop, used_attn_drop) = instantiate_model(model_name, dataset.num_features, cfg, B=B, n=n)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['wd'])
        best_val = -1000000000.0
        best_state = copy.deepcopy(model.state_dict())
        for epoch in range(cfg['epochs']):
            train_one_epoch(model, train_data, opt)
            val_metrics = evaluate(model, val_data)
            score = val_metrics[primary_metric]
            if score > best_val:
                best_val = score
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        test_metrics = evaluate(model, test_data)
        g = geometric_alignment(model, test_data)
        d = decision_alignment(model, test_data)
        pstats = param_stats(model)
        ckpt_path = save_checkpoint(model, dataset_name, model_name, seed, best_val, cfg, B=B, n=n)
        row = {'dataset': dataset_name, 'model': model_name, 'seed': seed, 'B': B, 'n': n, 'primary_metric': primary_metric, 'best_val_primary': best_val, 'GAlign': g, 'DAlign': d, 'lr_used': lr, 'drop_used': used_drop, 'attn_drop_used': used_attn_drop, 'checkpoint': ckpt_path}
        row.update(test_metrics)
        row.update(pstats)
        rows.append(row)
    return rows

def summarize(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = ['dataset', 'model', 'B', 'n', 'primary_metric']
    summary = df.groupby(keys, dropna=False).agg(auc_mean=('auc', 'mean'), auc_std=('auc', 'std'), ap_mean=('ap', 'mean'), ap_std=('ap', 'std'), hits10_mean=('hits10', 'mean'), hits10_std=('hits10', 'std'), hits20_mean=('hits20', 'mean'), hits20_std=('hits20', 'std'), hits50_mean=('hits50', 'mean'), hits50_std=('hits50', 'std'), hits100_mean=('hits100', 'mean'), hits100_std=('hits100', 'std'), GAlign_mean=('GAlign', 'mean'), GAlign_std=('GAlign', 'std'), DAlign_mean=('DAlign', 'mean'), DAlign_std=('DAlign', 'std'), params=('params', 'mean'), phm_params=('phm_params', 'mean'), linear_equiv_phm_params=('linear_equiv_phm_params', 'mean'), dense_equiv_total_params=('dense_equiv_total_params', 'mean'), phm_layer_reduction=('phm_layer_reduction', 'mean'), total_reduction=('total_reduction', 'mean')).reset_index()

    def primary_value(row):
        return row[f"{row['primary_metric']}_mean"]
    summary['primary_mean'] = summary.apply(primary_value, axis=1)
    best = summary.loc[summary.groupby(['dataset', 'model'], dropna=False)['primary_mean'].idxmax()].reset_index(drop=True)
    compact = best[['dataset', 'model', 'B', 'n', 'primary_metric', 'primary_mean', 'auc_mean', 'auc_std', 'ap_mean', 'ap_std', 'hits50_mean', 'hits50_std', 'GAlign_mean', 'DAlign_mean', 'params', 'phm_params', 'phm_layer_reduction', 'total_reduction']].copy()
    return (summary, best, compact)

def _bubble_size(vals: pd.Series) -> np.ndarray:
    v = vals.astype(float).to_numpy()
    if len(v) == 0:
        return np.array([])
    (vmin, vmax) = (np.nanmin(v), np.nanmax(v))
    if abs(vmax - vmin) < 1e-12:
        return np.full_like(v, 400.0)
    return 180.0 + 720.0 * (v - vmin) / (vmax - vmin)

# Plots alignment curves.
def plot_alignment_curves(summary: pd.DataFrame) -> None:
    for (align_col, fname, ylabel) in [('GAlign_mean', 'merged_GAlign_vs_B.png', 'GAlign / Alignment Score'), ('DAlign_mean', 'merged_DAlign_vs_B.png', 'DAlign')]:
        plt.figure(figsize=(10, 6.5))
        sub = summary[summary['model'].isin(['BCOS-GAT', 'PHC-BCOS-GAT'])]
        for ((dataset, model), g) in sub.groupby(['dataset', 'model']):
            curve = g.groupby('B', dropna=True)[align_col].mean().reset_index()
            if len(curve):
                plt.plot(curve['B'], curve[align_col], marker='o', linewidth=2.3, label=f'{dataset} | {model}')
        plt.xlabel('B')
        plt.ylabel(ylabel)
        plt.title(ylabel + ' vs B')
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, fname), dpi=300)
        plt.close()
    for (align_col, fname, ylabel) in [('GAlign_mean', 'merged_GAlign_vs_n.png', 'GAlign / Alignment Score'), ('DAlign_mean', 'merged_DAlign_vs_n.png', 'DAlign')]:
        plt.figure(figsize=(10, 6.5))
        sub = summary[summary['model'].isin(['PHC-GAT', 'PHC-BCOS-GAT'])]
        for ((dataset, model), g) in sub.groupby(['dataset', 'model']):
            curve = g.groupby('n', dropna=True)[align_col].mean().reset_index()
            if len(curve):
                plt.plot(curve['n'], curve[align_col], marker='o', linewidth=2.3, label=f'{dataset} | {model}')
        plt.xlabel('n')
        plt.ylabel(ylabel)
        plt.title(ylabel + ' vs n')
        plt.grid(True, alpha=0.3)
        plt.legend(ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, fname), dpi=300)
        plt.close()

# Plots pareto.
def plot_pareto(best: pd.DataFrame) -> None:
    for (metric_col, fname, ylabel) in [('auc_mean', 'pareto_auc_vs_params_bubble_GAlign.png', 'AUC'), ('primary_mean', 'pareto_primary_vs_params_bubble_GAlign.png', 'Primary metric')]:
        plt.figure(figsize=(10, 7))
        for (dataset, g) in best.groupby('dataset'):
            sizes = _bubble_size(g['GAlign_mean'])
            plt.scatter(g['params'] / 1000.0, g[metric_col], s=sizes, alpha=0.68, label=dataset)
            for (_, r) in g.iterrows():
                tag = r['model'].replace('GraphSAGE', 'SAGE')
                if pd.notna(r['B']):
                    tag += f"\nB={r['B']}"
                if pd.notna(r['n']):
                    tag += f", n={int(r['n'])}"
                plt.annotate(tag, (r['params'] / 1000.0, r[metric_col]), fontsize=9, xytext=(4, 4), textcoords='offset points')
        plt.xlabel('Parameters (K)')
        plt.ylabel(ylabel)
        plt.title(f'Pareto-style {ylabel} vs Parameters\nBubble size = GAlign')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, fname), dpi=300)
        plt.close()

# Plots amazon hits.
def plot_amazon_hits(best: pd.DataFrame) -> None:
    sub = best[best['dataset'] == 'Amazon-ratings'].copy()
    if sub.empty:
        return
    labels = []
    for (_, r) in sub.iterrows():
        lab = r['model']
        if pd.notna(r['B']):
            lab += f"\nB={r['B']}"
        if pd.notna(r['n']):
            lab += f", n={int(r['n'])}"
        labels.append(lab)
    plt.figure(figsize=(10, 6.2))
    plt.bar(labels, sub['hits50_mean'])
    plt.ylabel('Hits@50')
    plt.title('Amazon-ratings selected configurations using Hits@50')
    plt.xticks(rotation=25, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'amazon_hits50_selected_configs.png'), dpi=300)
    plt.close()

# Plots phcb heatmaps.
def plot_phcb_heatmaps(summary: pd.DataFrame) -> None:
    sub = summary[summary['model'] == 'PHC-BCOS-GAT'].copy()
    if sub.empty:
        return
    for (dataset, g) in sub.groupby('dataset'):
        primary_metric = PRIMARY_METRIC_BY_DATASET[dataset]
        primary_col = f'{primary_metric}_mean'
        for (value_col, title_suffix, fname_suffix) in [(primary_col, f'Primary metric ({primary_metric})', 'primary'), ('GAlign_mean', 'GAlign', 'GAlign')]:
            piv = g.pivot_table(index='n', columns='B', values=value_col, aggfunc='mean')
            if piv.empty:
                continue
            plt.figure(figsize=(10, 6.5))
            im = plt.imshow(piv.values, aspect='auto', origin='lower')
            plt.colorbar(im, label=title_suffix)
            plt.xticks(np.arange(len(piv.columns)), [str(c) for c in piv.columns])
            plt.yticks(np.arange(len(piv.index)), [str(int(i)) for i in piv.index])
            plt.xlabel('B')
            plt.ylabel('n')
            plt.title(f'PHC-BCOS-GAT {dataset}: {title_suffix} heatmap')
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    val = piv.values[i, j]
                    if not np.isnan(val):
                        plt.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=9)
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, f'heatmap_PHCBcos_{dataset}_{fname_suffix}.png'), dpi=300)
            plt.close()

def pca_2d(X: np.ndarray) -> np.ndarray:
    X = X - X.mean(axis=0, keepdims=True)
    (U, S, Vt) = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:2].T

# Plots link visualization for best.
@torch.no_grad()
def plot_link_visualization_for_best(best: pd.DataFrame, data_by_dataset: Dict[str, object], device: torch.device) -> None:
    for (_, r) in best.iterrows():
        dataset_name = r['dataset']
        model_name = r['model']
        cfg = CONFIG[dataset_name]
        (dataset, data) = data_by_dataset[dataset_name]
        B = None if pd.isna(r['B']) else float(r['B'])
        n = None if pd.isna(r['n']) else int(r['n'])
        seed = 0
        try:
            (_, _, test_data) = make_split(data, seed)
            test_data = test_data.to(device)
            (model, _, _, _) = instantiate_model(model_name, dataset.num_features, cfg, B=B, n=n)
            model = model.to(device)
            ckpt = os.path.join(CKPT_DIR, dataset_name, model_name, f'{dataset_name}_{model_name}_seed{seed}_B{safe_tag(B)}_n{safe_tag(n)}.pt')
            if not os.path.exists(ckpt):
                continue
            state = torch.load(ckpt, map_location=device)
            model.load_state_dict(state['model_state_dict'])
            model.eval()
            z = model.encode(test_data.x, test_data.edge_index)
            (src, dst) = test_data.edge_label_index
            h = (z[src] * z[dst]).detach().cpu().numpy()
            y = test_data.edge_label.detach().cpu().numpy()
            max_points = min(1200, h.shape[0])
            rng = np.random.default_rng(seed)
            idx = rng.choice(h.shape[0], size=max_points, replace=False)
            h2 = pca_2d(h[idx])
            y2 = y[idx]
            plt.figure(figsize=(8.5, 6.5))
            plt.scatter(h2[y2 == 0, 0], h2[y2 == 0, 1], s=18, alpha=0.55, label='Negative links')
            plt.scatter(h2[y2 == 1, 0], h2[y2 == 1, 1], s=18, alpha=0.55, label='Positive links')
            plt.xlabel('PC1 of edge representation')
            plt.ylabel('PC2 of edge representation')
            plt.title(f'Link representation visualization\n{dataset_name} | {model_name}')
            plt.grid(True, alpha=0.25)
            plt.legend()
            plt.tight_layout()
            fname = f'{dataset_name}_{model_name}_B{safe_tag(B)}_n{safe_tag(n)}_link_viz.png'
            plt.savefig(os.path.join(VIZ_DIR, fname), dpi=300)
            plt.close()
        except Exception as e:
            print(f'[WARN] Link visualization skipped for {dataset_name} | {model_name}: {e}')

# Makes all plots.
def make_all_plots(summary: pd.DataFrame, best: pd.DataFrame, data_by_dataset: Dict[str, object], device: torch.device) -> None:
    plot_alignment_curves(summary)
    plot_pareto(best)
    plot_amazon_hits(best)
    plot_phcb_heatmaps(summary)
    plot_link_visualization_for_best(best, data_by_dataset, device)

# Command-line entry point.
def main() -> None:
    ensure_dirs()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Output directory: {OUT_DIR}')
    data_by_dataset = {}
    all_rows = []
    for dataset_name in DATASETS:
        cfg = CONFIG[dataset_name]
        print('\n' + '=' * 90)
        print(f'Dataset: {dataset_name}')
        print(cfg)
        print('=' * 90)
        dataset = load_dataset(dataset_name)
        data = dataset[0]
        data_by_dataset[dataset_name] = (dataset, data)
        print('\n--- GAT ---')
        rows = run_config(dataset_name, dataset, data, 'GAT', cfg, device)
        all_rows.extend(rows)
        print_config_result(rows)
        for n in NS:
            print(f'\n--- PHC-GAT | n={n} ---')
            rows = run_config(dataset_name, dataset, data, 'PHC-GAT', cfg, device, n=n)
            all_rows.extend(rows)
            print_config_result(rows)
        for B in BS:
            print(f'\n--- BCOS-GAT | B={B} ---')
            rows = run_config(dataset_name, dataset, data, 'BCOS-GAT', cfg, device, B=B)
            all_rows.extend(rows)
            print_config_result(rows)
        for B in BS:
            for n in NS:
                print(f'\n--- PHC-BCOS-GAT | B={B}, n={n} ---')
                rows = run_config(dataset_name, dataset, data, 'PHC-BCOS-GAT', cfg, device, B=B, n=n)
                all_rows.extend(rows)
                print_config_result(rows)
        pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, 'all_results_partial.csv'), index=False)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, 'all_results.csv'), index=False)
    (summary, best, compact) = summarize(df)
    summary.to_csv(os.path.join(OUT_DIR, 'summary_all_configs.csv'), index=False)
    best.to_csv(os.path.join(OUT_DIR, 'best_per_model_dataset.csv'), index=False)
    compact.to_csv(os.path.join(OUT_DIR, 'best_per_model_dataset_compact.csv'), index=False)
    make_all_plots(summary, best, data_by_dataset, device)
    print('\nSaved:')
    print(f"- {os.path.join(OUT_DIR, 'all_results.csv')}")
    print(f"- {os.path.join(OUT_DIR, 'summary_all_configs.csv')}")
    print(f"- {os.path.join(OUT_DIR, 'best_per_model_dataset.csv')}")
    print(f"- {os.path.join(OUT_DIR, 'best_per_model_dataset_compact.csv')}")
    print(f'- plots in {PLOT_DIR}')
    print(f'- checkpoints in {CKPT_DIR}')

# Prints config result.
def print_config_result(rows: List[Dict]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    primary = df['primary_metric'].iloc[0]
    msg = f"{df['model'].iloc[0]} | B={df['B'].iloc[0]} | n={df['n'].iloc[0]} | {primary.upper()} {df[primary].mean():.4f}±{df[primary].std():.4f} | AUC {df['auc'].mean():.4f}±{df['auc'].std():.4f} | AP {df['ap'].mean():.4f}±{df['ap'].std():.4f} | Hits@50 {df['hits50'].mean():.4f}±{df['hits50'].std():.4f} | GAlign {df['GAlign'].mean():.4f} | DAlign {df['DAlign'].mean():.4f} | Params {df['params'].mean() / 1000.0:.1f}K | TotalRed {df['total_reduction'].mean():.2f}x"
    print(msg)
if __name__ == '__main__':
    main()
