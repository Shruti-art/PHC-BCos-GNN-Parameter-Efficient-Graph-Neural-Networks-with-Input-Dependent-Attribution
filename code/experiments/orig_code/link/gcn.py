#!/usr/bin/env python3
# Link prediction (PubMed, Roman-empire, Amazon-ratings), GCN backbone: the four variants with a linear decoder on z_u *
# z_v, training and model selection.

import os
import copy
import math
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch_geometric.datasets import Planetoid, HeterophilousGraphDataset
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import add_self_loops
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings('ignore')
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 9, 'figure.titlesize': 14})
OUT_DIR = 'results-gcn-link-merged-final-simple-skip-fidelity'
CONFIG = {'PubMed': {'hid': 256, 'out': 128, 'lr': 0.005, 'drop': 0.3, 'epochs': 300, 'wd': 0.0001, 'primary_metric': 'auc', 'eval_every': 10}, 'Roman-empire': {'hid': 512, 'out': 256, 'lr': 0.003, 'drop': 0.5, 'epochs': 500, 'wd': 0.0005, 'primary_metric': 'auc', 'eval_every': 10}, 'Amazon-ratings': {'hid': 512, 'out': 256, 'lr': 0.003, 'drop': 0.5, 'epochs': 500, 'wd': 0.0005, 'primary_metric': 'hits50', 'eval_every': 10}}
DATASETS = ['PubMed', 'Roman-empire', 'Amazon-ratings']
SEEDS = list(range(10))
NS = [1, 2, 4, 8, 16]
BS = [1.0, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
HITS_KS = [10, 20, 50, 100]

# Sets the random seeds (python, numpy, torch).
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x: int, n: int) -> int:
    return int(math.ceil(x / n) * n)

# Number of trainable parameters.
def count_params(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

# Formats mean std.
def fmt_mean_std(mean, std, digits=3):
    if pd.isna(mean):
        return '--'
    if pd.isna(std):
        std = 0.0
    return f'{mean:.{digits}f}±{std:.{digits}f}'

# Keep best checkpoint on CPU to avoid doubling GPU memory during long sweeps.
def clone_state_to_cpu(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for (k, v) in model.state_dict().items()}

# Sparse flushed progress print so long runs do not look frozen.
def maybe_print_progress(dataset_name, label, seed, epoch, epochs, loss, metric_name, score):
    if epoch == 0 or epoch == epochs - 1 or (epoch + 1) % 50 == 0:
        print(f'[{dataset_name}] {label} | seed={seed} | epoch={epoch + 1:04d}/{epochs} | loss={loss:.4f} | val_{metric_name}={score:.4f}', flush=True)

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
        self.B = B
        self.eps = 1e-06

    # Forward pass.
    def forward(self, h: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        z = h @ W.t()
        h_norm = h.norm(dim=1, keepdim=True) + self.eps
        w_norm = W.norm(dim=1, keepdim=True).t() + self.eps
        cos = z / (h_norm * w_norm)
        cos = torch.clamp(cos, -1 + 1e-06, 1 - 1e-06)
        return h_norm * torch.sign(cos) * torch.abs(cos).pow(self.B)

def gcn_aggregate(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    (edge_index, _) = add_self_loops(edge_index, num_nodes=x.size(0))
    (row, col) = edge_index
    deg = torch.bincount(col, minlength=x.size(0)).float()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    agg = torch.zeros_like(x)
    agg.index_add_(0, col, x[row] * norm.unsqueeze(1))
    return agg

# Baseline GCN model.
class VanillaGCN(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, drop: float):
        super().__init__()
        self.model_name = 'GCN'
        self.n = None
        self.B = None
        self.lin0 = nn.Linear(in_dim, hid, bias=False)
        self.lin1 = nn.Linear(hid, hid, bias=False)
        self.lin2 = nn.Linear(hid, hid, bias=False)
        self.decoder = nn.Linear(hid, out_dim, bias=False)
        self.norm = nn.LayerNorm(hid)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        h = self.lin0(x)
        a = gcn_aggregate(h, edge_index)
        h = self.drop(F.relu(self.lin1(self.norm(a))))
        a = gcn_aggregate(h, edge_index)
        h = self.drop(F.relu(self.lin2(self.norm(a))))
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z, edge_label_index):
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# PHC GCN model.
class PHCGCN(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, n: int, drop: float):
        super().__init__()
        self.model_name = 'PHC-GCN'
        self.n = n
        self.B = None
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        out2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.lin0 = PHMLinear(in2, hid2, n, bias=True)
        self.lin1 = PHMLinear(hid2, hid2, n, bias=True)
        self.lin2 = PHMLinear(hid2, hid2, n, bias=True)
        self.decoder = PHMLinear(hid2, out2, n, bias=False)
        self.norm = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(drop)

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.lin0(x)
        a = gcn_aggregate(h, edge_index)
        u = self.drop(F.relu(self.lin1(self.norm(a))))
        h = h + u
        a = gcn_aggregate(h, edge_index)
        u = self.drop(F.relu(self.lin2(self.norm(a))))
        h = h + u
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z, edge_label_index):
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# B-cos GCN model.
class BCosGCN(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, B: float, drop: float):
        super().__init__()
        self.model_name = 'BCOS-GCN'
        self.n = None
        self.B = B
        self.lin0 = nn.Linear(in_dim, hid, bias=False)
        self.lin1 = nn.Linear(hid, hid, bias=False)
        self.lin2 = nn.Linear(hid, hid, bias=False)
        self.decoder = nn.Linear(hid, out_dim, bias=False)
        self.norm = nn.LayerNorm(hid, elementwise_affine=False)
        self.drop = nn.Dropout(drop)
        self.bcos = BCosTransform(B)

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        h = self.lin0(x)
        a = gcn_aggregate(h, edge_index)
        h = self.drop(self.bcos(self.norm(a), self.lin1.weight))
        a = gcn_aggregate(h, edge_index)
        h = self.drop(self.bcos(self.norm(a), self.lin2.weight))
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z, edge_label_index):
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# PHC-BCos GCN layer.
class PHBCosGCNLayer(nn.Module):

    def __init__(self, dim: int, n: int, B: float, drop: float):
        super().__init__()
        self.lin = PHMLinear(dim, dim, n, bias=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.dropout = nn.Dropout(drop)
        self.bcos = BCosTransform(B)

    # Forward pass.
    def forward(self, x, edge_index):
        x = self.norm(x)
        agg = gcn_aggregate(x, edge_index)
        W = self.lin.compute_weight()
        out = self.bcos(agg, W)
        return self.dropout(out)

# PHC-BCos GCN model.
class PHBCosGCN(nn.Module):

    def __init__(self, in_dim: int, hid: int, out_dim: int, n: int, B: float, drop: float):
        super().__init__()
        self.model_name = 'PHC-BCOS-GCN'
        self.n = n
        self.B = B
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        out2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.input_proj = PHMLinear(in2, hid2, n, bias=False)
        self.conv1 = PHBCosGCNLayer(hid2, n, B, drop)
        self.conv2 = PHBCosGCNLayer(hid2, n, B, drop)
        self.decoder = PHMLinear(hid2, out2, n, bias=False)

    # Node embeddings of the encoder.
    def encode(self, x, edge_index):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.input_proj(x)
        h = h + self.conv1(h, edge_index)
        h = h + self.conv2(h, edge_index)
        return F.normalize(h, dim=1)

    # Link score from the two endpoint embeddings.
    def decode(self, z, edge_label_index):
        (src, dst) = edge_label_index
        h = z[src] * z[dst]
        return self.decoder(h).sum(dim=1)

# Edge representation.
def edge_representation(model: nn.Module, data) -> torch.Tensor:
    z = model.encode(data.x, data.edge_index)
    (src, dst) = data.edge_label_index
    return z[src] * z[dst]

def decoder_weight(model: nn.Module) -> torch.Tensor:
    if isinstance(model.decoder, nn.Linear):
        return model.decoder.weight
    if isinstance(model.decoder, PHMLinear):
        return model.decoder.compute_weight()
    raise TypeError(f'Unsupported decoder type: {type(model.decoder)}')

# Common GAlign for all variants.
@torch.no_grad()
def geometric_alignment(model: nn.Module, data) -> float:
    model.eval()
    h = edge_representation(model, data)
    W = decoder_weight(model)
    w_eff = W.sum(dim=0, keepdim=True)
    h_norm = h.norm(dim=1, keepdim=True) + 1e-08
    w_norm = w_eff.norm(dim=1, keepdim=True) + 1e-08
    cos = h @ w_eff.t() / (h_norm * w_norm)
    return cos.abs().mean().item()

# Average alignment with each decoder row before row summation.
@torch.no_grad()
def rowwise_decoder_alignment(model: nn.Module, data) -> float:
    model.eval()
    h = edge_representation(model, data)
    W = decoder_weight(model)
    h_norm = h.norm(dim=1, keepdim=True) + 1e-08
    W_norm = W.norm(dim=1, keepdim=True).t() + 1e-08
    cos = h @ W.t() / (h_norm * W_norm)
    return cos.abs().mean().item()

# ||sum_rows(W)|| / sum_i ||W_i||.
@torch.no_grad()
def decoder_cancellation_ratio(model: nn.Module) -> float:
    model.eval()
    W = decoder_weight(model)
    eff = W.sum(dim=0).norm()
    row_sum = W.norm(dim=1).sum() + 1e-08
    return (eff / row_sum).item()

# Positive/negative effective-direction GAlign diagnostic.
@torch.no_grad()
def geometric_alignment_by_label(model: nn.Module, data) -> dict:
    model.eval()
    h = edge_representation(model, data)
    W = decoder_weight(model)
    w_eff = W.sum(dim=0, keepdim=True)
    cos = h @ w_eff.t() / ((h.norm(dim=1, keepdim=True) + 1e-08) * (w_eff.norm(dim=1, keepdim=True) + 1e-08))
    score = cos.abs().view(-1)
    y = data.edge_label.bool()
    out = {'GAlign_pos': float('nan'), 'GAlign_neg': float('nan')}
    if y.any():
        out['GAlign_pos'] = score[y].mean().item()
    if (~y).any():
        out['GAlign_neg'] = score[~y].mean().item()
    return out

# Common DAlign for all variants.
@torch.no_grad()
def decision_alignment(model: nn.Module, data) -> float:
    model.eval()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    prob = torch.sigmoid(logits)
    return (torch.abs(prob - 0.5) * 2).mean().item()

# Global Hits@K over the candidate edge list produced by RandomLinkSplit.
def global_hits_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    if len(scores) == 0:
        return float('nan')
    k_eff = min(k, len(scores))
    order = np.argsort(-scores)[:k_eff]
    positives_in_topk = y_true[order].sum()
    denom = min(k_eff, y_true.sum())
    if denom <= 0:
        return float('nan')
    return float(positives_in_topk / denom)

# Predicts scores.
@torch.no_grad()
def predict_scores(model: nn.Module, data):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    scores = torch.sigmoid(logits).detach().cpu().numpy()
    y = data.edge_label.detach().cpu().numpy().astype(int)
    return (y, scores)

# Test metric of a model.
@torch.no_grad()
def evaluate(model: nn.Module, data) -> dict:
    (y, scores) = predict_scores(model, data)
    out = {}
    try:
        out['auc'] = float(roc_auc_score(y, scores))
    except ValueError:
        out['auc'] = float('nan')
    try:
        out['ap'] = float(average_precision_score(y, scores))
    except ValueError:
        out['ap'] = float('nan')
    for k in HITS_KS:
        out[f'hits{k}'] = global_hits_at_k(y, scores, k)
    return out

# Actual trainable parameters inside PHMLinear layers only.
def count_phm_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.A.numel() + m.S.numel()
            if m.bias is not None:
                total += m.bias.numel()
    return total

# Dense-layer equivalent of only the PHMLinear layers.
def linear_equivalent_phm_params(model: nn.Module) -> int:
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.in_dim * m.out_dim
            if m.bias is not None:
                total += m.out_dim
    return total

# Compression ratio for PHM layers only: dense-equivalent PHM / actual PHM.
def phm_layer_reduction_ratio(model: nn.Module) -> float:
    phm = count_phm_params(model)
    dense_phm = linear_equivalent_phm_params(model)
    return float(dense_phm / phm) if phm > 0 else 1.0

# Total dense-equivalent model size.
def total_dense_equivalent_params(model: nn.Module) -> int:
    actual_total = count_params(model)
    actual_phm = count_phm_params(model)
    dense_phm = linear_equivalent_phm_params(model)
    return int(actual_total - actual_phm + dense_phm)

def total_reduction_ratio(model: nn.Module) -> float:
    actual_total = count_params(model)
    dense_total = total_dense_equivalent_params(model)
    return float(dense_total / actual_total) if actual_total > 0 else 1.0

def param_report(model: nn.Module) -> dict:
    return {'params': count_params(model), 'phm_params': count_phm_params(model), 'linear_equiv_phm_params': linear_equivalent_phm_params(model), 'dense_equiv_total_params': total_dense_equivalent_params(model), 'phm_layer_reduction': phm_layer_reduction_ratio(model), 'total_reduction': total_reduction_ratio(model)}

# Bcos and PHC-Bcos should not use ReLU modules.
def assert_no_relu_in_bcos_models(model: nn.Module):
    if model.model_name in {'BCOS-GCN', 'PHC-BCOS-GCN'}:
        for m in model.modules():
            if isinstance(m, nn.ReLU):
                raise AssertionError(f'{model.model_name} must not contain nn.ReLU')

# Bcos and PHC-Bcos should be bias-free in trainable affine maps.
def assert_no_bias_in_bcos_models(model: nn.Module):
    if model.model_name not in {'BCOS-GCN', 'PHC-BCOS-GCN'}:
        return
    for m in model.modules():
        if isinstance(m, nn.Linear) and m.bias is not None:
            raise AssertionError(f'{model.model_name} has Linear bias')
        if isinstance(m, PHMLinear) and m.bias is not None:
            raise AssertionError(f'{model.model_name} has PHMLinear bias')
        if isinstance(m, nn.LayerNorm) and m.elementwise_affine:
            raise AssertionError(f'{model.model_name} has affine LayerNorm parameters')

# Checks model design.
def validate_model_design(model: nn.Module):
    assert_no_relu_in_bcos_models(model)
    assert_no_bias_in_bcos_models(model)

# Loads a dataset and its split.
def load_dataset(name: str):
    if name == 'PubMed':
        return Planetoid(root='data', name=name)
    return HeterophilousGraphDataset(root='data', name=name)

# Makes split.
def make_split(data, seed: int, device):
    set_seed(seed)
    transform = RandomLinkSplit(num_val=0.05, num_test=0.1, is_undirected=True, add_negative_train_samples=True)
    (train_data, val_data, test_data) = transform(data)
    val_data.edge_index = train_data.edge_index
    test_data.edge_index = train_data.edge_index
    return (train_data.to(device), val_data.to(device), test_data.to(device))

# One training epoch.
def train_one_epoch(model: nn.Module, data, opt) -> float:
    model.train()
    opt.zero_grad()
    z = model.encode(data.x, data.edge_index)
    logits = model.decode(z, data.edge_label_index)
    loss = F.binary_cross_entropy_with_logits(logits, data.edge_label.float())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    return float(loss.item())

# Builds a model for the given variant, backbone and (n, B).
def build_model(model_name: str, in_dim: int, hid: int, out_dim: int, drop: float, n=None, B=None):
    if model_name == 'GCN':
        return VanillaGCN(in_dim, hid, out_dim, drop)
    if model_name == 'PHC-GCN':
        return PHCGCN(in_dim, hid, out_dim, int(n), drop)
    if model_name == 'BCOS-GCN':
        return BCosGCN(in_dim, hid, out_dim, float(B), drop)
    if model_name == 'PHC-BCOS-GCN':
        return PHBCosGCN(in_dim, hid, out_dim, int(n), float(B), drop)
    raise ValueError(f'Unknown model_name={model_name}')

def model_grid():
    yield {'model': 'GCN', 'n': None, 'B': None}
    for n in NS:
        yield {'model': 'PHC-GCN', 'n': n, 'B': None}
    for B in BS:
        yield {'model': 'BCOS-GCN', 'n': None, 'B': B}
    for B in BS:
        for n in NS:
            yield {'model': 'PHC-BCOS-GCN', 'n': n, 'B': B}

# Return a filesystem-safe tag for checkpoint names.
def safe_tag(value) -> str:
    if value is None:
        return 'NA'
    return str(value).replace('.', 'p').replace('-', 'm')

# Save the selected best-validation checkpoint for one seed/configuration.
def save_checkpoint(model, out_dir, dataset_name, model_name, seed, best_val_score, cfg, B=None, n=None):
    ckpt_dir = os.path.join(out_dir, 'checkpoints', dataset_name, model_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_name = f'{dataset_name}_{model_name}_seed{seed}_B{safe_tag(B)}_n{safe_tag(n)}.pt'
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    torch.save({'model_state_dict': model.state_dict(), 'dataset': dataset_name, 'model': model_name, 'seed': seed, 'B': B, 'n': n, 'best_val_score': best_val_score, 'config': dict(cfg), 'model_class': model.__class__.__name__}, ckpt_path)
    return ckpt_path

# Trains and evaluates one configuration of the (n, B) grid.
def run_config(dataset_name, dataset, cfg, grid_item, device):
    rows = []
    primary_metric = cfg['primary_metric']
    model_name = grid_item['model']
    n = grid_item['n']
    B = grid_item['B']
    label_parts = [model_name]
    if n is not None:
        label_parts.append(f'n={n}')
    if B is not None:
        label_parts.append(f'B={B}')
    label = ' | '.join(label_parts)
    print(f'\n--- {dataset_name} | {label} | select={primary_metric} ---', flush=True)
    seed_primary = []
    seed_auc = []
    seed_ap = []
    seed_hits50 = []
    seed_g = []
    seed_d = []
    seed_params = []
    for seed in SEEDS:
        (train_data, val_data, test_data) = make_split(dataset[0], seed, device)
        set_seed(seed)
        model = build_model(model_name=model_name, in_dim=dataset.num_features, hid=cfg['hid'], out_dim=cfg['out'], drop=cfg['drop'], n=n, B=B).to(device)
        validate_model_design(model)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
        best_score = -float('inf')
        best_state = clone_state_to_cpu(model)
        for epoch in range(cfg['epochs']):
            train_one_epoch(model, train_data, opt)
            val_metrics = evaluate(model, val_data)
            score = val_metrics[primary_metric]
            if not np.isnan(score) and score > best_score:
                best_score = score
                best_state = clone_state_to_cpu(model)
        model.load_state_dict(best_state)
        ckpt_path = save_checkpoint(model=model, out_dir=OUT_DIR, dataset_name=dataset_name, model_name=model_name, seed=seed, best_val_score=best_score, cfg=cfg, B=B, n=n)
        test_metrics = evaluate(model, test_data)
        g = geometric_alignment(model, test_data)
        d = decision_alignment(model, test_data)
        g_rowwise = rowwise_decoder_alignment(model, test_data)
        cancel_ratio = decoder_cancellation_ratio(model)
        g_by_label = geometric_alignment_by_label(model, test_data)
        preport = param_report(model)
        primary_score = test_metrics[primary_metric]
        row = {'dataset': dataset_name, 'model': model_name, 'seed': seed, 'n': n, 'B': B, 'primary_metric': primary_metric, 'primary_score': primary_score, 'best_val_score': best_score, 'checkpoint': ckpt_path, 'auc': test_metrics['auc'], 'ap': test_metrics['ap'], 'hits10': test_metrics['hits10'], 'hits20': test_metrics['hits20'], 'hits50': test_metrics['hits50'], 'hits100': test_metrics['hits100'], 'GAlign': g, 'GAlign_rowwise': g_rowwise, 'GAlign_pos': g_by_label['GAlign_pos'], 'GAlign_neg': g_by_label['GAlign_neg'], 'DecoderCancel': cancel_ratio, 'DAlign': d, **preport}
        rows.append(row)
        seed_primary.append(primary_score)
        seed_auc.append(test_metrics['auc'])
        seed_ap.append(test_metrics['ap'])
        seed_hits50.append(test_metrics['hits50'])
        seed_g.append(g)
        seed_d.append(d)
        seed_params.append(preport['params'])
        del model, opt, train_data, val_data, test_data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f'{label} | Primary({primary_metric}) {np.nanmean(seed_primary):.3f}±{np.nanstd(seed_primary):.3f} | AUC {np.nanmean(seed_auc):.3f}±{np.nanstd(seed_auc):.3f} | AP {np.nanmean(seed_ap):.3f}±{np.nanstd(seed_ap):.3f} | Hits@50 {np.nanmean(seed_hits50):.3f}±{np.nanstd(seed_hits50):.3f} | GAlign {np.nanmean(seed_g):.3f} | DAlign {np.nanmean(seed_d):.3f} | Params {np.nanmean(seed_params) / 1000.0:.1f}K')
    return rows

# Makes summaries.
def make_summaries(df: pd.DataFrame):
    group_cols = ['dataset', 'model', 'n', 'B', 'primary_metric']
    summary = df.groupby(group_cols, dropna=False).agg(primary_mean=('primary_score', 'mean'), primary_std=('primary_score', 'std'), auc_mean=('auc', 'mean'), auc_std=('auc', 'std'), ap_mean=('ap', 'mean'), ap_std=('ap', 'std'), hits10_mean=('hits10', 'mean'), hits10_std=('hits10', 'std'), hits20_mean=('hits20', 'mean'), hits20_std=('hits20', 'std'), hits50_mean=('hits50', 'mean'), hits50_std=('hits50', 'std'), hits100_mean=('hits100', 'mean'), hits100_std=('hits100', 'std'), GAlign_mean=('GAlign', 'mean'), GAlign_std=('GAlign', 'std'), GAlign_rowwise_mean=('GAlign_rowwise', 'mean'), GAlign_pos_mean=('GAlign_pos', 'mean'), GAlign_neg_mean=('GAlign_neg', 'mean'), DecoderCancel_mean=('DecoderCancel', 'mean'), DAlign_mean=('DAlign', 'mean'), DAlign_std=('DAlign', 'std'), params_mean=('params', 'mean'), phm_params_mean=('phm_params', 'mean'), linear_equiv_phm_params_mean=('linear_equiv_phm_params', 'mean'), dense_equiv_total_params_mean=('dense_equiv_total_params', 'mean'), phm_layer_reduction_mean=('phm_layer_reduction', 'mean'), total_reduction_mean=('total_reduction', 'mean')).reset_index()
    best_idx = summary.groupby(['dataset', 'model'], dropna=False)['primary_mean'].idxmax()
    best = summary.loc[best_idx].sort_values(['dataset', 'model']).reset_index(drop=True)
    compact = best.copy()
    compact['Primary'] = [fmt_mean_std(m, s) for (m, s) in zip(compact['primary_mean'], compact['primary_std'])]
    compact['AUC'] = [fmt_mean_std(m, s) for (m, s) in zip(compact['auc_mean'], compact['auc_std'])]
    compact['AP'] = [fmt_mean_std(m, s) for (m, s) in zip(compact['ap_mean'], compact['ap_std'])]
    compact['Hits@50'] = [fmt_mean_std(m, s) for (m, s) in zip(compact['hits50_mean'], compact['hits50_std'])]
    compact['GAlign'] = compact['GAlign_mean'].map(lambda x: f'{x:.3f}')
    compact['DAlign'] = compact['DAlign_mean'].map(lambda x: f'{x:.3f}')
    compact['Params(K)'] = compact['params_mean'].map(lambda x: f'{x / 1000.0:.1f}')
    compact['PHM(K)'] = compact['phm_params_mean'].map(lambda x: f'{x / 1000.0:.1f}' if x > 0 else '--')
    compact['PHM-layer Red.'] = compact['phm_layer_reduction_mean'].map(lambda x: f'{x:.2f}x' if x > 1.0 else '--')
    compact['Total Red.'] = compact['total_reduction_mean'].map(lambda x: f'{x:.2f}x' if x > 1.0 else '--')
    compact = compact[['dataset', 'model', 'n', 'B', 'primary_metric', 'Primary', 'AUC', 'AP', 'Hits@50', 'GAlign', 'DAlign', 'Params(K)', 'PHM(K)', 'PHM-layer Red.', 'Total Red.']]
    return (summary, best, compact)

def safe_label(row):
    label = row['model']
    if pd.notna(row.get('n', np.nan)):
        label += f" n={int(row['n'])}"
    if pd.notna(row.get('B', np.nan)):
        label += f" B={row['B']:.1f}"
    return label

# Plots alignment against B.
def plot_alignment_vs_B(df: pd.DataFrame, metric: str, out_name: str):
    sub = df[df['B'].notna()].copy()
    if sub.empty:
        return
    plt.figure(figsize=(10, 6))
    for ((dataset, model), gdf) in sub.groupby(['dataset', 'model']):
        means = gdf.groupby('B')[metric].mean().sort_index()
        plt.plot(means.index, means.values, marker='o', linewidth=2, label=f'{dataset} | {model}')
    plt.title(f'{metric} vs B')
    plt.xlabel('B value')
    plt.ylabel('Alignment Score')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, out_name), dpi=300)
    plt.close()

# Plots phc alignment against n.
def plot_phc_alignment_vs_n(df: pd.DataFrame, metric: str, out_name: str):
    sub = df[df['n'].notna()].copy()
    if sub.empty:
        return
    plt.figure(figsize=(10, 6))
    for ((dataset, model), gdf) in sub.groupby(['dataset', 'model']):
        means = gdf.groupby('n')[metric].mean().sort_index()
        plt.plot(means.index, means.values, marker='o', linewidth=2, label=f'{dataset} | {model}')
    plt.title(f'{metric} vs PHM dimension n')
    plt.xlabel('PHM dimension n')
    plt.ylabel('Alignment Score')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, out_name), dpi=300)
    plt.close()

# Plots best params against primary.
def plot_best_params_vs_primary(best: pd.DataFrame):
    plt.figure(figsize=(9, 6))
    for (dataset, gdf) in best.groupby('dataset'):
        x = gdf['params_mean'] / 1000.0
        y = gdf['primary_mean']
        plt.scatter(x, y, s=80, label=dataset)
        for (_, row) in gdf.iterrows():
            plt.annotate(row['model'], (row['params_mean'] / 1000.0, row['primary_mean']), fontsize=9)
    plt.title('Best configuration per model: Primary metric vs Parameters')
    plt.xlabel('Parameters (K)')
    plt.ylabel('Primary metric: AUC except Amazon-ratings uses Hits@50')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'best_primary_vs_params.png'), dpi=300)
    plt.close()

# Plots amazon hits.
def plot_amazon_hits(best: pd.DataFrame):
    sub = best[best['dataset'] == 'Amazon-ratings'].copy()
    if sub.empty:
        return
    sub = sub.sort_values('hits50_mean', ascending=False)
    labels = [safe_label(row) for (_, row) in sub.iterrows()]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(sub)), sub['hits50_mean'].values)
    plt.xticks(range(len(sub)), labels, rotation=35, ha='right', fontsize=10)
    plt.ylabel('Hits@50')
    plt.title('Amazon-ratings: Hits@50 for selected configurations')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'amazon_hits50_selected_configs.png'), dpi=300)
    plt.close()

def bubble_sizes(values, min_size=80, max_size=900):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or np.nanmax(values) == np.nanmin(values):
        return np.full_like(values, (min_size + max_size) / 2.0)
    v = (values - np.nanmin(values)) / (np.nanmax(values) - np.nanmin(values) + 1e-12)
    return min_size + v * (max_size - min_size)

# Plots pareto auc params.
def plot_pareto_auc_params(best: pd.DataFrame):
    plt.figure(figsize=(11, 7))
    for (dataset, gdf) in best.groupby('dataset'):
        x = gdf['params_mean'] / 1000.0
        y = gdf['auc_mean']
        s = bubble_sizes(gdf['GAlign_mean'].values)
        plt.scatter(x, y, s=s, alpha=0.75, label=dataset)
        for (_, row) in gdf.iterrows():
            plt.annotate(row['model'], (row['params_mean'] / 1000.0, row['auc_mean']), fontsize=9)
    plt.title('Pareto-style plot: AUC vs Parameters; bubble size = GAlign')
    plt.xlabel('Parameters (K)')
    plt.ylabel('AUC')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'pareto_auc_vs_params_bubble_GAlign.png'), dpi=300)
    plt.close()

# Plots pareto primary params.
def plot_pareto_primary_params(best: pd.DataFrame):
    plt.figure(figsize=(11, 7))
    for (dataset, gdf) in best.groupby('dataset'):
        x = gdf['params_mean'] / 1000.0
        y = gdf['primary_mean']
        s = bubble_sizes(gdf['GAlign_mean'].values)
        plt.scatter(x, y, s=s, alpha=0.75, label=dataset)
        for (_, row) in gdf.iterrows():
            plt.annotate(row['model'], (row['params_mean'] / 1000.0, row['primary_mean']), fontsize=9)
    plt.title('Pareto-style plot: Primary metric vs Parameters; bubble size = GAlign')
    plt.xlabel('Parameters (K)')
    plt.ylabel('Primary metric: AUC except Amazon-ratings uses Hits@50')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'pareto_primary_vs_params_bubble_GAlign.png'), dpi=300)
    plt.close()

# Plots accuracy against params all.
def plot_accuracy_vs_params_all(summary: pd.DataFrame):
    plt.figure(figsize=(12, 7))
    for (model, gdf) in summary.groupby('model'):
        x = gdf['params_mean'] / 1000.0
        y = gdf['auc_mean']
        s = bubble_sizes(gdf['GAlign_mean'].values, min_size=50, max_size=550)
        plt.scatter(x, y, s=s, alpha=0.65, label=model)
    plt.title('All configurations: AUC vs Parameters; bubble size = GAlign')
    plt.xlabel('Parameters (K)')
    plt.ylabel('AUC')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'all_configs_auc_vs_params_bubble_GAlign.png'), dpi=300)
    plt.close()

# Plots metric against B.
def plot_metric_vs_B(summary: pd.DataFrame):
    sub = summary[summary['B'].notna()].copy()
    if sub.empty:
        return
    for (dataset, ddf) in sub.groupby('dataset'):
        primary_metric = ddf['primary_metric'].iloc[0]
        plt.figure(figsize=(11, 7))
        for (model, gdf) in ddf.groupby('model'):
            if model == 'PHC-BCOS-GCN':
                for (n, ndf) in gdf.groupby('n'):
                    means = ndf.groupby('B')['primary_mean'].mean().sort_index()
                    plt.plot(means.index, means.values, marker='o', linewidth=1.8, label=f'PHC-Bcos n={int(n)}')
            else:
                means = gdf.groupby('B')['primary_mean'].mean().sort_index()
                plt.plot(means.index, means.values, marker='s', linewidth=2.4, label=model)
        plt.title(f'{dataset}: primary metric vs B')
        plt.xlabel('B value')
        plt.ylabel(f'Primary metric ({primary_metric})')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=8, frameon=True, ncol=2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f'{dataset}_primary_metric_vs_B.png'), dpi=300)
        plt.close()

# Plots phcb heatmaps.
def plot_phcb_heatmaps(summary: pd.DataFrame):
    sub = summary[summary['model'] == 'PHC-BCOS-GCN'].copy()
    if sub.empty:
        return
    for (dataset, gdf) in sub.groupby('dataset'):
        primary_metric = gdf['primary_metric'].iloc[0]
        for (metric_col, label) in [('primary_mean', f'Primary metric ({primary_metric})'), ('GAlign_mean', 'GAlign')]:
            pivot = gdf.pivot(index='B', columns='n', values=metric_col).sort_index().sort_index(axis=1)
            plt.figure(figsize=(8, 6))
            im = plt.imshow(pivot.values, aspect='auto', origin='lower')
            plt.colorbar(im, label=label)
            plt.xticks(range(len(pivot.columns)), [str(int(c)) for c in pivot.columns])
            plt.yticks(range(len(pivot.index)), [f'{float(b):.1f}' for b in pivot.index])
            plt.xlabel('PHM dimension n')
            plt.ylabel('B value')
            plt.title(f'{dataset} | PHC-Bcos-GCN heatmap: {label}')
            for i in range(pivot.shape[0]):
                for j in range(pivot.shape[1]):
                    val = pivot.values[i, j]
                    if not np.isnan(val):
                        plt.text(j, i, f'{val:.3f}', ha='center', va='center', fontsize=8)
            plt.tight_layout()
            safe_metric = metric_col.replace('_mean', '')
            plt.savefig(os.path.join(OUT_DIR, f'heatmap_PHCBcos_{dataset}_{safe_metric}.png'), dpi=300)
            plt.close()

# Plots alignment diagnostics.
def plot_alignment_diagnostics(summary: pd.DataFrame):
    if 'DecoderCancel_mean' not in summary.columns or 'GAlign_rowwise_mean' not in summary.columns:
        return
    plt.figure(figsize=(11, 7))
    for (model, gdf) in summary.groupby('model'):
        plt.scatter(gdf['DecoderCancel_mean'], gdf['GAlign_mean'], s=90, alpha=0.7, label=model)
    plt.xlabel('Decoder cancellation ratio ||sum rows(W)|| / sum ||row(W)||')
    plt.ylabel('Effective-direction GAlign')
    plt.title('GAlign diagnostic: decoder-row cancellation')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'diagnostic_GAlign_vs_decoder_cancellation.png'), dpi=300)
    plt.close()
    plt.figure(figsize=(11, 7))
    for (model, gdf) in summary.groupby('model'):
        plt.scatter(gdf['GAlign_rowwise_mean'], gdf['GAlign_mean'], s=90, alpha=0.7, label=model)
    plt.xlabel('Row-wise decoder alignment')
    plt.ylabel('Effective-direction GAlign')
    plt.title('Row-wise vs effective decoder alignment')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'diagnostic_rowwise_vs_effective_GAlign.png'), dpi=300)
    plt.close()

# Loads model from row.
def load_model_from_row(row, dataset, device):
    cfg = CONFIG[row['dataset']]
    model = build_model(model_name=row['model'], in_dim=dataset.num_features, hid=cfg['hid'], out_dim=cfg['out'], drop=cfg['drop'], n=None if pd.isna(row.get('n', np.nan)) else int(row['n']), B=None if pd.isna(row.get('B', np.nan)) else float(row['B'])).to(device)
    ckpt = torch.load(row['checkpoint'], map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model

# Edge embedding 2d.
@torch.no_grad()
def edge_embedding_2d(model: nn.Module, data, max_points=2500):
    model.eval()
    h = edge_representation(model, data).detach().cpu()
    y = data.edge_label.detach().cpu().numpy().astype(int)
    if h.size(0) > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(h.size(0), size=max_points, replace=False)
        h = h[idx]
        y = y[idx]
    h = h - h.mean(dim=0, keepdim=True)
    try:
        (U, S, V) = torch.pca_lowrank(h, q=2)
        emb = (h @ V[:, :2]).numpy()
    except Exception:
        (U, S, Vh) = torch.linalg.svd(h, full_matrices=False)
        emb = (h @ Vh[:2].T).numpy()
    return (emb, y)

# Makes link visualization plots.
def make_link_visualization_plots(df: pd.DataFrame, best: pd.DataFrame, datasets_cache: dict, device):
    out_dir = os.path.join(OUT_DIR, 'link_visualizations')
    os.makedirs(out_dir, exist_ok=True)
    for (_, best_row) in best.iterrows():
        dataset_name = best_row['dataset']
        candidates = df[(df['dataset'] == dataset_name) & (df['model'] == best_row['model']) & (df['seed'] == 0)].copy()
        if pd.isna(best_row.get('n', np.nan)):
            candidates = candidates[candidates['n'].isna()]
        else:
            candidates = candidates[candidates['n'] == best_row['n']]
        if pd.isna(best_row.get('B', np.nan)):
            candidates = candidates[candidates['B'].isna()]
        else:
            candidates = candidates[np.isclose(candidates['B'].astype(float), float(best_row['B']))]
        if candidates.empty:
            continue
        row = candidates.iloc[0]
        dataset = datasets_cache[dataset_name]
        (_, _, test_data) = make_split(dataset[0], seed=0, device=device)
        model = load_model_from_row(row, dataset, device)
        (y, scores) = predict_scores(model, test_data)
        tag = f"{dataset_name}_{row['model']}_B{safe_tag(None if pd.isna(row.get('B', np.nan)) else row['B'])}_n{safe_tag(None if pd.isna(row.get('n', np.nan)) else int(row['n']))}"
        plt.figure(figsize=(9, 6))
        plt.hist(scores[y == 0], bins=40, alpha=0.6, label='Negative edges', density=True)
        plt.hist(scores[y == 1], bins=40, alpha=0.6, label='Positive edges', density=True)
        plt.xlabel('Predicted link probability')
        plt.ylabel('Density')
        plt.title(f'Link score distribution | {dataset_name} | {safe_label(row)}')
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'link_score_hist_{tag}.png'), dpi=300)
        plt.close()
        order = np.argsort(-scores)
        top = order[:min(300, len(order))]
        plt.figure(figsize=(10, 6))
        x = np.arange(len(top))
        plt.scatter(x, scores[top], s=22, alpha=0.8, label='Top-ranked candidate links')
        pos_top = y[top] == 1
        if pos_top.any():
            plt.scatter(x[pos_top], scores[top][pos_top], s=45, marker='x', label='True positive in top rank')
        plt.xlabel('Rank among top predicted candidate links')
        plt.ylabel('Predicted link probability')
        plt.title(f'Top-ranked link predictions | {dataset_name} | {safe_label(row)}')
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'top_ranked_links_{tag}.png'), dpi=300)
        plt.close()
        (emb2d, y2d) = edge_embedding_2d(model, test_data)
        plt.figure(figsize=(8.5, 7))
        neg = y2d == 0
        pos = y2d == 1
        plt.scatter(emb2d[neg, 0], emb2d[neg, 1], s=12, alpha=0.45, label='Negative edges')
        plt.scatter(emb2d[pos, 0], emb2d[pos, 1], s=14, alpha=0.65, label='Positive edges')
        plt.xlabel('Edge representation component 1')
        plt.ylabel('Edge representation component 2')
        plt.title(f'2D edge representation | {dataset_name} | {safe_label(row)}')
        plt.grid(True, alpha=0.25)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'edge_rep_2d_{tag}.png'), dpi=300)
        plt.close()
        h = edge_representation(model, test_data)
        W = decoder_weight(model)
        w_eff = W.sum(dim=0)
        attr = torch.abs(h * w_eff.unsqueeze(0)).mean(dim=0).detach().cpu().numpy()
        top_idx = np.argsort(-attr)[:min(30, len(attr))]
        plt.figure(figsize=(11, 6))
        plt.bar(range(len(top_idx)), attr[top_idx])
        plt.xticks(range(len(top_idx)), [str(i) for i in top_idx], rotation=90, fontsize=9)
        plt.xlabel('Top edge-feature dimensions')
        plt.ylabel('Mean |h_edge × w_eff|')
        plt.title(f'Decoder attribution profile | {dataset_name} | {safe_label(row)}')
        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'decoder_attribution_topdims_{tag}.png'), dpi=300)
        plt.close()

# Fid+ and Fid- at each sparsity level.
@torch.no_grad()
def fidelity_sparsity_curve(model: nn.Module, data, fractions=None):
    if fractions is None:
        fractions = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9], dtype=float)
    model.eval()
    z = model.encode(data.x, data.edge_index)
    (src, dst) = data.edge_label_index
    h = z[src] * z[dst]
    W = decoder_weight(model)
    w_eff = W.sum(dim=0)
    base_logits = (h * w_eff.unsqueeze(0)).sum(dim=1)
    base_prob = torch.sigmoid(base_logits)
    attr = torch.abs(h * w_eff.unsqueeze(0))
    dim = h.size(1)
    curve = []
    for frac in fractions:
        k = int(round(float(frac) * dim))
        if k <= 0:
            masked_h = h
        else:
            idx = torch.topk(attr, k=min(k, dim), dim=1).indices
            mask = torch.ones_like(h)
            mask.scatter_(1, idx, 0.0)
            masked_h = h * mask
        masked_logits = (masked_h * w_eff.unsqueeze(0)).sum(dim=1)
        masked_prob = torch.sigmoid(masked_logits)
        fidelity = torch.abs(base_prob - masked_prob).mean().item()
        curve.append({'sparsity': float(frac), 'fidelity': fidelity})
    return pd.DataFrame(curve)

# Plots fidelity against sparsity.
def plot_fidelity_vs_sparsity(df: pd.DataFrame, best: pd.DataFrame, datasets_cache: dict, device):
    out_dir = os.path.join(OUT_DIR, 'fidelity_sparsity')
    os.makedirs(out_dir, exist_ok=True)
    all_curves = []
    for (dataset_name, dataset) in datasets_cache.items():
        plt.figure(figsize=(11, 7))
        for (_, best_row) in best[best['dataset'] == dataset_name].iterrows():
            candidates = df[(df['dataset'] == dataset_name) & (df['model'] == best_row['model']) & (df['seed'] == 0)].copy()
            if pd.isna(best_row.get('n', np.nan)):
                candidates = candidates[candidates['n'].isna()]
            else:
                candidates = candidates[candidates['n'] == best_row['n']]
            if pd.isna(best_row.get('B', np.nan)):
                candidates = candidates[candidates['B'].isna()]
            else:
                candidates = candidates[np.isclose(candidates['B'].astype(float), float(best_row['B']))]
            if candidates.empty:
                continue
            row = candidates.iloc[0]
            (_, _, test_data) = make_split(dataset[0], seed=0, device=device)
            model = load_model_from_row(row, dataset, device)
            curve = fidelity_sparsity_curve(model, test_data)
            curve['dataset'] = dataset_name
            curve['model'] = best_row['model']
            curve['n'] = best_row.get('n', np.nan)
            curve['B'] = best_row.get('B', np.nan)
            all_curves.append(curve)
            plt.plot(curve['sparsity'], curve['fidelity'], marker='o', linewidth=2.2, label=safe_label(best_row))
        plt.xlabel('Sparsity: fraction of top-attributed edge dimensions removed')
        plt.ylabel('Fidelity: mean absolute probability change')
        plt.title(f'{dataset_name}: fidelity vs sparsity')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=9, frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'fidelity_vs_sparsity_{dataset_name}.png'), dpi=300)
        plt.close()
    if all_curves:
        pd.concat(all_curves, ignore_index=True).to_csv(os.path.join(OUT_DIR, 'fidelity_sparsity_curves.csv'), index=False)

# Makes plots.
def make_plots(df: pd.DataFrame, summary: pd.DataFrame, best: pd.DataFrame, datasets_cache: dict, device):
    plot_alignment_vs_B(df, 'GAlign', 'merged_GAlign_vs_B.png')
    plot_alignment_vs_B(df, 'DAlign', 'merged_DAlign_vs_B.png')
    plot_phc_alignment_vs_n(df, 'GAlign', 'merged_GAlign_vs_n.png')
    plot_phc_alignment_vs_n(df, 'DAlign', 'merged_DAlign_vs_n.png')
    plot_best_params_vs_primary(best)
    plot_pareto_auc_params(best)
    plot_pareto_primary_params(best)
    plot_accuracy_vs_params_all(summary)
    plot_metric_vs_B(summary)
    plot_alignment_diagnostics(summary)
    plot_phcb_heatmaps(summary)
    plot_amazon_hits(best)
    make_link_visualization_plots(df, best, datasets_cache, device)
    plot_fidelity_vs_sparsity(df, best, datasets_cache, device)
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Output directory: {OUT_DIR}')
    print(f"Checkpoints directory: {os.path.join(OUT_DIR, 'checkpoints')}")
    all_rows = []
    datasets_cache = {}
    for dataset_name in DATASETS:
        cfg = CONFIG[dataset_name]
        dataset = load_dataset(dataset_name)
        datasets_cache[dataset_name] = dataset
        print('\n' + '=' * 90)
        print(f'Dataset: {dataset_name}')
        print(f'Config: {cfg}')
        print(f'num_features={dataset.num_features}')
        print('=' * 90)
        for grid_item in model_grid():
            rows = run_config(dataset_name, dataset, cfg, grid_item, device)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, 'all_results_partial.csv'), index=False)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT_DIR, 'all_results.csv'), index=False)
    (summary, best, compact) = make_summaries(df)
    summary.to_csv(os.path.join(OUT_DIR, 'summary_all_configs.csv'), index=False)
    best.to_csv(os.path.join(OUT_DIR, 'best_per_model_dataset.csv'), index=False)
    compact.to_csv(os.path.join(OUT_DIR, 'best_per_model_dataset_compact.csv'), index=False)
    make_plots(df, summary, best, datasets_cache, device)
    print('\nSaved:')
    print(f'1. {OUT_DIR}/all_results.csv')
    print(f'2. {OUT_DIR}/summary_all_configs.csv')
    print(f'3. {OUT_DIR}/best_per_model_dataset.csv')
    print(f'4. {OUT_DIR}/best_per_model_dataset_compact.csv')
    print(f'5. {OUT_DIR}/merged_GAlign_vs_B.png')
    print(f'6. {OUT_DIR}/merged_DAlign_vs_B.png')
    print(f'7. {OUT_DIR}/merged_GAlign_vs_n.png')
    print(f'8. {OUT_DIR}/merged_DAlign_vs_n.png')
    print(f'9. {OUT_DIR}/best_primary_vs_params.png')
    print(f'10. {OUT_DIR}/amazon_hits50_selected_configs.png')
    print(f'11. {OUT_DIR}/pareto_auc_vs_params_bubble_GAlign.png')
    print(f'12. {OUT_DIR}/pareto_primary_vs_params_bubble_GAlign.png')
    print(f'13. {OUT_DIR}/all_configs_auc_vs_params_bubble_GAlign.png')
    print(f'14. {OUT_DIR}/<dataset>_primary_metric_vs_B.png')
    print(f'15. {OUT_DIR}/heatmap_PHCBcos_<dataset>_<metric>.png')
    print(f'16. {OUT_DIR}/diagnostic_GAlign_vs_decoder_cancellation.png')
    print(f'17. {OUT_DIR}/diagnostic_rowwise_vs_effective_GAlign.png')
    print(f'18. {OUT_DIR}/link_visualizations/*.png')
    print(f'19. {OUT_DIR}/fidelity_sparsity/*.png')
    print(f'20. {OUT_DIR}/fidelity_sparsity_curves.csv')
    print('\nCompact best table:')
    print(compact.to_string(index=False))
