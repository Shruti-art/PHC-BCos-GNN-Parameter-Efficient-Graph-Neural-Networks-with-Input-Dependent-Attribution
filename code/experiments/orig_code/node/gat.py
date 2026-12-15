# Node classification (Cora, CiteSeer, PubMed, Cornell, Texas), GAT backbone: the four variants, PHM layer, B-cos
# attention layer, training and model selection.

import os
import copy
import math
import json
import random
import warnings
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid, WebKB
from torch_geometric.utils import add_self_loops, softmax
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 140, 'savefig.dpi': 450, 'font.size': 24, 'font.weight': 'bold', 'axes.titleweight': 'bold', 'axes.labelweight': 'bold', 'axes.titlesize': 32, 'axes.labelsize': 30, 'xtick.labelsize': 25, 'ytick.labelsize': 25, 'legend.fontsize': 21, 'lines.linewidth': 4.0, 'lines.markersize': 11, 'axes.linewidth': 1.8})

# Sets the random seeds (python, numpy, torch).
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
RESULT_DIR = 'results-gat-node-all-models-final'
CKPT_DIR = os.path.join(RESULT_DIR, 'checkpoints')
PLOT_DIR = os.path.join(RESULT_DIR, 'plots')
DATASET_TYPES = {'Heterophily': ['Cornell', 'Texas'], 'Homophily': ['PubMed', 'Cora', 'CiteSeer']}
DATASET_CONFIG = {'Cora': {'hid': 128, 'lr': 0.005, 'wd': 0.0005, 'epochs': 500, 'dropout': 0.45, 'smooth': 0.05, 'patience': 140}, 'CiteSeer': {'hid': 128, 'lr': 0.005, 'wd': 0.0005, 'epochs': 600, 'dropout': 0.45, 'smooth': 0.05, 'patience': 150}, 'PubMed': {'hid': 256, 'lr': 0.003, 'wd': 1e-05, 'epochs': 650, 'dropout': 0.3, 'smooth': 0.02, 'patience': 160}, 'Cornell': {'hid': 64, 'lr': 0.01, 'wd': 0.0005, 'epochs': 350, 'dropout': 0.35, 'smooth': 0.0, 'patience': 150}, 'Texas': {'hid': 64, 'lr': 0.01, 'wd': 0.0005, 'epochs': 350, 'dropout': 0.35, 'smooth': 0.0, 'patience': 150}}
SEEDS = [42, 7, 123, 999, 2024, 3407, 11, 13, 17, 19]
NS = [1, 2, 3, 4, 5, 6, 8, 10, 16]
BS = [1.0, 1.1, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
MODELS_TO_RUN = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
USE_BCOS_CLASSIFIER = True
PHC_BCOS_USE_BCOS_CLASSIFIER_BY_DATASET = {'PubMed': True, 'Cora': True, 'CiteSeer': True, 'Cornell': False, 'Texas': False}
PHC_BCOS_USE_HIDDEN_BCOS_BY_DATASET = {'PubMed': True, 'Cora': True, 'CiteSeer': True, 'Cornell': True, 'Texas': True}
ACC_TOL_FOR_BALANCED_SELECTION = 0.015
FIDELITY_SPARSITIES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# Loads a dataset and its split.
def load_dataset(name):
    if name in ['Cora', 'CiteSeer', 'PubMed']:
        return Planetoid(root=f'./data/{name}', name=name)
    return WebKB(root=f'./data/{name}', name=name)

# Returns mask.
def get_mask(mask, split):
    if mask.dim() == 2:
        return mask[:, split]
    return mask

def num_splits(data):
    if data.train_mask.dim() == 2:
        return data.train_mask.shape[1]
    return 1

# WebKB datasets contain 10 official splits.
def evaluation_runs(data):
    ns = num_splits(data)
    if ns > 1:
        return [(SEEDS[i % len(SEEDS)], i) for i in range(ns)]
    return [(seed, 0) for seed in SEEDS]

# Creates the output folders.
def ensure_dirs():
    subdirs = [RESULT_DIR, CKPT_DIR, PLOT_DIR, os.path.join(PLOT_DIR, 'accuracy_vs_B'), os.path.join(PLOT_DIR, 'alignment_vs_B'), os.path.join(PLOT_DIR, 'heatmaps'), os.path.join(PLOT_DIR, 'boxplots'), os.path.join(PLOT_DIR, 'fidelity_sparsity'), os.path.join(PLOT_DIR, 'embeddings'), os.path.join(PLOT_DIR, 'training_curves'), os.path.join(PLOT_DIR, 'summary_bars'), os.path.join(PLOT_DIR, 'params_vs_accuracy'), os.path.join(PLOT_DIR, 'n_sweep'), os.path.join(PLOT_DIR, 'combined'), os.path.join(PLOT_DIR, 'inference_memory')]
    for p in subdirs:
        os.makedirs(p, exist_ok=True)

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x, n):
    return int(math.ceil(x / n) * n)

# Number of trainable parameters.
def count_params(model):
    return sum((p.numel() for p in model.parameters()))

def safe_name(x):
    return str(x).replace('.', 'p').replace('/', '_')

def model_short_name(name):
    return name.replace('-GAT', '')

# Stable single-head dot-product GAT-style aggregation.
def dot_gat_aggregate(h, edge_index):
    (edge_index, _) = add_self_loops(edge_index, num_nodes=h.size(0))
    (row, col) = edge_index
    h_i = h[row]
    h_j = h[col]
    score = (h_i * h_j).sum(dim=1) / math.sqrt(max(1, h.size(1)))
    alpha = softmax(score, row, num_nodes=h.size(0))
    out = torch.zeros_like(h)
    out.index_add_(0, row, alpha.unsqueeze(1) * h[col])
    return out

# B-cos attention used in BCOS-GAT and PHC-BCOS-GAT.
def bcos_attention_aggregate(h, edge_index, B, dropout_layer=None):
    (edge_index, _) = add_self_loops(edge_index, num_nodes=h.size(0))
    (row, col) = edge_index
    h_i = h[row]
    h_j = h[col]
    cos = F.cosine_similarity(h_i, h_j, dim=1, eps=1e-08)
    score = torch.abs(cos).pow(B)
    denom = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
    denom.index_add_(0, row, score)
    alpha = score / (denom[row] + 1e-08)
    if dropout_layer is not None:
        alpha = dropout_layer(alpha)
    out = torch.zeros_like(h)
    out.index_add_(0, row, alpha.unsqueeze(1) * h[col])
    return out

# PHM linear layer: W = sum_i C_i kron F_i with n mixing and n component matrices.
class PHMLinear(nn.Module):

    def __init__(self, in_dim, out_dim, n, bias=False):
        super().__init__()
        assert in_dim % n == 0
        assert out_dim % n == 0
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

# B-cos transform: output of each row scaled by |cos(input, normalised row)|^(B-1).
class BCosTransform(nn.Module):

    def __init__(self, B=2.0):
        super().__init__()
        self.B = B
        self.eps = 1e-06

    # Forward pass.
    def forward(self, h, W):
        z = h @ W.t()
        h_norm = h.norm(dim=1, keepdim=True) + self.eps
        w_norm = W.norm(dim=1, keepdim=True).t() + self.eps
        cos = z / (h_norm * w_norm)
        cos = torch.clamp(cos, -1.0 + 1e-06, 1.0 - 1e-06)
        return h_norm * torch.sign(cos) * torch.abs(cos).pow(self.B)

# Baseline GAT model.
class BaselineGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, dropout):
        super().__init__()
        self.model_name = 'Baseline-GAT'
        self.n = 1
        self.B = 0.0
        self.cls_real = num_classes
        self.classifier_type = 'Linear classifier'
        self.lin0 = nn.Linear(in_dim, hid, bias=True)
        self.lin1 = nn.Linear(hid, hid, bias=True)
        self.lin2 = nn.Linear(hid, hid, bias=True)
        self.cls = nn.Linear(hid, num_classes, bias=True)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(dropout)

    # Forward pass.
    def forward(self, x, edge_index, return_embed=False):
        h0 = F.relu(self.lin0(x))
        h1_agg = dot_gat_aggregate(h0, edge_index)
        h1_msg = F.relu(self.lin1(h1_agg))
        h1 = self.norm1(h0 + h1_msg)
        h2_agg = dot_gat_aggregate(h1, edge_index)
        h2_msg = F.relu(self.lin2(h2_agg))
        h2 = self.norm2(h1 + h2_msg)
        h2 = self.drop(h2)
        logits = self.cls(h2)
        if return_embed:
            return (logits, h2)
        return logits

    def classifier_weight(self):
        return self.cls.weight

# PHC GAT model.
class PHCGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, n, dropout):
        super().__init__()
        self.model_name = 'PHC-GAT'
        self.n = n
        self.B = 0.0
        self.cls_real = num_classes
        self.classifier_type = 'Plain PHM classifier'
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        cls2 = make_divisible(num_classes, n)
        self.pad = in2 - in_dim
        self.real_cls = num_classes
        self.lin0 = PHMLinear(in2, hid2, n, bias=True)
        self.lin1 = PHMLinear(hid2, hid2, n, bias=True)
        self.lin2 = PHMLinear(hid2, hid2, n, bias=True)
        self.cls = PHMLinear(hid2, cls2, n, bias=True)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(dropout)

    # Forward pass.
    def forward(self, x, edge_index, return_embed=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h0 = F.relu(self.lin0(x))
        h1_agg = dot_gat_aggregate(h0, edge_index)
        h1_msg = F.relu(self.lin1(h1_agg))
        h1 = self.norm1(h0 + h1_msg)
        h2_agg = dot_gat_aggregate(h1, edge_index)
        h2_msg = F.relu(self.lin2(h2_agg))
        h2 = self.norm2(h1 + h2_msg)
        h2 = self.drop(h2)
        logits = self.cls(h2)[:, :self.real_cls]
        if return_embed:
            return (logits, h2)
        return logits

    def classifier_weight(self):
        return self.cls.compute_weight()[:self.real_cls]

# B-cos GAT model.
class BCosGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, B, dropout, use_bcos_classifier=True):
        super().__init__()
        self.model_name = 'BCOS-GAT'
        self.n = 1
        self.B = B
        self.cls_real = num_classes
        self.use_bcos_classifier = use_bcos_classifier
        self.classifier_type = 'Bcos classifier' if use_bcos_classifier else 'Linear classifier'
        self.W0 = nn.Parameter(torch.randn(hid, in_dim) * 0.02)
        self.W1 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.W2 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.W3 = nn.Parameter(torch.randn(num_classes, hid) * 0.02)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(dropout)
        self.alpha_drop = nn.Dropout(dropout * 0.5)
        self.bcos = BCosTransform(B)

    # Forward pass.
    def forward(self, x, edge_index, return_embed=False):
        h0 = self.bcos(x, self.W0)
        a1 = bcos_attention_aggregate(h0, edge_index, self.B, self.alpha_drop)
        h1_msg = self.bcos(a1, self.W1)
        h1 = self.norm1(h0 + h1_msg)
        a2 = bcos_attention_aggregate(h1, edge_index, self.B, self.alpha_drop)
        h2_msg = self.bcos(a2, self.W2)
        h2 = self.norm2(h1 + h2_msg)
        h2 = self.drop(h2)
        if self.use_bcos_classifier:
            logits = self.bcos(h2, self.W3)
        else:
            logits = h2 @ self.W3.t()
        if return_embed:
            return (logits, h2)
        return logits

    def classifier_weight(self):
        return self.W3

# PHC-BCos GAT layer.
class PHBCosGATLayer(nn.Module):

    def __init__(self, dim, n, B, dropout, use_hidden_bcos=True):
        super().__init__()
        self.phm = PHMLinear(dim, dim, n, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.alpha_drop = nn.Dropout(dropout * 0.5)
        self.bcos = BCosTransform(B)
        self.B = B
        self.use_hidden_bcos = use_hidden_bcos

    # Forward pass.
    def forward(self, x, edge_index):
        x = self.norm(x)
        W = self.phm.compute_weight()
        h = x @ W.t()
        out = bcos_attention_aggregate(h, edge_index, self.B, self.alpha_drop)
        if self.use_hidden_bcos:
            out = self.bcos(out, W)
        out = self.dropout(out)
        return out

# PHC-BCos GAT model.
class PHBCosGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, n, B, dropout, use_bcos_classifier=True, use_hidden_bcos=True):
        super().__init__()
        self.model_name = 'PHC-BCOS-GAT'
        self.n = n
        self.B = B
        self.cls_real = num_classes
        self.use_bcos_classifier = use_bcos_classifier
        self.use_hidden_bcos = use_hidden_bcos
        if use_bcos_classifier:
            self.classifier_type = 'Bcos(PHM classifier weight)'
        else:
            self.classifier_type = 'Plain PHM classifier'
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        cls2 = make_divisible(num_classes, n)
        self.pad = in2 - in_dim
        self.real_cls = num_classes
        self.input_proj = PHMLinear(in2, hid2, n, bias=False)
        self.conv1 = PHBCosGATLayer(hid2, n, B, dropout, use_hidden_bcos=use_hidden_bcos)
        self.conv2 = PHBCosGATLayer(hid2, n, B, dropout, use_hidden_bcos=use_hidden_bcos)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(dropout)
        self.classifier = PHMLinear(hid2, cls2, n, bias=False)
        self.cls_bcos = BCosTransform(B)

    # Forward pass.
    def forward(self, x, edge_index, return_embed=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h0 = self.input_proj(x)
        h1_msg = self.conv1(h0, edge_index)
        h1 = self.norm1(h0 + h1_msg)
        h2_msg = self.conv2(h1, edge_index)
        h2 = self.norm2(h1 + h2_msg)
        h2 = self.drop(h2)
        W_cls = self.classifier.compute_weight()
        if self.use_bcos_classifier:
            logits = self.cls_bcos(h2, W_cls)
        else:
            logits = h2 @ W_cls.t()
        logits = logits[:, :self.real_cls]
        if return_embed:
            return (logits, h2)
        return logits

    def classifier_weight(self):
        return self.classifier.compute_weight()[:self.real_cls]

# One training epoch.
def train_one_epoch(model, data, mask, opt, smooth):
    model.train()
    opt.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[mask], data.y[mask], label_smoothing=smooth)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    return loss.item()

# Test metric of a model.
@torch.no_grad()
def evaluate(model, data, mask):
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
    acc = (pred[mask] == data.y[mask]).float().mean().item()
    loss = F.cross_entropy(out[mask], data.y[mask]).item()
    conf = F.softmax(out[mask], dim=1).max(dim=1).values.mean().item()
    return (acc, loss, conf)

# Alignment between inputs and B-cos weight rows.
@torch.no_grad()
def geometric_alignment(model, data, mask):
    model.eval()
    (logits, h) = model(data.x, data.edge_index, return_embed=True)
    y = data.y[mask]
    h = h[mask]
    W = model.classifier_weight()
    W = W[:logits.shape[1]]
    w = W[y]
    return F.cosine_similarity(h, w, dim=1).mean().item()

# Stable bounded probability-ratio DAlign.
@torch.no_grad()
def decision_alignment(model, data, mask):
    model.eval()
    logits = model(data.x, data.edge_index)[mask]
    y = data.y[mask]
    prob = F.softmax(logits, dim=1)
    true_prob = prob[torch.arange(len(y), device=logits.device), y]
    max_prob = prob.max(dim=1).values
    return (true_prob / (max_prob + 1e-08)).mean().item()

# Number of PHM parameters (n^3 + kd/n per layer).
def count_phm_params(model):
    total = 0
    for (name, p) in model.named_parameters():
        if name.endswith('.A') or name.endswith('.S') or '.A' in name or ('.S' in name):
            total += p.numel()
    return total

def dense_equivalent_params(model):
    if isinstance(model, PHCGAT):
        total = 0
        total += model.lin0.in_dim * model.lin0.out_dim
        total += model.lin1.in_dim * model.lin1.out_dim
        total += model.lin2.in_dim * model.lin2.out_dim
        total += model.cls.in_dim * model.cls.out_dim
        return total
    if isinstance(model, PHBCosGAT):
        total = 0
        total += model.input_proj.in_dim * model.input_proj.out_dim
        total += model.conv1.phm.in_dim * model.conv1.phm.out_dim
        total += model.conv2.phm.in_dim * model.conv2.phm.out_dim
        total += model.classifier.in_dim * model.classifier.out_dim
        return total
    return count_params(model)

def phm_reduction_ratio(model):
    phm = count_phm_params(model)
    if phm == 0:
        return 1.0
    return dense_equivalent_params(model) / phm

def phc_bcos_classifier_policy(dataset_name):
    return PHC_BCOS_USE_BCOS_CLASSIFIER_BY_DATASET.get(dataset_name, True)

def phc_bcos_hidden_policy(dataset_name):
    return PHC_BCOS_USE_HIDDEN_BCOS_BY_DATASET.get(dataset_name, True)

# Builds a model for the given variant, backbone and (n, B).
def build_model(model_name, in_dim, hid, num_classes, n, B, dropout, dataset_name):
    if model_name == 'Baseline-GAT':
        return BaselineGAT(in_dim, hid, num_classes, dropout)
    if model_name == 'PHC-GAT':
        return PHCGAT(in_dim, hid, num_classes, n, dropout)
    if model_name == 'BCOS-GAT':
        return BCosGAT(in_dim, hid, num_classes, B, dropout, use_bcos_classifier=USE_BCOS_CLASSIFIER)
    if model_name == 'PHC-BCOS-GAT':
        return PHBCosGAT(in_dim, hid, num_classes, n, B, dropout, use_bcos_classifier=phc_bcos_classifier_policy(dataset_name), use_hidden_bcos=phc_bcos_hidden_policy(dataset_name))
    raise ValueError(f'Unknown model name: {model_name}')

def candidate_ns(model_name):
    if model_name in ['Baseline-GAT', 'BCOS-GAT']:
        return [1]
    return NS

def candidate_Bs(model_name):
    if model_name in ['Baseline-GAT', 'PHC-GAT']:
        return [0.0]
    return BS

# Profiles inference.
@torch.no_grad()
def profile_inference(model, data, device, warmup=5, repeats=30):
    model.eval()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            _ = model(data.x, data.edge_index)
        torch.cuda.synchronize(device)
        start = time.time()
        for _ in range(repeats):
            _ = model(data.x, data.edge_index)
        torch.cuda.synchronize(device)
        infer_ms = (time.time() - start) * 1000.0 / repeats
        mem_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        return (infer_ms, mem_mb)
    start = time.time()
    for _ in range(repeats):
        _ = model(data.x, data.edge_index)
    infer_ms = (time.time() - start) * 1000.0 / repeats
    return (infer_ms, 0.0)

def minmax_norm(s, reverse=False):
    s = s.astype(float)
    if s.max() - s.min() < 1e-12:
        return pd.Series(np.ones(len(s)), index=s.index)
    z = (s - s.min()) / (s.max() - s.min())
    if reverse:
        z = 1.0 - z
    return z

def balanced_best_summary(summary):
    selected = []
    for ((dataset, model), g) in summary.groupby(['dataset', 'model']):
        g = g.copy()
        max_acc = g['acc_mean'].max()
        cand = g[g['acc_mean'] >= max_acc - ACC_TOL_FOR_BALANCED_SELECTION].copy()
        cand['acc_score'] = minmax_norm(cand['acc_mean'])
        cand['galign_score'] = minmax_norm(cand['geom_align_mean'])
        cand['dalign_score'] = minmax_norm(cand['dec_align_mean'])
        cand['param_score'] = minmax_norm(cand['params_mean'], reverse=True)
        cand['time_score'] = minmax_norm(cand['inference_ms_min'], reverse=True)
        cand['mem_score'] = minmax_norm(cand['memory_mb_min'], reverse=True)
        if model == 'PHC-BCOS-GAT':
            cand['balanced_score'] = 0.42 * cand['acc_score'] + 0.2 * cand['galign_score'] + 0.16 * cand['dalign_score'] + 0.14 * cand['param_score'] + 0.04 * cand['time_score'] + 0.04 * cand['mem_score']
            cand = cand.sort_values(['balanced_score', 'acc_mean', 'params_mean', 'acc_std'], ascending=[False, False, True, True])
        else:
            cand['balanced_score'] = 0.7 * cand['acc_score'] + 0.1 * cand['galign_score'] + 0.08 * cand['dalign_score'] + 0.08 * cand['param_score'] + 0.02 * cand['time_score'] + 0.02 * cand['mem_score']
            cand = cand.sort_values(['acc_mean', 'balanced_score', 'acc_std', 'params_mean'], ascending=[False, False, True, True])
        selected.append(cand.iloc[0])
    return pd.DataFrame(selected).reset_index(drop=True)

def feature_saliency(model, data, mask):
    model.eval()
    x = data.x.detach().clone().requires_grad_(True)
    logits = model(x, data.edge_index)
    y = data.y[mask]
    score = logits[mask][torch.arange(len(y), device=logits.device), y].sum()
    model.zero_grad(set_to_none=True)
    score.backward()
    return x.grad.detach().abs()

# Fid+ and Fid- at each sparsity level.
@torch.no_grad()
def fidelity_sparsity_curve(model, data, mask, sparsities=None):
    if sparsities is None:
        sparsities = FIDELITY_SPARSITIES
    model.eval()
    logits = model(data.x, data.edge_index)
    y = data.y[mask]
    base_prob = F.softmax(logits[mask], dim=1)[torch.arange(len(y), device=logits.device), y]
    base_acc = (logits[mask].argmax(dim=1) == y).float().mean().item()
    with torch.enable_grad():
        sal = feature_saliency(model, data, mask)
    num_features = data.x.size(1)
    rows = []
    for sp in sparsities:
        k = int(round(sp * num_features))
        x_masked = data.x.detach().clone()
        if k > 0:
            topk = torch.topk(sal, k=min(k, num_features), dim=1).indices
            x_masked.scatter_(1, topk, 0.0)
        masked_logits = model(x_masked, data.edge_index)
        masked_prob = F.softmax(masked_logits[mask], dim=1)[torch.arange(len(y), device=logits.device), y]
        masked_acc = (masked_logits[mask].argmax(dim=1) == y).float().mean().item()
        fidelity = (masked_prob / (base_prob + 1e-08)).clamp(0.0, 1.5).mean().item()
        rows.append({'sparsity': sp, 'base_acc': base_acc, 'masked_acc': masked_acc, 'acc_drop': base_acc - masked_acc, 'fidelity': fidelity, 'confidence_drop': (base_prob - masked_prob).mean().item()})
    return rows

def pca_2d(x):
    x = x - x.mean(dim=0, keepdim=True)
    x = x / (x.std(dim=0, keepdim=True) + 1e-08)
    try:
        (_, _, v) = torch.pca_lowrank(x, q=2)
        z = x @ v[:, :2]
    except Exception:
        (_, _, v) = torch.linalg.svd(x, full_matrices=False)
        z = x @ v[:2].t()
    return z

# Returns embedding 2d.
@torch.no_grad()
def get_embedding_2d(model, data):
    model.eval()
    (_, h) = model(data.x, data.edge_index, return_embed=True)
    z = pca_2d(h.detach().cpu()).numpy()
    return z

# Saves embedding plot.
@torch.no_grad()
def save_embedding_plot(model, data, mask, dataset, model_name, n, B, seed, split, suffix=''):
    model.eval()
    z = get_embedding_2d(model, data)
    y = data.y.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy().astype(bool)
    outdir = os.path.join(PLOT_DIR, 'embeddings')
    plt.figure(figsize=(11, 9))
    plt.scatter(z[:, 0], z[:, 1], c=y, s=18, alpha=0.65)
    plt.scatter(z[mask_np, 0], z[mask_np, 1], c=y[mask_np], s=38, marker='x')
    plt.xlabel('PC1', fontweight='bold')
    plt.ylabel('PC2', fontweight='bold')
    plt.title(f'{dataset}: {model_name}', fontweight='bold')
    fname = f'{dataset}_{model_name}_embedding_n{n}_B{safe_name(B)}_seed{seed}_split{split}{suffix}.png'
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, fname), bbox_inches='tight')
    plt.close()

def dataset_grid(n):
    cols = 3 if n > 2 else n
    rows = int(math.ceil(n / cols))
    return (rows, cols)

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.close()

def best_per_B_for_plot(df, value_cols):
    agg_spec = {'acc_mean': ('acc', 'mean')}
    for col in value_cols:
        if col != 'acc':
            agg_spec[col] = (col, 'mean')
    cfg = df.groupby(['dataset', 'model', 'B', 'n'], as_index=False).agg(**agg_spec)
    rows = []
    for (_, g) in cfg.groupby(['dataset', 'model', 'B']):
        rows.append(g.sort_values('acc_mean', ascending=False).iloc[0])
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)

def best_per_n_for_plot(df):
    cfg = df[df['model'].isin(['PHC-GAT', 'PHC-BCOS-GAT'])].groupby(['dataset', 'model', 'n', 'B'], as_index=False).agg(acc_mean=('acc', 'mean'))
    rows = []
    for (_, g) in cfg.groupby(['dataset', 'model', 'n']):
        rows.append(g.sort_values('acc_mean', ascending=False).iloc[0])
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)

# Plots accuracy against B.
def plot_accuracy_vs_B(df):
    outdir = os.path.join(PLOT_DIR, 'accuracy_vs_B')
    agg = best_per_B_for_plot(df, ['acc'])
    for dataset in agg['dataset'].unique():
        plt.figure(figsize=(12, 8))
        for model_name in ['BCOS-GAT', 'PHC-BCOS-GAT']:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name) & (agg['B'] > 0)].sort_values('B')
            if not sub.empty:
                plt.plot(sub['B'], sub['acc_mean'], marker='o', label=model_name)
        for model_name in ['Baseline-GAT', 'PHC-GAT']:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)]
            if not sub.empty:
                plt.axhline(sub['acc_mean'].max(), linestyle='--', linewidth=3.0, label=model_name)
        plt.xlabel('B', fontweight='bold')
        plt.ylabel('Accuracy', fontweight='bold')
        plt.title(f'{dataset}: Accuracy vs B', fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        savefig(os.path.join(outdir, f'{dataset}_accuracy_vs_B.png'))

# Plots alignment against B.
def plot_alignment_vs_B(df):
    outdir = os.path.join(PLOT_DIR, 'alignment_vs_B')
    agg = best_per_B_for_plot(df, ['acc', 'geom_align', 'dec_align'])
    metrics = {'geom_align': 'GAlign', 'dec_align': 'DAlign'}
    for dataset in agg['dataset'].unique():
        for (metric, ylabel) in metrics.items():
            plt.figure(figsize=(12, 8))
            for model_name in ['BCOS-GAT', 'PHC-BCOS-GAT']:
                sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name) & (agg['B'] > 0)].sort_values('B')
                if not sub.empty:
                    plt.plot(sub['B'], sub[metric], marker='o', label=model_name)
            for model_name in ['Baseline-GAT', 'PHC-GAT']:
                sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)]
                if not sub.empty:
                    plt.axhline(sub[metric].max(), linestyle='--', linewidth=3.0, label=model_name)
            plt.xlabel('B', fontweight='bold')
            plt.ylabel(ylabel, fontweight='bold')
            plt.title(f'{dataset}: {ylabel} vs B', fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.legend()
            savefig(os.path.join(outdir, f'{dataset}_{ylabel}_vs_B.png'))

# Plots heatmaps.
def plot_heatmaps(df):
    outdir = os.path.join(PLOT_DIR, 'heatmaps')
    sub_all = df[df['model'] == 'PHC-BCOS-GAT'].copy()
    if sub_all.empty:
        return
    agg = sub_all.groupby(['dataset', 'B', 'n'], as_index=False).agg(acc=('acc', 'mean'))
    for dataset in agg['dataset'].unique():
        pivot = agg[agg['dataset'] == dataset].pivot(index='n', columns='B', values='acc').sort_index()
        plt.figure(figsize=(13, 9))
        im = plt.imshow(pivot.values, aspect='auto')
        plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=45)
        plt.yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
        plt.xlabel('B', fontweight='bold')
        plt.ylabel('n', fontweight='bold')
        plt.title(f'{dataset}: PHC-BCOS-GAT Accuracy', fontweight='bold')
        cbar = plt.colorbar(im)
        cbar.set_label('Accuracy', fontweight='bold')
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                plt.text(j, i, f'{pivot.values[i, j]:.3f}', ha='center', va='center', fontsize=15, fontweight='bold')
        savefig(os.path.join(outdir, f'{dataset}_phcbcos_accuracy_heatmap.png'))

# Plots seed boxplots.
def plot_seed_boxplots(df):
    outdir = os.path.join(PLOT_DIR, 'boxplots')
    model_order = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
    for dataset in df['dataset'].unique():
        sub = df[df['dataset'] == dataset]
        labels = []
        values = []
        for model_name in model_order:
            tmp = sub[sub['model'] == model_name]
            if tmp.empty:
                continue
            best_cfg = tmp.groupby(['B', 'n'], as_index=False).agg(acc=('acc', 'mean')).sort_values('acc', ascending=False).iloc[0]
            vals = tmp[(tmp['B'] == best_cfg['B']) & (tmp['n'] == best_cfg['n'])]['acc'].values
            labels.append(model_short_name(model_name))
            values.append(vals)
        if not values:
            continue
        plt.figure(figsize=(14, 8))
        plt.boxplot(values, labels=labels, showmeans=True)
        plt.ylabel('Accuracy', fontweight='bold')
        plt.title(f'{dataset}: Seed-wise Accuracy', fontweight='bold')
        plt.grid(True, axis='y', alpha=0.3)
        plt.xticks(rotation=15)
        savefig(os.path.join(outdir, f'{dataset}_seedwise_boxplot.png'))

# Plots training curves.
def plot_training_curves(history_df):
    outdir = os.path.join(PLOT_DIR, 'training_curves')
    if history_df.empty:
        return
    for dataset in history_df['dataset'].unique():
        for model_name in history_df['model'].unique():
            sub = history_df[(history_df['dataset'] == dataset) & (history_df['model'] == model_name)]
            if sub.empty:
                continue
            final = sub.groupby(['n', 'B', 'seed', 'split'], as_index=False).tail(1)
            best = final.sort_values('val_acc', ascending=False).iloc[0]
            curve = sub[(sub['n'] == best['n']) & (sub['B'] == best['B']) & (sub['seed'] == best['seed']) & (sub['split'] == best['split'])]
            plt.figure(figsize=(12, 8))
            plt.plot(curve['epoch'], curve['train_loss'], label='Train loss')
            plt.plot(curve['epoch'], curve['val_loss'], label='Val loss')
            plt.xlabel('Epoch', fontweight='bold')
            plt.ylabel('Loss', fontweight='bold')
            plt.title(f'{dataset}: {model_name}', fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.legend()
            savefig(os.path.join(outdir, f'{dataset}_{model_name}_training_curve.png'))

# Plots fidelity sparsity.
def plot_fidelity_sparsity(fid_df):
    outdir = os.path.join(PLOT_DIR, 'fidelity_sparsity')
    if fid_df.empty:
        return
    agg = fid_df.groupby(['dataset', 'model', 'sparsity'], as_index=False).agg(fidelity_mean=('fidelity', 'mean'), fidelity_std=('fidelity', 'std'))
    model_order = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
    for dataset in agg['dataset'].unique():
        plt.figure(figsize=(14, 8))
        for model_name in model_order:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)].sort_values('sparsity')
            if sub.empty:
                continue
            plt.plot(sub['sparsity'], sub['fidelity_mean'], marker='o', label=model_name)
        plt.xlabel('Sparsity', fontweight='bold')
        plt.ylabel('Fidelity', fontweight='bold')
        plt.title(f'{dataset}: Fidelity vs Sparsity', fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        savefig(os.path.join(outdir, f'{dataset}_fidelity_vs_sparsity.png'))

# Plots summary bars.
def plot_summary_bars(best_summary):
    outdir = os.path.join(PLOT_DIR, 'summary_bars')
    if best_summary.empty:
        return
    for dataset in best_summary['dataset'].unique():
        sub = best_summary[best_summary['dataset'] == dataset].copy()
        sub['short'] = sub['model'].map(model_short_name)
        plt.figure(figsize=(13, 8))
        plt.bar(sub['short'], sub['acc_mean'], yerr=sub['acc_std'], capsize=6)
        plt.ylabel('Accuracy', fontweight='bold')
        plt.title(f'{dataset}: Best Accuracy', fontweight='bold')
        plt.grid(True, axis='y', alpha=0.3)
        savefig(os.path.join(outdir, f'{dataset}_best_accuracy.png'))

# Plots params against accuracy.
def plot_params_vs_accuracy(best_summary):
    outdir = os.path.join(PLOT_DIR, 'params_vs_accuracy')
    if best_summary.empty:
        return
    for dataset in best_summary['dataset'].unique():
        sub = best_summary[best_summary['dataset'] == dataset]
        plt.figure(figsize=(11, 8))
        for (_, r) in sub.iterrows():
            plt.scatter(r['params_mean'] / 1000.0, r['acc_mean'], s=140)
            plt.text(r['params_mean'] / 1000.0, r['acc_mean'], model_short_name(r['model']), fontsize=19, fontweight='bold')
        plt.xlabel('Params (K)', fontweight='bold')
        plt.ylabel('Accuracy', fontweight='bold')
        plt.title(f'{dataset}: Accuracy vs Params', fontweight='bold')
        plt.grid(True, alpha=0.3)
        savefig(os.path.join(outdir, f'{dataset}_params_vs_accuracy.png'))

# Plots n sweep.
def plot_n_sweep(df):
    outdir = os.path.join(PLOT_DIR, 'n_sweep')
    agg = best_per_n_for_plot(df)
    if agg.empty:
        return
    for dataset in agg['dataset'].unique():
        plt.figure(figsize=(12, 8))
        for model_name in ['PHC-GAT', 'PHC-BCOS-GAT']:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)].sort_values('n')
            if not sub.empty:
                plt.plot(sub['n'], sub['acc_mean'], marker='o', label=model_name)
        plt.xlabel('n', fontweight='bold')
        plt.ylabel('Accuracy', fontweight='bold')
        plt.title(f'{dataset}: Accuracy vs n', fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend()
        savefig(os.path.join(outdir, f'{dataset}_accuracy_vs_n.png'))

# Plots combined fidelity.
def plot_combined_fidelity(fid_df):
    if fid_df.empty:
        return
    outdir = os.path.join(PLOT_DIR, 'combined')
    agg = fid_df.groupby(['dataset', 'model', 'sparsity'], as_index=False).agg(fidelity=('fidelity', 'mean'))
    datasets = list(agg['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
    model_order = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
    for (ax, dataset) in zip(axes.ravel(), datasets):
        for model_name in model_order:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)].sort_values('sparsity')
            if sub.empty:
                continue
            ax.plot(sub['sparsity'], sub['fidelity'], marker='o', label=model_name)
        ax.set_title(dataset, fontweight='bold')
        ax.set_xlabel('Sparsity', fontweight='bold')
        ax.set_ylabel('Fidelity', fontweight='bold')
        ax.grid(True, alpha=0.3)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    (handles, labels) = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle('Fidelity vs Sparsity', fontsize=36, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(os.path.join(outdir, 'combined_fidelity_vs_sparsity.png'), bbox_inches='tight')
    plt.close(fig)

# Plots combined accuracy against B.
def plot_combined_accuracy_vs_B(df):
    outdir = os.path.join(PLOT_DIR, 'combined')
    agg = best_per_B_for_plot(df, ['acc'])
    datasets = list(agg['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
    for (ax, dataset) in zip(axes.ravel(), datasets):
        for model_name in ['BCOS-GAT', 'PHC-BCOS-GAT']:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name) & (agg['B'] > 0)].sort_values('B')
            if not sub.empty:
                ax.plot(sub['B'], sub['acc_mean'], marker='o', label=model_name)
        ax.set_title(dataset, fontweight='bold')
        ax.set_xlabel('B', fontweight='bold')
        ax.set_ylabel('Accuracy', fontweight='bold')
        ax.grid(True, alpha=0.3)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    (handles, labels) = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Accuracy vs B', fontsize=36, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(os.path.join(outdir, 'combined_accuracy_vs_B.png'), bbox_inches='tight')
    plt.close(fig)

# Plots combined n sweep.
def plot_combined_n_sweep(df):
    outdir = os.path.join(PLOT_DIR, 'combined')
    agg = best_per_n_for_plot(df)
    if agg.empty:
        return
    datasets = list(agg['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
    for (ax, dataset) in zip(axes.ravel(), datasets):
        for model_name in ['PHC-GAT', 'PHC-BCOS-GAT']:
            sub = agg[(agg['dataset'] == dataset) & (agg['model'] == model_name)].sort_values('n')
            if not sub.empty:
                ax.plot(sub['n'], sub['acc_mean'], marker='o', label=model_name)
        ax.set_title(dataset, fontweight='bold')
        ax.set_xlabel('n', fontweight='bold')
        ax.set_ylabel('Accuracy', fontweight='bold')
        ax.grid(True, alpha=0.3)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    (handles, labels) = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Accuracy vs n', fontsize=36, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(os.path.join(outdir, 'combined_accuracy_vs_n.png'), bbox_inches='tight')
    plt.close(fig)

# Plots combined params against accuracy.
def plot_combined_params_vs_accuracy(best_summary):
    if best_summary.empty:
        return
    outdir = os.path.join(PLOT_DIR, 'combined')
    datasets = list(best_summary['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
    for (ax, dataset) in zip(axes.ravel(), datasets):
        sub = best_summary[best_summary['dataset'] == dataset]
        for (_, r) in sub.iterrows():
            ax.scatter(r['params_mean'] / 1000.0, r['acc_mean'], s=160)
            ax.text(r['params_mean'] / 1000.0, r['acc_mean'], model_short_name(r['model']), fontsize=18, fontweight='bold')
        ax.set_title(dataset, fontweight='bold')
        ax.set_xlabel('Params (K)', fontweight='bold')
        ax.set_ylabel('Accuracy', fontweight='bold')
        ax.grid(True, alpha=0.3)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    fig.suptitle('Accuracy vs Params', fontsize=36, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(os.path.join(outdir, 'combined_params_vs_accuracy.png'), bbox_inches='tight')
    plt.close(fig)

# Plots combined heatmaps.
def plot_combined_heatmaps(df):
    outdir = os.path.join(PLOT_DIR, 'combined')
    sub_all = df[df['model'] == 'PHC-BCOS-GAT'].copy()
    if sub_all.empty:
        return
    agg = sub_all.groupby(['dataset', 'B', 'n'], as_index=False).agg(acc=('acc', 'mean'))
    datasets = list(agg['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.0, rows * 7.0), squeeze=False)
    im = None
    for (ax, dataset) in zip(axes.ravel(), datasets):
        pivot = agg[agg['dataset'] == dataset].pivot(index='n', columns='B', values='acc').sort_index()
        im = ax.imshow(pivot.values, aspect='auto')
        ax.set_title(dataset, fontweight='bold')
        ax.set_xlabel('B', fontweight='bold')
        ax.set_ylabel('n', fontweight='bold')
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(i) for i in pivot.index])
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7)
        cbar.set_label('Accuracy', fontweight='bold')
    fig.suptitle('PHC-BCOS-GAT Accuracy Heatmaps', fontsize=36, fontweight='bold', y=0.995)
    fig.savefig(os.path.join(outdir, 'combined_phcbcos_accuracy_heatmaps.png'), bbox_inches='tight')
    plt.close(fig)

# Plots combined boxplots.
def plot_combined_boxplots(df):
    outdir = os.path.join(PLOT_DIR, 'combined')
    datasets = list(df['dataset'].unique())
    (rows, cols) = dataset_grid(len(datasets))
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
    model_order = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
    for (ax, dataset) in zip(axes.ravel(), datasets):
        sub = df[df['dataset'] == dataset]
        labels = []
        vals = []
        for model_name in model_order:
            tmp = sub[sub['model'] == model_name]
            if tmp.empty:
                continue
            best_cfg = tmp.groupby(['B', 'n'], as_index=False).agg(acc=('acc', 'mean')).sort_values('acc', ascending=False).iloc[0]
            v = tmp[(tmp['B'] == best_cfg['B']) & (tmp['n'] == best_cfg['n'])]['acc'].values
            labels.append(model_short_name(model_name))
            vals.append(v)
        ax.boxplot(vals, labels=labels, showmeans=True)
        ax.set_title(dataset, fontweight='bold')
        ax.set_ylabel('Accuracy', fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3)
        ax.tick_params(axis='x', rotation=20)
    for ax in axes.ravel()[len(datasets):]:
        ax.axis('off')
    fig.suptitle('Seed-wise Accuracy', fontsize=36, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig(os.path.join(outdir, 'combined_seedwise_accuracy_boxplots.png'), bbox_inches='tight')
    plt.close(fig)

# Plots inference memory.
def plot_inference_memory(best_summary):
    if best_summary.empty:
        return
    outdir = os.path.join(PLOT_DIR, 'inference_memory')
    plot_specs = [('inference_ms_min', 'Inference Time (ms)', 'combined_inference_time_min_vs_model.png'), ('memory_mb_min', 'Memory (MB)', 'combined_memory_min_vs_model.png')]
    for (metric, ylabel, fname) in plot_specs:
        datasets = list(best_summary['dataset'].unique())
        (rows, cols) = dataset_grid(len(datasets))
        (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 7.2), squeeze=False)
        for (ax, dataset) in zip(axes.ravel(), datasets):
            sub = best_summary[best_summary['dataset'] == dataset].copy()
            sub['short'] = sub['model'].map(model_short_name)
            ax.bar(sub['short'], sub[metric])
            ax.set_title(dataset, fontweight='bold')
            ax.set_ylabel(ylabel, fontweight='bold')
            ax.grid(True, axis='y', alpha=0.3)
            ax.tick_params(axis='x', rotation=20)
        for ax in axes.ravel()[len(datasets):]:
            ax.axis('off')
        fig.suptitle(ylabel, fontsize=36, fontweight='bold', y=0.995)
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])
        fig.savefig(os.path.join(outdir, fname), bbox_inches='tight')
        plt.close(fig)

# Loads model from row.
def load_model_from_row(row, dataset, cfg, device):
    model = build_model(row['model'], dataset.num_node_features, cfg['hid'], dataset.num_classes, int(row['n']), float(row['B']), cfg['dropout'], row['dataset']).to(device)
    ckpt = torch.load(row['checkpoint'], map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model

# Computes fidelity for selected configs.
def compute_fidelity_for_selected_configs(df, best_summary, device):
    all_rows = []
    for (_, best) in best_summary.iterrows():
        dataset_name = best['dataset']
        model_name = best['model']
        n = int(best['n'])
        B = float(best['B'])
        dataset = load_dataset(dataset_name)
        data = dataset[0].to(device)
        cfg = DATASET_CONFIG[dataset_name]
        selected_runs = df[(df['dataset'] == dataset_name) & (df['model'] == model_name) & (df['n'] == n) & (df['B'] == B)].copy()
        for (_, run) in selected_runs.iterrows():
            split = int(run['split'])
            test_mask = get_mask(data.test_mask, split)
            model = load_model_from_row(run, dataset, cfg, device)
            curve = fidelity_sparsity_curve(model, data, test_mask, sparsities=FIDELITY_SPARSITIES)
            for r in curve:
                r.update({'dataset': dataset_name, 'model': model_name, 'n': n, 'B': B, 'seed': int(run['seed']), 'split': split})
                all_rows.append(r)
    return pd.DataFrame(all_rows)

# Returns representative runs.
def get_representative_runs(df, best_summary):
    reps = []
    for (_, best) in best_summary.iterrows():
        dataset_name = best['dataset']
        model_name = best['model']
        n = int(best['n'])
        B = float(best['B'])
        mean_acc = float(best['acc_mean'])
        selected_runs = df[(df['dataset'] == dataset_name) & (df['model'] == model_name) & (df['n'] == n) & (df['B'] == B)].copy()
        if selected_runs.empty:
            continue
        selected_runs['dist_to_mean'] = (selected_runs['acc'] - mean_acc).abs()
        rep = selected_runs.sort_values('dist_to_mean').iloc[0].copy()
        reps.append(rep)
    if not reps:
        return pd.DataFrame()
    return pd.DataFrame(reps)

# Saves representative embeddings.
def save_representative_embeddings(df, best_summary, device):
    reps = get_representative_runs(df, best_summary)
    for (_, rep) in reps.iterrows():
        dataset_name = rep['dataset']
        model_name = rep['model']
        dataset = load_dataset(dataset_name)
        data = dataset[0].to(device)
        cfg = DATASET_CONFIG[dataset_name]
        split = int(rep['split'])
        model = load_model_from_row(rep, dataset, cfg, device)
        test_mask = get_mask(data.test_mask, split)
        save_embedding_plot(model, data, test_mask, dataset_name, model_name, int(rep['n']), float(rep['B']), int(rep['seed']), split, suffix='_representative')

# Saves combined embedding plots.
def save_combined_embedding_plots(df, best_summary, device):
    reps = get_representative_runs(df, best_summary)
    if reps.empty:
        return
    outdir = os.path.join(PLOT_DIR, 'embeddings')
    combined_dir = os.path.join(PLOT_DIR, 'combined')
    model_order = ['Baseline-GAT', 'PHC-GAT', 'BCOS-GAT', 'PHC-BCOS-GAT']
    datasets = list(best_summary['dataset'].unique())
    for dataset_name in datasets:
        ds_reps = reps[reps['dataset'] == dataset_name]
        if ds_reps.empty:
            continue
        dataset = load_dataset(dataset_name)
        data = dataset[0].to(device)
        y = data.y.detach().cpu().numpy()
        cfg = DATASET_CONFIG[dataset_name]
        (fig, axes) = plt.subplots(1, 4, figsize=(28, 7), squeeze=False)
        for (ax, model_name) in zip(axes.ravel(), model_order):
            row = ds_reps[ds_reps['model'] == model_name]
            if row.empty:
                ax.axis('off')
                continue
            row = row.iloc[0]
            model = load_model_from_row(row, dataset, cfg, device)
            z = get_embedding_2d(model, data)
            ax.scatter(z[:, 0], z[:, 1], c=y, s=14, alpha=0.7)
            ax.set_title(model_short_name(model_name), fontweight='bold')
            ax.set_xlabel('PC1', fontweight='bold')
            ax.set_ylabel('PC2', fontweight='bold')
            ax.grid(True, alpha=0.2)
        fig.suptitle(f'{dataset_name}: PCA Embeddings', fontsize=36, fontweight='bold', y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f'{dataset_name}_combined_embeddings_all_models.png'), bbox_inches='tight')
        plt.close(fig)
    rows = len(datasets)
    cols = len(model_order)
    (fig, axes) = plt.subplots(rows, cols, figsize=(cols * 7.2, rows * 6.2), squeeze=False)
    for (i, dataset_name) in enumerate(datasets):
        dataset = load_dataset(dataset_name)
        data = dataset[0].to(device)
        y = data.y.detach().cpu().numpy()
        cfg = DATASET_CONFIG[dataset_name]
        ds_reps = reps[reps['dataset'] == dataset_name]
        for (j, model_name) in enumerate(model_order):
            ax = axes[i, j]
            row = ds_reps[ds_reps['model'] == model_name]
            if row.empty:
                ax.axis('off')
                continue
            row = row.iloc[0]
            model = load_model_from_row(row, dataset, cfg, device)
            z = get_embedding_2d(model, data)
            ax.scatter(z[:, 0], z[:, 1], c=y, s=10, alpha=0.7)
            if i == 0:
                ax.set_title(model_short_name(model_name), fontweight='bold')
            if j == 0:
                ax.set_ylabel(f'{dataset_name}\nPC2', fontweight='bold')
            else:
                ax.set_ylabel('PC2', fontweight='bold')
            ax.set_xlabel('PC1', fontweight='bold')
            ax.grid(True, alpha=0.2)
    fig.suptitle('PCA Embeddings Across Datasets and Models', fontsize=38, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0.01, 1, 0.97])
    fig.savefig(os.path.join(combined_dir, 'combined_embeddings_all_datasets_all_models.png'), bbox_inches='tight')
    plt.close(fig)

# Command-line entry point.
def main():
    ensure_dirs()
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Models: {MODELS_TO_RUN}')
    print(f'Seeds: {SEEDS}')
    print('All models use the same seeds/splits, optimizer, early stopping, and hidden sizes.')
    print('GAT uses stable attention normalization.')
    print('PHC-BCOS-GAT uses PHM + B-cos attention.')
    print('PHC-BCOS-GAT classifier policy:')
    print('  PubMed/Cora/CiteSeer: Bcos(PHM classifier weight)')
    print('  Cornell/Texas: Plain PHM classifier')
    config_dump = {'models_to_run': MODELS_TO_RUN, 'seeds': SEEDS, 'ns': NS, 'bs': BS, 'dataset_config': DATASET_CONFIG, 'use_bcos_classifier': USE_BCOS_CLASSIFIER, 'phc_bcos_use_bcos_classifier_by_dataset': PHC_BCOS_USE_BCOS_CLASSIFIER_BY_DATASET, 'phc_bcos_use_hidden_bcos_by_dataset': PHC_BCOS_USE_HIDDEN_BCOS_BY_DATASET, 'acc_tol_for_balanced_selection': ACC_TOL_FOR_BALANCED_SELECTION, 'note': 'PHC-BCOS-GAT uses Bcos(PHM classifier weight) for PubMed/Cora/CiteSeer and Plain PHM classifier for Cornell/Texas. Hidden layers keep B-cos attention.'}
    with open(os.path.join(RESULT_DIR, 'run_config.json'), 'w') as f:
        json.dump(config_dump, f, indent=2)
    rows = []
    history_rows = []
    for (dtype, datasets) in DATASET_TYPES.items():
        print('\n================================')
        print(dtype)
        print('================================')
        for dataset_name in datasets:
            print(f'\n===== {dataset_name} =====')
            dataset = load_dataset(dataset_name)
            data = dataset[0].to(device)
            cfg = DATASET_CONFIG[dataset_name]
            ds_ckpt_dir = os.path.join(CKPT_DIR, dataset_name)
            os.makedirs(ds_ckpt_dir, exist_ok=True)
            for model_name in MODELS_TO_RUN:
                print(f'\n### Model: {model_name} ###')
                for B in candidate_Bs(model_name):
                    print(f"\n--- B = {(B if B > 0 else 'NA')} ---")
                    for n in candidate_ns(model_name):
                        accs = []
                        losses = []
                        val_accs = []
                        galigns = []
                        daligns = []
                        params_list = []
                        phm_params_list = []
                        red_list = []
                        time_list = []
                        infer_list = []
                        mem_list = []
                        for (_, (seed, split)) in enumerate(evaluation_runs(data)):
                            set_seed(seed)
                            train_mask = get_mask(data.train_mask, split)
                            test_mask = get_mask(data.test_mask, split)
                            val_mask = get_mask(data.val_mask, split)
                            model = build_model(model_name, dataset.num_node_features, cfg['hid'], dataset.num_classes, n, B, cfg['dropout'], dataset_name).to(device)
                            opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
                            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
                            best_val = -1.0
                            best_epoch = 0
                            wait = 0
                            best_state = copy.deepcopy(model.state_dict())
                            start_time = time.time()
                            for epoch in range(1, cfg['epochs'] + 1):
                                train_loss = train_one_epoch(model, data, train_mask, opt, cfg['smooth'])
                                scheduler.step()
                                (val_acc, val_loss, _) = evaluate(model, data, val_mask)
                                if epoch == 1 or epoch % 10 == 0:
                                    history_rows.append({'dataset': dataset_name, 'type': dtype, 'model': model_name, 'n': n, 'B': B, 'seed': seed, 'split': split, 'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, 'val_acc': val_acc})
                                if val_acc > best_val:
                                    best_val = val_acc
                                    best_epoch = epoch
                                    best_state = copy.deepcopy(model.state_dict())
                                    wait = 0
                                else:
                                    wait += 1
                                if wait >= cfg['patience']:
                                    break
                            train_time = time.time() - start_time
                            model.load_state_dict(best_state)
                            (test_acc, test_loss, test_conf) = evaluate(model, data, test_mask)
                            (inference_ms, memory_mb) = profile_inference(model, data, device)
                            g_align = geometric_alignment(model, data, test_mask)
                            d_align = decision_alignment(model, data, test_mask)
                            total_p = count_params(model)
                            phm_p = count_phm_params(model)
                            dense_eq = dense_equivalent_params(model)
                            red = phm_reduction_ratio(model)
                            ckpt_name = f'{dataset_name}_{model_name}_n{n}_B{safe_name(B)}_seed{seed}_split{split}.pt'
                            ckpt_path = os.path.join(ds_ckpt_dir, ckpt_name)
                            torch.save({'model_state_dict': model.state_dict(), 'dataset': dataset_name, 'type': dtype, 'model': model_name, 'n': n, 'B': B, 'seed': seed, 'split': split, 'best_epoch': best_epoch, 'best_val_acc': best_val, 'test_acc': test_acc, 'test_loss': test_loss, 'confidence': test_conf, 'geom_align': g_align, 'dec_align': d_align, 'params': total_p, 'phm_params': phm_p, 'dense_equiv_params': dense_eq, 'reduction': red, 'train_time_sec': train_time, 'inference_ms': inference_ms, 'memory_mb': memory_mb, 'classifier_type': getattr(model, 'classifier_type', 'standard'), 'use_hidden_bcos': getattr(model, 'use_hidden_bcos', False), 'config': cfg}, ckpt_path)
                            row = {'dataset': dataset_name, 'type': dtype, 'model': model_name, 'B': B, 'n': n, 'seed': seed, 'split': split, 'best_epoch': best_epoch, 'best_val_acc': best_val, 'acc': test_acc, 'loss': test_loss, 'confidence': test_conf, 'geom_align': g_align, 'dec_align': d_align, 'params': total_p, 'phm_params': phm_p, 'dense_equiv_params': dense_eq, 'reduction': red, 'train_time_sec': train_time, 'inference_ms': inference_ms, 'memory_mb': memory_mb, 'classifier_type': getattr(model, 'classifier_type', 'standard'), 'use_hidden_bcos': getattr(model, 'use_hidden_bcos', False), 'checkpoint': ckpt_path}
                            rows.append(row)
                            accs.append(test_acc)
                            losses.append(test_loss)
                            val_accs.append(best_val)
                            galigns.append(g_align)
                            daligns.append(d_align)
                            params_list.append(total_p)
                            phm_params_list.append(phm_p)
                            red_list.append(red)
                            time_list.append(train_time)
                            infer_list.append(inference_ms)
                            mem_list.append(memory_mb)
                        print(f'n={n:2d} | Acc {np.mean(accs):.3f}±{np.std(accs):.3f} | Val {np.mean(val_accs):.3f} | Loss {np.mean(losses):.3f} | GAlign {np.mean(galigns):.3f} | DAlign {np.mean(daligns):.3f} | Params {np.mean(params_list) / 1000.0:.1f}K | PHM {np.mean(phm_params_list) / 1000.0:.1f}K | Red {np.mean(red_list):.2f}x | Inf {np.min(infer_list):.2f}ms | Mem {np.min(mem_list):.2f}MB | Time {np.mean(time_list):.2f}s')
                        pd.DataFrame(rows).to_csv(os.path.join(RESULT_DIR, 'seedwise_results.csv'), index=False)
                        pd.DataFrame(history_rows).to_csv(os.path.join(RESULT_DIR, 'training_history.csv'), index=False)
    df = pd.DataFrame(rows)
    history_df = pd.DataFrame(history_rows)
    df.to_csv(os.path.join(RESULT_DIR, 'seedwise_results.csv'), index=False)
    df.to_csv(os.path.join(RESULT_DIR, 'all_results.csv'), index=False)
    history_df.to_csv(os.path.join(RESULT_DIR, 'training_history.csv'), index=False)
    summary = df.groupby(['dataset', 'type', 'model', 'n', 'B'], as_index=False).agg(acc_mean=('acc', 'mean'), acc_std=('acc', 'std'), loss_mean=('loss', 'mean'), val_acc_mean=('best_val_acc', 'mean'), geom_align_mean=('geom_align', 'mean'), dec_align_mean=('dec_align', 'mean'), params_mean=('params', 'mean'), phm_params_mean=('phm_params', 'mean'), dense_equiv_params_mean=('dense_equiv_params', 'mean'), reduction_mean=('reduction', 'mean'), train_time_sec_mean=('train_time_sec', 'mean'), train_time_sec_min=('train_time_sec', 'min'), inference_ms_mean=('inference_ms', 'mean'), inference_ms_min=('inference_ms', 'min'), memory_mb_mean=('memory_mb', 'mean'), memory_mb_min=('memory_mb', 'min'))
    summary.to_csv(os.path.join(RESULT_DIR, 'summary_by_config.csv'), index=False)
    best_summary = balanced_best_summary(summary)
    best_summary.to_csv(os.path.join(RESULT_DIR, 'best_summary_by_model.csv'), index=False)
    best_overall = summary.sort_values(['dataset', 'acc_mean', 'acc_std'], ascending=[True, False, True]).groupby('dataset', as_index=False).head(1)
    best_overall.to_csv(os.path.join(RESULT_DIR, 'best_overall_summary.csv'), index=False)
    print('\nComputing averaged fidelity-sparsity curves for selected best configs...')
    fid_df = compute_fidelity_for_selected_configs(df, best_summary, device)
    fid_df.to_csv(os.path.join(RESULT_DIR, 'fidelity_sparsity_selected_mean_configs.csv'), index=False)
    print('Saving representative embedding plots...')
    save_representative_embeddings(df, best_summary, device)
    print('Saving combined embedding plots...')
    save_combined_embedding_plots(df, best_summary, device)
    print('Saving plots...')
    plot_accuracy_vs_B(df)
    plot_alignment_vs_B(df)
    plot_heatmaps(df)
    plot_seed_boxplots(df)
    plot_training_curves(history_df)
    plot_fidelity_sparsity(fid_df)
    plot_summary_bars(best_summary)
    plot_params_vs_accuracy(best_summary)
    plot_n_sweep(df)
    plot_combined_fidelity(fid_df)
    plot_combined_accuracy_vs_B(df)
    plot_combined_n_sweep(df)
    plot_combined_params_vs_accuracy(best_summary)
    plot_combined_heatmaps(df)
    plot_combined_boxplots(df)
    plot_inference_memory(best_summary)
    print('\n✅ Done.')
    print(f'Results directory: {RESULT_DIR}')
    print(f"Seed-wise results: {os.path.join(RESULT_DIR, 'seedwise_results.csv')}")
    print(f"Summary by config: {os.path.join(RESULT_DIR, 'summary_by_config.csv')}")
    print(f"Best summary by model: {os.path.join(RESULT_DIR, 'best_summary_by_model.csv')}")
    print(f"Best overall summary: {os.path.join(RESULT_DIR, 'best_overall_summary.csv')}")
    print(f"Fidelity curves: {os.path.join(RESULT_DIR, 'fidelity_sparsity_selected_mean_configs.csv')}")
    print(f'Checkpoints: {CKPT_DIR}')
    print(f'Plots: {PLOT_DIR}')
if __name__ == '__main__':
    main()
