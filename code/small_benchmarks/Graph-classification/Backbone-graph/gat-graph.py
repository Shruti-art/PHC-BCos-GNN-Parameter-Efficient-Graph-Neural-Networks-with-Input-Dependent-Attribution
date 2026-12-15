# Graph classification (MUTAG, PROTEINS), GAT backbone: Baseline, PHC, B-cos and PHC-BCos models, training and model
# selection over (n, B).

import os
import copy
import math
import time
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import degree, softmax, to_networkx
import networkx as nx
warnings.filterwarnings('ignore')
SAVE_DIR = 'results-gat-graph-alignment-fixed'
CHECKPOINT_DIR = os.path.join(SAVE_DIR, 'checkpoints')
EXPLAINER_DIR = os.path.join(SAVE_DIR, 'explainer_outputs')
COMBINED_DIR = os.path.join(SAVE_DIR, 'combined_plots')
MODEL_LABELS = {'BaselineGAT': 'baseline', 'PHCGAT': 'phc', 'BCosGAT': 'bcos', 'PHBCosGAT': 'phc bcos'}
plt.rcParams.update({'font.size': 24, 'axes.titlesize': 30, 'axes.labelsize': 30, 'xtick.labelsize': 26, 'ytick.labelsize': 26, 'legend.fontsize': 22, 'figure.titlesize': 32, 'lines.linewidth': 4.0, 'lines.markersize': 12})

# Sets the random seeds (python, numpy, torch).
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
DATASETS = ['MUTAG', 'PROTEINS']
DATASET_CONFIG = {'MUTAG': {'hid': 64, 'out': 32, 'epochs': 220, 'lr': 0.005, 'wd': 0.0001, 'dropout': 0.35, 'batch': 32, 'pool': 'add'}, 'PROTEINS': {'hid': 128, 'out': 64, 'epochs': 320, 'lr': 0.003, 'wd': 0.0005, 'dropout': 0.4, 'batch': 64, 'pool': 'mean'}}
MODELS = ['BaselineGAT', 'PHCGAT', 'BCosGAT', 'PHBCosGAT']
N_LIST = [1, 2, 3, 4, 5, 6, 8, 10, 16]
B_LIST = [1.0, 1.1, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
SEEDS = [42, 7, 123, 999, 2024]
SPARSITY_LIST = [0.0, 0.2, 0.4, 0.6, 0.8]
MAX_EXPLAINER_GRAPHS = 20

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x, n):
    return int(math.ceil(x / n) * n)

# Number of trainable parameters.
def count_params(model):
    return sum((p.numel() for p in model.parameters()))

# Returns pool.
def get_pool(name):
    return global_add_pool if name == 'add' else global_mean_pool

# Creates dir.
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def simple_model_name(model_name):
    return MODEL_LABELS.get(model_name, model_name)

# Loads a dataset and its split.
def load_dataset(name):
    ds = TUDataset(root='./data', name=name)
    if ds.num_features == 0:
        max_deg = 0
        for g in ds:
            d = degree(g.edge_index[0], g.num_nodes, dtype=torch.long)
            max_deg = max(max_deg, int(d.max()))
        for g in ds:
            d = degree(g.edge_index[0], g.num_nodes, dtype=torch.long)
            g.x = F.one_hot(d, num_classes=max_deg + 1).float()
    return ds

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
        W = None
        for i in range(self.n):
            Wi = torch.kron(self.A[i], self.S[i])
            W = Wi if W is None else W + Wi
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
        h_norm = h.norm(dim=1, keepdim=True).clamp_min(self.eps)
        w_norm = W.norm(dim=1, keepdim=True).t().clamp_min(self.eps)
        cos = z / (h_norm * w_norm)
        cos = torch.clamp(cos, -1 + 1e-06, 1 - 1e-06)
        return h_norm * torch.sign(cos) * torch.abs(cos).pow(self.B)

# GAT message passing with edge weights.
def gat_propagate(x, edge_index, att_src, att_dst):
    (row, col) = edge_index
    alpha = (x[row] * att_src).sum(-1) + (x[col] * att_dst).sum(-1)
    alpha = F.leaky_relu(alpha, 0.2)
    alpha = softmax(alpha, row)
    out = torch.zeros_like(x)
    out.index_add_(0, row, alpha.unsqueeze(1) * x[col])
    return out

# Cosine-attention message passing.
def cosine_propagate(x, edge_index):
    (row, col) = edge_index
    sim = F.cosine_similarity(x[row], x[col], dim=1)
    alpha = softmax(sim, row)
    out = torch.zeros_like(x)
    out.index_add_(0, row, alpha.unsqueeze(1) * x[col])
    return out

class GATLayer(nn.Module):

    def __init__(self, dim, drop):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        self.att_src = nn.Parameter(torch.randn(dim))
        self.att_dst = nn.Parameter(torch.randn(dim))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei):
        h = self.W(x)
        agg = gat_propagate(h, ei, self.att_src, self.att_dst)
        out = x + self.drop(F.relu(agg))
        out = self.norm(out)
        return out

# Baseline GAT model.
class BaselineGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, pool):
        super().__init__()
        self.lin = nn.Linear(in_dim, hid)
        self.g1 = GATLayer(hid, 0.3)
        self.g2 = GATLayer(hid, 0.3)
        self.cls = nn.Linear(hid, num_classes)
        self.pool = get_pool(pool)

    # Forward pass.
    def forward(self, x, ei, batch, return_embed=False):
        h = F.relu(self.lin(x))
        h = self.g1(h, ei)
        h = self.g2(h, ei)
        g = self.pool(h, batch)
        out = self.cls(g)
        return (out, g) if return_embed else out

class PHGATLayer(nn.Module):

    def __init__(self, dim, n, drop):
        super().__init__()
        self.phm = PHMLinear(dim, dim, n)
        self.att_src = nn.Parameter(torch.randn(dim))
        self.att_dst = nn.Parameter(torch.randn(dim))
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei):
        h = self.phm(x)
        agg = gat_propagate(h, ei, self.att_src, self.att_dst)
        out = x + self.drop(F.relu(agg))
        out = self.norm(out)
        return out

# PHC GAT model.
class PHCGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, n, pool):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        out2 = make_divisible(num_classes, n)
        self.pad = in2 - in_dim
        self.real_out = num_classes
        self.lin = PHMLinear(in2, hid2, n)
        self.g1 = PHGATLayer(hid2, n, 0.3)
        self.g2 = PHGATLayer(hid2, n, 0.3)
        self.cls = PHMLinear(hid2, out2, n)
        self.pool = get_pool(pool)

    # Forward pass.
    def forward(self, x, ei, batch, return_embed=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = F.relu(self.lin(x))
        h = self.g1(h, ei)
        h = self.g2(h, ei)
        g = self.pool(h, batch)
        out = self.cls(g)[:, :self.real_out]
        return (out, g) if return_embed else out

class BCosLayer(nn.Module):

    def __init__(self, dim, B, drop):
        super().__init__()
        self.W = nn.Parameter(torch.randn(dim, dim) * 0.02)
        self.bcos = BCosTransform(B)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei):
        agg = cosine_propagate(x, ei)
        out = self.bcos(agg, self.W)
        out = x + self.drop(out)
        out = self.norm(out)
        return out

# B-cos GAT model.
class BCosGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, B, pool):
        super().__init__()
        self.W0 = nn.Parameter(torch.randn(hid, in_dim) * 0.02)
        self.l1 = BCosLayer(hid, B, 0.3)
        self.l2 = BCosLayer(hid, B, 0.3)
        self.Wc = nn.Parameter(torch.randn(num_classes, hid) * 0.02)
        self.norm = nn.LayerNorm(hid)
        self.pool = get_pool(pool)
        self.bcos = BCosTransform(B)

    # Forward pass.
    def forward(self, x, ei, batch, return_embed=False):
        h = self.bcos(x, self.W0)
        h = self.norm(h)
        h = self.l1(h, ei)
        h = self.l2(h, ei)
        g = self.pool(h, batch)
        out = self.bcos(g, self.Wc)
        return (out, g) if return_embed else out

class PHBCosLayer(nn.Module):

    def __init__(self, dim, n, B, drop):
        super().__init__()
        self.phm = PHMLinear(dim, dim, n)
        self.bcos = BCosTransform(B)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.gamma = nn.Parameter(torch.tensor(0.5))
        self.tau = nn.Parameter(torch.tensor(0.7))

    # Forward pass.
    def forward(self, x, ei):
        h = self.phm(x)
        (row, col) = ei
        tau = torch.clamp(self.tau, min=0.3, max=2.0)
        sim = F.cosine_similarity(h[row], h[col], dim=1) / tau
        alpha = softmax(sim, row)
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, alpha.unsqueeze(1) * h[col])
        W = self.phm.compute_weight()
        out = self.bcos(agg, W)
        out = x + self.gamma * self.drop(out)
        out = self.norm(out)
        return out

# PHC-BCos GAT model.
class PHBCosGAT(nn.Module):

    def __init__(self, in_dim, hid, num_classes, n, B, drop, pool):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        cls2 = make_divisible(num_classes, n)
        self.pad = in2 - in_dim
        self.real_out = num_classes
        self.inp = PHMLinear(in2, hid2, n)
        self.l1 = PHBCosLayer(hid2, n, B, drop)
        self.l2 = PHBCosLayer(hid2, n, B, drop)
        self.cls = PHMLinear(hid2, cls2, n)
        self.norm = nn.LayerNorm(hid2)
        self.pool = get_pool(pool)
        self.bcos = BCosTransform(B)

    # Forward pass.
    def forward(self, x, ei, batch, return_embed=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.inp(x)
        h = self.norm(h)
        h = self.l1(h, ei)
        h = self.l2(h, ei)
        g = self.pool(h, batch)
        W = self.cls.compute_weight()
        out = self.bcos(g, W)[:, :self.real_out]
        return (out, g) if return_embed else out

def train(model, loader, opt, device):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(device)
        opt.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y, label_smoothing=0.03)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        total += loss.item()
    return total / max(len(loader), 1)

# Test metric of a model.
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
        total_loss += loss.item()
    return (correct / max(total, 1), total_loss / max(len(loader), 1))

# Measures inference stats.
@torch.no_grad()
def measure_inference_stats(model, loader, device, warmup=3, repeat=10):
    model.eval()
    for _ in range(warmup):
        for data in loader:
            data = data.to(device)
            _ = model(data.x, data.edge_index, data.batch)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    total_graphs = 0
    start = time.perf_counter()
    for _ in range(repeat):
        for data in loader:
            data = data.to(device)
            _ = model(data.x, data.edge_index, data.batch)
            total_graphs += data.y.size(0)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end = time.perf_counter()
    time_per_graph_ms = (end - start) / max(total_graphs, 1) * 1000.0
    peak_memory_mb = torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == 'cuda' else 0.0
    return (time_per_graph_ms, peak_memory_mb)

# Returns classifier weight.
@torch.no_grad()
def get_classifier_weight(model, logits):
    if hasattr(model, 'cls'):
        if isinstance(model.cls, PHMLinear):
            W = model.cls.compute_weight()[:logits.size(1)]
        elif isinstance(model.cls, nn.Linear):
            W = model.cls.weight
        else:
            W = model.Wc
    else:
        W = model.Wc
    return W

# Paper Alignment Score (AS): mean_i |cos(h_i, W_pred_i)|.
@torch.no_grad()
def alignment_score(model, loader, device):
    model.eval()
    vals = []
    for data in loader:
        data = data.to(device)
        (logits, h) = model(data.x, data.edge_index, data.batch, return_embed=True)
        W = get_classifier_weight(model, logits)
        pred = logits.argmax(dim=1)
        w_pred = W[pred]
        cos = F.cosine_similarity(h, w_pred, dim=1, eps=1e-08)
        cos = torch.nan_to_num(cos, nan=0.0, posinf=1.0, neginf=-1.0)
        cos = cos.clamp(-1.0, 1.0).abs()
        vals.append(cos.detach().cpu())
    vals = torch.cat(vals) if len(vals) > 0 else torch.tensor([0.0])
    score = vals.mean().item()
    if score < -1e-06 or score > 1.0 + 1e-06:
        raise ValueError(f'Invalid Alignment Score: {score}')
    return float(min(max(score, 0.0), 1.0))

# Forward-pass decision margin only for optional analysis.
@torch.no_grad()
def decision_margin(model, loader, device):
    model.eval()
    vals = []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        pred_score = out[torch.arange(len(pred), device=device), pred]
        tmp = out.clone()
        tmp[torch.arange(len(pred), device=device), pred] = -1000000000.0
        comp_score = tmp.max(dim=1).values
        vals.append((pred_score - comp_score).detach().cpu())
    vals = torch.cat(vals) if len(vals) > 0 else torch.tensor([0.0])
    return vals.mean().item()

# First layer edge importance.
@torch.no_grad()
def first_layer_edge_importance(model, data):
    x = data.x
    ei = data.edge_index
    (row, col) = ei
    if isinstance(model, BaselineGAT):
        h = F.relu(model.lin(x))
        h = model.g1.W(h)
        score = (h[row] * model.g1.att_src).sum(-1) + (h[col] * model.g1.att_dst).sum(-1)
        return F.leaky_relu(score, 0.2).detach()
    if isinstance(model, PHCGAT):
        if model.pad > 0:
            x = F.pad(x, (0, model.pad))
        h = F.relu(model.lin(x))
        h = model.g1.phm(h)
        score = (h[row] * model.g1.att_src).sum(-1) + (h[col] * model.g1.att_dst).sum(-1)
        return F.leaky_relu(score, 0.2).detach()
    if isinstance(model, BCosGAT):
        h = model.bcos(x, model.W0)
        h = model.norm(h)
        return F.cosine_similarity(h[row], h[col], dim=1).abs().detach()
    if isinstance(model, PHBCosGAT):
        if model.pad > 0:
            x = F.pad(x, (0, model.pad))
        h = model.inp(x)
        h = model.norm(h)
        h = model.l1.phm(h)
        return F.cosine_similarity(h[row], h[col], dim=1).abs().detach()
    raise ValueError('Unknown model type for edge importance.')

# Masks edges by sparsity.
def mask_edges_by_sparsity(edge_index, score, sparsity):
    E = edge_index.size(1)
    if E <= 1:
        return edge_index
    keep_ratio = max(1.0 - sparsity, 0.05)
    k = max(int(E * keep_ratio), 1)
    score = torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    idx = torch.topk(score, k=k, largest=True).indices
    return edge_index[:, idx]

@torch.no_grad()
def fidelity_with_edge_scores(model, loader, device, score_fn, sparsity_list=None, max_graphs=None):
    if sparsity_list is None:
        sparsity_list = SPARSITY_LIST
    model.eval()
    curve = []
    for sp in sparsity_list:
        vals = []
        seen = 0
        status_counts = {}
        for data in loader:
            data = data.to(device)
            full_out = model(data.x, data.edge_index, data.batch)
            full_prob = F.softmax(full_out, dim=1)
            full_pred = full_prob.argmax(dim=1)
            base_score = full_prob[torch.arange(full_pred.size(0), device=device), full_pred]
            edge_score = score_fn(model, data)
            status = getattr(score_fn, 'last_status', 'intrinsic')
            status_counts[status] = status_counts.get(status, 0) + 1
            masked_ei = mask_edges_by_sparsity(data.edge_index, edge_score, sp)
            masked_out = model(data.x, masked_ei, data.batch)
            masked_prob = F.softmax(masked_out, dim=1)
            masked_score = masked_prob[torch.arange(full_pred.size(0), device=device), full_pred]
            ratio = masked_score / (base_score + 1e-08)
            ratio = torch.clamp(ratio, min=0.0, max=1.0)
            vals.append(ratio.detach().cpu())
            seen += data.y.size(0)
            if max_graphs is not None and seen >= max_graphs:
                break
        vals = torch.cat(vals) if len(vals) > 0 else torch.tensor([0.0])
        dominant_status = max(status_counts, key=status_counts.get) if status_counts else 'unknown'
        curve.append({'sparsity': sp, 'fidelity': vals.mean().item(), 'explainer_status': dominant_status})
    return curve

# Number of PHM parameters (n^3 + kd/n per layer).
def count_phm_params(model):
    total = 0
    for (name, p) in model.named_parameters():
        if '.A' in name or '.S' in name or name.endswith('A') or name.endswith('S'):
            total += p.numel()
    return total

# Counts dense equivalent.
def count_dense_equivalent(model):
    total = 0
    for m in model.modules():
        if isinstance(m, PHMLinear):
            total += m.in_dim * m.out_dim
    return total

# Builds a model for the given variant, backbone and (n, B).
def build_model(dataset, cfg, model_name, n, B):
    if model_name == 'BaselineGAT':
        return BaselineGAT(dataset.num_features, cfg['hid'], dataset.num_classes, cfg['pool'])
    if model_name == 'PHCGAT':
        return PHCGAT(dataset.num_features, cfg['hid'], dataset.num_classes, n, cfg['pool'])
    if model_name == 'BCosGAT':
        return BCosGAT(dataset.num_features, cfg['hid'], dataset.num_classes, B, cfg['pool'])
    if model_name == 'PHBCosGAT':
        return PHBCosGAT(dataset.num_features, cfg['hid'], dataset.num_classes, n, B, cfg['dropout'], cfg['pool'])
    raise ValueError(f'Unknown model name: {model_name}')

# Makes split indices.
def make_split_indices(dataset_len, seed):
    set_seed(seed)
    idx = torch.randperm(dataset_len)
    n_total = dataset_len
    ntr = int(0.7 * n_total)
    nval = int(0.15 * n_total)
    tr = idx[:ntr]
    va = idx[ntr:ntr + nval]
    te = idx[ntr + nval:]
    return (tr, va, te)

# Returns split loaders.
def get_split_loaders(dataset_name, seed, shuffle_train=True):
    dataset = load_dataset(dataset_name)
    cfg = DATASET_CONFIG[dataset_name]
    (tr, va, te) = make_split_indices(len(dataset), seed)
    train_loader = DataLoader(dataset[tr], batch_size=cfg['batch'], shuffle=shuffle_train)
    val_loader = DataLoader(dataset[va], batch_size=cfg['batch'], shuffle=False)
    test_loader = DataLoader(dataset[te], batch_size=cfg['batch'], shuffle=False)
    return (dataset, train_loader, val_loader, test_loader, tr, va, te)

# Trains model on split.
def train_model_on_split(model, train_loader, val_loader, cfg, device, checkpoint_path=None):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    best = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience = 50
    wait = 0
    for ep in range(cfg['epochs']):
        train(model, train_loader, opt, device)
        (acc, _) = evaluate(model, val_loader, device)
        if acc > best:
            best = acc
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
            if checkpoint_path is not None:
                ensure_dir(os.path.dirname(checkpoint_path))
                torch.save({'epoch': best_epoch, 'best_val_acc': best, 'model_state_dict': best_state}, checkpoint_path)
        else:
            wait += 1
        sch.step()
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    return model

# Runs once.
def run_once(seed, dataset_name, model_name, n, B, device, checkpoint_dir=None):
    set_seed(seed)
    (dataset, train_loader, val_loader, test_loader, tr, va, te) = get_split_loaders(dataset_name, seed)
    cfg = DATASET_CONFIG[dataset_name]
    model = build_model(dataset, cfg, model_name, n, B)
    checkpoint_path = None
    if checkpoint_dir is not None:
        ckpt_name = f'{dataset_name}_{model_name}_seed{seed}_n{int(n)}_B{float(B):.1f}.pt'
        checkpoint_path = os.path.join(checkpoint_dir, ckpt_name)
    model = train_model_on_split(model, train_loader, val_loader, cfg, device, checkpoint_path=checkpoint_path)
    (acc, loss) = evaluate(model, test_loader, device)
    ascore = alignment_score(model, test_loader, device)
    margin = decision_margin(model, test_loader, device)
    (infer_ms, memory_mb) = measure_inference_stats(model, test_loader, device)
    params = count_params(model)
    phm = count_phm_params(model)
    dense_eq = count_dense_equivalent(model)
    red = 0.0 if phm == 0 else dense_eq / phm
    return (acc, loss, ascore, margin, params, phm, red, infer_ms, memory_mb)

def checkpoint_path(dataset_name, model_name, seed, n, B, checkpoint_dir=CHECKPOINT_DIR):
    return os.path.join(checkpoint_dir, f'{dataset_name}_{model_name}_seed{seed}_n{int(n)}_B{float(B):.1f}.pt')

# Loads model from checkpoint.
def load_model_from_checkpoint(dataset_name, model_name, n, B, seed, checkpoint_dir, device):
    dataset = load_dataset(dataset_name)
    cfg = DATASET_CONFIG[dataset_name]
    model = build_model(dataset, cfg, model_name, int(n), float(B)).to(device)
    ckpt_path = checkpoint_path(dataset_name, model_name, seed, n, B, checkpoint_dir)
    if not os.path.exists(ckpt_path):
        return (None, dataset)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return (model, dataset)

# Selects best configs.
def select_best_configs(summary_flat):
    rows = []
    for dataset_name in summary_flat['dataset'].unique():
        for model_name in summary_flat['model'].unique():
            dfx = summary_flat[(summary_flat['dataset'] == dataset_name) & (summary_flat['model'] == model_name)].copy()
            if len(dfx) == 0:
                continue
            dfx = dfx.sort_values(['acc', 'params_K', 'alignment_score'], ascending=[False, True, False])
            rows.append(dfx.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)

# Selects best over n per B.
def select_best_over_n_per_B(summary_flat, dataset_name, model_name):
    dfx = summary_flat[(summary_flat['dataset'] == dataset_name) & (summary_flat['model'] == model_name)].copy()
    if len(dfx) == 0:
        return dfx
    dfx = dfx.sort_values(['B', 'acc', 'params_K', 'alignment_score'], ascending=[True, False, True, False])
    return dfx.groupby('B', as_index=False).head(1).sort_values('B')

# Selects best over B per n.
def select_best_over_B_per_n(summary_flat, dataset_name, model_name):
    dfx = summary_flat[(summary_flat['dataset'] == dataset_name) & (summary_flat['model'] == model_name)].copy()
    if len(dfx) == 0:
        return dfx
    dfx = dfx.sort_values(['n', 'acc', 'params_K', 'alignment_score'], ascending=[True, False, True, False])
    return dfx.groupby('n', as_index=False).head(1).sort_values('n')

# Plots accuracy against alignment.
def plot_accuracy_vs_alignment(best_df, save_dir):
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy()
        plt.figure(figsize=(12, 8))
        for (_, row) in dfx.iterrows():
            plt.scatter(row['alignment_score'], row['acc'], s=460, alpha=0.85)
            plt.text(row['alignment_score'], row['acc'], f" {row['label']}", fontsize=24)
        plt.xlabel('Alignment Score')
        plt.ylabel('Accuracy')
        plt.title(ds_name)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_accuracy_vs_alignment_score.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Plots accuracy against params.
def plot_accuracy_vs_params(best_df, save_dir):
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy()
        plt.figure(figsize=(12, 8))
        for (_, row) in dfx.iterrows():
            plt.scatter(row['params_K'], row['acc'], s=460, alpha=0.85)
            plt.text(row['params_K'], row['acc'], f" {row['label']}", fontsize=24)
        plt.xlabel('Params(K)')
        plt.ylabel('Accuracy')
        plt.title(ds_name)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_accuracy_vs_params.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Plots inference against model.
def plot_inference_vs_model(best_df, save_dir):
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy().sort_values('model')
        plt.figure(figsize=(12, 8))
        plt.bar(dfx['label'], dfx['inference_ms_per_graph'])
        plt.xlabel('Model')
        plt.ylabel('Inference Time')
        plt.title(ds_name)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_inference_time_vs_model.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Plots memory against model.
def plot_memory_vs_model(best_df, save_dir):
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy().sort_values('model')
        plt.figure(figsize=(12, 8))
        plt.bar(dfx['label'], dfx['memory_mb'])
        plt.xlabel('Model')
        plt.ylabel('Memory')
        plt.title(ds_name)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_memory_vs_model.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Plots B sensitivity.
def plot_B_sensitivity(summary_flat, save_dir):
    for ds_name in summary_flat['dataset'].unique():
        for model_name in ['BCosGAT', 'PHBCosGAT']:
            dfx = select_best_over_n_per_B(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            label = MODEL_LABELS[model_name]
            plt.figure(figsize=(12, 8))
            plt.plot(dfx['B'], dfx['acc'], marker='o', label='Accuracy')
            plt.plot(dfx['B'], dfx['alignment_score'], marker='s', label='Alignment Score')
            if model_name == 'PHBCosGAT':
                for (_, row) in dfx.iterrows():
                    plt.annotate(f"n={int(row['n'])}", (row['B'], row['acc']), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=20)
            plt.xlabel('B')
            plt.ylabel('Score')
            plt.title(f'{ds_name}: {label}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{ds_name}_{label.replace(' ', '_')}_B_sensitivity.png"), dpi=400, bbox_inches='tight')
            plt.close()

# Separate Alignment Score vs B plots for Bcos and PHC-Bcos models.
def plot_alignment_score_vs_B(summary_flat, save_dir):
    for ds_name in summary_flat['dataset'].unique():
        for model_name in ['BCosGAT', 'PHBCosGAT']:
            dfx = select_best_over_n_per_B(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            label = MODEL_LABELS[model_name]
            plt.figure(figsize=(12, 8))
            plt.plot(dfx['B'], dfx['alignment_score'], marker='o', label='Alignment Score')
            if model_name == 'PHBCosGAT':
                for (_, row) in dfx.iterrows():
                    plt.annotate(f"n={int(row['n'])}", (row['B'], row['alignment_score']), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=20)
            plt.xlabel('B')
            plt.ylabel('Alignment Score')
            plt.title(f'{ds_name}: {label}')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{ds_name}_{label.replace(' ', '_')}_alignment_score_vs_B.png"), dpi=400, bbox_inches='tight')
            plt.close()

# Plots n sensitivity.
def plot_n_sensitivity(summary_flat, save_dir):
    for ds_name in summary_flat['dataset'].unique():
        for model_name in ['PHCGAT', 'PHBCosGAT']:
            dfx = select_best_over_B_per_n(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            label = MODEL_LABELS[model_name]
            plt.figure(figsize=(12, 8))
            plt.plot(dfx['n'], dfx['acc'], marker='o', label='Accuracy')
            plt.plot(dfx['n'], dfx['alignment_score'], marker='s', label='Alignment Score')
            if model_name == 'PHBCosGAT':
                for (_, row) in dfx.iterrows():
                    plt.annotate(f"B={row['B']:.1f}", (row['n'], row['acc']), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=20)
            plt.xlabel('n')
            plt.ylabel('Score')
            plt.title(f'{ds_name}: {label}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{ds_name}_{label.replace(' ', '_')}_n_sensitivity.png"), dpi=400, bbox_inches='tight')
            plt.close()

# Chooses visualization graph.
def choose_visualization_graph(dataset, test_indices):
    candidate = None
    best_gap = None
    for idx in test_indices.tolist():
        g = dataset[int(idx)]
        gap = abs(g.num_nodes - 25)
        if candidate is None or gap < best_gap:
            candidate = g
            best_gap = gap
    return candidate

# Aggregates undirected edge scores.
def aggregate_undirected_edge_scores(edge_index, scores):
    edge_dict = {}
    for k in range(edge_index.size(1)):
        u = int(edge_index[0, k])
        v = int(edge_index[1, k])
        key = tuple(sorted((u, v)))
        edge_dict.setdefault(key, []).append(float(scores[k]))
    (edges, vals) = ([], [])
    for (key, arr) in edge_dict.items():
        edges.append(key)
        vals.append(float(np.mean(arr)))
    return (edges, vals)

# Plots single graph importance.
def plot_single_graph_importance(ax, data, scores, title):
    g_nx = to_networkx(data, to_undirected=True)
    pos = nx.spring_layout(g_nx, seed=42)
    (undirected_edges, edge_vals) = aggregate_undirected_edge_scores(data.edge_index.cpu(), scores.detach().cpu())
    if len(edge_vals) == 0:
        edge_vals = [0.0]
    (vmin, vmax) = (min(edge_vals), max(edge_vals))
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1e-12
    nx.draw_networkx_nodes(g_nx, pos, ax=ax, node_color='lightgray', node_size=520, linewidths=1.2, edgecolors='black')
    nx.draw_networkx_edges(g_nx, pos, ax=ax, edgelist=undirected_edges, edge_color=edge_vals, edge_cmap=plt.cm.viridis, edge_vmin=vmin, edge_vmax=vmax, width=4.0, alpha=0.9)
    if g_nx.number_of_nodes() <= 25:
        nx.draw_networkx_labels(g_nx, pos, ax=ax, font_size=16)
    ax.set_title(title, fontsize=28)
    ax.axis('off')

# Plots graph visualization across B.
def plot_graph_visualization_across_B(summary_flat, save_dir, checkpoint_dir, device):
    target_model = 'PHBCosGAT'
    seed = SEEDS[0]
    selected_Bs = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    for ds_name in DATASETS:
        dfx = select_best_over_n_per_B(summary_flat, ds_name, target_model)
        dfx = dfx[dfx['B'].isin(selected_Bs)].copy()
        if len(dfx) == 0:
            continue
        (dataset, _, _, _, _, _, te) = get_split_loaders(ds_name, seed)
        sample_graph = choose_visualization_graph(dataset, te)
        (fig, axes) = plt.subplots(1, len(dfx), figsize=(6 * len(dfx), 6))
        if len(dfx) == 1:
            axes = [axes]
        for (ax, (_, row)) in zip(axes, dfx.iterrows()):
            (n, B) = (int(row['n']), float(row['B']))
            (model, _) = load_model_from_checkpoint(ds_name, target_model, n, B, seed, checkpoint_dir, device)
            if model is None:
                ax.text(0.5, 0.5, 'Missing checkpoint', ha='center', va='center', fontsize=22)
                ax.axis('off')
                continue
            data = sample_graph.to(device)
            scores = first_layer_edge_importance(model, data)
            plot_single_graph_importance(ax, sample_graph.cpu(), scores, title=f'B={B:.1f}')
        plt.suptitle(f'{ds_name}: B variation', fontsize=34)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_graph_visualization_B_variation.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Plots graph visualization across n.
def plot_graph_visualization_across_n(summary_flat, save_dir, checkpoint_dir, device):
    target_model = 'PHBCosGAT'
    seed = SEEDS[0]
    selected_n = [1, 2, 4, 8, 16]
    for ds_name in DATASETS:
        dfx = select_best_over_B_per_n(summary_flat, ds_name, target_model)
        dfx = dfx[dfx['n'].isin(selected_n)].copy()
        if len(dfx) == 0:
            continue
        (dataset, _, _, _, _, _, te) = get_split_loaders(ds_name, seed)
        sample_graph = choose_visualization_graph(dataset, te)
        (fig, axes) = plt.subplots(1, len(dfx), figsize=(6 * len(dfx), 6))
        if len(dfx) == 1:
            axes = [axes]
        for (ax, (_, row)) in zip(axes, dfx.iterrows()):
            (n, B) = (int(row['n']), float(row['B']))
            (model, _) = load_model_from_checkpoint(ds_name, target_model, n, B, seed, checkpoint_dir, device)
            if model is None:
                ax.text(0.5, 0.5, 'Missing checkpoint', ha='center', va='center', fontsize=22)
                ax.axis('off')
                continue
            data = sample_graph.to(device)
            scores = first_layer_edge_importance(model, data)
            plot_single_graph_importance(ax, sample_graph.cpu(), scores, title=f'n={n}')
        plt.suptitle(f'{ds_name}: n variation', fontsize=34)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{ds_name}_graph_visualization_n_variation.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Attempts PyG explainers.
def pyg_explainer_edge_score(model, data, method_name, device):
    try:
        from torch_geometric.explain import Explainer
        from torch_geometric.explain.config import ModelConfig
        if method_name == 'GNNExplainer':
            from torch_geometric.explain.algorithm import GNNExplainer
            algorithm = GNNExplainer(epochs=100, lr=0.01)
            explanation_type = 'model'
            target = None
        elif method_name == 'PGExplainer':
            from torch_geometric.explain.algorithm import PGExplainer
            algorithm = PGExplainer(epochs=30, lr=0.003)
            explanation_type = 'phenomenon'
            with torch.no_grad():
                target = model(data.x, data.edge_index, data.batch).argmax(dim=1)
        else:
            return None
        explainer = Explainer(model=model, algorithm=algorithm, explanation_type=explanation_type, edge_mask_type='object', node_mask_type=None, model_config=ModelConfig(mode='multiclass_classification', task_level='graph', return_type='raw'))
        if target is None:
            explanation = explainer(data.x, data.edge_index, batch=data.batch)
        else:
            explanation = explainer(data.x, data.edge_index, target=target, batch=data.batch)
        if hasattr(explanation, 'edge_mask') and explanation.edge_mask is not None:
            return explanation.edge_mask.detach()
        return None
    except Exception as e:
        print(f'[WARN] {method_name} failed on a batch: {str(e)[:150]}')
        return None

def posthoc_score_fn(method_name):

    def _score(model, data):
        score = pyg_explainer_edge_score(model, data, method_name, data.x.device)
        if score is None:
            _score.last_status = 'fallback_attention'
            return first_layer_edge_importance(model, data)
        _score.last_status = 'pyg'
        return score
    _score.last_status = 'not_run'
    return _score

def intrinsic_score_fn(model, data):
    intrinsic_score_fn.last_status = 'intrinsic'
    return first_layer_edge_importance(model, data)
intrinsic_score_fn.last_status = 'intrinsic'

# Loads best model for dataset.
def load_best_model_for_dataset(best_df, dataset_name, model_name, seed, checkpoint_dir, device):
    row = best_df[(best_df['dataset'] == dataset_name) & (best_df['model'] == model_name)].iloc[0]
    (n, B) = (int(row['n']), float(row['B']))
    (model, dataset) = load_model_from_checkpoint(dataset_name, model_name, n, B, seed, checkpoint_dir, device)
    return (model, dataset, n, B)

# Creates separate MUTAG and PROTEINS figures comparing: GNNExplainer, PGExplainer, Bcos-GNN, PHC-Bcos-GNN.
def compute_explainer_fidelity_curves(best_df, save_dir, checkpoint_dir, device):
    ensure_dir(EXPLAINER_DIR)
    rows = []
    seed = SEEDS[0]
    for dataset_name in DATASETS:
        (dataset, _, _, test_loader, _, _, _) = get_split_loaders(dataset_name, seed, shuffle_train=False)
        (baseline_model, _, _, _) = load_best_model_for_dataset(best_df, dataset_name, 'BaselineGAT', seed, checkpoint_dir, device)
        (bcos_model, _, _, _) = load_best_model_for_dataset(best_df, dataset_name, 'BCosGAT', seed, checkpoint_dir, device)
        (phcbcos_model, _, _, _) = load_best_model_for_dataset(best_df, dataset_name, 'PHBCosGAT', seed, checkpoint_dir, device)
        methods = [('GNNExplainer', baseline_model, posthoc_score_fn('GNNExplainer')), ('PGExplainer', baseline_model, posthoc_score_fn('PGExplainer')), ('Bcos-GNN', bcos_model, intrinsic_score_fn), ('PHC-Bcos-GNN', phcbcos_model, intrinsic_score_fn)]
        for (method_name, model, score_fn) in methods:
            if model is None:
                continue
            curve = fidelity_with_edge_scores(model, test_loader, device, score_fn, sparsity_list=SPARSITY_LIST, max_graphs=MAX_EXPLAINER_GRAPHS if method_name in ['GNNExplainer', 'PGExplainer'] else None)
            for item in curve:
                rows.append({'dataset': dataset_name, 'method': method_name, 'sparsity': item['sparsity'], 'fidelity': item['fidelity'], 'explainer_status': item.get('explainer_status', 'unknown')})
    fid_df = pd.DataFrame(rows)
    fid_df.to_csv(os.path.join(save_dir, 'fidelity_sparsity_explainer_comparison.csv'), index=False)
    for dataset_name in DATASETS:
        dfx = fid_df[fid_df['dataset'] == dataset_name].copy()
        if len(dfx) == 0:
            continue
        plt.figure(figsize=(13, 9))
        for method_name in ['GNNExplainer', 'PGExplainer', 'Bcos-GNN', 'PHC-Bcos-GNN']:
            mdf = dfx[dfx['method'] == method_name].sort_values('sparsity')
            if len(mdf) == 0:
                continue
            plt.plot(mdf['sparsity'], mdf['fidelity'], marker='o', label=method_name)
        plt.xlabel('Sparsity')
        plt.ylabel('Fidelity')
        plt.title(dataset_name)
        plt.ylim(0.0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{dataset_name}_fidelity_sparsity_explainer_comparison.png'), dpi=400, bbox_inches='tight')
        plt.close()

# Fidelity-sparsity curves for all four best GAT variants on MUTAG and PROTEINS: baseline, phc, bcos, phc bcos.
def compute_all_model_fidelity_curves(best_df, save_dir, checkpoint_dir, device):
    rows = []
    seed = SEEDS[0]
    for dataset_name in DATASETS:
        (dataset, _, _, test_loader, _, _, _) = get_split_loaders(dataset_name, seed, shuffle_train=False)
        for model_name in MODELS:
            sub = best_df[(best_df['dataset'] == dataset_name) & (best_df['model'] == model_name)]
            if len(sub) == 0:
                print(f'[WARN] No best config found for {dataset_name} | {model_name}')
                continue
            row = sub.iloc[0]
            best_n = int(row['n'])
            best_B = float(row['B'])
            label = row['label']
            (model, _) = load_model_from_checkpoint(dataset_name, model_name, best_n, best_B, seed, checkpoint_dir, device)
            if model is None:
                print(f'[WARN] Missing checkpoint for {dataset_name} | {model_name} | n={best_n} | B={best_B:.1f}')
                continue
            curve = fidelity_with_edge_scores(model, test_loader, device, intrinsic_score_fn, sparsity_list=SPARSITY_LIST, max_graphs=None)
            for item in curve:
                rows.append({'dataset': dataset_name, 'model': model_name, 'label': label, 'n': best_n, 'B': best_B, 'sparsity': item['sparsity'], 'fidelity': item['fidelity'], 'importance_status': item.get('explainer_status', 'intrinsic')})
    fid_df = pd.DataFrame(rows)
    out_csv = os.path.join(save_dir, 'fidelity_sparsity_all_models.csv')
    fid_df.to_csv(out_csv, index=False)
    for dataset_name in DATASETS:
        dfx = fid_df[fid_df['dataset'] == dataset_name].copy()
        if len(dfx) == 0:
            continue
        plt.figure(figsize=(13, 9))
        for label_name in ['baseline', 'phc', 'bcos', 'phc bcos']:
            mdf = dfx[dfx['label'] == label_name].sort_values('sparsity')
            if len(mdf) == 0:
                continue
            plt.plot(mdf['sparsity'], mdf['fidelity'], marker='o', label=label_name)
        plt.xlabel('Sparsity')
        plt.ylabel('Fidelity')
        plt.title(dataset_name)
        plt.ylim(0.0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{dataset_name}_fidelity_sparsity_all_models.png'), dpi=400, bbox_inches='tight')
        plt.close()
    plot_combined_fidelity_sparsity_all_models(fid_df, save_dir)
    return fid_df

# Combined MUTAG + PROTEINS fidelity-sparsity plot for all four model variants.
def plot_combined_fidelity_sparsity_all_models(fid_df, save_dir):
    ensure_dir(COMBINED_DIR)
    if fid_df is None or len(fid_df) == 0:
        return
    (fig, axes) = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
    for (ax, dataset_name) in zip(axes, DATASETS):
        dfx = fid_df[fid_df['dataset'] == dataset_name].copy()
        for label_name in ['baseline', 'phc', 'bcos', 'phc bcos']:
            mdf = dfx[dfx['label'] == label_name].sort_values('sparsity')
            if len(mdf) == 0:
                continue
            ax.plot(mdf['sparsity'], mdf['fidelity'], marker='o', label=label_name)
        ax.set_title(dataset_name)
        ax.set_xlabel('Sparsity')
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Fidelity')
    (handles, labels) = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, fontsize=22)
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(os.path.join(COMBINED_DIR, 'combined_fidelity_sparsity_all_models.png'), dpi=400, bbox_inches='tight')
    plt.close()

# Plots combined accuracy against alignment.
def plot_combined_accuracy_vs_alignment(best_df, save_dir):
    ensure_dir(COMBINED_DIR)
    plt.figure(figsize=(14, 9))
    markers = {'MUTAG': 'o', 'PROTEINS': 's'}
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy()
        for (_, row) in dfx.iterrows():
            plt.scatter(row['alignment_score'], row['acc'], s=520, marker=markers.get(ds_name, 'o'), alpha=0.85)
            plt.text(row['alignment_score'], row['acc'], f" {ds_name}-{row['label']}", fontsize=20)
    plt.xlabel('Alignment Score')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, 'combined_accuracy_vs_alignment_score.png'), dpi=400, bbox_inches='tight')
    plt.close()

# Plots combined accuracy against params.
def plot_combined_accuracy_vs_params(best_df, save_dir):
    ensure_dir(COMBINED_DIR)
    plt.figure(figsize=(14, 9))
    markers = {'MUTAG': 'o', 'PROTEINS': 's'}
    for ds_name in best_df['dataset'].unique():
        dfx = best_df[best_df['dataset'] == ds_name].copy()
        for (_, row) in dfx.iterrows():
            plt.scatter(row['params_K'], row['acc'], s=520, marker=markers.get(ds_name, 'o'), alpha=0.85)
            plt.text(row['params_K'], row['acc'], f" {ds_name}-{row['label']}", fontsize=20)
    plt.xlabel('Params(K)')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, 'combined_accuracy_vs_params.png'), dpi=400, bbox_inches='tight')
    plt.close()

# Plots combined efficiency bars.
def plot_combined_efficiency_bars(best_df, save_dir):
    ensure_dir(COMBINED_DIR)
    for (metric, ylabel, fname) in [('inference_ms_per_graph', 'Inference Time', 'combined_inference_time_vs_model.png'), ('memory_mb', 'Memory', 'combined_memory_vs_model.png')]:
        pivot = best_df.pivot(index='label', columns='dataset', values=metric).reindex(['baseline', 'phc', 'bcos', 'phc bcos'])
        ax = pivot.plot(kind='bar', figsize=(14, 9), width=0.78)
        ax.set_xlabel('Model')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(COMBINED_DIR, fname), dpi=400, bbox_inches='tight')
        plt.close()

# Plots combined B sensitivity.
def plot_combined_B_sensitivity(summary_flat, save_dir):
    ensure_dir(COMBINED_DIR)
    for model_name in ['BCosGAT', 'PHBCosGAT']:
        plt.figure(figsize=(14, 9))
        label = MODEL_LABELS[model_name]
        for ds_name in summary_flat['dataset'].unique():
            dfx = select_best_over_n_per_B(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            plt.plot(dfx['B'], dfx['acc'], marker='o', label=f'{ds_name} Accuracy')
            plt.plot(dfx['B'], dfx['alignment_score'], marker='s', linestyle='--', label=f'{ds_name} AS')
        plt.xlabel('B')
        plt.ylabel('Score')
        plt.title(label)
        plt.legend(ncol=2)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(COMBINED_DIR, f"combined_{label.replace(' ', '_')}_B_sensitivity.png"), dpi=400, bbox_inches='tight')
        plt.close()

# Combined Alignment Score vs B plots across MUTAG and PROTEINS.
def plot_combined_alignment_score_vs_B(summary_flat, save_dir):
    ensure_dir(COMBINED_DIR)
    for model_name in ['BCosGAT', 'PHBCosGAT']:
        plt.figure(figsize=(14, 9))
        label = MODEL_LABELS[model_name]
        for ds_name in summary_flat['dataset'].unique():
            dfx = select_best_over_n_per_B(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            plt.plot(dfx['B'], dfx['alignment_score'], marker='o', label=f'{ds_name}')
            if model_name == 'PHBCosGAT':
                for (_, row) in dfx.iterrows():
                    plt.annotate(f"n={int(row['n'])}", (row['B'], row['alignment_score']), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=18)
        plt.xlabel('B')
        plt.ylabel('Alignment Score')
        plt.title(label)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(COMBINED_DIR, f"combined_{label.replace(' ', '_')}_alignment_score_vs_B.png"), dpi=400, bbox_inches='tight')
        plt.close()

# Plots combined n sensitivity.
def plot_combined_n_sensitivity(summary_flat, save_dir):
    ensure_dir(COMBINED_DIR)
    for model_name in ['PHCGAT', 'PHBCosGAT']:
        plt.figure(figsize=(14, 9))
        label = MODEL_LABELS[model_name]
        for ds_name in summary_flat['dataset'].unique():
            dfx = select_best_over_B_per_n(summary_flat, ds_name, model_name)
            if len(dfx) == 0:
                continue
            plt.plot(dfx['n'], dfx['acc'], marker='o', label=f'{ds_name} Accuracy')
            plt.plot(dfx['n'], dfx['alignment_score'], marker='s', linestyle='--', label=f'{ds_name} AS')
        plt.xlabel('n')
        plt.ylabel('Score')
        plt.title(label)
        plt.legend(ncol=2)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(COMBINED_DIR, f"combined_{label.replace(' ', '_')}_n_sensitivity.png"), dpi=400, bbox_inches='tight')
        plt.close()

# Plots combined fidelity sparsity.
def plot_combined_fidelity_sparsity(fid_df, save_dir):
    ensure_dir(COMBINED_DIR)
    (fig, axes) = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
    for (ax, ds_name) in zip(axes, DATASETS):
        dfx = fid_df[fid_df['dataset'] == ds_name].copy()
        for method_name in ['GNNExplainer', 'PGExplainer', 'Bcos-GNN', 'PHC-Bcos-GNN']:
            mdf = dfx[dfx['method'] == method_name].sort_values('sparsity')
            if len(mdf) == 0:
                continue
            ax.plot(mdf['sparsity'], mdf['fidelity'], marker='o', label=method_name)
        ax.set_title(ds_name)
        ax.set_xlabel('Sparsity')
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Fidelity')
    axes[1].legend(loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(COMBINED_DIR, 'combined_fidelity_sparsity_explainer_comparison.png'), dpi=400, bbox_inches='tight')
    plt.close()
if __name__ == '__main__':
    ensure_dir(SAVE_DIR)
    ensure_dir(CHECKPOINT_DIR)
    ensure_dir(EXPLAINER_DIR)
    ensure_dir(COMBINED_DIR)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Save directory: {SAVE_DIR}')
    all_rows = []
    for dataset_name in DATASETS:
        print('\n======================')
        print(dataset_name)
        print('======================')
        for model_name in MODELS:
            print(f'\n--- {model_name} ---')
            if model_name == 'BaselineGAT':
                combos = [(1, 1.0)]
            elif model_name == 'PHCGAT':
                combos = [(n, 1.0) for n in N_LIST]
            elif model_name == 'BCosGAT':
                combos = [(1, B) for B in B_LIST]
            else:
                combos = [(n, B) for B in B_LIST for n in N_LIST]
            for (n, B) in combos:
                (accs, losses, ascores, margins) = ([], [], [], [])
                (ps, ph, rd, times, mems) = ([], [], [], [], [])
                for seed in SEEDS:
                    (a, l, ascore, margin, p, pp, r, t_ms, mem_mb) = run_once(seed, dataset_name, model_name, n, B, device, checkpoint_dir=CHECKPOINT_DIR)
                    accs.append(a)
                    losses.append(l)
                    ascores.append(ascore)
                    margins.append(margin)
                    ps.append(p)
                    ph.append(pp)
                    rd.append(r)
                    times.append(t_ms)
                    mems.append(mem_mb)
                    all_rows.append({'dataset': dataset_name, 'model': model_name, 'label': simple_model_name(model_name), 'seed': seed, 'n': n, 'B': B, 'acc': a, 'loss': l, 'alignment_score': ascore, 'decision_margin': margin, 'params': p, 'params_K': p / 1000.0, 'phm_params': pp, 'reduction': r, 'inference_ms_per_graph': t_ms, 'memory_mb': mem_mb})
                tag = f'n={n:2d} | B={B:.1f}'
                base_msg = f'{tag} | Acc {np.mean(accs):.3f}±{np.std(accs):.3f} | Loss {np.mean(losses):.3f} | AS {np.mean(ascores):.3f} | Margin {np.mean(margins):.3f} | Params {np.mean(ps) / 1000.0:.1f}K | Time {np.min(times):.3f}ms/g | Mem {np.min(mems):.1f}MB'
                if model_name in ['PHCGAT', 'PHBCosGAT']:
                    extra_msg = f' | PHMParams {np.mean(ph) / 1000.0:.1f}K | Red {np.mean(rd):.2f}x'
                    print(base_msg + extra_msg)
                else:
                    print(base_msg)
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(SAVE_DIR, 'seedwise_results.csv'), index=False)
    summary_flat = df.groupby(['dataset', 'model', 'label', 'n', 'B'], as_index=False).agg(acc=('acc', 'mean'), acc_std=('acc', 'std'), loss=('loss', 'mean'), alignment_score=('alignment_score', 'mean'), alignment_score_std=('alignment_score', 'std'), decision_margin=('decision_margin', 'mean'), params=('params', 'mean'), params_K=('params_K', 'mean'), phm_params=('phm_params', 'mean'), reduction=('reduction', 'mean'), inference_ms_per_graph=('inference_ms_per_graph', 'min'), memory_mb=('memory_mb', 'min'))
    summary_flat.to_csv(os.path.join(SAVE_DIR, 'summary_all_configs.csv'), index=False)
    best_df = select_best_configs(summary_flat)
    best_df.to_csv(os.path.join(SAVE_DIR, 'best_configs.csv'), index=False)
    plot_accuracy_vs_alignment(best_df, SAVE_DIR)
    plot_accuracy_vs_params(best_df, SAVE_DIR)
    plot_inference_vs_model(best_df, SAVE_DIR)
    plot_memory_vs_model(best_df, SAVE_DIR)
    plot_B_sensitivity(summary_flat, SAVE_DIR)
    plot_alignment_score_vs_B(summary_flat, SAVE_DIR)
    plot_n_sensitivity(summary_flat, SAVE_DIR)
    plot_graph_visualization_across_B(summary_flat, SAVE_DIR, CHECKPOINT_DIR, device)
    plot_graph_visualization_across_n(summary_flat, SAVE_DIR, CHECKPOINT_DIR, device)
    compute_explainer_fidelity_curves(best_df, SAVE_DIR, CHECKPOINT_DIR, device)
    compute_all_model_fidelity_curves(best_df, SAVE_DIR, CHECKPOINT_DIR, device)
    plot_combined_accuracy_vs_alignment(best_df, SAVE_DIR)
    plot_combined_accuracy_vs_params(best_df, SAVE_DIR)
    plot_combined_efficiency_bars(best_df, SAVE_DIR)
    plot_combined_B_sensitivity(summary_flat, SAVE_DIR)
    plot_combined_alignment_score_vs_B(summary_flat, SAVE_DIR)
    plot_combined_n_sensitivity(summary_flat, SAVE_DIR)
    fid_csv = os.path.join(SAVE_DIR, 'fidelity_sparsity_explainer_comparison.csv')
    if os.path.exists(fid_csv):
        plot_combined_fidelity_sparsity(pd.read_csv(fid_csv), SAVE_DIR)
    all_fid_csv = os.path.join(SAVE_DIR, 'fidelity_sparsity_all_models.csv')
    if os.path.exists(all_fid_csv):
        plot_combined_fidelity_sparsity_all_models(pd.read_csv(all_fid_csv), SAVE_DIR)
    print('\nDone. Results + plots saved in:', SAVE_DIR)
    print('Combined plots saved in:', COMBINED_DIR)
