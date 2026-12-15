# Graph classification (MUTAG, PROTEINS), GCN backbone: Baseline, PHC, B-cos and PHC-BCos models, training and model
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
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree
from torch_geometric.nn import global_mean_pool, global_add_pool, GCNConv
warnings.filterwarnings('ignore')
sns.set(style='whitegrid')
SAVE_DIR = 'gcn-graph-result'
CHECKPOINT_DIR = os.path.join(SAVE_DIR, 'checkpoints')
PLOT_DIR = os.path.join(SAVE_DIR, 'plots')
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
DATASET_CONFIG = {'MUTAG': {'hidden': 64, 'dropout': 0.5, 'lr': 0.005, 'epochs': 250, 'batch': 16}, 'PROTEINS': {'hidden': 128, 'dropout': 0.3, 'lr': 0.01, 'epochs': 200, 'batch': 32}}
DATASETS = list(DATASET_CONFIG.keys())
SEEDS = [42, 7, 123, 999, 2024]
N_LIST = [1, 2, 3, 4, 5, 6, 8, 10, 16]
B_LIST = [1.0, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
FIDELITY_KEEP_RATIOS = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1]
INFERENCE_REPEAT = 30
INFERENCE_WARMUP = 5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Sets the random seeds (python, numpy, torch).
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

# Number of trainable parameters.
def count_params(model):
    return sum((p.numel() for p in model.parameters()))

# Number of PHM parameters (n^3 + kd/n per layer).
def count_phm_params(model):
    return sum((p.numel() for (name, p) in model.named_parameters() if '.A' in name or '.S' in name))

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x, n):
    return int(math.ceil(x / n) * n)

# Cleans float.
def sanitize_float(x):
    return str(x).replace('.', 'p')

def checkpoint_name(dataset_name, model_name, seed, n, B):
    btxt = sanitize_float(B)
    return os.path.join(CHECKPOINT_DIR, f'{dataset_name}_{model_name}_seed{seed}_n{n}_B{btxt}.pt')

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

# Builds loaders.
def build_loaders(ds, batch=32):
    idx = torch.randperm(len(ds))
    n = len(ds)
    tr = int(0.7 * n)
    va = int(0.15 * n)
    train_ds = ds[idx[:tr]]
    val_ds = ds[idx[tr:tr + va]]
    test_ds = ds[idx[tr + va:]]
    return (DataLoader(train_ds, batch_size=batch, shuffle=True), DataLoader(val_ds, batch_size=batch, shuffle=False), DataLoader(test_ds, batch_size=batch, shuffle=False))

# PHM linear layer: W = sum_i C_i kron F_i with n mixing and n component matrices.
class PHMLinear(nn.Module):

    def __init__(self, in_dim, out_dim, n):
        super().__init__()
        assert in_dim % n == 0
        assert out_dim % n == 0
        self.n = n
        self.in_dim = in_dim
        self.out_dim = out_dim
        di = in_dim // n
        do = out_dim // n
        self.A = nn.Parameter(torch.randn(n, n, n) * 0.02)
        self.S = nn.Parameter(torch.randn(n, do, di) * 0.02)

    # PHM weight W = sum_i A_i (kron) S_i.
    def compute_weight(self):
        W = 0
        for i in range(self.n):
            W = W + torch.kron(self.A[i], self.S[i])
        return W

    # Forward pass.
    def forward(self, x):
        W = self.compute_weight()
        return x @ W.t()

# B-cos transform: output of each row scaled by |cos(input, normalised row)|^(B-1).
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

# GCN aggregation with edge weights.
def gcn_agg(x, edge_index):
    (row, col) = edge_index
    degv = degree(row, x.size(0), dtype=x.dtype)
    inv = (degv + 1e-06).pow(-0.5)
    norm = inv[row] * inv[col]
    out = torch.zeros_like(x)
    out.index_add_(0, row, norm.unsqueeze(1) * x[col])
    return out

# Baseline GCN model.
class BaselineGCN(nn.Module):

    def __init__(self, in_dim, hid, out_dim, drop):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hid)
        self.conv2 = GCNConv(hid, hid)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.cls = nn.Linear(hid, out_dim)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        h0 = F.relu(self.conv1(x, ei))
        h0 = self.norm1(h0)
        h1 = F.relu(self.conv2(h0, ei))
        h = self.norm2(h0 + h1)
        h = self.drop(h)
        g = global_mean_pool(h, batch)
        out = self.cls(g)
        return (out, g) if ret else out

# PHC GCN model.
class PHCGCN(nn.Module):

    def __init__(self, in_dim, hid, out_dim, n, drop):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        out2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.real_out = out_dim
        self.inp = PHMLinear(in2, hid2, n)
        self.W1 = PHMLinear(hid2, hid2, n)
        self.W2 = PHMLinear(hid2, hid2, n)
        self.cls = PHMLinear(hid2, out2, n)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h0 = self.inp(x)
        a1 = gcn_agg(h0, ei)
        h1 = self.norm1(h0 + self.W1(a1))
        a2 = gcn_agg(h1, ei)
        h2 = self.norm2(h1 + self.W2(a2))
        h = self.drop(h2)
        g = global_mean_pool(h, batch)
        out = self.cls(g)[:, :self.real_out]
        return (out, g) if ret else out

# B-cos GCN model.
class BCosGCN(nn.Module):

    def __init__(self, in_dim, hid, out_dim, B, drop):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid, bias=False)
        self.W1 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.W2 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.W3 = nn.Parameter(torch.randn(out_dim, hid) * 0.02)
        self.bcos = BCosTransform(B)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        h0 = self.inp(x)
        a1 = gcn_agg(h0, ei)
        h1 = self.norm1(h0 + self.bcos(a1, self.W1))
        a2 = gcn_agg(h1, ei)
        h2 = self.norm2(h1 + self.bcos(a2, self.W2))
        h = self.drop(h2)
        g = global_mean_pool(h, batch)
        out = self.bcos(g, self.W3)
        return (out, g) if ret else out

# UPDATED PHC-BCOS-GCN.
class PHBCosGCN(nn.Module):

    def __init__(self, in_dim, hid, out_dim, n, B, drop):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        cls2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.real_out = out_dim
        self.inp = PHMLinear(in2, hid2, n)
        self.W1 = PHMLinear(hid2, hid2, n)
        self.W2 = PHMLinear(hid2, hid2, n)
        self.cls = PHMLinear(hid2, cls2, n)
        self.bcos = BCosTransform(B)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h0 = self.inp(x)
        a1 = gcn_agg(h0, ei)
        z1 = self.bcos(a1, self.W1.compute_weight())
        h1 = self.norm1(h0 + z1)
        a2 = gcn_agg(h1, ei)
        z2 = self.bcos(a2, self.W2.compute_weight())
        h2 = self.norm2(h1 + z2)
        h = self.drop(h2)
        g = global_mean_pool(h, batch)
        Wc = self.cls.compute_weight()
        out = self.bcos(g, Wc)[:, :self.real_out]
        return (out, g) if ret else out

# Builds a model for the given variant, backbone and (n, B).
def build_model(model_name, in_dim, hid, out_dim, n, B, drop):
    if model_name == 'Baseline-GCN':
        return BaselineGCN(in_dim, hid, out_dim, drop)
    if model_name == 'PHC-GCN':
        return PHCGCN(in_dim, hid, out_dim, n, drop)
    if model_name == 'BCOS-GCN':
        return BCosGCN(in_dim, hid, out_dim, B, drop)
    if model_name == 'PHC-BCOS-GCN':
        return PHBCosGCN(in_dim, hid, out_dim, n, B, drop)
    raise ValueError(f'Unknown model: {model_name}')

def train(model, loader, opt):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(device)
        opt.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        total += loss.item()
    return total / max(len(loader), 1)

# Test metric of a model.
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    return correct / max(total, 1)

# Collects embeddings.
@torch.no_grad()
def collect_embeddings(model, loader):
    model.eval()
    allg = []
    for data in loader:
        data = data.to(device)
        (_, g) = model(data.x, data.edge_index, data.batch, True)
        allg.append(g.detach().cpu())
    return torch.cat(allg, dim=0)

# Computes galign.
def compute_galign(z):
    z = F.normalize(z, dim=1)
    sim = z @ z.t()
    return sim.mean().item()

# Computes dalign.
def compute_dalign(z):
    c = z.mean(0, keepdim=True)
    return F.cosine_similarity(z, c).mean().item()

# Measures inference time and memory.
@torch.no_grad()
def measure_inference_time_and_memory(model, loader, repeat=30, warmup=5):
    model.eval()
    for (i, data) in enumerate(loader):
        if i >= warmup:
            break
        data = data.to(device)
        _ = model(data.x, data.edge_index, data.batch)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeat):
        for data in loader:
            data = data.to(device)
            _ = model(data.x, data.edge_index, data.batch)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    end = time.time()
    total_graphs = repeat * len(loader.dataset)
    inference_time_ms = (end - start) / max(total_graphs, 1) * 1000.0
    if device.type == 'cuda':
        memory_mb = torch.cuda.max_memory_allocated() / 1024 ** 2
    else:
        memory_mb = 0.0
    return (inference_time_ms, memory_mb)

# Feature/node perturbation mask.
@torch.no_grad()
def mask_nodes_per_graph(x, batch, keep_ratio):
    x_masked = torch.zeros_like(x)
    unique_graphs = batch.unique()
    for gid in unique_graphs:
        idx = (batch == gid).nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            continue
        scores = x[idx].abs().sum(dim=1)
        k = max(1, int(math.ceil(keep_ratio * idx.numel())))
        top_local = torch.topk(scores, k=k, largest=True).indices
        keep_idx = idx[top_local]
        x_masked[keep_idx] = x[keep_idx]
    return x_masked

# Fidelity = fraction of graph predictions preserved after masking.
@torch.no_grad()
def compute_fidelity_sparsity(model, loader, keep_ratios):
    model.eval()
    rows = []
    for keep_ratio in keep_ratios:
        same = 0
        total = 0
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            pred = out.argmax(dim=1)
            x_masked = mask_nodes_per_graph(data.x, data.batch, keep_ratio)
            out_masked = model(x_masked, data.edge_index, data.batch)
            pred_masked = out_masked.argmax(dim=1)
            same += (pred == pred_masked).sum().item()
            total += pred.numel()
        fidelity = same / max(total, 1)
        sparsity = 1.0 - keep_ratio
        rows.append({'keep_ratio': keep_ratio, 'sparsity': sparsity, 'fidelity': fidelity})
    return rows

def savefig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()

# Adds reduction columns.
def add_reduction_columns(summary_df):
    df = summary_df.copy()
    baseline_map = df[df['model'] == 'Baseline-GCN'].set_index('dataset')['params'].to_dict()
    df['baseline_params'] = df['dataset'].map(baseline_map)
    df['reduction_x'] = df['baseline_params'] / df['params']
    return df

# Returns best summary.
def get_best_summary(summary_df):
    idx = summary_df.groupby(['dataset', 'model'])['acc_mean'].idxmax()
    best_df = summary_df.loc[idx].copy()
    best_df = best_df.sort_values(['dataset', 'model']).reset_index(drop=True)
    return best_df

# Makes all plots.
def make_all_plots(seed_df, summary_df, best_df, efficiency_df=None, fidelity_df=None):
    os.makedirs(PLOT_DIR, exist_ok=True)
    summary_df = add_reduction_columns(summary_df)
    best_df = add_reduction_columns(best_df)
    key_cols = ['dataset', 'model', 'n', 'B']
    best_keys = best_df[key_cols].copy()
    best_seed_df = seed_df.merge(best_keys, on=key_cols, how='inner')
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=best_seed_df, x='model', y='acc', hue='dataset')
    plt.xticks(rotation=20)
    plt.ylabel('Accuracy')
    plt.xlabel('Model')
    plt.title('Accuracy Distribution Across Seeds: Best Configuration')
    savefig('boxplot_accuracy_best_configs_merged.png')
    plt.figure(figsize=(12, 6))
    plot_df = best_df.copy()
    plot_df['label'] = plot_df['model']
    ax = sns.pointplot(data=plot_df, x='model', y='acc_mean', hue='dataset', dodge=0.35, markers='o', capsize=0.15, errorbar=None)
    for (i, row) in plot_df.reset_index(drop=True).iterrows():
        pass
    plt.xticks(rotation=20)
    plt.ylabel('Mean Accuracy')
    plt.xlabel('Model')
    plt.title('Best Mean Accuracy per Model')
    savefig('pointplot_best_accuracy_merged.png')
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=best_df, x='params', y='acc_mean', hue='model', style='dataset', size='galign', sizes=(80, 300))
    plt.xlabel('Parameter Count')
    plt.ylabel('Mean Accuracy')
    plt.title('Accuracy vs Parameter Count')
    savefig('scatter_accuracy_vs_params_best.png')
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=best_df, x='reduction_x', y='acc_mean', hue='model', style='dataset', size='galign', sizes=(80, 300))
    plt.axvline(1.0, linestyle='--', linewidth=1)
    plt.xlabel('Parameter Reduction vs Baseline-GCN (x)')
    plt.ylabel('Mean Accuracy')
    plt.title('Accuracy vs Parameter Reduction')
    savefig('scatter_accuracy_vs_reduction_best.png')
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=best_df, x='galign', y='acc_mean', hue='model', style='dataset', size='params', sizes=(80, 300))
    plt.xlabel('GAlign')
    plt.ylabel('Mean Accuracy')
    plt.title('Accuracy vs GAlign')
    savefig('scatter_accuracy_vs_galign_best.png')
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=best_df, x='dalign', y='acc_mean', hue='model', style='dataset', size='params', sizes=(80, 300))
    plt.xlabel('DAlign')
    plt.ylabel('Mean Accuracy')
    plt.title('Accuracy vs DAlign')
    savefig('scatter_accuracy_vs_dalign_best.png')
    for dataset_name in DATASETS:
        temp = summary_df[(summary_df['dataset'] == dataset_name) & (summary_df['model'] == 'PHC-BCOS-GCN')]
        for (metric, title) in [('acc_mean', 'Accuracy'), ('galign', 'GAlign'), ('dalign', 'DAlign'), ('params', 'Params'), ('reduction_x', 'Reduction x')]:
            pivot = temp.pivot(index='n', columns='B', values=metric)
            plt.figure(figsize=(10, 6))
            sns.heatmap(pivot, annot=True, fmt='.3f' if metric != 'params' else '.0f', cmap='viridis')
            plt.title(f'{dataset_name}: PHC-BCOS-GCN {title} Heatmap')
            plt.xlabel('B value')
            plt.ylabel('n')
            savefig(f'{dataset_name}_phc_bcos_{metric}_heatmap.png')
    b_models = summary_df[summary_df['model'].isin(['BCOS-GCN', 'PHC-BCOS-GCN'])].copy()
    b_grouped = b_models.groupby(['dataset', 'model', 'B'], as_index=False).agg({'acc_mean': 'mean', 'galign': 'mean', 'dalign': 'mean', 'params': 'mean', 'reduction_x': 'mean'})
    for (metric, ylabel) in [('acc_mean', 'Mean Accuracy'), ('galign', 'GAlign'), ('dalign', 'DAlign')]:
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=b_grouped, x='B', y=metric, hue='model', style='dataset', marker='o')
        plt.ylabel(ylabel)
        plt.xlabel('B value')
        plt.title(f'{ylabel} vs B Value')
        savefig(f'line_{metric}_vs_B_merged.png')
    n_models = summary_df[summary_df['model'].isin(['PHC-GCN', 'PHC-BCOS-GCN'])].copy()
    n_grouped = n_models.groupby(['dataset', 'model', 'n'], as_index=False).agg({'acc_mean': 'mean', 'galign': 'mean', 'dalign': 'mean', 'params': 'mean', 'reduction_x': 'mean'})
    for (metric, ylabel) in [('acc_mean', 'Mean Accuracy'), ('galign', 'GAlign'), ('dalign', 'DAlign'), ('reduction_x', 'Reduction x')]:
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=n_grouped, x='n', y=metric, hue='model', style='dataset', marker='o')
        plt.ylabel(ylabel)
        plt.xlabel('n')
        plt.title(f'{ylabel} vs n')
        savefig(f'line_{metric}_vs_n_merged.png')
    plt.figure(figsize=(12, 6))
    sns.pointplot(data=best_df, x='model', y='params', hue='dataset', dodge=0.35, markers='o', errorbar=None)
    plt.xticks(rotation=20)
    plt.ylabel('Parameter Count')
    plt.xlabel('Model')
    plt.title('Parameter Count: Best Configuration')
    savefig('pointplot_params_best_configs_merged.png')
    if efficiency_df is not None and len(efficiency_df) > 0:
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=efficiency_df, x='model', y='inference_time_ms', hue='dataset')
        plt.xticks(rotation=20)
        plt.ylabel('Inference Time per Graph (ms)')
        plt.xlabel('Model')
        plt.title('Inference Time vs Model: Best Configurations')
        savefig('boxplot_inference_time_vs_model_best.png')
        plt.figure(figsize=(12, 6))
        sns.boxplot(data=efficiency_df, x='model', y='memory_mb', hue='dataset')
        plt.xticks(rotation=20)
        plt.ylabel('Peak Memory (MB)')
        plt.xlabel('Model')
        plt.title('Memory vs Model: Best Configurations')
        savefig('boxplot_memory_vs_model_best.png')
    if fidelity_df is not None and len(fidelity_df) > 0:
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=fidelity_df, x='sparsity', y='fidelity', hue='model', style='dataset', marker='o', errorbar='sd')
        plt.xlabel('Sparsity')
        plt.ylabel('Fidelity')
        plt.title('Fidelity vs Sparsity: Best Configurations')
        savefig('line_fidelity_vs_sparsity_merged.png')
        for dataset_name in DATASETS:
            temp = fidelity_df[fidelity_df['dataset'] == dataset_name]
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=temp, x='sparsity', y='fidelity', hue='model', marker='o', errorbar='sd')
            plt.xlabel('Sparsity')
            plt.ylabel('Fidelity')
            plt.title(f'{dataset_name}: Fidelity vs Sparsity')
            savefig(f'{dataset_name}_fidelity_vs_sparsity.png')
all_seed_rows = []
summary_rows = []
start_total = time.time()
print('Device:', device)
for dataset_name in DATASETS:
    cfg = DATASET_CONFIG[dataset_name]
    HID = cfg['hidden']
    DROP = cfg['dropout']
    LR = cfg['lr']
    EPOCHS = cfg['epochs']
    BATCH = cfg['batch']
    print('\n' + '=' * 80)
    print('DATASET:', dataset_name)
    print('=' * 80)
    dataset = load_dataset(dataset_name)
    in_dim = dataset.num_features
    out_dim = dataset.num_classes
    baseline_params = None
    model_space = [('Baseline-GCN', [(1, 1.0)]), ('PHC-GCN', [(n, 1.0) for n in N_LIST]), ('BCOS-GCN', [(1, B) for B in B_LIST]), ('PHC-BCOS-GCN', [(n, B) for B in B_LIST for n in N_LIST])]
    for (model_name, configs) in model_space:
        print('\n' + '-' * 70)
        print(model_name)
        print('-' * 70)
        for (n, B) in configs:
            accs = []
            losses = []
            gs = []
            ds = []
            ps = []
            phs = []
            for seed in SEEDS:
                set_seed(seed)
                (train_loader, val_loader, test_loader) = build_loaders(dataset, batch=BATCH)
                model = build_model(model_name=model_name, in_dim=in_dim, hid=HID, out_dim=out_dim, n=n, B=B, drop=DROP).to(device)
                opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0.0005)
                best_val = -1.0
                best_test = 0.0
                best_loss = 0.0
                best_emb = None
                best_state = None
                train_curve = []
                val_curve = []
                test_curve = []
                for ep in range(1, EPOCHS + 1):
                    loss = train(model, train_loader, opt)
                    val = evaluate(model, val_loader)
                    tst = evaluate(model, test_loader)
                    train_curve.append(loss)
                    val_curve.append(val)
                    test_curve.append(tst)
                    if val >= best_val:
                        best_val = val
                        best_test = tst
                        best_loss = loss
                        best_state = copy.deepcopy(model.state_dict())
                        best_emb = collect_embeddings(model, test_loader)
                model.load_state_dict(best_state)
                ckpt_path = checkpoint_name(dataset_name, model_name, seed, n, B)
                torch.save(best_state, ckpt_path)
                galign = compute_galign(best_emb)
                dalign = compute_dalign(best_emb)
                params = count_params(model)
                phm_params = count_phm_params(model)
                accs.append(best_test)
                losses.append(best_loss)
                gs.append(galign)
                ds.append(dalign)
                ps.append(params)
                phs.append(phm_params)
                all_seed_rows.append({'dataset': dataset_name, 'model': model_name, 'seed': seed, 'n': n, 'B': B, 'acc': best_test, 'loss': best_loss, 'galign': galign, 'dalign': dalign, 'params': params, 'phm_params': phm_params, 'checkpoint': ckpt_path})
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs))
            mean_loss = float(np.mean(losses))
            mean_g = float(np.mean(gs))
            mean_d = float(np.mean(ds))
            mean_p = float(np.mean(ps))
            mean_ph = float(np.mean(phs))
            if model_name == 'Baseline-GCN':
                baseline_params = mean_p
                red = 1.0
            else:
                red = baseline_params / mean_p
            if model_name == 'Baseline-GCN':
                print(f'Acc {mean_acc:.3f}±{std_acc:.3f} | Loss {mean_loss:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | Red by {red:.2f}x')
            elif model_name == 'PHC-GCN':
                print(f'n={n} | Acc {mean_acc:.3f}±{std_acc:.3f} | Loss {mean_loss:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | PHM Params {mean_ph / 1000.0:.1f}K | Red by {red:.2f}x')
            elif model_name == 'BCOS-GCN':
                print(f'B={B:.1f} | Acc {mean_acc:.3f}±{std_acc:.3f} | Loss {mean_loss:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | Red by {red:.2f}x')
            else:
                print(f'B={B:.1f}, n={n} | Acc {mean_acc:.3f}±{std_acc:.3f} | Loss {mean_loss:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | PHM Params {mean_ph / 1000.0:.1f}K | Red by {red:.2f}x')
            summary_rows.append({'dataset': dataset_name, 'model': model_name, 'n': n, 'B': B, 'acc_mean': mean_acc, 'acc_std': std_acc, 'loss_mean': mean_loss, 'galign': mean_g, 'dalign': mean_d, 'params': mean_p, 'phm_params': mean_ph, 'reduction_x': red})
seed_df = pd.DataFrame(all_seed_rows)
summary_df = pd.DataFrame(summary_rows)
summary_df = add_reduction_columns(summary_df)
seed_csv = os.path.join(SAVE_DIR, 'seedwise_results.csv')
summary_csv = os.path.join(SAVE_DIR, 'summary_results.csv')
seed_df.to_csv(seed_csv, index=False)
summary_df.to_csv(summary_csv, index=False)
best_df = get_best_summary(summary_df)
best_df = add_reduction_columns(best_df)
best_csv = os.path.join(SAVE_DIR, 'best_config_results.csv')
best_df.to_csv(best_csv, index=False)
best_seed_df = seed_df.merge(best_df[['dataset', 'model', 'n', 'B']], on=['dataset', 'model', 'n', 'B'], how='inner')
best_seed_csv = os.path.join(SAVE_DIR, 'best_seedwise_results.csv')
best_seed_df.to_csv(best_seed_csv, index=False)
efficiency_rows = []
fidelity_rows = []
print('\n' + '=' * 80)
print('BEST CONFIGURATION EFFICIENCY + FIDELITY EVALUATION')
print('=' * 80)
for (_, row) in best_df.iterrows():
    dataset_name = row['dataset']
    model_name = row['model']
    n = int(row['n'])
    B = float(row['B'])
    cfg = DATASET_CONFIG[dataset_name]
    HID = cfg['hidden']
    DROP = cfg['dropout']
    BATCH = cfg['batch']
    dataset = load_dataset(dataset_name)
    in_dim = dataset.num_features
    out_dim = dataset.num_classes
    print(f'\nEvaluating best: {dataset_name} | {model_name} | n={n} | B={B}')
    for seed in SEEDS:
        set_seed(seed)
        (_, _, test_loader) = build_loaders(dataset, batch=BATCH)
        model = build_model(model_name=model_name, in_dim=in_dim, hid=HID, out_dim=out_dim, n=n, B=B, drop=DROP).to(device)
        ckpt_path = checkpoint_name(dataset_name, model_name, seed, n, B)
        if not os.path.exists(ckpt_path):
            print(f'WARNING: missing checkpoint: {ckpt_path}')
            continue
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        (inf_ms, mem_mb) = measure_inference_time_and_memory(model, test_loader, repeat=INFERENCE_REPEAT, warmup=INFERENCE_WARMUP)
        acc = evaluate(model, test_loader)
        efficiency_rows.append({'dataset': dataset_name, 'model': model_name, 'seed': seed, 'n': n, 'B': B, 'acc': acc, 'inference_time_ms': inf_ms, 'memory_mb': mem_mb, 'params': count_params(model), 'phm_params': count_phm_params(model)})
        fs_rows = compute_fidelity_sparsity(model, test_loader, keep_ratios=FIDELITY_KEEP_RATIOS)
        for fs in fs_rows:
            fidelity_rows.append({'dataset': dataset_name, 'model': model_name, 'seed': seed, 'n': n, 'B': B, 'keep_ratio': fs['keep_ratio'], 'sparsity': fs['sparsity'], 'fidelity': fs['fidelity']})
efficiency_df = pd.DataFrame(efficiency_rows)
fidelity_df = pd.DataFrame(fidelity_rows)
efficiency_csv = os.path.join(SAVE_DIR, 'efficiency_results.csv')
fidelity_csv = os.path.join(SAVE_DIR, 'fidelity_sparsity_results.csv')
efficiency_df.to_csv(efficiency_csv, index=False)
fidelity_df.to_csv(fidelity_csv, index=False)
make_all_plots(seed_df=seed_df, summary_df=summary_df, best_df=best_df, efficiency_df=efficiency_df, fidelity_df=fidelity_df)
print('\n' + '=' * 80)
print('BEST CONFIGURATION TABLE')
print('=' * 80)
display_cols = ['dataset', 'model', 'n', 'B', 'acc_mean', 'acc_std', 'galign', 'dalign', 'params', 'phm_params', 'reduction_x']
print(best_df[display_cols].sort_values(['dataset', 'model']).to_string(index=False))
tt = (time.time() - start_total) / 60.0
print('\n' + '=' * 80)
print('ALL EXPERIMENTS COMPLETED')
print(f'Total Time: {tt:.2f} minutes')
print(f'Results saved in: {SAVE_DIR}')
print(f'Plots saved in: {PLOT_DIR}')
print('=' * 80)
