# Graph classification (MUTAG, PROTEINS), GraphSAGE backbone: Baseline, PHC, B-cos and PHC-BCos models, training and
# model selection over (n, B).

import os
import copy
import math
import time
import random
import warnings
from pathlib import Path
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
from torch_geometric.nn import global_mean_pool
warnings.filterwarnings('ignore')
sns.set(style='whitegrid')
SAVE_DIR = 'sage-graph-result1'
CKPT_DIR = os.path.join(SAVE_DIR, 'checkpoints')
PLOT_DIR = os.path.join(SAVE_DIR, 'plots')
CURVE_DIR = os.path.join(SAVE_DIR, 'curves')
for d in [SAVE_DIR, CKPT_DIR, PLOT_DIR, CURVE_DIR]:
    os.makedirs(d, exist_ok=True)
DATASET_CONFIG = {'MUTAG': {'hidden': 64, 'mid': 32, 'dropout': 0.5, 'lr': 0.005, 'epochs': 250, 'batch': 16}, 'PROTEINS': {'hidden': 128, 'mid': 64, 'dropout': 0.3, 'lr': 0.01, 'epochs': 200, 'batch': 32}}
DATASETS = list(DATASET_CONFIG.keys())
SEEDS = [42, 7, 123, 999, 2024]
N_LIST = [1, 2, 3, 4, 5, 6, 8, 10, 16]
B_LIST = [1.0, 1.2, 1.5, 1.7, 2.0, 2.2, 2.5, 3.0]
WEIGHT_DECAY = 0.0005
CLIP_NORM = 2.0
FIDELITY_SPARSITY_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RESOURCE_ACC_TOL = 0.01
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Sets the random seeds (python, numpy, torch).
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Number of trainable parameters.
def count_params(model):
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

# Number of PHM parameters (n^3 + kd/n per layer).
def count_phm_params(model):
    return sum((p.numel() for (name, p) in model.named_parameters() if p.requires_grad and ('.A' in name or '.S' in name)))

# Rounds a width up to a multiple of n (PHM padding).
def make_divisible(x, n):
    return int(math.ceil(x / n) * n)

def safe_name(text):
    return str(text).replace('/', '_').replace(' ', '_').replace('.', 'p')

# Saves a checkpoint.
def save_checkpoint(path, model, meta):
    torch.save({'model_state_dict': copy.deepcopy(model.state_dict()), 'meta': meta}, path)

# Loads a checkpoint.
def load_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return (model, ckpt.get('meta', {}))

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

    def __init__(self, in_dim, out_dim, n, bias=True):
        super().__init__()
        assert in_dim % n == 0, f'in_dim={in_dim} must be divisible by n={n}'
        assert out_dim % n == 0, f'out_dim={out_dim} must be divisible by n={n}'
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

# GraphSAGE mean aggregation with edge weights.
def sage_agg(x, edge_index):
    (row, col) = edge_index
    out = torch.zeros_like(x)
    out.index_add_(0, row, x[col])
    degv = degree(row, x.size(0), dtype=x.dtype).view(-1, 1)
    out = out / (degv + 1e-06)
    return out

# Lightweight, model-agnostic edge score used for fidelity-sparsity curves.
def edge_importance_from_degrees(edge_index, num_nodes):
    (row, col) = edge_index
    degv = degree(row, num_nodes=num_nodes, dtype=torch.float)
    score = degv[row] + degv[col]
    return score

# Keeps or removes the top-ranked edges at a sparsity level.
def sparsify_edge_index(edge_index, num_nodes, sparsity):
    if sparsity <= 0.0:
        return edge_index
    e = edge_index.size(1)
    keep = max(1, int(round((1.0 - sparsity) * e)))
    if keep >= e:
        return edge_index
    score = edge_importance_from_degrees(edge_index, num_nodes).to(edge_index.device)
    idx = torch.topk(score, k=keep, largest=True).indices
    return edge_index[:, idx]

# Baseline GraphSAGE model.
class BaselineGraphSAGE(nn.Module):

    def __init__(self, in_dim, hid, out_dim, drop):
        super().__init__()
        self.lin_self1 = nn.Linear(in_dim, hid, bias=True)
        self.lin_nei1 = nn.Linear(in_dim, hid, bias=True)
        self.lin_self2 = nn.Linear(hid, hid, bias=True)
        self.lin_nei2 = nn.Linear(hid, hid, bias=True)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.cls = nn.Linear(hid, out_dim, bias=True)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        n1 = sage_agg(x, ei)
        h0 = F.relu(self.lin_self1(x) + self.lin_nei1(n1))
        h0 = self.norm1(h0)
        n2 = sage_agg(h0, ei)
        h1 = F.relu(self.lin_self2(h0) + self.lin_nei2(n2))
        h = self.norm2(h0 + h1)
        h = self.drop(h)
        g = global_mean_pool(h, batch)
        out = self.cls(g)
        return (out, g) if ret else out

# PHC GraphSAGE model.
class PHCGraphSAGE(nn.Module):

    def __init__(self, in_dim, hid, out_dim, n, drop):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        out2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.real_out = out_dim
        self.self1 = PHMLinear(in2, hid2, n, bias=True)
        self.nei1 = PHMLinear(in2, hid2, n, bias=True)
        self.self2 = PHMLinear(hid2, hid2, n, bias=True)
        self.nei2 = PHMLinear(hid2, hid2, n, bias=True)
        self.cls = PHMLinear(hid2, out2, n, bias=True)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(hid2)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        n1 = sage_agg(x, ei)
        h0 = F.relu(self.self1(x) + self.nei1(n1))
        h0 = self.norm1(h0)
        n2 = sage_agg(h0, ei)
        h1 = F.relu(self.self2(h0) + self.nei2(n2))
        h = self.norm2(h0 + h1)
        h = self.drop(h)
        g = global_mean_pool(h, batch)
        out = self.cls(g)[:, :self.real_out]
        return (out, g) if ret else out

# B-cos GraphSAGE model.
class BCosGraphSAGE(nn.Module):

    def __init__(self, in_dim, hid, out_dim, B, drop):
        super().__init__()
        self.self1 = nn.Parameter(torch.randn(hid, in_dim) * 0.02)
        self.nei1 = nn.Parameter(torch.randn(hid, in_dim) * 0.02)
        self.self2 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.nei2 = nn.Parameter(torch.randn(hid, hid) * 0.02)
        self.clsW = nn.Parameter(torch.randn(out_dim, hid) * 0.02)
        self.bcos = BCosTransform(B)
        self.norm1 = nn.LayerNorm(hid)
        self.norm2 = nn.LayerNorm(hid)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        n1 = sage_agg(x, ei)
        h0 = self.bcos(x, self.self1) + self.bcos(n1, self.nei1)
        h0 = self.norm1(h0)
        n2 = sage_agg(h0, ei)
        h1 = self.bcos(h0, self.self2) + self.bcos(n2, self.nei2)
        h = self.norm2(h0 + h1)
        h = self.drop(h)
        g = global_mean_pool(h, batch)
        out = self.bcos(g, self.clsW)
        return (out, g) if ret else out

# PHC-BCOS GraphSAGE with corrected skip connection.
class PHBCosGraphSAGE(nn.Module):

    def __init__(self, in_dim, hid, mid, out_dim, n, B, drop):
        super().__init__()
        in2 = make_divisible(in_dim, n)
        hid2 = make_divisible(hid, n)
        mid2 = make_divisible(mid, n)
        out2 = make_divisible(out_dim, n)
        self.pad = in2 - in_dim
        self.real_out = out_dim
        self.self1 = PHMLinear(in2, hid2, n, bias=False)
        self.nei1 = PHMLinear(in2, hid2, n, bias=False)
        self.self2 = PHMLinear(hid2, mid2, n, bias=False)
        self.nei2 = PHMLinear(hid2, mid2, n, bias=False)
        self.skip2 = PHMLinear(hid2, mid2, n, bias=False)
        self.cls = PHMLinear(mid2, out2, n, bias=False)
        self.bcos = BCosTransform(B)
        self.norm1 = nn.LayerNorm(hid2)
        self.norm2 = nn.LayerNorm(mid2)
        self.drop = nn.Dropout(drop)

    # Forward pass.
    def forward(self, x, ei, batch, ret=False):
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        n1 = sage_agg(x, ei)
        h0 = self.bcos(x, self.self1.compute_weight()) + self.bcos(n1, self.nei1.compute_weight())
        h0 = self.norm1(h0)
        n2 = sage_agg(h0, ei)
        h1 = self.bcos(h0, self.self2.compute_weight()) + self.bcos(n2, self.nei2.compute_weight())
        h_skip = self.bcos(h0, self.skip2.compute_weight())
        h = self.norm2(h_skip + h1)
        h = self.drop(h)
        g = global_mean_pool(h, batch)
        out = self.bcos(g, self.cls.compute_weight())[:, :self.real_out]
        return (out, g) if ret else out

# Builds a model for the given variant, backbone and (n, B).
def build_model(model_name, in_dim, hid, mid, out_dim, n, B, drop):
    if model_name == 'Baseline-GraphSAGE':
        return BaselineGraphSAGE(in_dim, hid, out_dim, drop)
    if model_name == 'PHC-GraphSAGE':
        return PHCGraphSAGE(in_dim, hid, out_dim, n, drop)
    if model_name == 'BCOS-GraphSAGE':
        return BCosGraphSAGE(in_dim, hid, out_dim, B, drop)
    if model_name == 'PHC-BCOS-GraphSAGE':
        return PHBCosGraphSAGE(in_dim, hid, mid, out_dim, n, B, drop)
    raise ValueError(f'Unknown model_name: {model_name}')

# One training epoch.
def train_one_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for data in loader:
        data = data.to(DEVICE)
        opt.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        opt.step()
        total += loss.item()
    return total / max(1, len(loader))

# Test metric of a model.
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data = data.to(DEVICE)
        out = model(data.x, data.edge_index, data.batch)
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    return correct / max(1, total)

# Collects embeddings.
@torch.no_grad()
def collect_embeddings(model, loader):
    model.eval()
    all_g = []
    for data in loader:
        data = data.to(DEVICE)
        (_, g) = model(data.x, data.edge_index, data.batch, True)
        all_g.append(g.detach().cpu())
    return torch.cat(all_g, dim=0)

# Computes galign.
def compute_galign(z):
    z = F.normalize(z, dim=1)
    sim = z @ z.t()
    return sim.mean().item()

# Computes dalign.
def compute_dalign(z):
    c = z.mean(0, keepdim=True)
    return F.cosine_similarity(z, c).mean().item()

# Evaluates sparsified.
@torch.no_grad()
def evaluate_sparsified(model, loader, sparsity):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data = data.to(DEVICE)
        sparse_ei = sparsify_edge_index(data.edge_index, data.num_nodes, sparsity)
        out = model(data.x, sparse_ei, data.batch)
        pred = out.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    return correct / max(1, total)

# Measures inference time.
@torch.no_grad()
def measure_inference_time(model, loader, repeat=5):
    model.eval()
    for data in loader:
        data = data.to(DEVICE)
        _ = model(data.x, data.edge_index, data.batch)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for data in loader:
            data = data.to(DEVICE)
            _ = model(data.x, data.edge_index, data.batch)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.mean(times))

# Measures memory mb.
def measure_memory_mb(model):
    param_bytes = sum((p.numel() * p.element_size() for p in model.parameters()))
    buffer_bytes = sum((b.numel() * b.element_size() for b in model.buffers()))
    return (param_bytes + buffer_bytes) / 1024 ** 2
all_seed_rows = []
summary_rows = []
curve_rows = []
ckpt_rows = []
resource_rows = []
fidelity_rows = []
start_total = time.time()
for dataset_name in DATASETS:
    cfg = DATASET_CONFIG[dataset_name]
    HID = cfg['hidden']
    MID = cfg['mid']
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
    model_space = [('Baseline-GraphSAGE', [(1, 1.0)]), ('PHC-GraphSAGE', [(n, 1.0) for n in N_LIST]), ('BCOS-GraphSAGE', [(1, B) for B in B_LIST]), ('PHC-BCOS-GraphSAGE', [(n, B) for B in B_LIST for n in N_LIST])]
    for (model_name, configs) in model_space:
        print('\n' + '-' * 70)
        print(model_name)
        print('-' * 70)
        for (n, B) in configs:
            (accs, vals, gs, ds, ps, phs, mems, infs) = ([], [], [], [], [], [], [], [])
            best_ckpt_for_config = None
            for seed in SEEDS:
                set_seed(seed)
                (train_loader, val_loader, test_loader) = build_loaders(dataset, batch=BATCH)
                model = build_model(model_name, in_dim, HID, MID, out_dim, n, B, DROP).to(DEVICE)
                opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                best_val = -1.0
                best_test = 0.0
                best_emb = None
                best_state = None
                best_epoch = 0
                train_curve = []
                val_curve = []
                test_curve = []
                for ep in range(1, EPOCHS + 1):
                    train_loss = train_one_epoch(model, train_loader, opt)
                    val_acc = evaluate(model, val_loader)
                    test_acc = evaluate(model, test_loader)
                    train_curve.append(train_loss)
                    val_curve.append(val_acc)
                    test_curve.append(test_acc)
                    curve_rows.append([dataset_name, model_name, seed, n, B, ep, train_loss, val_acc, test_acc])
                    if val_acc >= best_val:
                        best_val = val_acc
                        best_test = test_acc
                        best_epoch = ep
                        best_state = copy.deepcopy(model.state_dict())
                        best_emb = collect_embeddings(model, test_loader)
                model.load_state_dict(best_state)
                ckpt_name = f"{safe_name(dataset_name)}__{safe_name(model_name)}__n{n}__B{str(B).replace('.', 'p')}__seed{seed}.pt"
                ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
                meta = {'dataset': dataset_name, 'model': model_name, 'seed': seed, 'n': n, 'B': B, 'best_epoch': best_epoch, 'best_val': best_val, 'best_test': best_test, 'in_dim': in_dim, 'out_dim': out_dim, 'hidden': HID, 'mid': MID, 'dropout': DROP, 'lr': LR, 'batch': BATCH, 'epochs': EPOCHS}
                save_checkpoint(ckpt_path, model, meta)
                galign = compute_galign(best_emb)
                dalign = compute_dalign(best_emb)
                params = count_params(model)
                phm_params = count_phm_params(model)
                memory_mb = measure_memory_mb(model)
                infer_sec = measure_inference_time(model, test_loader, repeat=3)
                accs.append(best_test)
                vals.append(best_val)
                gs.append(galign)
                ds.append(dalign)
                ps.append(params)
                phs.append(phm_params)
                mems.append(memory_mb)
                infs.append(infer_sec)
                all_seed_rows.append([dataset_name, model_name, seed, n, B, best_epoch, best_val, best_test, galign, dalign, params, phm_params, memory_mb, infer_sec, ckpt_path])
                ckpt_rows.append([dataset_name, model_name, seed, n, B, best_epoch, best_val, best_test, ckpt_path])
            mean_acc = float(np.mean(accs))
            std_acc = float(np.std(accs))
            mean_val = float(np.mean(vals))
            mean_g = float(np.mean(gs))
            mean_d = float(np.mean(ds))
            mean_p = float(np.mean(ps))
            mean_ph = float(np.mean(phs))
            mean_mem = float(np.mean(mems))
            mean_inf = float(np.mean(infs))
            if model_name == 'Baseline-GraphSAGE':
                baseline_params = mean_p
            red = baseline_params / mean_p if baseline_params is not None else 1.0
            summary_rows.append([dataset_name, model_name, n, B, mean_acc, std_acc, mean_val, mean_g, mean_d, mean_p, mean_ph, red, mean_mem, mean_inf])
            if model_name == 'Baseline-GraphSAGE':
                print(f'Acc {mean_acc:.3f}±{std_acc:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | Mem {mean_mem:.3f} MB | Infer {mean_inf:.4f}s')
            elif model_name == 'BCOS-GraphSAGE':
                print(f'B={B:.1f} | Acc {mean_acc:.3f}±{std_acc:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | Red by {red:.2f}x | Mem {mean_mem:.3f} MB | Infer {mean_inf:.4f}s')
            else:
                prefix = f'n={n}'
                if model_name == 'PHC-BCOS-GraphSAGE':
                    prefix = f'B={B:.1f}, n={n}'
                print(f'{prefix} | Acc {mean_acc:.3f}±{std_acc:.3f} | GAlign {mean_g:.3f} | DAlign {mean_d:.3f} | Params {mean_p / 1000.0:.1f}K | PHM {mean_ph / 1000.0:.1f}K | Red by {red:.2f}x | Mem {mean_mem:.3f} MB | Infer {mean_inf:.4f}s')
seed_df = pd.DataFrame(all_seed_rows, columns=['dataset', 'model', 'seed', 'n', 'B', 'best_epoch', 'best_val_acc', 'acc', 'galign', 'dalign', 'params', 'phm_params', 'memory_mb', 'inference_time_sec', 'checkpoint'])
summary_df = pd.DataFrame(summary_rows, columns=['dataset', 'model', 'n', 'B', 'acc_mean', 'acc_std', 'val_acc_mean', 'galign', 'dalign', 'params', 'phm_params', 'red_by', 'memory_mb', 'inference_time_sec'])
curve_df = pd.DataFrame(curve_rows, columns=['dataset', 'model', 'seed', 'n', 'B', 'epoch', 'train_loss', 'val_acc', 'test_acc'])
ckpt_df = pd.DataFrame(ckpt_rows, columns=['dataset', 'model', 'seed', 'n', 'B', 'best_epoch', 'best_val_acc', 'best_test_acc', 'checkpoint'])
seed_df.to_csv(os.path.join(SAVE_DIR, 'seedwise_results.csv'), index=False)
summary_df.to_csv(os.path.join(SAVE_DIR, 'summary_results.csv'), index=False)
curve_df.to_csv(os.path.join(SAVE_DIR, 'training_curves.csv'), index=False)
ckpt_df.to_csv(os.path.join(SAVE_DIR, 'checkpoint_index.csv'), index=False)

# Selects best by accuracy.
def select_best_by_accuracy(df):
    rows = []
    for ((dataset, model), g) in df.groupby(['dataset', 'model']):
        gg = g.sort_values(by=['acc_mean', 'acc_std', 'params'], ascending=[False, True, True])
        rows.append(gg.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)

# For resource plots: - Baseline, PHC, BCOS: use best-accuracy associated setting.
def select_resource_representative(df):
    rows = []
    for ((dataset, model), g) in df.groupby(['dataset', 'model']):
        if model == 'PHC-BCOS-GraphSAGE':
            best_acc = g['acc_mean'].max()
            candidates = g[g['acc_mean'] >= best_acc - RESOURCE_ACC_TOL].copy()
            selected = candidates.sort_values(by=['memory_mb', 'inference_time_sec', 'params'], ascending=[True, True, True]).iloc[0]
        else:
            selected = g.sort_values(by=['acc_mean', 'acc_std', 'params'], ascending=[False, True, True]).iloc[0]
        rows.append(selected)
    return pd.DataFrame(rows).reset_index(drop=True)
best_df = select_best_by_accuracy(summary_df)
resource_df = select_resource_representative(summary_df)
best_df.to_csv(os.path.join(SAVE_DIR, 'best_by_accuracy.csv'), index=False)
resource_df.to_csv(os.path.join(SAVE_DIR, 'resource_plot_selected_configs.csv'), index=False)
final_ckpt_rows = []
for (_, row) in best_df.iterrows():
    temp = seed_df[(seed_df.dataset == row.dataset) & (seed_df.model == row.model) & (seed_df.n == row.n) & (seed_df.B == row.B)].copy()
    temp['distance_to_mean'] = (temp['acc'] - row.acc_mean).abs()
    chosen = temp.sort_values(['distance_to_mean', 'acc'], ascending=[True, False]).iloc[0]
    src = chosen.checkpoint
    dst = os.path.join(CKPT_DIR, f'BEST__{safe_name(row.dataset)}__{safe_name(row.model)}.pt')
    ckpt = torch.load(src, map_location='cpu')
    torch.save(ckpt, dst)
    final_ckpt_rows.append([row.dataset, row.model, row.n, row.B, row.acc_mean, row.acc_std, chosen.seed, dst])
final_ckpt_df = pd.DataFrame(final_ckpt_rows, columns=['dataset', 'model', 'n', 'B', 'acc_mean', 'acc_std', 'chosen_seed', 'best_checkpoint'])
final_ckpt_df.to_csv(os.path.join(SAVE_DIR, 'final_best_checkpoints.csv'), index=False)
for (_, row) in final_ckpt_df.iterrows():
    dataset_name = row.dataset
    model_name = row.model
    cfg = DATASET_CONFIG[dataset_name]
    dataset = load_dataset(dataset_name)
    in_dim = dataset.num_features
    out_dim = dataset.num_classes
    set_seed(int(row.chosen_seed))
    (_, _, test_loader) = build_loaders(dataset, batch=cfg['batch'])
    model = build_model(model_name=model_name, in_dim=in_dim, hid=cfg['hidden'], mid=cfg['mid'], out_dim=out_dim, n=int(row.n), B=float(row.B), drop=cfg['dropout']).to(DEVICE)
    (model, _) = load_checkpoint(model, row.best_checkpoint, DEVICE)
    full_acc = evaluate_sparsified(model, test_loader, sparsity=0.0)
    for sp in FIDELITY_SPARSITY_LEVELS:
        sparse_acc = evaluate_sparsified(model, test_loader, sparsity=sp)
        fidelity = sparse_acc / max(full_acc, 1e-08)
        fidelity_rows.append([dataset_name, model_name, int(row.n), float(row.B), float(sp), float(full_acc), float(sparse_acc), float(fidelity)])
fidelity_df = pd.DataFrame(fidelity_rows, columns=['dataset', 'model', 'n', 'B', 'sparsity', 'full_acc', 'sparse_acc', 'fidelity'])
fidelity_df.to_csv(os.path.join(SAVE_DIR, 'fidelity_sparsity.csv'), index=False)

# Saves barplot.
def save_barplot(df, x, y, hue, title, ylabel, filename, rotate=True):
    plt.figure(figsize=(10, 6))
    if hue is None:
        sns.barplot(data=df, x=x, y=y)
    else:
        sns.barplot(data=df, x=x, y=y, hue=hue)
    if rotate:
        plt.xticks(rotation=20, ha='right')
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=300)
    plt.close()

# Saves lineplot.
def save_lineplot(df, x, y, hue, title, ylabel, filename, style=None):
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x=x, y=y, hue=hue, style=style, marker='o')
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=300)
    plt.close()
for dataset_name in DATASETS:
    best_temp = best_df[best_df.dataset == dataset_name].copy()
    resource_temp = resource_df[resource_df.dataset == dataset_name].copy()
    full_temp = summary_df[summary_df.dataset == dataset_name].copy()
    fid_temp = fidelity_df[fidelity_df.dataset == dataset_name].copy()
    save_barplot(best_temp, 'model', 'acc_mean', None, f'{dataset_name}: Best Accuracy by Model', 'Mean Accuracy', f'{dataset_name}_best_accuracy_by_model.png')
    save_barplot(best_temp, 'model', 'params', None, f'{dataset_name}: Parameters at Best Accuracy', 'Parameters', f'{dataset_name}_params_at_best_accuracy.png')
    save_barplot(best_temp, 'model', 'red_by', None, f'{dataset_name}: Parameter Reduction at Best Accuracy', 'Reduction by ×', f'{dataset_name}_parameter_reduction_at_best_accuracy.png')
    save_barplot(best_temp, 'model', 'galign', None, f'{dataset_name}: GAlign at Best Accuracy', 'GAlign', f'{dataset_name}_galign_at_best_accuracy.png')
    save_barplot(best_temp, 'model', 'dalign', None, f'{dataset_name}: DAlign at Best Accuracy', 'DAlign', f'{dataset_name}_dalign_at_best_accuracy.png')
    save_barplot(resource_temp, 'model', 'memory_mb', None, f'{dataset_name}: Memory vs Model', 'Memory (MB)', f'{dataset_name}_memory_vs_model.png')
    save_barplot(resource_temp, 'model', 'inference_time_sec', None, f'{dataset_name}: Inference Time vs Model', 'Inference Time (s)', f'{dataset_name}_inference_time_vs_model.png')
    save_lineplot(fid_temp, 'sparsity', 'fidelity', 'model', f'{dataset_name}: Fidelity vs Sparsity', 'Fidelity = Sparse Accuracy / Full Accuracy', f'{dataset_name}_fidelity_vs_sparsity.png')
    save_lineplot(fid_temp, 'sparsity', 'sparse_acc', 'model', f'{dataset_name}: Sparse Accuracy vs Sparsity', 'Sparse Accuracy', f'{dataset_name}_sparse_accuracy_vs_sparsity.png')
    bcos_temp = full_temp[full_temp.model == 'BCOS-GraphSAGE'].copy()
    if len(bcos_temp) > 0:
        save_lineplot(bcos_temp, 'B', 'acc_mean', None, f'{dataset_name}: BCOS Accuracy vs B-value', 'Mean Accuracy', f'{dataset_name}_bcos_accuracy_vs_B.png')
        save_lineplot(bcos_temp, 'B', 'galign', None, f'{dataset_name}: BCOS GAlign vs B-value', 'GAlign', f'{dataset_name}_bcos_galign_vs_B.png')
        save_lineplot(bcos_temp, 'B', 'dalign', None, f'{dataset_name}: BCOS DAlign vs B-value', 'DAlign', f'{dataset_name}_bcos_dalign_vs_B.png')
    phc_temp = full_temp[full_temp.model == 'PHC-GraphSAGE'].copy()
    if len(phc_temp) > 0:
        save_lineplot(phc_temp, 'n', 'acc_mean', None, f'{dataset_name}: PHC Accuracy vs n-value', 'Mean Accuracy', f'{dataset_name}_phc_accuracy_vs_n.png')
        save_lineplot(phc_temp, 'n', 'params', None, f'{dataset_name}: PHC Parameters vs n-value', 'Parameters', f'{dataset_name}_phc_params_vs_n.png')
    phb_temp = full_temp[full_temp.model == 'PHC-BCOS-GraphSAGE'].copy()
    if len(phb_temp) > 0:
        plt.figure(figsize=(11, 7))
        pivot = phb_temp.pivot(index='n', columns='B', values='acc_mean')
        sns.heatmap(pivot, annot=True, fmt='.3f', cmap='viridis')
        plt.title(f'{dataset_name}: PHC-BCOS Accuracy Heatmap over n and B')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_phc_bcos_acc_heatmap_n_B.png'), dpi=300)
        plt.close()
        plt.figure(figsize=(11, 7))
        pivot = phb_temp.pivot(index='n', columns='B', values='red_by')
        sns.heatmap(pivot, annot=True, fmt='.2f', cmap='magma')
        plt.title(f'{dataset_name}: PHC-BCOS Reduction Heatmap over n and B')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_phc_bcos_reduction_heatmap_n_B.png'), dpi=300)
        plt.close()
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=phb_temp, x='params', y='acc_mean', hue='B', size='n', sizes=(40, 220), palette='viridis')
        plt.title(f'{dataset_name}: PHC-BCOS Accuracy vs Parameters by B and n')
        plt.xlabel('Parameters')
        plt.ylabel('Mean Accuracy')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_phc_bcos_accuracy_params_scatter_B_n.png'), dpi=300)
        plt.close()
        save_lineplot(phb_temp, 'B', 'galign', 'n', f'{dataset_name}: PHC-BCOS GAlign vs B-value for each n', 'GAlign', f'{dataset_name}_phc_bcos_galign_vs_B_by_n.png')
        save_lineplot(phb_temp, 'B', 'dalign', 'n', f'{dataset_name}: PHC-BCOS DAlign vs B-value for each n', 'DAlign', f'{dataset_name}_phc_bcos_dalign_vs_B_by_n.png')
    seed_temp = seed_df[seed_df.dataset == dataset_name].copy()
    if len(seed_temp) > 0:
        plt.figure(figsize=(11, 6))
        sns.boxplot(data=seed_temp, x='model', y='acc')
        sns.stripplot(data=seed_temp, x='model', y='acc', alpha=0.45, jitter=True)
        plt.title(f'{dataset_name}: Seed-wise Accuracy Distribution')
        plt.xlabel('Model')
        plt.ylabel('Test Accuracy')
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_seedwise_accuracy_boxplot.png'), dpi=300)
        plt.close()
    save_barplot(best_temp, 'model', 'acc_std', None, f'{dataset_name}: Accuracy Std at Best Configuration', 'Accuracy Std', f'{dataset_name}_accuracy_std_best_config.png')
    plt.figure(figsize=(11, 7))
    sns.scatterplot(data=full_temp, x='params', y='acc_mean', hue='model', style='model', s=95)
    plt.title(f'{dataset_name}: Accuracy vs Parameter Trade-off Across All Configurations')
    plt.xlabel('Parameters')
    plt.ylabel('Mean Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_accuracy_vs_params_all_configs.png'), dpi=300)
    plt.close()
    plt.figure(figsize=(11, 7))
    sns.scatterplot(data=full_temp, x='red_by', y='acc_mean', hue='model', style='model', s=95)
    plt.title(f'{dataset_name}: Accuracy vs Parameter Reduction Across All Configurations')
    plt.xlabel('Parameter reduction by ×')
    plt.ylabel('Mean Accuracy')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_accuracy_vs_reduction_all_configs.png'), dpi=300)
    plt.close()
    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=full_temp, x='galign', y='dalign', hue='model', style='model', size='acc_mean', sizes=(40, 220))
    plt.title(f'{dataset_name}: GAlign vs DAlign Across All Configurations')
    plt.xlabel('GAlign')
    plt.ylabel('DAlign')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_galign_vs_dalign_all_configs.png'), dpi=300)
    plt.close()
    phc_temp = full_temp[full_temp.model == 'PHC-GraphSAGE'].copy()
    if len(phc_temp) > 0:
        save_lineplot(phc_temp, 'n', 'acc_mean', None, f'{dataset_name}: PHC Accuracy vs n-value', 'Mean Accuracy', f'{dataset_name}_phc_accuracy_vs_n.png')
        save_lineplot(phc_temp, 'n', 'params', None, f'{dataset_name}: PHC Parameters vs n-value', 'Parameters', f'{dataset_name}_phc_params_vs_n.png')
        save_lineplot(phc_temp, 'n', 'red_by', None, f'{dataset_name}: PHC Reduction vs n-value', 'Reduction by ×', f'{dataset_name}_phc_reduction_vs_n.png')
        save_lineplot(phc_temp, 'n', 'galign', None, f'{dataset_name}: PHC GAlign vs n-value', 'GAlign', f'{dataset_name}_phc_galign_vs_n.png')
        save_lineplot(phc_temp, 'n', 'dalign', None, f'{dataset_name}: PHC DAlign vs n-value', 'DAlign', f'{dataset_name}_phc_dalign_vs_n.png')
    if len(phb_temp) > 0:
        for (metric, label) in [('galign', 'GAlign'), ('dalign', 'DAlign'), ('memory_mb', 'Memory MB'), ('inference_time_sec', 'Inference Time'), ('params', 'Parameters')]:
            pivot = phb_temp.pivot(index='n', columns='B', values=metric)
            plt.figure(figsize=(10, 6))
            sns.heatmap(pivot, annot=True, fmt='.3f' if metric not in ['params'] else '.0f')
            plt.title(f'{dataset_name}: PHC-BCOS {label} Heatmap over n and B')
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, f'{dataset_name}_phc_bcos_{metric}_heatmap_n_B.png'), dpi=300)
            plt.close()
        save_lineplot(phb_temp, 'n', 'acc_mean', 'B', f'{dataset_name}: PHC-BCOS Accuracy vs n-value for each B', 'Mean Accuracy', f'{dataset_name}_phc_bcos_accuracy_vs_n_by_B.png')
        save_lineplot(phb_temp, 'n', 'red_by', 'B', f'{dataset_name}: PHC-BCOS Reduction vs n-value for each B', 'Reduction by ×', f'{dataset_name}_phc_bcos_reduction_vs_n_by_B.png')
save_barplot(best_df, 'model', 'acc_mean', 'dataset', 'Merged: Best Accuracy by Model and Dataset', 'Mean Accuracy', 'merged_best_accuracy_by_model_dataset.png')
save_barplot(best_df, 'model', 'params', 'dataset', 'Merged: Parameters at Best Accuracy', 'Parameters', 'merged_params_at_best_accuracy.png')
save_barplot(best_df, 'model', 'red_by', 'dataset', 'Merged: Parameter Reduction at Best Accuracy', 'Reduction by ×', 'merged_parameter_reduction_at_best_accuracy.png')
save_barplot(best_df, 'model', 'galign', 'dataset', 'Merged: GAlign at Best Accuracy', 'GAlign', 'merged_galign_at_best_accuracy.png')
save_barplot(best_df, 'model', 'dalign', 'dataset', 'Merged: DAlign at Best Accuracy', 'DAlign', 'merged_dalign_at_best_accuracy.png')
save_barplot(resource_df, 'model', 'memory_mb', 'dataset', 'Merged: Memory vs Model', 'Memory (MB)', 'merged_memory_vs_model.png')
save_barplot(resource_df, 'model', 'inference_time_sec', 'dataset', 'Merged: Inference Time vs Model', 'Inference Time (s)', 'merged_inference_time_vs_model.png')
plt.figure(figsize=(11, 7))
sns.lineplot(data=fidelity_df, x='sparsity', y='fidelity', hue='model', style='dataset', marker='o')
plt.title('Merged: Fidelity vs Sparsity')
plt.ylabel('Fidelity = Sparse Accuracy / Full Accuracy')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'merged_fidelity_vs_sparsity.png'), dpi=300)
plt.close()
for dataset_name in DATASETS:
    best_configs = best_df[best_df.dataset == dataset_name]
    for (_, b) in best_configs.iterrows():
        temp = curve_df[(curve_df.dataset == b.dataset) & (curve_df.model == b.model) & (curve_df.n == b.n) & (curve_df.B == b.B)].copy()
        if len(temp) == 0:
            continue
        mean_curve = temp.groupby('epoch', as_index=False).agg({'train_loss': 'mean', 'val_acc': 'mean', 'test_acc': 'mean'})
        plt.figure(figsize=(10, 6))
        plt.plot(mean_curve['epoch'], mean_curve['train_loss'], label='Train Loss')
        plt.title(f'{dataset_name}: {b.model} Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(CURVE_DIR, f'{dataset_name}_{safe_name(b.model)}_train_loss.png'), dpi=300)
        plt.close()
        plt.figure(figsize=(10, 6))
        plt.plot(mean_curve['epoch'], mean_curve['val_acc'], label='Validation Accuracy')
        plt.plot(mean_curve['epoch'], mean_curve['test_acc'], label='Test Accuracy')
        plt.title(f'{dataset_name}: {b.model} Validation/Test Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(CURVE_DIR, f'{dataset_name}_{safe_name(b.model)}_acc_curve.png'), dpi=300)
        plt.close()
print('\n' + '=' * 80)
print('BEST CONFIGURATION BY MEAN ACCURACY')
print('=' * 80)
for (_, r) in best_df.sort_values(['dataset', 'model']).iterrows():
    print(f'{r.dataset:8s} | {r.model:22s} | Acc {r.acc_mean:.3f}±{r.acc_std:.3f} | n={int(r.n)} | B={float(r.B):.1f} | GAlign {r.galign:.3f} | DAlign {r.dalign:.3f} | Params {r.params / 1000.0:.1f}K | Red {r.red_by:.2f}x')
elapsed_min = (time.time() - start_total) / 60.0
print('\n' + '=' * 80)
print('ALL EXPERIMENTS COMPLETED')
print(f'Device: {DEVICE}')
print(f'Total Time: {elapsed_min:.2f} minutes')
print(f'Results saved in: {SAVE_DIR}')
print(f'Checkpoints saved in: {CKPT_DIR}')
print(f'Plots saved in: {PLOT_DIR}')
print(f'Training curves saved in: {CURVE_DIR}')
print('=' * 80)
