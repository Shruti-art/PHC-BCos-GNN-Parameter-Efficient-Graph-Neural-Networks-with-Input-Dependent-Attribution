# Edge removal, edge addition and Gaussian feature noise for the stability study.

import numpy as np
LEVELS = (0.05, 0.1, 0.2)

# Randomly delete `frac` of the edges.
def drop_edges(edge_index, frac, rng, undirected=True):
    ei = np.asarray(edge_index)
    E = ei.shape[1]
    if E == 0 or frac <= 0:
        return ei.copy()
    if undirected:
        (src, dst) = (ei[0], ei[1])
        canon = np.stack([np.minimum(src, dst), np.maximum(src, dst)])
        (_, inv) = np.unique(canon, axis=1, return_inverse=True)
        n_pairs = inv.max() + 1
        n_drop = int(round(frac * n_pairs))
        if n_drop < 1:
            return ei.copy()
        drop = set(rng.choice(n_pairs, size=n_drop, replace=False).tolist())
        keep = np.array([i not in drop for i in inv], dtype=bool)
    else:
        n_drop = int(round(frac * E))
        if n_drop < 1:
            return ei.copy()
        keep = np.ones(E, dtype=bool)
        keep[rng.choice(E, size=n_drop, replace=False)] = False
    return ei[:, keep]

# Add Gaussian noise of magnitude `frac` x (feature std).
def add_feature_noise(x, frac, rng, per_feature=True):
    x = np.asarray(x, dtype=float)
    if frac <= 0:
        return x.copy()
    if per_feature:
        sd = x.std(axis=0, keepdims=True)
    else:
        sd = np.full((1, x.shape[1]), x.std())
    sd = np.where(sd > 0, sd, 1.0)
    return x + rng.normal(0.0, 1.0, size=x.shape) * (frac * sd)

# Node degrees.
def node_degrees(edge_index, num_nodes):
    ei = np.asarray(edge_index)
    deg = np.zeros(int(num_nodes), dtype=float)
    if ei.size:
        np.add.at(deg, ei[0], 1.0)
    return deg

# Split nodes into equal-count degree bins.
def density_strata(degrees, n_bins=3, labels=('sparse', 'medium', 'dense')):
    d = np.asarray(degrees, dtype=float)
    qs = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(d, qs)
    edges[0] -= 1e-09
    edges[-1] += 1e-09
    strata = np.digitize(d, edges[1:-1], right=True)
    return (strata, edges, list(labels[:n_bins]))

# Group already-computed per-node robustness by degree stratum.
def robustness_by_density(per_node_rank_corr, per_node_jaccard, degrees, n_bins=3):
    (strata, edges, labels) = density_strata(degrees, n_bins=n_bins)
    rc = np.asarray(per_node_rank_corr, dtype=float)
    jc = np.asarray(per_node_jaccard, dtype=float)
    rows = []
    for s in range(n_bins):
        sel = strata == s
        if not sel.any():
            continue
        rows.append({'stratum': labels[s], 'degree_range': '%.0f-%.0f' % (edges[s], edges[s + 1]), 'n_nodes': int(sel.sum()), 'mean_degree': float(np.asarray(degrees)[sel].mean()), 'rank_corr': float(np.nanmean(rc[sel])), 'jaccard': float(np.nanmean(jc[sel]))})
    return rows

# Average degree and edge density, for the dataset-level version.
def graph_density_stats(edge_index, num_nodes):
    n = float(num_nodes)
    e = float(np.asarray(edge_index).shape[1])
    return {'num_nodes': int(num_nodes), 'num_edges': int(e), 'avg_degree': e / n if n else float('nan'), 'density': e / (n * (n - 1)) if n > 1 else float('nan')}
