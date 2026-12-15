# Stratified test-item sampling for the fidelity and stability runs.

from __future__ import print_function
import os
import numpy as np
__version__ = '1.2-stratified-split'
GT_DIR = os.path.expanduser(os.environ['PHC_ROOT'] + '/experiments/groundtruth')
DEGREE_BINS = 10

# Node features = one-hot of (clipped) degree.
def degree_onehot(data, bins=DEGREE_BINS):
    import torch
    n = int(data.num_nodes)
    ei = data.edge_index
    d = np.zeros(n, dtype=np.int64)
    if ei.numel():
        np.add.at(d, ei[0].cpu().numpy(), 1)
    d = np.clip(d, 0, bins - 1)
    x = np.zeros((n, bins), dtype=np.float32)
    x[np.arange(n), d] = 1.0
    return torch.from_numpy(x)

# True when node features carry no information (so they must be built).
def needs_constructed_features(dataset, n_check=50):
    rows = set()
    for i in range(min(len(dataset), n_check)):
        x = dataset[i].x
        if x is None:
            return True
        for r in x.cpu().numpy().tolist():
            rows.add(tuple(r))
            if len(rows) > 1:
                return False
    return len(rows) <= 1

# Graph-level label per graph, as a numpy array.
def class_labels(dataset):
    return np.array([int(dataset[i].y.view(-1)[0]) for i in range(len(dataset))])

# True when the dataset is sorted by class, so any prefix is skewed.
def is_ordered_by_class(dataset, labels=None):
    y = class_labels(dataset) if labels is None else labels
    return int(np.sum(np.diff(y) != 0)) <= max(1, len(set(y.tolist())) - 1)

# An index that interleaves the classes.
def stratified_index(dataset, labels=None, seed=0, shuffle_within=True):
    y = class_labels(dataset) if labels is None else np.asarray(labels)
    rng = np.random.default_rng(int(seed))
    per = []
    for c in sorted(set(y.tolist())):
        ix = np.where(y == c)[0]
        if shuffle_within:
            ix = ix[rng.permutation(ix.size)]
        per.append(ix)
    out = []
    for k in range(max((p.size for p in per))):
        for p in per:
            if k < p.size:
                out.append(int(p[k]))
    return np.array(out, dtype=np.int64)

# What the first N of this index actually contain for the caption.
def describe_index(dataset, idx, ns=(20, 50, 100)):
    y = class_labels(dataset)
    out = {'full': dict(zip(*[v.tolist() for v in np.unique(y, return_counts=True)]))}
    for n in ns:
        if n <= idx.size:
            sub = y[idx[:n]]
            out['first_%d' % n] = dict(zip(*[v.tolist() for v in np.unique(sub, return_counts=True)]))
    return out

# A train/test split whose TEST set matches the dataset's class balance.
def stratified_split(dataset, labels=None, seed=0, train_frac=0.8, exclude=None):
    y = class_labels(dataset) if labels is None else np.asarray(labels)
    drop = set() if exclude is None else set((int(i) for i in np.asarray(exclude).reshape(-1).tolist()))
    rng = np.random.default_rng(int(seed))
    (tr, te) = ([], [])
    for c in sorted(set(y.tolist())):
        ix = np.array([i for i in np.where(y == c)[0].tolist() if i not in drop], dtype=np.int64)
        if ix.size == 0:
            continue
        ix = ix[rng.permutation(ix.size)]
        k = int(round(train_frac * ix.size))
        k = max(1, min(ix.size - 1, k)) if ix.size > 1 else ix.size
        tr.append(ix[:k])
        te.append(ix[k:])
    tr = np.concatenate(tr) if tr else np.array([], dtype=np.int64)
    te = np.concatenate(te) if te else np.array([], dtype=np.int64)
    tr = tr[rng.permutation(tr.size)]
    te = te[rng.permutation(te.size)]
    return (tr.astype(np.int64), te.astype(np.int64))

# Class counts on each side, so a caption can state the split honestly.
def split_report(dataset, labels, tr, te):
    y = class_labels(dataset) if labels is None else np.asarray(labels)

    def counts(ix):
        if ix.size == 0:
            return {}
        (lab, cnt) = np.unique(y[ix], return_counts=True)
        return dict(zip(lab.tolist(), cnt.tolist()))
    (ctr, cte) = (counts(tr), counts(te))
    full = counts(np.arange(y.size))

    def maj(d):
        return max(d.values()) / float(sum(d.values())) if d else float('nan')
    return {'train': ctr, 'test': cte, 'full': full, 'train_majority': maj(ctr), 'test_majority': maj(cte), 'full_majority': maj(full), 'overlap': len(set(tr.tolist()) & set(te.tolist()))}

# Per-edge 0/1 ground truth for one graph, as wrote it.
def load_edge_groundtruth(name, graph_id, convention='narrow', gt_dir=None):
    d = gt_dir or GT_DIR
    if name.lower().startswith('ba2'):
        if convention not in ('narrow', 'only', 'motif'):
            raise ValueError("BA-2Motifs has a single ground-truth convention; '%s' does not exist for it" % convention)
        p = os.path.join(d, 'ba2motif_gt_%05d.npy' % int(graph_id))
        return np.load(p).astype(np.int8)
    p = os.path.join(d, 'mutagenicity_gt_%05d.npy' % int(graph_id))
    both = np.load(p)
    if convention == 'narrow':
        return both[0].astype(np.int8)
    if convention == 'wide':
        return both[1].astype(np.int8)
    raise ValueError("convention must be 'narrow' or 'wide', got %r" % convention)

# Mutagenicity graphs that failed the valence check (4 of 4337).
def malformed_index(gt_dir=None):
    p = os.path.join(gt_dir or GT_DIR, 'mutagenicity_malformed_index.npy')
    if not os.path.isfile(p):
        return np.array([], dtype=np.int64)
    return np.load(p)

# How many per-graph ground-truth files exist, so a runner can check.
def groundtruth_available(name, gt_dir=None):
    import glob
    d = gt_dir or GT_DIR
    pat = 'ba2motif_gt_*.npy' if name.lower().startswith('ba2') else 'mutagenicity_gt_*.npy'
    return len(glob.glob(os.path.join(d, pat)))
