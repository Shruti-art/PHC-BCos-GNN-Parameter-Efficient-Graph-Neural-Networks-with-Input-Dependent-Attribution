# Fid+, Fid- and Fid (area over sparsity 0.2-0.8), completeness, Spearman correlation and top-k Jaccard.

import numpy as np
__version__ = '1.8-tie-correct-average-precision'
try:
    from scipy.stats import spearmanr
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False
_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz
DEFAULT_SPARSITY = (0.0, 0.2, 0.4, 0.6, 0.8)
REPORT_AT = (0.2, 0.4, 0.6, 0.8)

class NotAProbability(ValueError):
    pass

# Refuse logits.
def _check_prob(v, where):
    a = np.asarray(v, dtype=float)
    if a.size and (np.nanmin(a) < -1e-06 or np.nanmax(a) > 1.0 + 1e-06):
        raise NotAProbability('%s produced %.4g .. %.4g, which is outside [0, 1]: predict_fn is returning logits, not probabilities.  Fidelity on logits is not comparable across variants -- it made plain B-cos look 144x more faithful than PHC-B-cos purely through logit scale.  Wrap the model with softmax (phc_eval.baselines.probability_predictor).' % (where, np.nanmin(a), np.nanmax(a)))
    return a

# Group the two directions of each undirected edge under one id.
def edge_pair_groups(edge_index):
    ei = np.asarray(edge_index)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError('edge_index must be [2, E]')
    lo = np.minimum(ei[0], ei[1])
    hi = np.maximum(ei[0], ei[1])
    key = lo.astype(np.int64) * (int(ei.max()) + 2) + hi.astype(np.int64)
    (_u, gid) = np.unique(key, return_inverse=True)
    return (gid, int(gid.max()) + 1 if gid.size else 0)

# Boolean mask keeping the top (1 - sparsity) fraction by score.
def topk_mask(scores, sparsity, groups=None, reduce='mean'):
    scores = np.asarray(scores, dtype=float).ravel()
    n = scores.size
    if groups is None:
        keep = max(1, min(n, int(round((1.0 - float(sparsity)) * n))))
        mask = np.zeros(n, dtype=bool)
        mask[np.argsort(-scores)[:keep]] = True
        return mask
    groups = np.asarray(groups, dtype=np.int64).ravel()
    if groups.size != n:
        raise ValueError('groups has %d entries for %d scores' % (groups.size, n))
    g = int(groups.max()) + 1
    tot = np.zeros(g, dtype=float)
    cnt = np.zeros(g, dtype=float)
    np.add.at(tot, groups, scores)
    np.add.at(cnt, groups, 1.0)
    gs = tot / np.maximum(cnt, 1.0) if reduce == 'mean' else tot
    keepg = max(1, min(g, int(round((1.0 - float(sparsity)) * g))))
    sel = np.zeros(g, dtype=bool)
    sel[np.argsort(-gs)[:keepg]] = True
    return sel[groups]

# Fid+ and Fid- across a sparsity grid, for ONE instance.
def fidelity_curve(predict_fn, apply_mask_fn, data, scores, target, sparsity=DEFAULT_SPARSITY, groups=None):
    base = float(_check_prob(predict_fn(data), 'predict_fn(data)').ravel()[target])
    (plus, minus) = ([], [])
    for s in sparsity:
        m = topk_mask(scores, s, groups=groups)
        p_removed = float(_check_prob(predict_fn(apply_mask_fn(data, m, keep=False)), 'predict_fn(edges removed)').ravel()[target])
        p_kept = float(_check_prob(predict_fn(apply_mask_fn(data, m, keep=True)), 'predict_fn(edges kept)').ravel()[target])
        plus.append(base - p_removed)
        minus.append(base - p_kept)
    return {'sparsity': list(sparsity), 'fid_plus': plus, 'fid_minus': minus, 'fid_delta': [a - b for (a, b) in zip(plus, minus)]}

# The s = 0 point, reported on its own rather than inside the curve.
def edge_free_reference(curve):
    s = np.asarray(curve['sparsity'], dtype=float)
    j = int(np.argmin(np.abs(s)))
    if abs(s[j]) > 1e-09:
        return None
    return {'fid_plus_all_edges_removed': float(curve['fid_plus'][j]), 'fid_minus_at_zero': float(curve['fid_minus'][j])}

# The three things that must hold, or the apparatus is miswired.
def check_curve_invariants(curve, tol=1e-06, skip_zero=True):
    s = np.asarray(curve['sparsity'], dtype=float)
    p = np.asarray(curve['fid_plus'], dtype=float)
    m = np.asarray(curve['fid_minus'], dtype=float)
    order = np.argsort(s)
    (s, p, m) = (s[order], p[order], m[order])
    zero_at = float(m[0]) if s[0] <= tol else None
    if skip_zero and s.size > 2 and (s[0] <= tol):
        (s, p, m) = (s[1:], p[1:], m[1:])
    (dp, dm) = (np.diff(p), np.diff(m))
    out = {'checked_from_sparsity': float(s[0]), 'fid_minus_at_zero': zero_at, 'fid_minus_at_zero_ok': abs(zero_at) <= 0.0001 if zero_at is not None else None, 'fid_plus_non_increasing': bool((dp <= tol).all()), 'fid_plus_worst_rise': float(dp.max()) if dp.size else 0.0, 'fid_minus_non_decreasing': bool((dm >= -tol).all()), 'fid_minus_worst_fall': float(dm.min()) if dm.size else 0.0}
    out['ok'] = bool(out['fid_plus_non_increasing'] and out['fid_minus_non_decreasing'] and (out['fid_minus_at_zero_ok'] is not False))
    return out

# What fraction of INDIVIDUAL curves are monotone.
def monotonicity_rate(curves, tol=1e-09, skip_zero=True):
    okp = okm = 0
    worst_p = worst_m = 0.0
    for c in curves:
        inv = check_curve_invariants(c, tol=tol, skip_zero=skip_zero)
        okp += 1 if inv['fid_plus_non_increasing'] else 0
        okm += 1 if inv['fid_minus_non_decreasing'] else 0
        worst_p = max(worst_p, inv['fid_plus_worst_rise'])
        worst_m = min(worst_m, inv['fid_minus_worst_fall'])
    n = max(len(curves), 1)
    return {'n': len(curves), 'fid_plus_monotone_rate': okp / float(n), 'fid_minus_monotone_rate': okm / float(n), 'fid_plus_worst_rise': worst_p, 'fid_minus_worst_fall': worst_m}

# Read the curve at the requested sparsity levels (exact grid points).
def fid_at_k(curve, ks=REPORT_AT, which='fid_plus'):
    s = np.asarray(curve['sparsity'], dtype=float)
    v = np.asarray(curve[which], dtype=float)
    out = {}
    for k in ks:
        j = int(np.argmin(np.abs(s - k)))
        if abs(s[j] - k) > 1e-09:
            out['Fid@%d' % round(100 * k)] = float(np.interp(k, s, v))
        else:
            out['Fid@%d' % round(100 * k)] = float(v[j])
    return out

# Normalised area under the fidelity-sparsity curve.
def fid_auc(curve, which='fid_plus', lo=None, hi=None):
    s = np.asarray(curve['sparsity'], dtype=float)
    v = np.asarray(curve[which], dtype=float)
    order = np.argsort(s)
    (s, v) = (s[order], v[order])
    lo = s[0] if lo is None else float(lo)
    hi = s[-1] if hi is None else float(hi)
    sel = (s >= lo - 1e-12) & (s <= hi + 1e-12)
    if sel.sum() < 2:
        return float('nan')
    width = s[sel][-1] - s[sel][0]
    if width <= 0:
        return float('nan')
    return float(_TRAPZ(v[sel], s[sel]) / width)

# Mean +- SD over instances, on a shared sparsity grid.
def aggregate_curves(curves):
    grid = curves[0]['sparsity']
    out = {'sparsity': grid, 'n': len(curves)}
    for key in ('fid_plus', 'fid_minus', 'fid_delta'):
        arr = np.array([c[key] for c in curves], dtype=float)
        out[key] = arr.mean(axis=0).tolist()
        out[key + '_sd'] = arr.std(axis=0, ddof=1).tolist() if len(curves) > 1 else [0.0] * len(grid)
    return out

# Rank-based ROC-AUC, ties averaged.
def _roc_auc(y, s):
    y = np.asarray(y).ravel().astype(float)
    s = np.asarray(s).ravel().astype(float)
    npos = float((y > 0).sum())
    nneg = float((y <= 0).sum())
    if npos == 0 or nneg == 0:
        return float('nan')
    order = np.argsort(s)
    ranks = np.empty(s.size, dtype=float)
    ranks[order] = np.arange(1, s.size + 1, dtype=float)
    (uniq, inv, cnt) = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(uniq.size)
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    return float((ranks[y > 0].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))

# Average precision (PR-AUC), with TIES HANDLED.
def _average_precision(y, s):
    y = np.asarray(y).ravel().astype(float) > 0
    s = np.asarray(s).ravel().astype(float)
    npos = float(y.sum())
    if npos == 0:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    ys = y[order]
    ss = s[order]
    distinct = np.where(np.diff(ss) != 0)[0]
    idx = np.r_[distinct, ss.size - 1]
    tp = np.cumsum(ys)[idx]
    fp = np.cumsum(~ys)[idx]
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec = tp / npos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))

# ROC-AUC and average precision of an attribution against motif labels.
def explanation_auc(scores, ground_truth, groups=None, reduce='mean'):
    s = np.asarray(scores, dtype=float).ravel()
    y = np.asarray(ground_truth, dtype=float).ravel()
    if s.size != y.size:
        raise ValueError('scores has %d entries, ground truth %d' % (s.size, y.size))
    if groups is not None:
        g = np.asarray(groups, dtype=np.int64).ravel()
        if g.size != s.size:
            raise ValueError('groups has %d entries for %d scores' % (g.size, s.size))
        (_u, g) = np.unique(g, return_inverse=True)
        n = int(g.max()) + 1
        st = np.zeros(n)
        ct = np.zeros(n)
        yt = np.zeros(n)
        np.add.at(st, g, s)
        np.add.at(ct, g, 1.0)
        np.add.at(yt, g, y)
        s = st / np.maximum(ct, 1.0)
        y = (yt > 0).astype(float)
    npos = int((y > 0).sum())
    nneg = int((y <= 0).sum())
    return {'roc_auc': _roc_auc(y, s), 'average_precision': _average_precision(y, s), 'n_pos': npos, 'n_neg': nneg, 'n': int(y.size), 'positive_rate': npos / float(max(y.size, 1)), 'defined': bool(npos > 0 and nneg > 0), 'pooled_to_undirected': groups is not None}

# Mean over graphs where the AUC is DEFINED, plus the pooled alternative.
def aggregate_auc(per_graph):
    ok = [r for r in per_graph if r.get('defined')]
    out = {'graphs_total': len(per_graph), 'graphs_defined': len(ok), 'graphs_undefined': len(per_graph) - len(ok)}
    if ok:
        out['roc_auc_mean'] = float(np.nanmean([r['roc_auc'] for r in ok]))
        out['roc_auc_sd'] = float(np.nanstd([r['roc_auc'] for r in ok]))
        out['ap_mean'] = float(np.nanmean([r['average_precision'] for r in ok]))
        out['ap_sd'] = float(np.nanstd([r['average_precision'] for r in ok]))
        out['positive_rate'] = float(np.nanmean([r['positive_rate'] for r in ok]))
    return out

# |sum(contributions) - output| / (|output| + delta).
def completeness_error(contributions, output, delta=1e-12):
    c = np.asarray(contributions, dtype=float).ravel()
    return float(abs(c.sum() - float(output)) / (abs(float(output)) + delta))

# Spearman rank correlation between two attribution vectors.
def rank_correlation(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    n = min(a.size, b.size)
    (a, b) = (a[:n], b[:n])
    if n < 3 or np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return float('nan')
    if _HAVE_SCIPY:
        return float(spearmanr(a, b).correlation)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float('nan')

# Overlap of the top-k sets: |A n B| / |A u B|.
def topk_jaccard(a, b, k=10):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    k = int(min(k, a.size, b.size))
    if k < 1:
        return float('nan')
    sa = set(np.argsort(-a)[:k].tolist())
    sb = set(np.argsort(-b)[:k].tolist())
    union = sa | sb
    return float(len(sa & sb) / len(union)) if union else float('nan')

# Compare an attribution before and after a perturbation, ALIGNED.
def attribution_stability(base_scores, pert_scores, keep_mask=None, base_groups=None, pert_groups=None, k_frac=0.2):
    b = np.asarray(base_scores, dtype=float).ravel()
    p_ = np.asarray(pert_scores, dtype=float).ravel()
    if keep_mask is not None:
        keep = np.asarray(keep_mask, dtype=bool).ravel()
        if keep.size != b.size:
            raise ValueError('keep_mask has %d entries for %d base scores' % (keep.size, b.size))
        b = b[keep]
        if base_groups is not None:
            base_groups = np.asarray(base_groups).ravel()[keep]
    if b.size != p_.size:
        raise ValueError('after alignment, %d base vs %d perturbed scores -- the keep_mask does not match this perturbation' % (b.size, p_.size))

    def pool(v, g):
        if g is None:
            return v
        g = np.asarray(g, dtype=np.int64).ravel()
        (_u, g) = np.unique(g, return_inverse=True)
        n = int(g.max()) + 1
        tot = np.zeros(n)
        cnt = np.zeros(n)
        np.add.at(tot, g, v)
        np.add.at(cnt, g, 1.0)
        return tot / np.maximum(cnt, 1.0)
    if base_groups is not None and pert_groups is None:
        pert_groups = base_groups
    bb = pool(b, base_groups)
    pp = pool(p_, pert_groups)
    if bb.size != pp.size:
        (bb, pp) = (b, p_)
        pooled = False
    else:
        pooled = base_groups is not None
    k = max(2, int(round(k_frac * bb.size)))
    return {'n': int(bb.size), 'pooled_to_undirected': bool(pooled), 'rank_corr': rank_correlation(bb, pp), 'jaccard': topk_jaccard(bb, pp, k=k), 'k': k}

# Attribution stability under one perturbation level.
def robustness(explain_fn, perturb_fn, data, target, level, k=10, repeats=3, seed=0):
    rng = np.random.default_rng(seed)
    base = np.asarray(explain_fn(data, target), dtype=float).ravel()
    (rc, jac) = ([], [])
    for _ in range(int(repeats)):
        pert = perturb_fn(data, level, rng)
        a = np.asarray(explain_fn(pert, target), dtype=float).ravel()
        rc.append(rank_correlation(base, a))
        jac.append(topk_jaccard(base, a, k=k))
    return {'level': level, 'rank_corr': float(np.nanmean(rc)), 'rank_corr_sd': float(np.nanstd(rc, ddof=1)) if repeats > 1 else 0.0, 'jaccard': float(np.nanmean(jac)), 'jaccard_sd': float(np.nanstd(jac, ddof=1)) if repeats > 1 else 0.0, 'repeats': int(repeats)}
