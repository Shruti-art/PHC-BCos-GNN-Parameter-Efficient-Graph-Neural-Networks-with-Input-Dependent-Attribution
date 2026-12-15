# Explanation time and stored model size (KiB) for the cost tables.

import time
import numpy as np
try:
    import torch
    _HAVE_TORCH = True
except Exception:
    _HAVE_TORCH = False

def _sync():
    if _HAVE_TORCH and torch.cuda.is_available():
        torch.cuda.synchronize()

# Wall-clock for forward pass + attribution, in milliseconds.
def time_explanation(explain_fn, data, target, repeats=10, warmup=3):
    for _ in range(int(warmup)):
        explain_fn(data, target)
    _sync()
    times = []
    for _ in range(int(repeats)):
        _sync()
        t0 = time.perf_counter()
        explain_fn(data, target)
        _sync()
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.asarray(times, dtype=float)
    return {'ms_median': float(np.median(t)), 'ms_mean': float(t.mean()), 'ms_sd': float(t.std(ddof=1)) if t.size > 1 else 0.0, 'ms_min': float(t.min()), 'repeats': int(t.size), 'warmup_discarded': int(warmup)}

# Trainable parameters and the bytes they occupy.
def model_size(model):
    if not _HAVE_TORCH:
        raise RuntimeError('torch required')
    n = sum((p.numel() for p in model.parameters() if p.requires_grad))
    b = sum((p.numel() * p.element_size() for p in model.parameters() if p.requires_grad))
    buf = sum((x.numel() * x.element_size() for x in model.buffers()))
    return {'params': int(n), 'param_mb': b / 1024.0 ** 2, 'buffer_mb': buf / 1024.0 ** 2, 'total_mb': (b + buf) / 1024.0 ** 2}

# Peak CUDA memory during one call, reported SEPARATELY from model size.
def peak_activation_mb(fn, *args, **kwargs):
    if not (_HAVE_TORCH and torch.cuda.is_available()):
        return float('nan')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn(*args, **kwargs)
    _sync()
    return torch.cuda.max_memory_allocated() / 1024.0 ** 2

# Save weights plus the metadata needed to reproduce the row.
def save_checkpoint(path, model, meta):
    if not _HAVE_TORCH:
        raise RuntimeError('torch required')
    required = ('dataset', 'backbone', 'variant', 'seed')
    missing = [k for k in required if k not in meta]
    if missing:
        raise ValueError('checkpoint meta is missing %s' % missing)
    torch.save({'state_dict': model.state_dict(), 'meta': dict(meta), 'size': model_size(model)}, path)
    return path
