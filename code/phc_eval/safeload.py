# Imports the model builders of the training scripts without running them.

from __future__ import print_function
import ast
import os
import sys
import types
__version__ = '1.3-registers-in-sys-modules'
KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Try)
try:
    KEEP = KEEP + (ast.AsyncFunctionDef,)
except AttributeError:
    pass

# Execute only the definitions in `path`.
def load_defs(path, name=None, require=(), strict=True, verbose=True):
    path = os.path.expanduser(path)
    with open(path, 'r') as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    (kept, dropped) = ([], [])
    for (i, node) in enumerate(tree.body):
        if isinstance(node, KEEP):
            kept.append(node)
            continue
        if i == 0 and isinstance(node, ast.Expr) and isinstance(getattr(node, 'value', None), ast.Constant) and isinstance(node.value.value, str):
            kept.append(node)
            continue
        dropped.append((type(node).__name__, getattr(node, 'lineno', -1)))
    modname = name or 'safeload_' + os.path.basename(path).replace('.', '_').replace('-', '_')
    mod = types.ModuleType(modname)
    mod.__file__ = path
    sys.modules[modname] = mod
    ns = mod.__dict__
    failed = []
    for node in kept:
        mod1 = ast.Module(body=[node], type_ignores=[])
        ast.fix_missing_locations(mod1)
        kind = type(node).__name__
        try:
            exec(compile(mod1, filename=path, mode='exec'), ns)
        except Exception as e:
            failed.append((kind, getattr(node, 'lineno', -1), '%s: %s' % (type(e).__name__, str(e)[:80])))
    missing = [r for r in require if r not in ns]
    report = {'path': path, 'kept': len(kept), 'dropped': len(dropped), 'dropped_nodes': dropped[:20], 'missing': missing, 'failed': failed, 'module': modname, 'in_sys_modules': modname in sys.modules, 'agg_functions': sorted((k for k in ns if k.endswith('_agg') and callable(ns[k]))), 'n_callables': sum((1 for v in ns.values() if callable(v)))}
    if verbose:
        print('  safeload %s: kept %d definitions, dropped %d executable statements' % (os.path.basename(path), len(kept), len(dropped)))
        if dropped:
            kinds = {}
            for (k, _) in dropped:
                kinds[k] = kinds.get(k, 0) + 1
            print('    dropped: %s' % ', '.join(('%s x%d' % kv for kv in sorted(kinds.items()))))
            print("    (their script's own pipeline lives in those; not running it is the point)")
        if failed:
            hard = [f for f in failed if f[0] in ('FunctionDef', 'ClassDef', 'AsyncFunctionDef', 'Import', 'ImportFrom')]
            print('    %d kept statement(s) could not execute and were skipped:' % len(failed))
            for (kind, ln, msg) in failed[:8]:
                print('      line %-5s %-14s %s' % (ln, kind, msg))
            if hard:
                print('    *** %d of those were definitions or imports, which DOES matter ***' % len(hard))
            else:
                print('    all were module-level assignments, which a def does not need in order to be defined')
        print('    module %r registered in sys.modules: %s' % (modname, modname in sys.modules))
        if report['agg_functions']:
            print('    aggregation functions visible to find_aggs(): %s' % ', '.join(report['agg_functions']))
        else:
            print('    NO *_agg functions found -- edge weighting will fall')
            print('    back to the attention route and may not connect')
        if missing:
            print('    *** MISSING required names: %s ***' % ', '.join(missing))
    if missing and strict:
        raise AttributeError('%s does not define %s after dropping executable statements. If one of those names is bound inside a module-level if/for, it cannot be recovered this way -- transcribe it instead of executing their script.' % (os.path.basename(path), ', '.join(missing)))
    return (ns, report)

# Attribute access over the namespace dict, so callers read naturally.
class _NS(object):

    def __init__(self, ns):
        self.__dict__['_ns'] = ns

    def __getattr__(self, k):
        try:
            return self._ns[k]
        except KeyError:
            raise AttributeError('%r was not defined by the loaded file (it may live inside a module-level if/for that safeload deliberately skipped)' % k)

# load_defs, wrapped so `mod.build_model(...)` works as with import.
def load_module(path, require=(), strict=True, verbose=True):
    (ns, report) = load_defs(path, require=require, strict=strict, verbose=verbose)
    return (_NS(ns), report)

# Load one of their three backbone harnesses, definitions only.
def their_backbone(which, base=None, require=('build_model',), verbose=True):
    base = base or os.path.expanduser(os.environ['PHC_ROOT'] + '/small_benchmarks/Graph-classification/Backbone-graph')
    files = {'gcn': 'gcn-graph.py', 'sage': 'graphSAGE1.py', 'gat': 'gat-graph.py'}
    key = str(which).lower()
    if key not in files:
        raise ValueError('which must be one of %s, got %r' % (sorted(files), which))
    p = os.path.join(base, files[key])
    if not os.path.isfile(p):
        raise IOError('not found: %s' % p)
    return load_module(p, require=require, verbose=verbose)
