# Loads the SubgraphX implementation of DIG without its optional dependencies.

from __future__ import print_function
import importlib
import os
import sys
import traceback
import types
VERBOSE = True
SubgraphX = None
available = False
error = None
route = None
notes = []

# Put a real-enough module in sys.modules so its __init__ is skipped.
def _stub_parent(pkgname, path):
    m = types.ModuleType(pkgname)
    m.__path__ = [path]
    m.__package__ = pkgname
    m.__file__ = os.path.join(path, '__init__.py')
    sys.modules[pkgname] = m
    return m

# Locate dig/xgraph/method on disk without executing dig's __init__.
def _find_pkg_dir():
    import importlib.util
    spec = importlib.util.find_spec('dig')
    if spec is None or not spec.submodule_search_locations:
        raise ImportError('dig is not installed (no spec)')
    root = list(spec.submodule_search_locations)[0]
    d = os.path.join(root, 'xgraph', 'method')
    if not os.path.isdir(d):
        raise ImportError('no xgraph/method under %s' % root)
    return (root, d)

def _clear_dig():
    for k in [k for k in list(sys.modules) if k == 'dig' or k.startswith('dig.')]:
        sys.modules.pop(k, None)

# Load dig.xgraph.method.subgraphx with the package __init__ skipped.
def _route_direct():
    _clear_dig()
    (root, method_dir) = _find_pkg_dir()
    _stub_parent('dig', root)
    _stub_parent('dig.xgraph', os.path.join(root, 'xgraph'))
    _stub_parent('dig.xgraph.method', method_dir)
    mod = importlib.import_module('dig.xgraph.method.subgraphx')
    return getattr(mod, 'SubgraphX')

# The ordinary import, for the record.
def _route_plain():
    _clear_dig()
    mod = importlib.import_module('dig.xgraph.method')
    return getattr(mod, 'SubgraphX')
for (name, fn) in (('direct (skip method/__init__.py)', _route_direct), ('plain  (from dig.xgraph.method)', _route_plain)):
    try:
        SubgraphX = fn()
        (available, route) = (True, name)
        if VERBOSE:
            print('  dig_shim2: SubgraphX loaded via %s' % name)
        break
    except Exception as e:
        error = e
        notes.append('%-34s -> %s: %s' % (name, type(e).__name__, str(e)[:90]))
        if VERBOSE:
            print('  dig_shim2: %s failed -- %s: %s' % (name.split()[0], type(e).__name__, str(e)[:90]))
if __name__ == '__main__':
    print('=' * 74)
    print('dig_shim2 self-test')
    print('=' * 74)
    print('  SubgraphX available : %s' % available)
    print('  route               : %s' % (route or 'none'))
    for n in notes:
        print('    %s' % n)
    if available:
        import inspect
        print('\n  class    : %s' % SubgraphX)
        try:
            sig = inspect.signature(SubgraphX.__init__)
            print('  __init__ : %s' % sig)
        except Exception as e:
            print('  __init__ : could not read (%s)' % e)
        for meth in ('explain', '__call__', 'forward'):
            if hasattr(SubgraphX, meth):
                try:
                    print('  .%-8s: %s' % (meth, inspect.signature(getattr(SubgraphX, meth))))
                except Exception:
                    print('  .%-8s: present' % meth)
        src = getattr(sys.modules.get(SubgraphX.__module__, None), '__file__', '?')
        print('  file     : %s' % src)
        try:
            import subprocess
            out = subprocess.run(['grep', '-c', 'captum', src], capture_output=True, text=True).stdout.strip()
            print('  captum mentions in that file: %s' % (out or '0'))
        except Exception:
            pass
    else:
        print('\n  full traceback of the last attempt:')
        traceback.print_exception(type(error), error, error.__traceback__)
        print('\n  -> SubgraphX comes out of the table.')
        print('     The other five explainers run without it.')
    print()
    for mod in ('torch', 'captum'):
        try:
            m = importlib.import_module(mod)
            print('  %-7s %s' % (mod, getattr(m, '__version__', '?')))
        except Exception as e:
            print('  %-7s problem: %s' % (mod, e))
