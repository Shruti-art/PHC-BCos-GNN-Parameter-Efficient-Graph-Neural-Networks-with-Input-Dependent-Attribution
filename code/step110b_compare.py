# Collects the per-seed results of the step110 runs into one folder per family.

import glob
import os
import pandas as pd
RE = os.path.join(os.environ['PHC_ROOT'], 'experiments')
NEW = os.path.join(RE, 'frozen_tables3to6')
O = os.path.join(NEW, 'compare')
FAM = {'node': 'node_fid', 'feat': 'feature_fid', 'link': 'link_fid', 'lfeat': 'link_feature_fid', 'graph': 'graph_fid', 'gfeat': 'graph_feature_fid', 'gsub': 'graph_subgraph_fid'}
SKIP = ('partial', 'check', '_acc', 'smoke', 'summary', 'completeness')

def load(folder):
    fs = [f for f in glob.glob(os.path.join(folder, '*.csv')) if not any((s in os.path.basename(f) for s in SKIP))]
    D = []
    for f in fs:
        x = pd.read_csv(f)
        if 'seed' in x and 'variant' in x:
            D.append(x)
    if not D:
        return None
    D = pd.concat(D, ignore_index=True)
    key = [c for c in ('dataset', 'backbone', 'variant', 'seed', 'split') if c in D]
    return (D.drop_duplicates(key, keep='last'), key)

def ms(x):
    x = pd.Series(x).dropna()
    return '' if not len(x) else '%.4f ± %.4f' % (x.mean(), x.std(ddof=1)) if len(x) > 1 else '%.4f' % x.mean()

# Command-line entry point.
def main():
    os.makedirs(os.path.join(O, 'seedwise'), exist_ok=True)
    comp = []
    for (fam, old) in FAM.items():
        r = load(os.path.join(NEW, fam))
        if r is None:
            print(fam, 'no new results')
            continue
        (N, key) = r
        r0 = load(os.path.join(RE, old))
        (Od, _) = r0 if r0 else (None, None)
        for (_, row) in N.iterrows():
            nm = '%s_%s_%s_%s_s%d%s.csv' % (fam, row.get('dataset'), row.get('backbone', ''), row['variant'], int(row['seed']), '_split%d' % int(row['split']) if 'split' in row and row['split'] == row['split'] else '')
            pd.DataFrame([row]).to_csv(os.path.join(O, 'seedwise', nm), index=False)
        cols = [c for c in N.columns if 'fid_' in c and (Od is None or c in Od)]
        gk = [c for c in ('dataset', 'backbone', 'variant') if c in N]
        rows = []
        for (g, q) in N.groupby(gk):
            g = g if isinstance(g, tuple) else (g,)
            r_ = dict(zip(gk, g), seeds_frozen=q.seed.nunique())
            p = Od
            if p is not None:
                for (k, val) in zip(gk, g):
                    if k in p:
                        p = p[p[k] == val]
                r_['seeds_plain'] = p.seed.nunique()
            for c in cols:
                r_[c + '_plain'] = ms(p[c]) if p is not None and c in p else ''
                r_[c + '_frozen'] = ms(q[c])
                if p is not None and c in p and len(p[c].dropna()):
                    r_[c + '_diff'] = round(float(q[c].mean() - p[c].mean()), 4)
            rows.append(r_)
        pd.DataFrame(rows).to_csv(os.path.join(O, 'compare_%s.csv' % fam), index=False)
        print('%-6s runs new %d (old %s), cells %d, Fid columns %s' % (fam, len(N), len(Od) if Od is not None else '-', len(rows), cols))
        for f in glob.glob(os.path.join(NEW, fam, 'completeness_*.csv')):
            c = pd.read_csv(f)
            c.insert(0, 'family', fam)
            comp.append(c)
    if comp:
        C = pd.concat(comp, ignore_index=True)
        C.to_csv(os.path.join(O, 'completeness.csv'), index=False)
        print('completeness: runs %d, ok %d, max %.2e, graph edge vs tab:gt max %.2e' % (len(C), int(C.compl_ok.sum()), C.compl_frozen_max.max(), C.edge_vs_tabgt_max.max()))
if __name__ == '__main__':
    main()
