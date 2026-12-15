# Recomputes every number of the paper tables from the run results and compares it with the paper.

import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
B = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ['PHC_ROOT'], 'experiments')
B = B.rstrip('/') + '/'
fid = lambda a, b: 2 * a * (1 - b) / (a + 1 - b)
PV = json.loads('{"T2": [{"sec": "node", "ds": "Cora", "bb": "GCN", "pb": 217.6, "pp": 30.6, "vals": [0.791, 0.748, 0.784, 0.765, 0.256, 0.0, 0.262, 0.333], "sds": [0.017, 0.023, 0.013, 0.015, 0.041, 0.0, 0.048, 0.034]}, {"sec": "node", "ds": "Cora", "bb": "GAT", "pb": 218.0, "pp": 31.1, "vals": [0.731, 0.614, 0.759, 0.714, 0.222, 0.037, 0.33, 0.255], "sds": [0.014, 0.014, 0.009, 0.008, 0.035, 0.017, 0.029, 0.036]}, {"sec": "node", "ds": "Cora", "bb": "GraphSAGE", "pb": 251.0, "pp": 35.5, "vals": [0.718, 0.709, 0.75, 0.713, 0.204, 0.173, 0.332, 0.34], "sds": [0.01, 0.02, 0.016, 0.018, 0.025, 0.042, 0.023, 0.04]}, {"sec": "node", "ds": "CiteSeer", "bb": "GCN", "pb": 508.0, "pp": 48.8, "vals": [0.661, 0.663, 0.669, 0.66, 0.158, 0.0, 0.162, 0.234], "sds": [0.014, 0.019, 0.009, 0.016, 0.045, 0.0, 0.071, 0.048]}, {"sec": "node", "ds": "CiteSeer", "bb": "GAT", "pb": 508.4, "pp": 49.3, "vals": [0.631, 0.578, 0.642, 0.612, 0.172, 0.026, 0.252, 0.141], "sds": [0.012, 0.015, 0.01, 0.014, 0.033, 0.018, 0.035, 0.018]}, {"sec": "node", "ds": "CiteSeer", "bb": "GraphSAGE", "pb": 541.4, "pp": 59.5, "vals": [0.612, 0.623, 0.636, 0.613, 0.131, 0.064, 0.202, 0.163], "sds": [0.023, 0.013, 0.008, 0.012, 0.02, 0.07, 0.04, 0.026]}, {"sec": "node", "ds": "PubMed", "bb": "GCN", "pb": 260.9, "pp": 34.0, "vals": [0.747, 0.745, 0.749, 0.763, 0.233, 0.092, 0.148, 0.205], "sds": [0.015, 0.011, 0.019, 0.01, 0.073, 0.148, 0.062, 0.019]}, {"sec": "node", "ds": "PubMed", "bb": "GAT", "pb": 261.6, "pp": 32.9, "vals": [0.726, 0.718, 0.746, 0.732, 0.109, 0.027, 0.092, 0.134], "sds": [0.015, 0.015, 0.015, 0.015, 0.045, 0.024, 0.055, 0.048]}, {"sec": "node", "ds": "PubMed", "bb": "GraphSAGE", "pb": 393.2, "pp": 48.4, "vals": [0.732, 0.728, 0.743, 0.725, 0.075, 0.092, 0.133, 0.108], "sds": [0.01, 0.012, 0.003, 0.01, 0.036, 0.031, 0.053, 0.043]}, {"sec": "node", "ds": "Cornell", "bb": "GCN", "pb": 117.8, "pp": 24.1, "vals": [0.638, 0.657, 0.697, 0.708, 0.175, 0.147, 0.041, 0.109], "sds": [0.065, 0.051, 0.044, 0.052, 0.075, 0.136, 0.029, 0.076]}, {"sec": "node", "ds": "Cornell", "bb": "GAT", "pb": 118.0, "pp": 59.4, "vals": [0.711, 0.746, 0.689, 0.759, 0.042, 0.01, 0.088, 0.0], "sds": [0.029, 0.019, 0.048, 0.045, 0.044, 0.021, 0.076, 0.003]}, {"sec": "node", "ds": "Cornell", "bb": "GraphSAGE", "pb": 126.3, "pp": 23.5, "vals": [0.681, 0.73, 0.722, 0.746, 0.05, 0.033, 0.101, 0.027], "sds": [0.054, 0.061, 0.057, 0.048, 0.068, 0.044, 0.048, 0.038]}, {"sec": "node", "ds": "Texas", "bb": "GCN", "pb": 117.8, "pp": 17.3, "vals": [0.686, 0.781, 0.757, 0.778, 0.229, 0.214, 0.099, 0.111], "sds": [0.068, 0.076, 0.056, 0.067, 0.092, 0.122, 0.097, 0.077]}, {"sec": "node", "ds": "Texas", "bb": "GAT", "pb": 118.0, "pp": 17.6, "vals": [0.795, 0.797, 0.741, 0.819, 0.256, 0.013, 0.099, 0.023], "sds": [0.065, 0.05, 0.066, 0.051, 0.106, 0.019, 0.048, 0.021]}, {"sec": "node", "ds": "Texas", "bb": "GraphSAGE", "pb": 126.3, "pp": 19.3, "vals": [0.757, 0.814, 0.803, 0.827, 0.189, 0.027, 0.232, 0.014], "sds": [0.091, 0.068, 0.062, 0.063, 0.092, 0.034, 0.073, 0.014]}, {"sec": "graph", "ds": "MUTAG", "bb": "GCN", "pb": 5.1, "pp": 3.5, "vals": [0.766, 0.8, 0.8, 0.814, 0.3, 0.439, 0.427, 0.337], "sds": [0.096, 0.066, 0.082, 0.076, 0.237, 0.275, 0.113, 0.221]}, {"sec": "graph", "ds": "MUTAG", "bb": "GAT", "pb": 9.3, "pp": 4.8, "vals": [0.703, 0.738, 0.738, 0.731, 0.161, 0.025, -0.024, 0.008], "sds": [0.105, 0.087, 0.052, 0.086, 0.095, 0.032, 0.198, 0.016]}, {"sec": "graph", "ds": "MUTAG", "bb": "GraphSAGE", "pb": 9.7, "pp": 2.4, "vals": [0.766, 0.786, 0.766, 0.786, 0.483, 0.53, 0.281, 0.234], "sds": [0.066, 0.057, 0.089, 0.086, 0.14, 0.197, 0.13, 0.112]}, {"sec": "graph", "ds": "PROTEINS", "bb": "GCN", "pb": 17.8, "pp": 12.0, "vals": [0.73, 0.732, 0.725, 0.738, 0.314, 0.15, 0.285, 0.309], "sds": [0.027, 0.019, 0.042, 0.029, 0.024, 0.103, 0.134, 0.113]}, {"sec": "graph", "ds": "PROTEINS", "bb": "GAT", "pb": 34.6, "pp": 17.6, "vals": [0.714, 0.73, 0.729, 0.683, 0.312, 0.252, 0.218, 0.084], "sds": [0.017, 0.034, 0.02, 0.021, 0.076, 0.083, 0.062, 0.101]}, {"sec": "graph", "ds": "PROTEINS", "bb": "GraphSAGE", "pb": 34.8, "pp": 6.4, "vals": [0.74, 0.727, 0.725, 0.742, 0.257, 0.197, 0.335, 0.263], "sds": [0.025, 0.03, 0.028, 0.04, 0.148, 0.121, 0.068, 0.067]}, {"sec": "link", "ds": "Amazon-ratings", "bb": "GCN", "pb": 810.0, "pp": 809.0, "vals": [0.924, 0.767, 0.934, 0.927, 0.041, 0.153, 0.071, 0.037], "sds": [0.033, 0.068, 0.017, 0.014, 0.006, 0.211, 0.023, 0.115]}, {"sec": "link", "ds": "Amazon-ratings", "bb": "GAT", "pb": 276.2, "pp": 33.5, "vals": [0.995, 0.993, 0.993, 0.986, 0.534, 0.484, 0.543, 0.46], "sds": [0.001, 0.001, 0.003, 0.001, 0.039, 0.05, 0.055, 0.032]}, {"sec": "link", "ds": "Amazon-ratings", "bb": "GraphSAGE", "pb": 1338.4, "pp": 1333.3, "vals": [0.769, 0.701, 0.779, 0.792, 0.061, 0.073, 0.115, 0.001], "sds": [0.012, 0.067, 0.02, 0.027, 0.007, 0.15, 0.035, 0.001]}, {"sec": "link", "ds": "Roman-empire", "bb": "GCN", "pb": 810.0, "pp": 67.1, "vals": [0.801, 0.776, 0.854, 0.819, 0.273, 0.407, 0.546, 0.462], "sds": [0.008, 0.02, 0.006, 0.005, 0.036, 0.043, 0.059, 0.031]}, {"sec": "link", "ds": "Roman-empire", "bb": "GAT", "pb": 276.2, "pp": 273.4, "vals": [0.844, 0.813, 0.856, 0.85, 0.597, 0.572, 0.462, 0.506], "sds": [0.005, 0.008, 0.004, 0.011, 0.031, 0.057, 0.045, 0.063]}, {"sec": "link", "ds": "Roman-empire", "bb": "GraphSAGE", "pb": 1338.4, "pp": 99.8, "vals": [0.587, 0.67, 0.815, 0.855, 0.456, 0.457, 0.509, 0.431], "sds": [0.011, 0.033, 0.012, 0.01, 0.036, 0.086, 0.064, 0.111]}, {"sec": "link", "ds": "PubMed", "bb": "GCN", "pb": 292.4, "pp": 34.8, "vals": [0.948, 0.973, 0.936, 0.945, 0.627, 0.826, 0.179, 0.352], "sds": [0.003, 0.001, 0.003, 0.003, 0.107, 0.032, 0.037, 0.027]}, {"sec": "link", "ds": "PubMed", "bb": "GAT", "pb": 114.6, "pp": 16.3, "vals": [0.962, 0.969, 0.947, 0.94, 0.84, 0.729, 0.203, 0.336], "sds": [0.003, 0.001, 0.003, 0.005, 0.027, 0.034, 0.036, 0.114]}, {"sec": "link", "ds": "PubMed", "bb": "GraphSAGE", "pb": 425.5, "pp": 211.5, "vals": [0.925, 0.931, 0.942, 0.926, 0.852, 0.781, 0.818, 0.752], "sds": [0.003, 0.005, 0.005, 0.021, 0.022, 0.029, 0.104, 0.246]}], "S4": [[[0.146, 0.026], [0.0, 0.0], [0.151, 0.031], [0.199, 0.025], [-0.055, 0.014], [0.0, 0.0], [-0.035, 0.015], [-0.045, 0.008]], [[0.125, 0.022], [0.019, 0.009], [0.197, 0.021], [0.146, 0.023], [-0.029, 0.005], [-0.009, 0.004], [-0.019, 0.008], [-0.019, 0.006]], [[0.114, 0.015], [0.095, 0.025], [0.198, 0.017], [0.204, 0.028], [-0.031, 0.008], [-0.025, 0.006], [-0.027, 0.008], [-0.031, 0.006]], [[0.086, 0.027], [0.0, 0.0], [0.089, 0.041], [0.133, 0.031], [-0.048, 0.007], [0.0, 0.0], [-0.034, 0.009], [-0.029, 0.009]], [[0.094, 0.02], [0.013, 0.009], [0.144, 0.023], [0.076, 0.01], [-0.024, 0.006], [-0.008, 0.004], [-0.015, 0.005], [-0.016, 0.004]], [[0.07, 0.011], [0.034, 0.038], [0.113, 0.025], [0.089, 0.015], [-0.028, 0.007], [-0.012, 0.011], [-0.007, 0.003], [-0.015, 0.006]], [[0.133, 0.048], [0.054, 0.087], [0.081, 0.035], [0.114, 0.011], [-0.052, 0.017], [-0.025, 0.03], [-0.032, 0.012], [-0.044, 0.015]], [[0.058, 0.026], [0.014, 0.012], [0.049, 0.03], [0.073, 0.028], [-0.024, 0.011], [-0.008, 0.007], [0.014, 0.037], [-0.007, 0.003]], [[0.039, 0.019], [0.049, 0.017], [0.072, 0.03], [0.057, 0.024], [-0.021, 0.013], [-0.021, 0.006], [-0.007, 0.005], [-0.007, 0.006]], [[0.131, 0.06], [0.124, 0.083], [0.054, 0.056], [0.06, 0.045], [-0.021, 0.014], [-0.015, 0.014], [-0.007, 0.01], [-0.012, 0.017]], [[0.15, 0.073], [0.007, 0.01], [0.052, 0.027], [0.012, 0.011], [-0.02, 0.01], [-0.009, 0.011], [-0.012, 0.018], [-0.01, 0.011]], [[0.107, 0.057], [0.014, 0.018], [0.132, 0.047], [0.007, 0.007], [-0.034, 0.016], [-0.007, 0.004], [-0.033, 0.024], [-0.004, 0.004]], [[0.097, 0.045], [0.085, 0.083], [0.021, 0.015], [0.059, 0.043], [-0.041, 0.016], [-0.02, 0.029], [-0.015, 0.025], [-0.016, 0.011]], [[0.022, 0.023], [0.005, 0.011], [0.048, 0.041], [0.0, 0.002], [-0.011, 0.006], [-0.004, 0.006], [-0.005, 0.021], [0.0, 0.001]], [[0.027, 0.037], [0.017, 0.024], [0.054, 0.027], [0.014, 0.02], [-0.015, 0.01], [-0.006, 0.006], [-0.022, 0.024], [-0.005, 0.006]], [[0.19, 0.159], [0.312, 0.212], [0.286, 0.107], [0.22, 0.156], [-0.078, 0.062], [0.038, 0.081], [0.058, 0.096], [0.045, 0.049]], [[0.091, 0.056], [0.013, 0.016], [-0.004, 0.099], [0.004, 0.008], [0.039, 0.111], [-0.002, 0.007], [-0.045, 0.267], [-0.001, 0.008]], [[0.362, 0.146], [0.389, 0.176], [0.168, 0.088], [0.137, 0.071], [0.195, 0.057], [0.107, 0.161], [0.025, 0.119], [0.104, 0.151]], [[0.188, 0.017], [0.083, 0.061], [0.173, 0.091], [0.191, 0.082], [0.044, 0.011], [-0.014, 0.043], [0.025, 0.019], [0.09, 0.07]], [[0.191, 0.059], [0.148, 0.057], [0.126, 0.039], [0.046, 0.058], [0.063, 0.07], [0.075, 0.079], [0.121, 0.031], [0.039, 0.058]], [[0.154, 0.09], [0.115, 0.074], [0.207, 0.051], [0.154, 0.046], [0.009, 0.021], [0.029, 0.057], [0.082, 0.069], [0.07, 0.073]], [[0.462, 0.112], [0.693, 0.043], [0.098, 0.022], [0.213, 0.02], [-0.009, 0.008], [-0.026, 0.009], [-0.028, 0.011], [-0.038, 0.005]], [[0.714, 0.038], [0.563, 0.042], [0.113, 0.023], [0.204, 0.091], [-0.022, 0.012], [-0.038, 0.006], [-0.019, 0.004], [-0.037, 0.034]], [[0.707, 0.035], [0.64, 0.037], [0.656, 0.116], [0.62, 0.21], [-0.073, 0.013], [-0.005, 0.021], [-0.102, 0.026], [-0.048, 0.032]], [[0.158, 0.024], [0.253, 0.033], [0.367, 0.055], [0.299, 0.026], [-0.011, 0.015], [-0.046, 0.012], [-0.088, 0.029], [-0.027, 0.013]], [[0.418, 0.031], [0.394, 0.054], [0.289, 0.034], [0.329, 0.053], [-0.048, 0.018], [-0.059, 0.019], [-0.164, 0.02], [-0.109, 0.016]], [[0.295, 0.03], [0.299, 0.075], [0.326, 0.055], [0.27, 0.086], [-0.012, 0.018], [-0.024, 0.033], [-0.19, 0.043], [-0.157, 0.04]], [[0.021, 0.003], [0.095, 0.136], [0.037, 0.013], [0.023, 0.07], [0.0, 0.0], [-0.033, 0.045], [0.001, 0.0], [-0.002, 0.007]], [[0.365, 0.038], [0.321, 0.045], [0.372, 0.051], [0.298, 0.026], [-0.003, 0.003], [-0.002, 0.004], [-0.019, 0.01], [-0.012, 0.005]], [[0.031, 0.004], [0.044, 0.092], [0.061, 0.02], [0.001, 0.001], [0.0, 0.0], [-0.006, 0.015], [-0.002, 0.008], [0.0, 0.0]]]}')
TOTAL = {'cells': 0, 'bad': 0}

def chk(name, got, paper, nd=3):
    TOTAL['cells'] += 1
    ok = abs(round(float(got), nd) - paper) <= 0.6 * 10 ** (-nd)
    if not ok:
        TOTAL['bad'] += 1
        print('   MISMATCH %-60s result %.4f  paper %s' % (name, got, paper))
    return ok

def head(t):
    print('\n' + '=' * 100 + '\n' + t + '\n' + '=' * 100)
head('Table I  (frozen_variants/summary/per_seed.csv)')
p = pd.read_csv(B + 'frozen_variants/summary/per_seed.csv')
p['fid'] = fid(p.fid_plus_edge, p.fid_minus_edge)
met = {'ogbn-arxiv': 'test_acc', 'Flickr': 'test_acc', 'ogbl-collab': 'test_hits50_recomputed', 'ogbl-ddi': 'test_hits20_recomputed'}
T1 = {('ogbn-arxiv', 'GCN'): (175.1, 44.8, [0.684, 0.672, 0.693, 0.696], [0.312, 0.254, 0.384, 0.303]), ('ogbn-arxiv', 'GAT'): (175.9, 25.9, [0.702, 0.697, 0.692, 0.687], [0.496, 0.513, 0.441, 0.511]), ('ogbn-arxiv', 'SAGE'): (307.5, 154.7, [0.703, 0.7, 0.704, 0.695], [0.512, 0.524, 0.539, 0.56]), ('Flickr', 'GCN'): (261.9, 35.8, [0.505, 0.511, 0.509, 0.514], [0.332, 0.323, 0.235, 0.24]), ('Flickr', 'GAT'): (262.7, 35.1, [0.508, 0.496, 0.517, 0.516], [0.344, 0.303, 0.367, 0.373]), ('Flickr', 'SAGE'): (394.2, 54.3, [0.519, 0.518, 0.518, 0.518], [0.345, 0.457, 0.411, 0.614]), ('ogbl-collab', 'GCN'): (197.1, 26.6, [0.171, 0.266, 0.05, 0.36], [0.478, 0.543, 0.378, 0.411]), ('ogbl-collab', 'GAT'): (66.9, 16.6, [0.207, 0.179, 0.227, 0.33], [0.72, 0.683, 0.387, 0.377]), ('ogbl-collab', 'SAGE'): (330.2, 43.0, [0.294, 0.336, 0.335, 0.416], [0.852, 0.685, 0.891, 0.339]), ('ogbl-ddi', 'GCN'): (229.9, 30.7, [0.118, 0.35, 0.075, 0.342], [0.987, 0.067, 0.98, 0.684]), ('ogbl-ddi', 'GAT'): (232.2, 30.7, [0.232, 0.222, 0.202, 0.349], [0.994, 0.989, 0.984, 0.992]), ('ogbl-ddi', 'SAGE'): (363.0, 38.9, [0.213, 0.352, 0.172, 0.405], [0.909, 0.135, 0.985, 0.926])}
M = ['Baseline', 'PHC', 'B-cos', 'PHC-BCos']
n0 = TOTAL['bad']
for ((ds, bb), (pb, pp, tm, fd)) in T1.items():
    for (i, m) in enumerate(M):
        g = p[(p.dataset == ds) & (p.backbone == bb) & (p.model == m)]
        chk('%s %s %s test' % (ds, bb, m), g[met[ds]].mean(), tm[i])
        chk('%s %s %s Fid' % (ds, bb, m), g.fid.mean(), fd[i])
    emb = 4267 * 256 if ds == 'ogbl-ddi' else 0
    for (m, v) in (('Baseline', pb), ('PHC-BCos', pp)):
        n = int(p[(p.dataset == ds) & (p.backbone == bb) & (p.model == m)].params.iloc[0]) - emb
        chk('%s %s %s params (K)' % (ds, bb, m), n / 1000.0, v, 1)
print('Table I: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
s = pd.read_csv(B + 't36_fid_new/summary.csv')
s = s[~s.file.str.contains('compare')]
s['fam'] = s.file.str.split('/').str[1]
vc = lambda v: (lambda u: 3 if 'PHC-BCOS' in u else 2 if 'BCOS' in u else 1 if 'PHC' in u else 0)(v.upper().replace('PHBCOS', 'PHC-BCOS'))
s['vc'] = s.variant.map(vc)
bbm = {'GCN': 'GCN', 'GAT': 'GAT', 'GraphSAGE': 'SAGE'}
head('Table S9  (t36_fid_new/summary.csv)')
n0 = TOTAL['bad']
for r in PV['T2']:
    g = s[(s.fam == r['sec']) & (s.dataset == r['ds']) & (s.backbone == bbm[r['bb']]) & (s.measure == ('fid_plus_ours' if r['sec'] == 'graph' else 'fid_plus'))]
    mc = 'test_auc' if r['sec'] == 'link' else 'test_acc'
    for k in range(4):
        h = g[g.vc == k].iloc[0]
        t = '%s %s %s v%d' % (r['ds'], r['sec'], r['bb'], k)
        chk(t + ' test', h[mc], r['vals'][k])
        chk(t + ' test sd', h[mc + '_sd'], r['sds'][k])
        chk(t + ' Fid', h.fid, r['vals'][4 + k])
        chk(t + ' Fid sd', h.fid_sd, r['sds'][4 + k])
    chk('%s %s %s params base' % (r['ds'], r['sec'], r['bb']), g[g.vc == 0].params.iloc[0] / 1000.0, r['pb'], 1)
    chk('%s %s %s params PHC-BCos' % (r['ds'], r['sec'], r['bb']), g[g.vc == 3].params.iloc[0] / 1000.0, r['pp'], 1)
print('Table S9: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table S4  (t36_fid_new/summary.csv)')
n0 = TOTAL['bad']
order = ['Cora', 'CiteSeer', 'PubMed', 'Texas', 'Cornell', 'MUTAG', 'PROTEINS', 'PubMed', 'Roman-empire', 'Amazon-ratings']
for (i, v) in enumerate(PV['S4']):
    ds = order[i // 3]
    bb = ['GCN', 'GAT', 'SAGE'][i % 3]
    fam = 'graph' if ds in ('MUTAG', 'PROTEINS') else 'link' if i >= 21 else 'node'
    g = s[(s.fam == fam) & (s.dataset == ds) & (s.backbone == bb) & (s.measure == ('fid_plus_ours' if fam == 'graph' else 'fid_plus'))]
    for k in range(4):
        h = g[g.vc == k].iloc[0]
        t = '%s %s %s v%d' % (ds, fam, bb, k)
        chk(t + ' Fid+', h.fp, v[k][0])
        chk(t + ' Fid+ sd', h.fp_sd, v[k][1])
        chk(t + ' Fid-', h.fm, v[4 + k][0])
        chk(t + ' Fid- sd', h.fm_sd, v[4 + k][1])
print('Table S4: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table II  (stability)')
n0 = TOTAL['bad']
G = {'molhiv': {'ours': [0.61, 0.04, 0.63, 0.03, 0.76, 0.05, 0.66, 0.05, 0.7, 0.06, 0.63, 0.06, 0.476, 0.076, 0.464, 0.083], 'saliency': [0.55, 0.03, 0.56, 0.04, 0.76, 0.03, 0.6, 0.03, 0.66, 0.03, 0.61, 0.06, 0.402, 0.103, 0.391, 0.11], 'ig': [0.75, 0.04, 0.77, 0.03, 0.85, 0.02, 0.79, 0.04, 0.81, 0.04, 0.76, 0.04, 0.579, 0.062, 0.556, 0.058], 'gnnexp': [0.48, 0.03, 0.64, 0.03, 0.87, 0.02, 0.67, 0.04, 0.67, 0.03, 0.66, 0.02, 0.502, 0.071, 0.476, 0.077], 'pg': [0.93, 0.02, 0.93, 0.02, 0.99, 0.0, 0.95, 0.02, 0.95, 0.01, 0.95, 0.01, 0.434, 0.085, 0.415, 0.093], 'idea': [0.92, 0.03, 0.92, 0.02, 0.99, 0.0, 0.94, 0.02, 0.94, 0.02, 0.94, 0.02, 0.311, 0.1, 0.298, 0.098], 'gsiq': [0.24, 0.16, 0.04, 0.13, 0.95, 0.01, 0.51, 0.1, 0.49, 0.09, 0.36, 0.06, 0.346, 0.103, 0.343, 0.11], 'sgx': [0.28, 0.13, 0.35, 0.13, 0.57, 0.13, 0.44, 0.11, 0.41, 0.11, 0.38, 0.13, 0.355, 0.124, 0.355, 0.118]}, 'MUTAG': {'ours': [0.86, 0.04, 0.85, 0.03, 0.93, 0.04, 0.88, 0.04, 0.87, 0.04, 0.84, 0.05, 0.27, 0.177, 0.247, 0.172], 'saliency': [0.76, 0.08, 0.74, 0.06, 0.84, 0.07, 0.78, 0.07, 0.78, 0.06, 0.75, 0.1, 0.184, 0.108, 0.18, 0.108], 'ig': [0.82, 0.06, 0.82, 0.08, 0.88, 0.07, 0.84, 0.06, 0.81, 0.07, 0.8, 0.06, 0.382, 0.154, 0.359, 0.145], 'gnnexp': [0.42, 0.08, 0.75, 0.06, 0.93, 0.05, 0.69, 0.07, 0.69, 0.04, 0.69, 0.07, 0.303, 0.134, 0.271, 0.142], 'pg': [0.82, 0.05, 0.81, 0.06, 0.92, 0.02, 0.87, 0.05, 0.85, 0.04, 0.8, 0.04, 0.235, 0.175, 0.225, 0.157], 'idea': [0.87, 0.03, 0.86, 0.04, 0.91, 0.04, 0.91, 0.03, 0.88, 0.03, 0.81, 0.03, 0.104, 0.083, 0.081, 0.068], 'gsiq': [0.76, 0.06, 0.77, 0.08, 0.87, 0.04, 0.8, 0.08, 0.83, 0.03, 0.72, 0.06, 0.245, 0.089, 0.21, 0.079], 'sgx': [0.32, 0.23, 0.4, 0.14, 0.56, 0.14, 0.47, 0.16, 0.46, 0.1, 0.35, 0.23, 0.204, 0.103, 0.164, 0.093]}}
for (ds, f) in (('molhiv', 'molhiv_stab10/tables/combined/per_seed_values.csv'), ('MUTAG', 'mutag10_cpu/tables/stab_combined/per_seed_values.csv')):
    d = pd.read_csv(B + f)
    d = d[(d.dataset == ds) & (d.model == 'PHC-BCOS')]
    print('  %s: %d seeds' % (ds, d.seed.nunique()))
    for (ex, v) in G[ds].items():
        g = d[d.explainer == ex]
        cols = [g['rho_remove_0.1'], g['rho_add_0.1'], g['rho_noise_0.1'], g.rho_low, g.rho_mid, g.rho_high, fid(g.fidp_clean, g.fidm_clean), fid(g['fidp_remove_0.1'], g['fidm_remove_0.1'])]
        for (j, x) in enumerate(cols):
            nd = 3 if j >= 6 else 2
            chk('%s %s col%d mean' % (ds, ex, j), x.mean(), v[2 * j], nd)
            chk('%s %s col%d sd' % (ds, ex, j), x.std(ddof=1), v[2 * j + 1], nd)
a = pd.read_csv(B + 'arxiv_stab/tables/per_seed.csv')
fa = pd.read_csv(B + 'stability_fid_combined/arxiv_fid_orig_rm_per_seed.csv')
A = {'ours_frozen': [0.998, 0.001, 0.992, 0.002, 0.997, 0.001, 0.993, 0.002, 0.996, 0.002, 0.997, 0.001, 0.359, 0.04, 0.362, 0.042], 'saliency': [0.985, 0.003, 0.935, 0.011, 0.974, 0.002, 0.948, 0.01, 0.96, 0.006, 0.971, 0.004, 0.358, 0.041, 0.361, 0.042], 'ig': [0.991, 0.002, 0.935, 0.01, 0.983, 0.002, 0.971, 0.01, 0.968, 0.006, 0.958, 0.007, 0.374, 0.039, 0.376, 0.041], 'gnnexp': [0.188, 0.039, 0.154, 0.066, 0.979, 0.009, 0.503, 0.056, 0.453, 0.035, 0.369, 0.017, 0.364, 0.066, 0.361, 0.064], 'pgexp': [0.946, 0.024, 0.813, 0.1, 0.99, 0.007, 0.954, 0.033, 0.913, 0.036, 0.841, 0.061, 0.309, 0.072, 0.311, 0.084]}
print('  ogbn-arxiv: which node set reproduces Table II?  (sub = 30 nodes, all = 100 nodes)')
for scope in ('sub', 'all'):
    bad = 0
    tot = 0
    for (ex, v) in A.items():
        g = a[(a.explainer == ex) & (a.scope == scope)]
        if g.empty:
            continue
        cols = [g['spearman_remove_0.1'], g['spearman_add_0.1'], g['spearman_noise_0.1'], g.spearman_low, g.spearman_mid, g.spearman_high]
        for (j, x) in enumerate(cols):
            for (val, pv) in ((x.mean(), v[2 * j]), (x.std(ddof=1), v[2 * j + 1])):
                tot += 1
                bad += abs(round(val, 3) - pv) > 0.0006
    print('     scope %-3s: %d of %d stability cells match the paper' % (scope, tot - bad, tot))
for (ex, v) in A.items():
    g = a[(a.explainer == ex) & (a.scope == 'sub')]
    cols = [g['spearman_remove_0.1'], g['spearman_add_0.1'], g['spearman_noise_0.1'], g.spearman_low, g.spearman_mid, g.spearman_high]
    for (j, x) in enumerate(cols):
        chk('arxiv %s col%d mean' % (ex, j), x.mean(), v[2 * j])
        chk('arxiv %s col%d sd' % (ex, j), x.std(ddof=1), v[2 * j + 1])
    h = fa[fa.explainer == ex]
    for (j, (val, pv)) in enumerate(((h.fid_orig.mean(), v[12]), (h.fid_orig.std(ddof=1), v[13]), (h.fid_rm.mean(), v[14]), (h.fid_rm.std(ddof=1), v[15]))):
        chk('arxiv %s Fid %d' % (ex, j), val, pv)
print("  ogbn-arxiv nodes per seed in the 'sub' set:", sorted(a[a.scope == 'sub'].n_items.unique()))
dd = pd.read_csv(B + 'ddi_expl/tables/stability_per_seed.csv')
dd = dd[(dd.variant == 'PHC-BCOS') & (dd.scope == 'all')]
fd = pd.read_csv(B + 'stability_fid_combined/ddi_fid_orig_rm_per_seed.csv')
D = {'ours_frozen': [0.988, 0.003, 0.953, 0.009, 0.996, 0.0, 0.961, 0.005, 0.977, 0.006, 0.985, 0.006, 0.722, 0.195, 0.722, 0.196], 'saliency': [0.965, 0.003, 0.885, 0.013, 0.914, 0.02, 0.896, 0.015, 0.908, 0.01, 0.924, 0.009, 0.213, 0.114, 0.212, 0.113], 'ig': [0.983, 0.002, 0.949, 0.011, 0.958, 0.035, 0.946, 0.01, 0.952, 0.012, 0.955, 0.016, 0.598, 0.103, 0.599, 0.103], 'gnnexp': [0.001, 0.0, 0.001, 0.0, 1.0, 0.0, 0.334, 0.0, 0.334, 0.0, 0.334, 0.0, 0.17, 0.086, 0.167, 0.084]}
for (ex, v) in D.items():
    g = dd[dd.explainer == ex]
    for (j, k) in enumerate(('remove', 'add', 'noise')):
        x = g[(g.condition == k) & np.isclose(g.level, 0.1)].spearman
        chk('ddi %s %s mean' % (ex, k), x.mean(), v[2 * j])
        chk('ddi %s %s sd' % (ex, k), x.std(ddof=1), v[2 * j + 1])
    for (j, k) in enumerate(('low', 'mid', 'high')):
        x = g.groupby('seed')['spearman_' + k].mean()
        chk('ddi %s %s mean' % (ex, k), x.mean(), v[6 + 2 * j])
        chk('ddi %s %s sd' % (ex, k), x.std(ddof=1), v[7 + 2 * j])
    h = fd[fd.explainer == ex]
    for (j, (val, pv)) in enumerate(((h.fid_orig.mean(), v[12]), (h.fid_orig.std(ddof=1), v[13]), (h.fid_rm.mean(), v[14]), (h.fid_rm.std(ddof=1), v[15]))):
        chk('ddi %s Fid %d' % (ex, j), val, pv)
print('  ogbl-ddi links per seed (scope all):', dd.groupby('explainer').n_items.max().to_dict())
d = pd.read_csv(B + 'molhiv_stab10/tables/combined/per_seed_values.csv')
d = d[(d.dataset == 'molhiv') & (d.model == 'PHC-BCOS') & (d.explainer == 'ours')]
print('  level check, molhiv Ours edge removal: 10%% only = %.2f, average 5/10/20%% = %.2f, paper = 0.61' % (d['rho_remove_0.1'].mean(), d[['rho_remove_0.05', 'rho_remove_0.1', 'rho_remove_0.2']].mean(axis=1).mean()))
print('Table II: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table III  (diag_large_runs/r2_normalised_long.csv)')
n0 = TOTAL['bad']
r = pd.read_csv(B + 'diag_large_runs/r2_normalised_long.csv')
o = r[r.explainer == 'ours']
for ((ds, bb), (vb, vp)) in {('collab', 'SAGE'): (0.782, 0.097), ('ddi', 'GCN'): (0.271, 0.078), ('arxiv', 'GCN'): (0.238, 0.178)}.items():
    for (m, v) in (('B-cos', vb), ('PHC-BCos', vp)):
        x = o[(o.ds == ds) & (o.backbone == bb) & (o.model == m)].groupby('seed').ceiling_mean.first().mean()
        chk('%s %s %s edge reliance' % (ds, bb, m), x, v)
print('Table III: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table IV  (cost_large_eq/extra_cols_cost_*.csv)')
n0 = TOTAL['bad']
V = {'proteins_v2': {'B-cos GCN, Ours (frozen)': [2.52, 0.3, 0.286, 0.134, 2.21, 1.04, 886, 441, 132.5], 'PHC-BCos GCN, Ours (frozen)': [3.71, 0.65, 0.31, 0.113, 6.78, 2.47, 1805, 513, 46.8], 'GCN + Saliency': [1.65, 0.24, 0.257, 0.023, 3.79, 0.339, 2335, 415, 69.5], 'GCN + IG': [30.8, 2.3, 0.243, 0.033, 3.58, 0.48, 117, 18.6, 69.5], 'GCN + GNNExplainer': [201, 13.3, 0.242, 0.03, 3.57, 0.449, 17.8, 2.54, 69.5], 'GCN + PGExplainer': [29.5, 3.27, 0.103, 0.018, 0.789, 0.138, 27.2, 6.27, 134.0], 'GCN + IDEA': [194, 20.2, 0.104, 0.016, 1.05, 0.158, 5.48, 1.25, 101.8], 'GCN + GraphSHAP-IQ': [8585, 2130, 0.289, 0.065, 4.26, 0.959, 0.524, 0.209, 69.5], 'GCN + SubgraphX': [871000.0, 579000.0, 0.233, 0.072, 3.43, 1.07, 0.008, 0.011, 69.5]}, 'molhiv': {'B-cos GCN, Ours (frozen)': [3.19, 0.43, 0.529, 0.046, 1.92, 0.168, 611, 88.9, 281.8], 'PHC-BCos GCN, Ours (frozen)': [3.44, 0.42, 0.495, 0.047, 2.72, 0.261, 806, 139, 185.9], 'GCN + Saliency': [1.46, 0.06, 0.319, 0.123, 1.15, 0.446, 794, 307, 283.0], 'GCN + IG': [28.8, 1.7, 0.55, 0.066, 1.99, 0.239, 69.3, 9.34, 283.0], 'GCN + GNNExplainer': [181, 7.39, 0.428, 0.105, 1.55, 0.379, 8.58, 2.23, 283.0], 'GCN + PGExplainer': [24.1, 3.41, 0.364, 0.149, 1.18, 0.482, 49.9, 20.6, 315.5], 'GCN + IDEA': [2586, 140, 0.145, 0.082, 0.496, 0.281, 0.191, 0.105, 299.3], 'GCN + GraphSHAP-IQ': [5406, 1107, 0.183, 0.154, 0.663, 0.558, 0.134, 0.109, 283.0], 'GCN + SubgraphX': [92230, 56697, 0.214, 0.16, 0.776, 0.579, 0.01, 0.008, 283.0]}}
for (name, rows) in V.items():
    d = pd.read_csv(B + 'cost_large_eq/extra_cols_cost_%s.csv' % name)
    d['f'] = fid(d.fid_plus, d.fid_minus)
    mib = d.model_kib / 1024
    d['fs'] = d.f / mib
    d['fts'] = d.f / (d.explain_ms / 1000 * mib)
    for (row, v) in rows.items():
        g = d[d.row == row]
        for (j, c) in enumerate(('explain_ms', 'f', 'fs', 'fts')):
            (m, sd) = (g[c].mean(), g[c].std(ddof=1))
            dec = lambda y: len(repr(float(y)).split('.')[1].rstrip('0')) if '.' in repr(float(y)) and 'e' not in repr(float(y)) else 0
            rel = lambda x, y: abs(x - y) <= max(0.006 * abs(y), 0.5 * 10 ** (-dec(y)) + 1e-09)
            TOTAL['cells'] += 2
            for (val, pv, lab) in ((m, v[2 * j], 'mean'), (sd, v[2 * j + 1], 'sd')):
                if not rel(val, pv):
                    TOTAL['bad'] += 1
                    print('   MISMATCH %s %s %s %s result %.4g paper %s' % (name, row, c, lab, val, pv))
        chk('%s %s size KiB' % (name, row), g.model_kib.iloc[0], v[8], 1)
for row in ('B-cos GCN, Ours (frozen)', 'GCN + IG'):
    d = pd.read_csv(B + 'cost_large_eq/extra_cols_cost_molhiv.csv')
    d['f'] = fid(d.fid_plus, d.fid_minus)
    x = d[d.row == 'PHC-BCos GCN, Ours (frozen)'].set_index('seed').f.sort_index()
    y = d[d.row == row].set_index('seed').f.sort_index()
    print('  molhiv paired t-test PHC-BCos vs %s: p = %.3f' % (row, ttest_rel(x, y).pvalue))
print('Table IV: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table S5  (two_ds/combined/summary.csv)')
n0 = TOTAL['bad']
t = pd.read_csv(B + 'two_ds/combined/summary.csv')
S5 = {'molhiv': [('ours', 'BCOS', 0.64, 0.03, 0.48, 0.02, 0.117), ('ours', 'PHC-BCOS', 0.6, 0.02, 0.46, 0.02, 0.134), ('saliency', 'Baseline', 0.62, 0.04, 0.51, 0.04, 0.089), ('ig', 'Baseline', 0.75, 0.03, 0.6, 0.03, 0.089), ('gnnexp', 'Baseline', 0.47, 0.03, 0.4, 0.02, 0.089), ('pg', 'Baseline', 0.96, 0.01, 0.86, 0.03, 0.089), ('idea', 'Baseline', 0.95, 0.01, 0.77, 0.03, 0.089), ('gsiq', 'Baseline', 0.24, 0.05, 0.33, 0.04, 0.102), ('sgx', 'Baseline', 0.33, 0.1, 0.48, 0.09, 0.12)], 'MUTAG': [('ours', 'BCOS', 0.85, 0.04, 0.62, 0.04, 0.076), ('ours', 'PHC-BCOS', 0.86, 0.02, 0.7, 0.07, 0.078), ('saliency', 'Baseline', 0.86, 0.02, 0.7, 0.05, 0.014), ('ig', 'Baseline', 0.89, 0.03, 0.75, 0.06, 0.014), ('gnnexp', 'Baseline', 0.43, 0.05, 0.39, 0.04, 0.014), ('pg', 'Baseline', 0.88, 0.03, 0.7, 0.07, 0.014), ('idea', 'Baseline', 0.9, 0.02, 0.7, 0.08, 0.014), ('gsiq', 'Baseline', 0.83, 0.03, 0.64, 0.04, 0.014), ('sgx', 'Baseline', 0.42, 0.21, 0.68, 0.14, 0.014)]}
for (ds, rows) in S5.items():
    for (me, mo, r1, r1s, j1, j1s, fl) in rows:
        h = t[(t.dataset == ds) & (t.method == me) & (t.model == mo)].iloc[0]
        for (val, pv, nd) in ((h.rho_mean, r1, 2), (h.rho_sd, r1s, 2), (h.jac_mean, j1, 2), (h.jac_sd, j1s, 2), (h.flip_rate_mean, fl, 3)):
            chk('%s %s %s' % (ds, me, mo), val, pv, nd)
    print('  %s seeds: %s' % (ds, sorted(t[t.dataset == ds].seeds.unique())))
print('Table S5: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table S6  (cost_large_eq_gpu, time_phcbcos_orig, cost_link)')
n0 = TOTAL['bad']
c = pd.read_csv(B + 'cost_large_eq_gpu/C_cpu_gpu_per_seed.csv')
to = pd.read_csv(B + 'time_phcbcos_orig/per_seed.csv')
S6 = {'ogbn-arxiv': {'saliency': (34.2, 0.33, 0.494, 15.5, 684.0), 'ig': (666, 0.365, 0.546, 0.858, 684.0), 'gnnexp': (3403, 0.297, 0.445, 0.139, 684.0), 'pgexp': (890, 0.333, 0.389, 0.516, 876.5), 'B-cos': (50.3, 0.427, 0.639, 13.5, 684.0), 'PHC-BCos original': (46.1, 0.356, 2.08, 45.1, 175.0)}, 'Flickr': {'saliency': (5.54, 0.106, 0.106, 18.9, 1023.0), 'ig': (119, 0.416, 0.416, 3.49, 1023.0), 'gnnexp': (624, 0.127, 0.127, 0.198, 1023.0), 'pgexp': (326, 0.135, 0.114, 0.349, 1215.5), 'B-cos': (10.7, 0.273, 0.273, 27.8, 1023.0), 'PHC-BCos original': (10.6, 0.249, 1.82, 169, 140.0)}}
for (ds, rows) in S6.items():
    for (k, (tm, f0, fs0, fts0, sz)) in rows.items():
        if k in ('B-cos', 'PHC-BCos original'):
            g = to[(to.dataset == ds) & (to.row == k) & (to.scope == 'sub30')]
            (fp, fm, tt) = (g.fid_plus, g.fid_minus, g.explain_ms_amortised)
        else:
            g = c[(c.dataset == ds) & (c.model == 'Baseline') & (c.explainer == k) & (c.scope == 'sub30')]
            (fp, fm, tt) = (g.fid_plus_gpu, g.fid_minus_gpu, g.explain_ms_amortised_gpu)
        f = fid(fp, fm)
        mib = g.size_kib / 1024
        for (lab, val, pv) in (('time', tt.mean(), tm), ('Fid', f.mean(), f0), ('Fid/size', (f / mib).mean(), fs0), ('Fid/(t*size)', (f / (tt / 1000 * mib)).mean(), fts0), ('size', g.size_kib.iloc[0], sz)):
            TOTAL['cells'] += 1
            if abs(val - pv) > 0.006 * abs(pv) + 0.0006:
                TOTAL['bad'] += 1
                print('   MISMATCH %s %s %s result %.4g paper %s' % (ds, k, lab, val, pv))
lk = pd.read_csv(B + 'cost_link/summary.csv')
print('  link rows (cost_link/summary.csv), compare by eye with Table S6:')
print(lk[['dataset', 'model', 'explainer', 'time_ms', 'total_s', 'fid', 'fid_per_size', 'fid_per_t_size', 'size_kib']].to_string(index=False))
print('Table S6 (node rows): %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table S7  (diag_large_runs/r2_normalised_long.csv)')
n0 = TOTAL['bad']
S7 = {('arxiv', 'GCN', 'B-cos'): [0.237, 0.026, 0.062, 0.01, -0.019, 0.005, 0.069, 0.011, 0.238], ('arxiv', 'GCN', 'PHC-BCos'): [0.178, 0.024, 0.037, 0.011, -0.041, 0.006, 0.038, 0.013, 0.178], ('arxiv', 'GAT', 'B-cos'): [0.282, 0.021, 0.068, 0.013, -0.011, 0.002, 0.069, 0.015, 0.282], ('arxiv', 'GAT', 'PHC-BCos'): [0.337, 0.028, 0.077, 0.018, -0.059, 0.009, 0.078, 0.015, 0.327], ('arxiv', 'SAGE', 'B-cos'): [0.369, 0.035, 0.093, 0.016, -0.006, 0.005, 0.089, 0.018, 0.37], ('arxiv', 'SAGE', 'PHC-BCos'): [0.387, 0.029, 0.093, 0.017, -0.022, 0.007, 0.097, 0.019, 0.387], ('collab', 'GCN', 'B-cos'): [0.204, 0.084, 0.006, 0.024, -0.089, 0.079, 0.012, 0.021], ('collab', 'GCN', 'PHC-BCos'): [0.236, 0.067, 0.028, 0.018, -0.037, 0.021, 0.032, 0.015], ('collab', 'GAT', 'B-cos'): [0.206, 0.078, 0.026, 0.022, -0.031, 0.037, 0.033, 0.023], ('collab', 'GAT', 'PHC-BCos'): [0.201, 0.066, 0.026, 0.017, -0.039, 0.028, 0.031, 0.009], ('collab', 'SAGE', 'B-cos'): [0.787, 0.106, 0.115, 0.039, -0.045, 0.016, 0.131, 0.031], ('collab', 'SAGE', 'PHC-BCos'): [0.187, 0.047, 0.067, 0.017, -0.04, 0.019, 0.069, 0.021], ('ddi', 'GCN', 'B-cos'): [0.892, 0.087, -0.024, 0.032, -0.076, 0.103, -0.031, 0.035], ('ddi', 'GCN', 'PHC-BCos'): [0.557, 0.215, 0.002, 0.003, -0.087, 0.049, -0.001, 0.002], ('ddi', 'GAT', 'B-cos'): [0.861, 0.04, 0.012, 0.011, -0.123, 0.045, 0.006, 0.007], ('ddi', 'GAT', 'PHC-BCos'): [0.904, 0.065, 0.022, 0.015, -0.096, 0.065, 0.027, 0.035], ('ddi', 'SAGE', 'B-cos'): [0.886, 0.037, 0.018, 0.013, -0.109, 0.041, 0.013, 0.013], ('ddi', 'SAGE', 'PHC-BCos'): [0.79, 0.097, 0.007, 0.009, -0.166, 0.08, 0.006, 0.006]}
for ((ds, bb, mo), v) in S7.items():
    g = r[(r.ds == ds) & (r.backbone == bb) & (r.model == mo) & (r.scope == ('all' if ds == 'arxiv' else 'sub10'))]
    (o_, q_) = (g[g.explainer == 'ours'], g[g.explainer == 'random'])
    got = [o_.fid_plus.mean(), o_.fid_plus.std(ddof=1), q_.fid_plus.mean(), q_.fid_plus.std(ddof=1), o_.fid_minus.mean(), o_.fid_minus.std(ddof=1), q_.fid_minus.mean(), q_.fid_minus.std(ddof=1)]
    if ds == 'arxiv':
        got.append(o_.ceiling_mean.mean())
    for (j, (val, pv)) in enumerate(zip(got, v)):
        chk('%s %s %s col%d' % (ds, bb, mo, j), val, pv)
print('Table S7: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Table S8  (diag_large_runs/r1_long.csv, gpu_extra/E2_per_seed.csv)')
n0 = TOTAL['bad']
r1 = pd.read_csv(B + 'diag_large_runs/r1_long.csv')
r1['fid'] = fid(r1.fid_plus, r1.fid_minus)
e2 = pd.read_csv(B + 'gpu_extra/E2_per_seed.csv')
S8 = {('arxiv', 'gnnexp'): ('2/1/0', '2/1/0'), ('arxiv', 'pgexp'): ('3/0/0', '3/0/0'), ('arxiv', 'ig'): ('0/1/2', '0/0/3'), ('collab', 'gnnexp'): ('2/1/0', '2/1/0'), ('collab', 'ig'): ('0/2/1', '0/1/2'), ('ddi', 'gnnexp'): ('3/0/0', '3/0/0'), ('ddi', 'ig'): ('2/1/0', '2/1/0')}

# Win / tie / loss from a paired t-test (p < 0.05).
def wtl(x, y):
    p_ = ttest_rel(np.asarray(x), np.asarray(y)).pvalue
    return 'T' if p_ >= 0.05 else 'W' if np.mean(x) > np.mean(y) else 'L'
for ((ds, ex), pv) in S8.items():
    for (mo, want) in zip(('B-cos', 'PHC-BCos'), pv):
        cnt = {'W': 0, 'T': 0, 'L': 0}
        for bb in ('GCN', 'GAT', 'SAGE'):
            if ex == 'ig' and ds != 'arxiv':
                h = e2[(e2.ds == ds) & (e2.backbone == bb) & (e2.model == mo)].sort_values('seed')
                cnt[wtl(fid(h.fid_plus_edge, h.fid_minus_edge), fid(h.fid_plus_ig, h.fid_minus_ig))] += 1
            else:
                g = r1[(r1.ds == ds) & (r1.backbone == bb) & (r1.model == mo)]
                j = g[g.explainer == 'ours'].set_index('seed').fid.to_frame('o').join(g[g.explainer == ex].set_index('seed').fid.to_frame('x'), how='inner')
                cnt[wtl(j.o, j.x)] += 1
        got = '%d/%d/%d' % (cnt['W'], cnt['T'], cnt['L'])
        TOTAL['cells'] += 1
        if got != want:
            TOTAL['bad'] += 1
            print('   MISMATCH %s %s %s result %s paper %s' % (ds, ex, mo, got, want))
print('Table S8: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('Numbers in the text')
n0 = TOTAL['bad']
p = pd.read_csv(B + 'frozen_variants/summary/per_seed.csv')
g = p[(p.dataset == 'ogbn-arxiv') & (p.backbone == 'GCN')]
print('  arxiv GCN accuracy PHC-BCos vs B-cos: p = %.4f (paper 0.0504)' % ttest_rel(g[g.model == 'PHC-BCos'].sort_values('seed').test_acc, g[g.model == 'B-cos'].sort_values('seed').test_acc).pvalue)
for (f, key, pts) in (('b_sweep_plot/per_seed.csv', ('molhiv', 'GCN'), {1.5: 0.495, 2.5: 0.565}), ('b_sweep_plot2/per_seed.csv', ('arxiv', 'GCN'), {1.5: 0.303, 2.5: 0.339}), ('b_sweep_plot/per_seed.csv', ('collab', 'GAT'), {1.0: 0.377, 3.0: 0.481}), ('b_sweep_plot2/per_seed.csv', ('ddi', 'SAGE'), {2.5: 0.926, 3.0: 0.585})):
    d = pd.read_csv(B + f)
    d = d[(d.dataset == key[0]) & (d.backbone == key[1]) & (d.model == 'PHC-BCOS')]
    d['f'] = fid(d.fid_plus, d.fid_minus)
    for (b, v) in pts.items():
        chk('B sweep %s %s B=%s Fid' % (key[0], key[1], b), d[d.B == b].f.mean(), v)
print('Text: %s' % ('all match' if TOTAL['bad'] == n0 else '%d mismatches' % (TOTAL['bad'] - n0)))
head('TOTAL: %d cells checked, %d mismatches' % (TOTAL['cells'], TOTAL['bad']))
