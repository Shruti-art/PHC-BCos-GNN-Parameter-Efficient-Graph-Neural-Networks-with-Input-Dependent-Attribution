# Fig. S4 and the node / link examples: draws the attribution figures from the saved scores.

import argparse
import math
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
LABEL = {'ours': 'Ours', 'ixg': 'input $\\times$ gradient', 'sal': 'saliency', 'gnnexp': 'GNNExplainer', 'pg': 'PGExplainer', 'idea': 'IDEA', 'gsiq': 'GraphSHAP-IQ'}
PLAIN = {'ours': 'Ours', 'ixg': 'input x gradient', 'sal': 'saliency', 'gnnexp': 'GNNExplainer', 'pg': 'PGExplainer', 'idea': 'IDEA', 'gsiq': 'GraphSHAP-IQ'}
ORDER = ['flickr', 'arxiv', 'collab', 'ddi', 'molhiv']
CMAP = LinearSegmentedColormap.from_list('f7', ['#f3f6f8', '#c8d6df', '#86a6b9', '#41698a', '#1b3550'])
(INK, EDGE, LINE) = ('#1f2f3c', '#3d4f5c', '#8c979f')
EL = 'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn'.split()
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif']

# Targets in the centre, hop-1 nodes on a ring (two targets: own side / shared nodes above and below).
def radial(R):
    (T, disp, hop, par) = (R['targets'], R['disp'], R['hop'], R['parent'])
    E = set(map(tuple, R['edges']))
    adj = lambda u, v: (min(u, v), max(u, v)) in E
    kids = {}
    for v in disp:
        if v not in T:
            kids.setdefault(par.get(v, -1), []).append(v)
    pos = {}
    h1 = sorted([v for v in disp if hop.get(v) == 1], key=lambda v: R['nb'][v])
    wt = lambda v: 1.0 + 0.7 * len(kids.get(v, []))
    if len(T) == 1:
        pos[T[0]] = np.zeros(2)
        tot = sum((wt(v) for v in h1)) or 1.0
        r1 = max(1.35, 0.62 * tot / (2 * math.pi))
        a0 = math.pi / 2
        for v in h1:
            span = 2 * math.pi * wt(v) / tot
            a = a0 - span / 2
            pos[v] = r1 * np.array([math.cos(a), math.sin(a)])
            a0 -= span
    else:
        (pos[T[0]], pos[T[1]]) = (np.array([-0.8, 0.0]), np.array([0.8, 0.0]))
        L = [v for v in h1 if adj(v, T[0]) and (not adj(v, T[1]))]
        Rr = [v for v in h1 if adj(v, T[1]) and (not adj(v, T[0]))]
        Bo = [v for v in h1 if v not in L and v not in Rr]
        (ru, rl) = (Rr[:(len(Rr) + 1) // 2], Rr[(len(Rr) + 1) // 2:])
        seq = ru + Bo[0::2] + L + Bo[1::2] + rl
        n1 = max(len(seq), 1)
        ax_ = max(2.5, 0.72 * n1 / (2 * math.pi) * 1.15)
        a0 = -2 * math.pi * (len(rl) - (len(Rr) % 2 == 0 and len(Rr) > 0) * 0.5) / n1
        for (k, v) in enumerate(seq):
            a = a0 + 2 * math.pi * k / n1
            pos[v] = np.array([ax_ * math.cos(a), 0.8 * ax_ * math.sin(a)])
    maxh = max([hop.get(v, 1) for v in disp] + [1])
    for h in range(2, maxh + 1):
        for p_ in sorted(set((par.get(v, -1) for v in disp if hop.get(v) == h))):
            ch = sorted([v for v in disp if hop.get(v) == h and par.get(v) == p_], key=lambda v: R['nb'][v])
            if p_ not in pos:
                continue
            anchor = pos[T[0]] if len(T) == 1 else pos[T[0]] if np.linalg.norm(pos[p_] - pos[T[0]]) < np.linalg.norm(pos[p_] - pos[T[1]]) else pos[T[1]]
            d = pos[p_] - anchor
            d = d / (np.linalg.norm(d) or 1.0)
            nrm = np.array([-d[1], d[0]])
            for (k, v) in enumerate(ch):
                off = (k - (len(ch) - 1) / 2.0) * 0.95
                pos[v] = pos[p_] + 1.6 * d + off * nrm
    for v in disp:
        if v not in pos:
            a = 2 * math.pi * (hash(int(R['nb'][v])) % 360) / 360.0
            pos[v] = 3.2 * np.array([math.cos(a), math.sin(a)])
    return pos

def molecule(R):
    n = len(R['disp'])
    xy = None
    if R.get('smiles'):
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            m = Chem.MolFromSmiles(R['smiles'])
            if m is not None and m.GetNumAtoms() == n and all((m.GetAtomWithIdx(i).GetAtomicNum() == int(R['atoms'][i]) for i in range(n))):
                AllChem.Compute2DCoords(m)
                c = m.GetConformer()
                xy = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y] for i in range(n)])
        except Exception:
            xy = None
    if xy is None:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(R['edges'])
        p = nx.kamada_kawai_layout(G)
        xy = np.array([p[i] for i in range(n)])
    L = np.median([np.linalg.norm(xy[u] - xy[v]) for (u, v) in R['edges']]) or 1.0
    xy = xy / L
    xy = xy - xy.mean(0)
    return ({i: xy[i] for i in range(n)}, xy is not None)

def rel(R, e):
    s = np.abs(np.asarray(R['scores'][e], np.float64))
    mx = s.max() if s.size and s.max() > 0 else 1.0
    return s / mx

def panel(ax, R, pos, e, small=False):
    mol = R['meta']['dataset'] == 'molhiv'
    r = (0.3 if mol else 0.24) * (1.0 if not small else 1.08)
    fs_id = 5.2 if small else 8.0
    fs_rk = 5.2 if small else 8.0
    lw = 0.6 if small else 1.0
    val = rel(R, e)
    for (u, v) in R['edges']:
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=LINE, lw=lw * 1.1, zorder=1, solid_capstyle='round')
    rk = {i: k + 1 for (k, i) in enumerate(R['top'][e][:3])}
    cen = np.mean(np.array(list(pos.values())), 0)
    for v in R['disp']:
        (x, y) = pos[v]
        c = CMAP(val[v])
        if v in R['targets']:
            ax.add_patch(Circle((x, y), r * 1.42, facecolor='white', edgecolor=INK, lw=lw * 1.3, zorder=2))
        ax.add_patch(Circle((x, y), r, facecolor=c, edgecolor=EDGE, lw=lw, zorder=3))
        if v in rk:
            ax.text(x, y, str(rk[v]), ha='center', va='center_baseline', fontsize=fs_rk, fontweight='bold', color='white' if val[v] > 0.5 else INK, zorder=4)
        if not mol and len(R['disp']) > 18:
            fs_id = min(fs_id, 4.6 if small else 6.8)
        if mol:
            lab = EL[int(R['atoms'][v]) - 1] if 0 < int(R['atoms'][v]) <= len(EL) else '?'
            if lab == 'C':
                continue
            d = np.array([x, y]) - cen
            d = d / (np.linalg.norm(d) or 1.0)
            ax.text(x + d[0] * r * 1.75, y + d[1] * r * 1.75, lab, ha='center', va='center', fontsize=fs_id * 0.9, color=INK, zorder=4)
            continue
        lab = str(int(R['nb'][v]))
        if v in R['targets']:
            (ha_t, dx) = ('center', 0.0)
            if len(R['targets']) == 2:
                left = v == R['targets'][0]
                (ha_t, dx) = ('right', -r * 0.6) if left else ('left', r * 0.6)
            ax.text(x + dx, y - r * 1.42 - (0.12 if small else 0.1), lab, ha=ha_t, va='top', fontsize=fs_id, fontweight='bold', color=INK, zorder=4)
            continue
        d = np.array([x, y]) - cen
        d = d / (np.linalg.norm(d) or 1.0)
        ha = 'left' if d[0] > 0.35 else 'right' if d[0] < -0.35 else 'center'
        va = 'bottom' if d[1] > 0.35 else 'top' if d[1] < -0.35 else 'center'
        ax.text(x + d[0] * r * 1.45, y + d[1] * r * 1.45, lab, ha=ha, va=va, fontsize=fs_id, color=INK, zorder=4)
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    pad = 1.25 if not mol else 0.7
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect('equal')
    ax.axis('off')

def colorbar(fig, rect, small=False):
    cax = fig.add_axes(rect)
    g = np.linspace(0, 1, 256)[None, :]
    cax.imshow(g, aspect='auto', cmap=CMAP, extent=(0, 1, 0, 1))
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1])
    cax.set_xticklabels(['0', '0.5', '1'])
    cax.tick_params(labelsize=6 if small else 8, length=0, pad=2)
    for s in cax.spines.values():
        s.set_visible(False)
    cax.set_title('Relative node score', fontsize=7 if small else 9, color=INK, pad=3)

def one_dataset(R, out, letters):
    M = R['methods']
    mol = R['meta']['dataset'] == 'molhiv'
    pos = molecule(R)[0] if mol else radial(R)
    nc = 2 if len(M) == 4 else 3
    nr = int(math.ceil(len(M) / float(nc)))
    rh = 2.35 if nc == 3 else 2.9
    Hf = rh * nr + 0.8
    fig = plt.figure(figsize=(7.16, Hf))
    hgt = 1 - 0.8 / Hf
    for (k, e) in enumerate(M):
        (rr, cc) = divmod(k, nc)
        ax = fig.add_axes([cc / nc + 0.01, 1 - (rr + 1) * hgt / nr + 0.06 * hgt / nr, 1.0 / nc - 0.02, 0.9 * hgt / nr])
        panel(ax, R, pos, e)
        ax.set_title('(%s) %s, %s' % (letters[k], R['meta']['label'], LABEL[e]), y=-0.08, fontsize=9, family='serif', color='black', va='top')
    colorbar(fig, [0.62, 0.12 / Hf, 0.3, 0.09 / Hf])
    if R['targets']:
        fig.text(0.05, 0.16 / Hf, "Double outline: target%s.  Numbers: each method's top three ranks." % ('s' if len(R['targets']) > 1 else ''), fontsize=8, color=INK)
    else:
        fig.text(0.05, 0.16 / Hf, "Numbers: each method's top three ranks.  Unlabeled atoms are carbon.", fontsize=8, color=INK)
    base = os.path.join(out, 'fig7_%s' % R['meta']['dataset'])
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=300)
    plt.close(fig)
    return base

def combined(Rs, out):
    nc = max((len(R['methods']) for R in Rs))
    nr = len(Rs)
    pw = 7.16 / nc
    fig = plt.figure(figsize=(7.16, pw * 1.18 * nr + 0.55))
    H_ = pw * 1.18 * nr + 0.55
    k = 0
    for (i, R) in enumerate(Rs):
        mol = R['meta']['dataset'] == 'molhiv'
        pos = molecule(R)[0] if mol else radial(R)
        for (j, e) in enumerate(R['methods']):
            bot = 1 - (i + 1) * (pw * 1.18) / H_
            L0 = 0.03
            ax = fig.add_axes([L0 + j * (1 - L0) / nc + 0.003, bot + 0.16 * pw / H_, (1 - L0) / nc - 0.006, pw * 0.98 / H_])
            panel(ax, R, pos, e, small=True)
            ax.set_title('(%s) %s' % ('abcdefghijklmnopqrstuvwxyz'[k], LABEL[e]), y=-0.04, fontsize=6.5, family='serif', va='top')
            k += 1
        fig.text(0.004, 1 - (i + 0.5) * (pw * 1.18) / H_, R['meta']['label'], rotation=90, ha='left', va='center', fontsize=7.5, family='serif')
    colorbar(fig, [0.66, 0.16 / H_, 0.28, 0.07 / H_], small=True)
    fig.text(0.03, 0.17 / H_, "Double outline: target.  Numbers: each method's top three ranks.", fontsize=6.5, color=INK)
    base = os.path.join(out, 'fig7_large_all')
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=300)
    plt.close(fig)
    return base

# Formats nb.
def fmt_nb(R, v):
    if R['meta']['dataset'] == 'molhiv':
        return '%s%d' % (EL[int(R['atoms'][v]) - 1], v)
    return str(int(R['nb'][v]))

def summary(R):
    m = R['meta']
    L = ['== %s, seed %s, n = %s, B = %s: %s' % (m['label'], m['seed'], m['n'], m['B'], m['item_text']), '   %s; identity %.1e; frozen completeness %.1e (float64); neighbourhood %d nodes; shown %d nodes, %d edges' % (m['gate_text'], m['identity_err'], m['compl_err'], len(R['nb']), len(R['disp']), len(R['edges']))]
    for e in R['methods']:
        val = rel(R, e)
        order = np.argsort(-val, kind='stable')
        tr = ''
        if R['targets']:
            tr = '  target rank %s' % ', '.join((str(int(np.where(order == t)[0][0]) + 1) for t in R['targets']))
        L.append('   %-20s top3 %s%s   [%s, %s]' % (PLAIN[e], ', '.join(('%s (%.2f)' % (fmt_nb(R, i), val[i]) for i in R['top'][e][:3])), tr, m['device'][e], '%.1f s' % (m['ms'][e] / 1000.0)))
    return '\n'.join(L)

def head(R):
    if R['meta']['dataset'] == 'molhiv':
        return "Node attributions of the PHC-BCos GCN for one Table~\\ref{tab:stab} prediction. Numbers inside nodes give each method's top three ranks. Color shows attribution magnitude divided by the method's maximum over the molecule."
    return "Node attributions of the PHC-BCos GCN for one Table~\\ref{tab:stab} prediction. A double outline marks the %s. Numbers inside nodes give each method's top three ranks. Adjacent labels are dataset node IDs. Color shows attribution magnitude divided by the method's maximum over the full computational neighborhood." % ('two endpoints of the explained link' if len(R['targets']) > 1 else 'target')

def caption(R, letters):
    m = R['meta']
    M = R['methods']
    pan = '(%s)--(%s)' % (letters[0], letters[len(M) - 1])
    nB = '$n = %s$, $B = %s$' % ('%g' % float(m['n']) if m['n'] is not None else '--', '%g' % float(m['B']) if m['B'] is not None else '--')
    ex = 'Ours records the B-cos scales, layer-normalization scales and ReLU gates%s at the clean input and replays them; a node receives the sum of absolute feature contributions, and the signed contributions plus the frozen offset reconstruct the explained logit to within $10^{%d}$ in double precision. Input $\\times$ gradient and saliency use ordinary derivatives of the original predictor. GNNExplainer optimizes a node-feature mask for %d epochs with seed %d and sums its entries per node.' % (' and max-pooling choices' if m['dataset'] == 'molhiv' else '', int(math.ceil(math.log10(max(m['compl_err'], 1e-16)))), m['gnnexp']['epochs'], m['gnnexp']['seed'])
    if m['dataset'] in ('arxiv', 'flickr'):
        it = "%s (target %s, predicted class %d, true class %d, seed %d, %s), panels %s show the same %d of the %d nodes within two hops of the target. These comprise each method's five highest-scoring nodes, the nodes on shortest paths to the target and the target's highest-scoring direct neighbours, up to 16 nodes. All dataset edges among them are shown.%s" % (m['label'], m['item'], m['cls'], m['true'], m['seed'], nB, pan, len(R['disp']), len(R['nb']), ' PGExplainer scores edges; a node receives the sum of its incident edge scores over the two-hop computation graph.' if 'pg' in M else '')
    elif m['dataset'] in ('ddi', 'collab'):
        it = "%s (positive test pair %s, predicted link probability %.2f, seed %d, %s; the input is the %s), panels %s show the same %d of the %d nodes within two hops of either endpoint. These comprise each method's five highest-scoring nodes, the nodes on shortest paths to the endpoints and the endpoints' highest-scoring direct neighbours, up to 16 nodes; both endpoints have a double outline. All dataset edges among them are shown. For the bilinear link decoder the frozen logit is quadratic in the input, so a contribution is $\\frac12 x(\\nabla f(x)+\\nabla f(0))$." % (m['label'], m['item'], m['prob'], m['seed'], nB, 'learned node embedding' if m['dataset'] == 'ddi' else 'node feature matrix', pan, len(R['disp']), len(R['nb']))
    else:
        it = 'ogbg-molhiv (test molecule %s, %d atoms, predicted %s, seed %d, %s; the input is the atom-encoder output), panels %s show the whole molecule; labels give element symbols, unlabeled atoms are carbon. IDEA scores edges; a node receives the sum of its incident edge scores. GraphSHAP-IQ gives each atom its Shapley value; the panel shows its magnitude.' % (m['item'], len(R['nb']), 'active' if m['cls'] else 'inactive', m['seed'], nB, pan)
    return (it, ex)

# Command-line entry point.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Rs = []
    for ds in ORDER:
        p = os.path.join(a.scores, 'scores_%s.pt' % ds)
        if os.path.isfile(p):
            Rs.append(torch.load(p, weights_only=False))
        else:
            print('missing %s (left out)' % p)
    (S, caps, k) = ([], [], 0)
    lets = 'abcdefghijklmnopqrstuvwxyz'
    for R in Rs:
        own = lets[:len(R['methods'])]
        print('wrote', one_dataset(R, a.out, own) + '.pdf/.png')
        (it, ex) = caption(R, own)
        caps.append('%% fig7_%s.pdf\n%s For %s %s\n' % (R['meta']['dataset'], head(R), it, ex))
        S.append(summary(R))
    open(os.path.join(a.out, 'captions.tex'), 'w').write('\n'.join(caps))
    open(os.path.join(a.out, 'summary.txt'), 'w').write('\n\n'.join(S) + '\n')
    print('\n\n'.join(S))
if __name__ == '__main__':
    main()
