"""The 复奏 study's numbers. python lab_stats.py mine <arm.jsonl …>   what goes with high damage in the matches
                                python lab_stats.py cmp <base.jsonl> <arm.jsonl …>   arms against the base, same seeds
The measure: own damage per second in the Hidden Core, in units of 1e4 HP/s (log2 for tests: it is ratio-like), the opening's
Hidden Core boss taken out by its mean; a match that never reaches it counts as LOW."""
import json, sys, math
import numpy as np
from collections import Counter, defaultdict
LOW = 0.5   # 1e4 HP/s for a match without the Hidden Core
def load(f):
    G = {}
    for l in open(f, encoding='utf-8'):
        try: g = json.loads(l)
        except ValueError: continue
        g['dps'] = max(LOW, g['hcDmg'] * g['hcPool'] / (g['hcSec'] or 200.0) / 1e4) if g['hid'] and g['hcPool'] else LOW
        G[g['seed']] = g
    return G
def ci(x, n=4000):
    x = np.asarray(x, float); r = np.random.default_rng(0); return np.percentile(x[r.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])
def cmpr(A, B, name):
    S = sorted(set(A) & set(B)); a, b = (np.array([math.log2(X[s]['dps']) for s in S]) for X in (A, B)); d = b - a; lo, hi = ci(d)
    sec = lambda X: np.median([X[s]['hcSec'] or 250 for s in S]); sh = lambda X: np.mean([X[s]['hcDmg'] for s in S]); k = lambda X: np.mean([bool(X[s]['hcl']) for s in S])
    print(f"{name:26s} n {len(S):4d}  own DPS ×{2 ** d.mean():.3f} [{2 ** lo:.3f}, {2 ** hi:.3f}]{' *' if lo > 0 or hi < 0 else '  '} median {2 ** np.median(a):.0f}→{2 ** np.median(b):.0f}万/s  share {sh(A):.3f}→{sh(B):.3f}  kill {k(A):.3f}→{k(B):.3f}  med sec {sec(A):.0f}→{sec(B):.0f}")
def mine(G):
    G = list(G.values()); L = np.array([math.log2(g['dps']) for g in G]); hb = np.array([g['hcb'] for g in G])
    print(len(G), 'matches; own DPS 万/s: median %.0f, quartiles %.0f / %.0f, top 10%% %.0f' % tuple(np.percentile([g['dps'] for g in G], [50, 25, 75, 90])), '| share %.3f' % np.mean([g['hcDmg'] for g in G]), 'kill %.3f' % np.mean([bool(g['hcl']) for g in G]), 'sec', np.median([g['hcSec'] or 250 for g in G]))
    for b in set(hb): L[hb == b] -= L[hb == b].mean()
    R = []
    def bi(name, x):
        x = np.array(x, bool)
        if min(x.sum(), (~x).sum()) < 20: return
        a, b = L[x], L[~x]; R.append(((a.mean() - b.mean()) / math.sqrt(a.var() / len(a) + b.var() / len(b)), name, int(x.sum()), 2 ** (a.mean() - b.mean())))
    fin = [g['rounds'][-1] for g in G]
    for o in {b[0] for f in fin for b in f['board']}: nm = next(b[1].rstrip('★') for f in fin for b in f['board'] if b[0] == o); bi('干员 ' + nm, [any(b[0] == o for b in f['board']) for f in fin]); bi('精锐 ' + nm, [any(b[0] == o and '★' in b[1] for b in f['board']) for f in fin])
    for c in {c for f in fin for c in f['bonds']}: bi('盟约 ' + c, [c in f['bonds'] for f in fin]); bi('盟约2阶 ' + c, [f['bonds'].get(c, [0, 0])[1] >= 2 for f in fin])
    for i in {i.rstrip('＋') for f in fin for b in f['board'] for i in b[4]}: bi('装备 ' + i, [any(i == j.rstrip('＋') for b in f['board'] for j in b[4]) for f in fin])
    for c in {c for g in G for c in g['bans']}: bi('禁用 ' + c, [c in g['bans'] for g in G])
    for r, l in ((4, 2), (5, 3), (6, 3), (6, 4), (7, 4), (8, 4), (9, 5), (10, 5), (12, 5), (15, 5)): bi(f'第{r}回合末≥{l}级', [any(x['r'] == r and x['lv'][1] >= l for x in g['rounds']) for g in G])
    for w, a, b in (('前期1-5', 1, 5), ('中期6-9', 6, 9), ('后期10-15', 10, 15)):
        n = np.array([sum(x['merges'] for x in g['rounds'] if a <= x['r'] <= b) for g in G]); bi(f'{w} 合成数>中位({np.median(n):.0f})', n > np.median(n))
        m = np.array([sum(x['merges'] > 0 for x in g['rounds'] if a <= x['r'] <= b) for g in G]); bi(f'{w} 有合成的回合数>中位({np.median(m):.0f})', m > np.median(m))
    R.sort(); print('最拖后腿:'); [print(f'  {n:26s} n {k:4d}  ×{f:.2f}  z {z:+.1f}') for z, n, k, f in R[:22]]; print('最有利:'); [print(f'  {n:26s} n {k:4d}  ×{f:.2f}  z {z:+.1f}') for z, n, k, f in R[::-1][:34]]
    T = defaultdict(list)
    for g in G:
        for k, v in g['tally']:
            if k == 'hc':
                tot = sum(x[1] for x in v) or 1
                for x in v: T[x[0]].append(x[1] / tot)
    print('隐秘 boss 自己伤害的来源:', [(n, len(v), round(sum(v) / len(G), 3), round(float(np.mean(v)), 2)) for n, v in sorted(T.items(), key=lambda t: -sum(t[1]))[:14]])
if __name__ == '__main__':
    if sys.argv[1] == 'mine':
        G = {}
        for f in sys.argv[2:]: G.update(load(f))
        mine(G)
    else:
        A = load(sys.argv[2])
        for f in sys.argv[3:]: cmpr(A, load(f), f.split('/')[-1][:-6])
