"""Two coop_ttk.mjs runs on the same seeds, match by match: the Hidden Core's kill time, our damage share, the economy curve.

  python compare.py <run A (before)> <run B (after)>     or   python compare.py <run>   for one run's summary

A match without a kill counts as its boss surviving: 'capped time' puts it at CAP seconds, so that a net cannot look faster by
losing its slow matches. 95% intervals: bootstrap over matches."""
import json, math, os, sys
import numpy as np

CAP = 250.0
def load(d): return {g['seed']: g for g in map(json.loads, open(os.path.join(d, 'games.jsonl'), encoding='utf-8')) if not g.get('err')}
def share(g): by = g['hc']['by']; return by[g['me']] / max(sum(by), 1e-9)
M = {
    'reached the hidden core': lambda g: float(bool(g['hc'])),
    'killed it': lambda g: float(bool(g['hc'] and g['hc']['kill'])),
    'killed within 60 s': lambda g: float(bool(g['hc'] and g['hc']['kill'] and g['hc']['sec'] <= 60)),
    'capped time, s': lambda g: min(CAP, g['hc']['sec']) if g['hc'] and g['hc']['kill'] else CAP,
    'log2 capped time': lambda g: math.log2(min(CAP, g['hc']['sec']) if g['hc'] and g['hc']['kill'] else CAP),
    'own damage share': lambda g: share(g) if g['hc'] else 0.0,
    'top damage of the four': lambda g: float(bool(g['hc'] and max(g['hc']['by']) == g['hc']['by'][g['me']])),
    'refreshes per match': lambda g: float(sum(e[11] for e in g['eco'] if len(e) > 11)),
    'funds left, r1-10 mean': lambda g: float(np.mean([e[4] for e in g['eco'] if e[0] <= 10 and e[4] is not None])),
    'rounds until level 5': lambda g: float(next((e[0] for e in g['eco'] if (e[8] or 0) >= 5), 16)),
    'rounds until level 6': lambda g: float(next((e[0] for e in g['eco'] if (e[8] or 0) >= 6), 16)),
    'morph worn at the end': lambda g: float('chess_item_6_03' in json.dumps(g['board'])),
}
rng = np.random.default_rng(0)
def ci(x): b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); return np.percentile(b, [2.5, 97.5])
runs = [load(d) for d in sys.argv[1:3]]
if len(runs) == 1:
    G = list(runs[0].values()); t = [g['hc']['sec'] for g in G if g['hc'] and g['hc']['kill']]
    print(f'{len(G)} matches; kill time of the kills: median {np.median(t):.1f} mean {np.mean(t):.1f} s, quartiles {np.percentile(t, 25):.1f} / {np.percentile(t, 75):.1f}')
    for k, f in M.items(): x = np.array([f(g) for g in G]); lo, hi = ci(x); print(f'{k:26s} {x.mean():8.3f}  [{lo:.3f}, {hi:.3f}]')
    for key in ('hcBoss', 'map'):
        for b in sorted({g[key] for g in G}):
            H = [g for g in G if g[key] == b]; tt = [M['capped time, s'](g) for g in H]; print(f'  {b:20s} n {len(H):3d} median capped {np.median(tt):6.1f} s, kills {sum(bool(g["hc"] and g["hc"]["kill"]) for g in H)}, own share {np.mean([M["own damage share"](g) for g in H]):.3f}')
    print('round: LP, level, funds at start / left, refreshes, fielded/cap, layers')
    for r in range(1, 17):
        e = [x for g in G for x in g['eco'] if x[0] == r]
        if e: f = lambda i: np.mean([x[i] for x in e if len(x) > i and x[i] is not None] or [np.nan]); print(f'  r{r:2d} n {len(e):3d}  LP {f(1):5.1f}  lv {f(2):.2f}→{f(8):.2f}  funds {f(3):5.1f} / {f(4):5.1f}  ref {f(11):4.1f}  buys {f(9):4.1f}  {f(5):4.1f}/{f(6):4.1f}  layers {f(7):6.1f}')
else:
    A, B = runs; S = sorted(set(A) & set(B)); print(f'{len(S)} paired matches ({len(A)} / {len(B)})')
    print(f'{"":26s} {"before":>9s} {"after":>9s}   difference [95%]')
    for k, f in M.items():
        a, b = np.array([f(A[s]) for s in S]), np.array([f(B[s]) for s in S]); lo, hi = ci(b - a); print(f'{k:26s} {a.mean():9.3f} {b.mean():9.3f}   {(b - a).mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{" *" if lo > 0 or hi < 0 else ""}')
    a, b = (np.array([M['capped time, s'](R[s]) for s in S]) for R in (A, B)); print(f'median capped time {np.median(a):.1f} → {np.median(b):.1f} s; faster in {(b < a - .5).sum()}, slower in {(b > a + .5).sum()}, same in {(abs(a - b) <= .5).sum()}')
