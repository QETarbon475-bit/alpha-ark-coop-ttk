"""Do two main covenants pay?  python dual.py <base.jsonl> <arm.jsonl …>: whole, and where the arm really held both for 4 rounds or more"""
import math, sys, numpy as np, lab_stats as L
A = L.load(sys.argv[1]); P = ('莱塔尼亚', '萨尔贡')
n = lambda g: sum(all(c in x['bonds'] for c in P) for x in g['rounds'] if x['r'] >= 9); end = lambda g: all(c in g['rounds'][-1]['bonds'] for c in P)
def row(S, B, nm):
    if len(S) < 8: return print(f'{nm}: only {len(S)} matches')
    d = np.array([math.log2(B[s]['dps']) - math.log2(A[s]['dps']) for s in S]); lo, hi = L.ci(d)
    print(f"{nm}: n {len(S)} ×{2**d.mean():.2f} [{2**lo:.2f}, {2**hi:.2f}] median {np.median([A[s]['dps'] for s in S]):.0f}→{np.median([B[s]['dps'] for s in S]):.0f}万/s kill {np.mean([bool(A[s]['hcl']) for s in S]):.0%}→{np.mean([bool(B[s]['hcl']) for s in S]):.0%}")
for f in sys.argv[2:]:
    B = L.load(f); S = [s for s in B if s in A]; print('##', f.split('/')[-1], f"both at the end: AI {np.mean([end(A[s]) for s in S]):.0%} → arm {np.mean([end(B[s]) for s in S]):.0%}")
    row(S, B, 'all'); row([s for s in S if n(B[s]) >= 4 and n(A[s]) == 0], B, 'both held ≥4 rounds from round 9'); row([s for s in S if end(B[s]) and not end(A[s])], B, 'both at the end'); row([s for s in S if n(B[s]) == 0], B, 'never got both')
