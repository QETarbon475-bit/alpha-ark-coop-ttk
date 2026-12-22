"""Arms against the baseline on the same seeds, whole and by opening.  python arms.py <base.jsonl> <arm.jsonl …>"""
import sys; sys.path.insert(0, __file__.rsplit('/', 1)[0])
import lab_stats as L
A = L.load(sys.argv[1])
for f in sys.argv[2:]:
    B = L.load(f); n = f.split('/')[-1][:-6]
    if len(B) < 10: continue
    L.cmpr(A, B, n)
    for nm, t in (('  莱塔尼亚可用', False), ('  莱塔尼亚被禁', True)):
        S = {s for s in B if s in A and ('莱塔尼亚' in A[s]['bans']) == t}
        if len(S) > 8: L.cmpr({s: A[s] for s in S}, {s: B[s] for s in S}, nm)
