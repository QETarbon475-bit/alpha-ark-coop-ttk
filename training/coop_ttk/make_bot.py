"""The 复奏 rule player's tables (bot.json) from what the net does in recorded matches (lab.sh with a binary that records `seen`):
  v   a reward pick's worth: a choice model on every 选一 (what was taken of what was shown)
  b   a shop copy's worth: how often a shown, affordable copy was bought, by the copies owned (0 / 1 / 2 / its elite)
  f fe  the line-up's order: a model of which owned operators stand on the board, normal and elite
per opening (莱塔尼亚 usable or banned) and phase of the match, on 0–100, rounded to tens.
  python make_bot.py <out.json> <base.jsonl …>"""
import json, re, sys
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, __file__.rsplit('/', 1)[0])
V = 'third_party/Stronghold-Protocol-dev/data/versions/act3autochess-v3_1_1/'
C = json.load(open(V + 'chess.json')); C = C.values() if isinstance(C, dict) else C
KEY, NAME, TIER = {}, {}, {}
for x in C:
    if not x['isGolden'] and re.match(r'chess_char_\d_\d\d_a$', x['chessId']): k = x['chessId'][11:15]; KEY[x['name']] = k; NAME[k] = x['name']; TIER[k] = x['tier']
SOLD = 2
PH = [(3, 1), (6, 4), (9, 7), (12, 10), (15, 13)]
I = json.load(open(V + 'items.json')); ITEM = {x['name']: x['id'][11:15] for x in (I.values() if isinstance(I, dict) else I)}
sig = lambda x: 1 / (1 + np.exp(-x))
def choice(R, it=600):   # P(taken) ∝ exp(w[operator] + c[copies owned]) within the shown set; R: [(index taken, [(operator, copies 0–2, elite owned) …]) …]
    ops = sorted({q[0] for _, s in R for q in s}); ix = {o: i for i, o in enumerate(ops)}; m = len(ops); n = Counter(q[0] for _, s in R for q in s); F = [(t, s) for t, s in R if len(s) == 3]
    A = np.array([[ix[q[0]] for q in s] for _, s in F]); X = np.array([[[q[1] == 1, q[1] >= 2, q[2] > 0] for q in s] for _, s in F], float); T = np.array([t for t, _ in F]); w, c = np.zeros(m), np.zeros(3); I = np.arange(len(F)); N = np.array([n[o] for o in ops])
    for _ in range(it):
        e = w[A] + X @ c; e = np.exp(e - e.max(1, keepdims=True)); e /= e.sum(1, keepdims=True); d = -e; d[I, T] += 1
        w += 2 * (np.bincount(A.ravel(), d.ravel(), minlength=m) - 0.5 * w) / (N * 0.75 + 1); c += 2 * ((d[..., None] * X).sum((0, 1)) - 0.5 * c) / (X.sum((0, 1)) * 0.75 + 1)
    return {o: (w[ix[o]], n[o]) for o in ops}, c
def stand(R, it=300):    # logistic: on the board or in the hand
    ops = sorted({o for o, _ in R}); ix = {o: i for i, o in enumerate(ops)}; a = np.array([ix[o] for o, _ in R]); y = np.array([t for _, t in R], float); w = np.zeros(len(ops)); n = np.bincount(a)
    for _ in range(it): g = np.bincount(a, y - sig(w[a]), minlength=len(ops)) - 0.5 * w; w += g / (n * 0.25 + 0.5)
    return {o: (w[ix[o]], n[ix[o]]) for o in ops}
ten = lambda x: int(round(float(x) / 10) * 10)
def main():
    G = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; plans = []
    for ban in (False, True):
        S = [g for g in G if ('莱塔尼亚' in g['bans']) == ban]; T = {k: [] for k in ('v', 'b', 'f', 'fe', 'take', 'k', 'ke')}
        for hi, lo in PH:
            off, st, seen, bd = [], [], defaultdict(lambda: [[0, 0] for _ in range(4)]), Counter(); n = 0
            for g in S:
                for x in g['rounds']:
                    if not lo <= x['r'] <= hi: continue
                    n += 1
                    for t, z in x['off']:
                        z = [(KEY.get(o.replace('★', '')), min(2, a), b) for o, a, b in z]
                        if all(q[0] for q in z) and len(set(q[0] for q in z)) > 1: off.append((t, z))
                    for t in x['acts']:      # sold = not worth a place
                        m = re.match(r'^卖 (\S+)', t); o = m and KEY.get(m[1].replace('★', ''))
                        if o: st += [((o, '★' in m[1]), 0)] * SOLD
                    for nm, c0, c1, b, a in x.get('seen', []):
                        o = KEY.get(nm)
                        if o and (a or b): z = seen[o][3 if c1 else min(2, c0)]; z[0] += b; z[1] += 1
                    for q in (q for q in x['board'] if q[0] in TIER): st.append(((q[0], '★' in q[1]), 1)); bd[q[0]] += 1
                    for h in x['hand']:
                        o = KEY.get(h.replace('★', ''))
                        if o: st.append(((o, '★' in h), 0))
            held, gone = Counter(), Counter()
            for g in S:
                for x in g['rounds']:
                    if lo <= x['r'] <= min(hi, 14):     # the last round's sales are the clear-out
                        for h in x['hand']: held[h] += 1
                        for t in x['acts']:
                            m = re.match(r'^卖 (\S+)', t)
                            if m: gone[m[1]] += 1
            for t, e in (('k', False), ('ke', True)): T[t].append([hi, {KEY[o.replace('★', '')]: ten(100 * held[o] / (held[o] + gone[o] + 1)) for o in set(held) | set(gone) if ('★' in o) == e and o.replace('★', '') in KEY and held[o] + gone[o] >= 4}])
            W, c = choice(off) if off else ({}, np.zeros(3))
            T['v'].append([hi, {o: max(0, ten(50 + 17 * w)) for o, (w, k) in W.items() if k >= 5 and 50 + 17 * w >= 5}]); T['take'].append([hi, [ten(17 * x) for x in c]])
            T['b'].append([hi, {o: [ten(100 * (z[0] + 0.2) / (z[1] + 1)) for z in Z] for o, Z in seen.items() if sum(z[1] for z in Z) >= 5}])
            F = stand(st)
            for t, e in (('f', False), ('fe', True)): T[t].append([hi, {o: max(1, round(float(100 * sig(w / 1.5)))) for (o, z), (w, k) in F.items() if z == e and k >= 5}])
        E, buy = defaultdict(Counter), Counter()
        for g in S:
            for x in g['rounds']:
                for a in x['acts']:
                    m = re.match(r'^装备 (\S+) → (\S+)', a)
                    if m and x['r'] >= 7 and KEY.get(m[2].replace('★', '')): E[ITEM.get(m[1].rstrip('＋'))][KEY[m[2].replace('★', '')]] += 1
                    m = re.match(r'^买 (\S+)', a)
                    if m and m[1].rstrip('＋') in ITEM: buy[ITEM[m[1].rstrip('＋')]] += 1
        items = {i: [o for o, v in c.most_common(7) if v >= 0.05 * sum(c.values())] + (['*'] if max(c.values()) < 0.3 * sum(c.values()) else []) for i, c in E.items() if i and sum(c.values()) >= 10}
        iv = {i: min(75, 45 + ten(25 * v / len(S))) for i, v in buy.items() if v / len(S) >= 0.3}; iv.update({'5_04': 99, '5_03': 95})
        bonds = {'奥术': [[2, 80], [3, 160]], '灵巧': [[2, 80]], '绝技': [[2, 30], [5, 110]], '聚合': [[2, 30]], '精准': [[2, 60], [3, 160 if ban else 80]]}
        if not ban: bonds['莱塔尼亚'] = [[3, 250]]
        core = {'奥术': 3, '精准': 3, '奇迹': 2, '远见': 2} if ban else {'莱塔尼亚': 3, '奥术': 2, '奇迹': 2}
        plans.append({'items': items, 'iv': iv, 'bonds': bonds, 'core': core, 'name': '莱塔尼亚被禁' if ban else '莱塔尼亚可用', 'need': [] if ban else ['莱塔尼亚'], **T,
                      'level': [[4, 2], [5, 3], [7, 4]] + ([[10, 5]] if ban else []), 'deadline': [[5, 2], [6, 3], [8, 4]] + ([[11, 5]] if ban else [])})
    top = {'def': {}, 'pairs': [[1, 1], [7, 0]], 'units': [[1, 6], [5, 8]], 'hold': [[1, 2], [5, 0]], 'pair': 15, 'trio': 30, 'cashOut': 15, 'again': 0.3, 'elite': 1.5, 'room': 1, 'fill': 100, 'keepV': 0.5, 'lack': 30, 'lackFrom': 5, 'benchElite': 60, 'bench': {'奇迹': 2, '远见': 2}, 'benchKeep': 40, 'keepPair': 30,
           'buyMin': [[1, 25], [5, 40]], 'freezeAt': 90, 'freezeFunds': 3, 'sellFor': 3, 'sellElite': 20, 'refreshFrom': 2, 'flip': {'3_18': 7}, 'itemMin': 40, 'itemFrom': 7, 'raiseFor': 2, 'raiseAt': 80, 'junk': 60, 'plans': plans}
    json.dump(top, open(sys.argv[1], 'w'), ensure_ascii=False)
    for p in plans:
        print('\n##', p['name'], '奖励: 有1张/有2张/已有精锐 加分', p['take'], '\n 装备', {n: [NAME.get(o, o) for o in p['items'][k]] for n, k in ITEM.items() if k in p['items']})
        for i, (hi, lo) in enumerate(PH):
            v, b, f, fe = (p[t][i][1] for t in ('v', 'b', 'f', 'fe')); by = lambda D, k, m: ' '.join(f'{NAME[o]}{x}' for o, x in sorted(((o, k(x)) for o, x in D.items()), key=lambda t: -t[1])[:m] if x >= 40)
            print(f' R{lo}-{hi} 奖励: {by(v, lambda x: x, 14)}\n   单张就买: {by(b, lambda x: x[0], 14)}\n   有1张再买: {by(b, lambda x: x[1], 16)}\n   已有精锐还买: {by(b, lambda x: x[3], 10)}\n   上场(精锐): {by(fe, lambda x: x, 14)}')
main()
