"""What an arm changes in the opening and in the 远见 economy.  python early.py <base.jsonl> <arm.jsonl …>"""
import json, re, sys, statistics as s
A = {g['seed']: g for g in map(json.loads, open(sys.argv[1]))}
def lv_at_merge(g, r):
    out = []
    for x in g['rounds'][:r]:
        lv = x['lv'][0]
        for a in x['acts']:
            m = re.match(r'^升(\d)级', a); lv = int(m[1]) if m else lv
            if '=合成' in a: out.append((x['r'], lv))
    return out
def early(G):
    n = len(G); M = [lv_at_merge(g, 5) for g in G]; T = lambda x: sum(int(b[0][0]) >= 3 for b in x['board']) + 0
    return f"3回合末已2本 {s.mean(g['rounds'][2]['lv'][1] >= 2 for g in G):.0%} | 前5回合合成 {s.mean(len(m) for m in M):.2f} 其中≥2本时 {s.mean(sum(l >= 2 for _, l in m) for m in M):.2f}; 3回合内≥2本合成 {s.mean(any(l >= 2 and r <= 3 for r, l in m) for m in M):.0%} | 场上≥3阶: 4回合 {s.mean(T(g['rounds'][3]) for g in G):.2f} 6回合 {s.mean(T(g['rounds'][5]) for g in G):.2f} | 首次3本 R{s.mean(next((x['r'] for x in g['rounds'] if x['lv'][1] >= 3), 16) for g in G):.2f} 4本 R{s.mean(next((x['r'] for x in g['rounds'] if x['lv'][1] >= 4), 16) for g in G):.2f} | 7回合时生命 {s.mean(g['rounds'][min(6, len(g['rounds']) - 1)]['lp'] for g in G):.1f}"
def yj(G):
    G = [g for g in G if '远见' not in g['bans']]; X = [(a, b) for g in G for a, b in zip(g['rounds'], g['rounds'][1:]) if 8 <= a['r'] <= 14]
    has = lambda x, k: any(b[0] == k for b in x['board'])
    d = [b['bonds']['远见'][2] - a['bonds']['远见'][2] for a, b in X if '远见' in a['bonds'] and '远见' in b['bonds']]
    return f"远见可用{len(G)}局: 8-14回合 激活 {s.mean('远见' in a['bonds'] for a, _ in X):.0%} 每回合+{s.mean(d) if d else 0:.1f}层 | 寒檀在场 {s.mean(has(a, '4_27') for a, _ in X):.0%} 佩佩 {s.mean(has(a, '5_06') for a, _ in X):.0%} | 起始资金 {s.mean(b['f'][0] for _, b in X):.1f} 刷新 {s.mean(a['ref'] for a, _ in X):.1f} 合成 {s.mean(a['merges'] for a, _ in X):.2f}"
for f in sys.argv[2:]:
    B = {g['seed']: g for g in map(json.loads, open(f))}; S = [k for k in B if k in A and len(A[k]['rounds']) > 6 and len(B[k]['rounds']) > 6]
    print('##', f.split('/')[-1]); [print('  ', n, h([D[k] for k in S])) for h in (early, yj) for n, D in (('AI ', A), ('规则', B))]
