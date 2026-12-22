"""python progress.py <train run dir>: every iteration's sampled matches, and those steered by guide.json against the rest"""
import glob, json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppo_ttk import summary  # noqa: E402
allg = []
for d in sorted(glob.glob(os.path.join(sys.argv[1], 'it*'))):
    G = [json.loads(l) for l in open(os.path.join(d, 'games.jsonl'), encoding='utf-8')]; ok = [g for g in G if not g.get('err')]; allg += ok
    print(os.path.basename(d), json.dumps(summary(ok)), f'errors {len(G) - len(ok)}')
off = lambda g: 'lethaniaShip' in g['bans']   # the net's own main covenant is banned
for n, f in (('plain', lambda g: not g.get('guide')), ('guide', lambda g: g.get('guide') is True), ('strong', lambda g: g.get('guide') == 'strong')):
    for o in (False, True): G = [g for g in allg if f(g) and off(g) == o]; print(f"{n:6s} 莱塔尼亚 {'banned ' if o else 'allowed'}", json.dumps(summary(G))) if G else None
