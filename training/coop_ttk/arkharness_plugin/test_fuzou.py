"""Offline checks of the plugin through ArkHarness's real AlphaArk decision path (engine and v0.3.2 weights, no game).

    <python with arkguardrl-core> -B test_fuzou.py <ArkHarness folder with the plugin installed>
"""
import contextlib
import io
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))
from harness.adapters import alpha, economy, fuzou  # noqa: E402
from harness.catalog import load  # noqa: E402
from harness.core.opening import opening_view  # noqa: E402

COOP, SOLO = "mode_multi_abyss", "mode_single_20"
gd = load()
policy = alpha.AlphaPolicy(ROOT / "models/alpha-ark/econ-v0.3.2")
DEFAULT_CONFIG = fuzou.CONFIG
RULES = {**fuzou.DEFAULTS, "level_then_third_until": 4, "hantan_from": 5}
fuzou.CONFIG = Path(tempfile.mkdtemp()) / "fuzou.json"  # the rule checks run with both rules on
fuzou.CONFIG.write_text(json.dumps(RULES), encoding="utf-8")
HAN, KONG = "chess_char_4_27_a", "chess_char_3_16_a"
tier1 = [k for k, c in gd.raw["chess"].items() if c.get("tier") == 1 and not c.get("isGolden") and not c.get("isDiy") and c.get("price")]
tier4 = [k for k, c in gd.raw["chess"].items() if c.get("tier") == 4 and not c.get("isGolden") and not c.get("isDiy") and c.get("price")]
FLOOR = [f"{r},{c}" for r in range(9, 13) for c in range(2, 11)]


def state(rnd=2, funds=10, level=1, shelf=(), hand=(), board=(), mode=COOP, band="band_bonus", drawn=(), up=5, offer=None):
    view = gd.for_mode(mode)
    own = opening_view(view)
    uid = iter(range(1, 99))
    row = [dict(kind="chess", uid=next(uid), id=i, items=[]) for i in hand]
    own["hand"] = (row + [None] * len(own["hand"]))[:len(own["hand"])]
    own["board"] = [dict(kind="chess", uid=next(uid), id=i, row=9 + n // 9, col=2 + n % 9, dir="RIGHT", items=[]) for n, i in enumerate(board)]
    own.update(bandId=band, lp=20, funds=funds, deployCount=len(board), deployCap=9, deployTiles={t: True for t in FLOOR}, nextEnemies=[])
    own["shop"].update(level=level, upgradePrice=up, refreshPrice=1,
                       slots=[dict(id=i, kind="chess", price=gd.chess(i)["price"], sold=False, frozen=False) for i in shelf])
    if offer:
        own["shop"].update(slots=[], rewardOffer=dict(slots=[dict(id=i, kind="chess", price=0, sold=False) for i in offer]))
    static = view.mode_inactive_bonds
    match = dict(stageId="act3autochess_m11", round=rnd, bossId="boss_13", disabledBonds=sorted(static | set(drawn or ())), sp=None)
    if mode == COOP:
        match["drawnDisabledBonds"] = None if drawn is None else sorted(drawn)
    return dict(config={"modeId": mode}, match=match, self=own)


def decide(st, phase="econ", fresh=True):
    """(result, what was printed)"""
    if fresh:
        policy._fuzou = None
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = policy.predict(st, phase, stats=dict(steps=0, buys=0, sells=0, refreshes=0))
    return result, out.getvalue()


def stock(st, phase="econ"):
    return economy.predict(policy.net(st), st, phase, stats=dict(steps=0, buys=0, sells=0, refreshes=0))


def scores(st, phase="econ"):
    """What the rules add, by action, in words."""
    seen = {}

    def extend(inputs, actions):
        add, _ = fuzou.bias(st, phase, actions, gd, RULES)
        for a, x in zip(actions, add):
            seen[tuple(v for k, v in a.items() if k != "to")] = float(x)
        return inputs, actions
    economy.predict(policy.net(st), st, phase, extend=extend, stats=dict(steps=0, buys=0, sells=0, refreshes=0))
    return seen


passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    print(("ok    " if ok else "FAIL  ") + name + ("" if ok else f"   {detail}"))


a, b, c = tier1[:3]
pair = dict(hand=(a, a), shelf=(b, a, c))
price = gd.chess(a)["price"]

r, text = decide(state(rnd=2, funds=5 + price, **pair))
check("R2, 1 本, 对子 + 第三张, 钱刚好够: 先升本", r["action"]["kind"] == "level", r)
check("启用提示和原因写进日志", "已启用" in text and "先升本再拿第三张、寒檀 + 空弦" in text and "第 2 回合：先升 2 本" in text, text)
s = scores(state(rnd=2, funds=5 + price - 1, **pair))
check("钱差 1: 不强推升本", s.get(("level",)) in (None, 0.0), s)
r, _ = decide(state(rnd=2, funds=price, level=2, up=7, **pair))
check("升到 2 本后: 买第三张", r["action"] == dict(kind="buy", idx=1), r)
s = scores(state(rnd=2, funds=5 + price, **pair))
check("对子不卖", all(x == -200 for k, x in s.items() if k[0] == "sell"), s)
s = scores(state(rnd=5, funds=20, **pair))
check("R5 起不再强推先升本", not any(s.values()), s)
s = scores(state(rnd=3, funds=20, hand=(a,), shelf=(a, b)))
check("只有单张: 规则不出手", not any(s.values()), s)
gold = gd.golden_id_of(a)
s = scores(state(rnd=3, funds=20, hand=(gold, gold), shelf=(a, b)))
check("两个精锐不算对子", not any(s.values()), s)

late = dict(funds=20, level=4, up=11, shelf=(HAN, KONG, tier4[0]), hand=(HAN, tier4[1]), board=(KONG, tier4[2]))
s = scores(state(rnd=8, **late))
check("R8 远见可用: 寒檀 +8 空弦 +4, 卖出相反",
      s.get(("buy", 0)) == 8 and s.get(("buy", 1)) == 4 and s.get(("buy", 2)) == 0 and s.get(("sell", 1)) == -8, s)
s = scores(state(rnd=8, drawn=("visiShip",), **late))
check("R8 远见被禁: 规则不出手", not any(s.values()), s)
s = scores(state(rnd=8, drawn=None, **late))
check("R8 禁用盟约没读到: 规则不出手", not any(s.values()), s)
s = scores(state(rnd=15, **{**late, "board": (HAN, KONG)}))
check("R15: 寒檀 -12, 换下 +12, 空弦不变",
      s.get(("buy", 0)) == -12 and s.get(("buy", 1)) == 0 and any(k[0] == "bench" and x == 12 for k, x in s.items()), s)
s = scores(state(rnd=15, drawn=("visiShip",), **late))
check("R15 远见被禁: 规则不出手", not any(s.values()), s)
s = scores(state(rnd=8, level=4, offer=(tier4[0], HAN, tier4[1])), "offer")
check("合成奖励三选一: 寒檀 +8", s.get(("offer", 1)) == 8 and s.get(("offer", 0)) == 0, s)

# The same decisions as stock wherever the plugin must stay out, over random states.
rng, same, total, took = random.Random(5), 0, 0, 0
pool = [k for k, x in gd.raw["chess"].items() if not x.get("isDiy") and not x.get("isGolden") and x.get("price")]


def sample(**kw):
    level = rng.randint(1, 5)
    near = [k for k in pool if gd.tier_of(k) <= level]
    return state(rnd=rng.randint(1, 15), funds=rng.randint(0, 25), level=level, up=rng.randint(3, 11), shelf=rng.choices(near, k=5),
                 hand=rng.choices(near, k=rng.randint(0, 6)), board=rng.choices(near, k=rng.randint(1, 7)), **kw)


for n in range(60):
    st = sample(**[dict(mode=SOLO), dict(band="band_gain")][n % 2])
    r, text = decide(st)
    total, same = total + 1, same + (r == stock(st) and not text)
check(f"单人或别的指挥官: {total} 个随机局面和原版逐字相同", same == total, f"{same}/{total}")
same = total = 0
for n in range(120):
    st = sample()
    (r, _), plain = decide(st), stock(st)
    total += 1
    took += "fuzou" in r
    same += r == plain or "fuzou" in r and r["fuzou"]["instead"] == plain["action"] and r["action"] != plain["action"]
check(f"联机复奏: {total} 个随机局面, 规则改了 {took} 个, 其余和原版相同", same == total and took, f"{same}/{total}")

# Faults must not stop a match.
st = state(rnd=2, funds=5 + price, **pair)
keep = fuzou.bias
fuzou.bias = lambda *_: 1 / 0
r, text = decide(st)
check("规则出错: 用原版选择并说明", r["action"] == stock(st)["action"] and "规则出错" in text, (r, text))
fuzou.bias = keep
stuck = [decide(st, fresh=n == 0) for n in range(4)]
check("同一步连续无效: 第三次起本回合还给模型",
      ["fuzou" in r for r, _ in stuck[:2]] == ["fuzou" in stuck[0][0]] * 2 and "fuzou" not in stuck[2][0] and "fuzou" not in stuck[3][0], stuck)
r, _ = decide(state(rnd=3, funds=5 + price, **pair), fresh=False)
check("下一回合规则恢复", r["action"]["kind"] == "level", r)
config, saved = fuzou.CONFIG, fuzou.CONFIG.read_text(encoding="utf-8")
try:
    config.write_text("{坏的", encoding="utf-8")
    r, text = decide(st)
    check("设置文件写坏: 用默认设置继续", r == stock(st) and "默认设置" in text, (r, text))
    config.write_text('{"level_then_third_until": "4", "hantan_from": 5}', encoding="utf-8")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        got = fuzou.settings()
    check("一项写错: 只有它用默认值", got["level_then_third_until"] == 0 and got["hantan_from"] == 5 and "填写有误" in out.getvalue(), got)
    config.write_text('{"enabled": false}', encoding="utf-8")
    r, text = decide(st)
    check("enabled: false 时和原版相同", r == stock(st) and not text, (r, text))
    config.write_text('{"weights": "models/alpha-ark/没有"}', encoding="utf-8")
    r, text = decide(st)
    check("权重缺失: 改用启动器的模型", r == stock(st) and "改用启动器" in text and "权重用启动器所选模型的" in text, (r, text))
finally:
    config.write_text(saved, encoding="utf-8")

# Through the backend ArkHarness drives, a whole decision row.
backend = alpha.AlphaBackend(policy)
backend.configure(gd.for_mode(COOP))
policy._fuzou = None
with contextlib.redirect_stdout(io.StringIO()):
    action, row = backend.decide(st, "prep", ctx=SimpleNamespace(actions=0, freezes=0), state=SimpleNamespace(game=0))
check("完整决策链路给出升本指令", row["action"].lower().startswith("level"), row["action"])
# The launcher's 多指挥官 pack: a 复奏 co-op match runs on the tested weights and never opens the pack.
multi = alpha.AlphaPolicy(ROOT / "models/adapter/not-installed" / "alpha-multi.zip")
with contextlib.redirect_stdout(io.StringIO()):
    r = multi.predict(st, "econ", stats=dict(steps=0, buys=0, sells=0, refreshes=0))
check("选「AlphaArk 多指挥官」时同样生效", multi.alpha_multi and r["action"]["kind"] == "level", r)

def cards(ids):
    s = state(rnd=5, funds=8, hand=(a, b), board=(c,))
    s["match"].update(sp=dict(cards=[dict(id=i, idx=n, kind="item", price=0) for n, i in enumerate(ids)], taken={}), spRound=True)
    return s


# As shipped: the v0.3.2 weights for every kind of decision, no rule.
fuzou.CONFIG, multi._fuzou = DEFAULT_CONFIG, None
check("随附设置就是默认设置", fuzou.settings() == fuzou.DEFAULTS and not fuzou.DEFAULTS["level_then_third_until"] and not fuzou.DEFAULTS["hantan_from"], fuzou.settings())
items = [k for k, x in gd.raw["items"].items() if not x.get("isGolden")][:3]
same = 0
views = [(sample(), "econ") for _ in range(60)] + [(state(rnd=8, level=4, offer=(tier4[0], HAN, tier4[1])), "offer"), (cards(items), "card")]
for s, phase in views:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        r = multi.predict(s, phase, stats=dict(steps=0, buys=0, sells=0, refreshes=0))  # the pack's file does not exist here
    same += r == stock(s, phase)
check(f"默认设置 + 多指挥官: 买卖、三选一、选卡共 {len(views)} 个局面都等于 v0.3.2 的选择", same == len(views), same)
r, text = decide(st)
check("默认设置的日志写明权重和规则关闭", "权重 econ-v0.3.2，攻略规则：关" in text, text)
print(f"\n{passed} 项通过, {failed} 项失败")
sys.exit(bool(failed))
