"""复奏 in co-op with AlphaArk, for ArkHarness (copied to harness/adapters/fuzou.py by install.py).

It holds only in a joint simulation (联合模拟) whose commander is 复奏, and does two things there:
 1. It plays the official econ-v0.3.2 weights. The launcher's 多指挥官 pack carries econ-v0.3.0 for this commander.
 2. Off by default: two rules of 复奏攻略 that add to the scores of a few actions. `bias` mirrors engine/src/lab.rs of this
    repository, LAB={"pairUp":[4,0],"to":4,"then":{"when":["远见"],"from":5,"fav":{…}}}.
Both were measured in that simulator. 使用说明.md has the numbers.

Settings: config/fuzou.json. Any fault here falls back to AlphaArk's own choice.
SPDX-License-Identifier: GPL-3.0-only
"""
import json
from pathlib import Path

import numpy as np

VERSION = "1.0"
BAND = "band_bonus"
KONGXIAN, HANTAN, VISION = "3_16", "4_27", "visiShip"
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config/fuzou.json"
DEFAULTS = {
    "enabled": True,
    "modes": ["mode_multi_abyss", "mode_multi_hard", "mode_multi_normal", "mode_multi_funny"],
    # null keeps the weights of the model chosen in the launcher.
    "weights": "models/alpha-ark/econ-v0.3.2",
    "level_then_third_until": 0,   # last round of 先升本再拿第三张 (tested: 4); 0 switches the rule off
    "hantan_from": 0,              # 寒檀 + 空弦 from this round (tested: 5); 0 switches the rule off
    "hantan_until": 14,            # … to this one; 寒檀 leaves the field afterwards
}


def say(text):
    print(f"[复奏插件] {text}", flush=True)


def settings():
    """config/fuzou.json over the defaults. A value of the wrong type keeps its default."""
    result = dict(DEFAULTS)
    if not CONFIG.is_file():
        return result
    try:
        saved = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
        for name, value in saved.items():
            if name not in DEFAULTS:
                continue
            if type(value) is type(DEFAULTS[name]) or name == "weights" and value is None:
                result[name] = value
            else:
                say(f"config/fuzou.json 的 {name} 填写有误，改用默认值 {DEFAULTS[name]}。")
    except Exception as error:
        say(f"config/fuzou.json 读不了（{error}），全部改用默认设置。")
        return dict(DEFAULTS)
    return result


def key(piece_id):
    """chess_char_4_27_b -> 4_27"""
    return str(piece_id).removeprefix("chess_char_")[:4]


def bias(st, phase, actions, gd, cfg):
    """(what to add to each action's score, {index: why})."""
    out, why = np.zeros(len(actions), np.float32), {}
    own, match = st["self"], st["match"]
    rnd, shop = match["round"], own.get("shop") or {}
    pieces = {p["uid"]: p for p in (*(own.get("board") or ()), *(own.get("hand") or ())) if p and p.get("kind", "chess") == "chess"}
    copies = {}
    for piece in pieces.values():
        copies[piece["id"]] = copies.get(piece["id"], 0) + 1
    slots = shop.get("slots") or []
    offers = (shop.get("rewardOffer") or {}).get("slots") or []

    def listed(action):
        """The operator this action is about."""
        kind = action["kind"]
        if kind in ("buy", "offer"):
            rows = slots if kind == "buy" else offers
            row = rows[action["idx"]] if action["idx"] < len(rows) else None
            return row["id"] if row and row.get("kind") == "chess" else None
        if kind in ("sell", "field", "bench"):
            return (pieces.get(action["uid"]) or {}).get("id")
        return None

    def finishes(piece_id):
        return not gd.is_golden(piece_id) and copies.get(piece_id, 0) + 1 >= (gd.merge_count(piece_id) or 3)

    def favour(scores, reason):
        for i, action in enumerate(actions):
            piece_id = listed(action)
            value = scores.get(key(piece_id), 0) if piece_id else 0
            if value:
                out[i] += -value if action["kind"] in ("sell", "bench") else value
                why[i] = reason

    if rnd <= (cfg["level_then_third_until"] or 0):
        thirds = [slot["price"] for slot in slots if slot and not slot.get("sold") and slot.get("kind") == "chess"
                  and slot.get("price") is not None and finishes(slot["id"])]
        if phase == "econ" and thirds:
            level, funds, price = shop.get("level"), own.get("funds"), shop.get("upgradePrice")
            now = (level == 1 and None not in (funds, price) and funds >= price + min(thirds)
                   and any(a["kind"] == "level" for a in actions))
            for i, action in enumerate(actions):
                kind = action["kind"]
                if kind == "level" and now:
                    out[i], why[i] = out[i] + 200, "先升 2 本，再拿第三张"
                elif kind == "buy" and level == 2 and listed(action) and finishes(listed(action)):
                    out[i], why[i] = out[i] + 200, "买第三张合成"
                elif kind == "sell" and (piece_id := listed(action)) and not gd.is_golden(piece_id) and copies[piece_id] >= 2:
                    out[i], why[i] = out[i] - 200, "留住对子"
        return out, why
    # The drawn list is None until the briefing has been read: then nobody knows whether 远见 is in the match.
    drawn = match["drawnDisabledBonds"] if "drawnDisabledBonds" in match else match.get("disabledBonds")
    if not cfg["hantan_from"] or rnd < cfg["hantan_from"] or drawn is None or VISION in drawn:
        return out, why
    if rnd > cfg["hantan_until"]:
        favour({HANTAN: -12}, "最后换下寒檀")
    else:
        favour({HANTAN: 8, KONGXIAN: 4}, "寒檀 + 空弦叠远见")
    return out, why


class Bent:
    """AlphaArk's network with the rules added to its scores."""

    def __init__(self, net):
        self.net, self.rules, self.took = net, None, None

    def choose(self, inputs):
        logits, value = self.net({**inputs, "ti": inputs["ti"][:, :self.net.columns]})
        if not (np.isfinite(logits).all() and np.isfinite(value)):
            raise RuntimeError("The decision network's output is not finite")
        plain, best, self.took = int(logits.argmax()), int(logits.argmax()), None
        if self.rules is not None:
            add, why = self.rules
            best = int((logits + add).argmax())
            if best != plain:
                self.took = plain, best, why.get(best) or why.get(plain) or "规则"
        share = np.exp(logits.astype(np.float64) - logits.max())
        return best, float(share[best] / share.sum()), float(value)


class Rules:
    """What one running match needs to remember."""

    def __init__(self, cfg, gd):
        self.cfg, self.gd = cfg, gd
        self.nets = {}
        self.told = False
        self.stuck, self.repeats, self.off_round, self.round = None, 0, None, None

    def applies(self, st):
        return bool(self.cfg["enabled"]) and st["self"].get("bandId") == BAND and (st.get("config") or {}).get("modeId") in self.cfg["modes"]

    def net(self, policy, st):
        """The tested weights, or the launcher's when they are not there."""
        path = self.cfg["weights"]
        if path is None:
            return policy.net(st)
        if path not in self.nets:
            from .alpha_assets import DIGESTS
            from .networks import DecisionNet, read_weight
            weight = ROOT / path
            try:
                self.nets[path] = DecisionNet(read_weight(weight, DIGESTS[weight.name]),
                                              read_weight(weight.with_name(weight.name + ".json"), DIGESTS[weight.name + ".json"]))
            except Exception as error:
                say(f"没能加载 {path}（{error}），改用启动器里选的模型。")
                self.nets[path] = None
        return self.nets[path] or policy.net(st)

    def describe(self):
        path, on = self.cfg["weights"], []
        if self.cfg["level_then_third_until"]:
            on.append("先升本再拿第三张")
        if self.cfg["hantan_from"]:
            on.append("寒檀 + 空弦")
        weights = f"权重 {Path(path).name}" if path and self.nets.get(path) else "权重用启动器所选模型的"
        return f"{weights}，攻略规则：{'、'.join(on) or '关'}"

    def predict(self, policy, st, phase, options, predict):
        rnd = st["match"]["round"]
        if rnd != self.round:
            self.round, self.off_round = rnd, None
        bent, seen = Bent(self.net(policy, st)), []
        if not self.told:
            self.told = True
            say(f"v{VERSION} 已启用：联合模拟 + 复奏，{self.describe()}。")

        def extend(inputs, actions):
            seen[:] = actions
            try:
                bent.rules = None if self.off_round == rnd else bias(st, phase, actions, self.gd, self.cfg)
            except Exception as error:
                bent.rules = None
                say(f"第 {rnd} 回合规则出错，这一步用 AlphaArk 原来的选择：{error!r}")
            return inputs, actions

        result = predict(bent, st, phase, extend=extend, **options)
        if bent.took is None or result.get("fallback"):
            return result
        plain, best, reason = bent.took
        if self.repeated(st, result["action"]):
            # The game did not take this step twice running. Give the round back to the network.
            self.off_round, bent.rules = rnd, None
            say(f"第 {rnd} 回合：“{reason}”连续两次没有生效，本回合改回 AlphaArk 自己决定。")
            return predict(bent, st, phase, extend=extend, **options)
        say(f"第 {rnd} 回合：{reason}")
        result["fuzou"] = {"rule": reason, "instead": seen[plain]}
        return result

    def repeated(self, st, action):
        own, shop = st["self"], st["self"].get("shop") or {}
        now = json.dumps([st["match"]["round"], action, own.get("funds"), shop.get("level"),
                          sorted(p["uid"] for p in (*(own.get("board") or ()), *(own.get("hand") or ())) if p),
                          sorted(p["uid"] for p in own.get("board") or () if p),
                          [s and s.get("id") for s in shop.get("slots") or ()]], sort_keys=True)
        self.repeats = self.repeats + 1 if now == self.stuck else 0
        self.stuck = now
        return self.repeats >= 2


def install(policy_class, predict):
    """Put the rules in front of AlphaPolicy.predict."""
    original = policy_class.predict

    def with_rules(self, st, phase, **options):
        rules = getattr(self, "_fuzou", None)
        if rules is None:
            from ..catalog import load
            rules = self._fuzou = Rules(settings(), load())
        if not rules.applies(st):
            return original(self, st, phase, **options)
        return rules.predict(self, st, phase, options, predict)

    policy_class.predict = with_rules
