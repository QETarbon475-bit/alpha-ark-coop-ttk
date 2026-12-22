//! The 复奏 rule player (LAB_BOT=<json file>): the 复奏 seat's shop, reward, line-up and item decisions by a short list of rules a
//! person can follow, without the net (training/coop_ttk/bot.json has them; the 自选 / 机变卡 choices stay the net's). Each decision
//! goes to the first rule that applies: items → level-up → finishing a merge → field the best eight → room on the bench → wanted
//! purchases → freeze what is wanted but too dear → refresh → end.
//!   plans: [ {need / without: [covenant …]: the opening it is for (the first plan that fits is played), and the tables below} … ];
//!   a table missing from the plan is read from the top level. [[round, x], …] = x from that round on.
//!   v: [[last round, {operator: worth 0–100}] …]   how much an operator is wanted; def: {tier: worth} for the rest
//!   b: [[last round, {operator: [with 0, 1, 2 copies owned, with its elite owned]}] …]   a shop copy's worth (default: v, pair, trio)
//!   fe: like f for the elites (default f × elite)
//!   bonds: {covenant: [[operators, worth] …]}   the line-up's worth for so many different operators of it (elites: "绝技")
//!   k ke: the same for keeping a normal / elite copy in the hand (default from b and fe); bench: {covenant: n} it also works from the hand:
//!   the copies that make up its n are worth `benchKeep` more
//!   take: [[last round, [with 1, 2 copies owned, with its elite owned]] …]   added to a reward's v (default pair, trio, × again)
//!   lack: added to a reward / shop copy of an operator not owned yet whose covenant (one of `core`) is short of its first step
//!   f: the same for the line-up (default v)         dup: {operator: how many of it to field / raise} (default 1)
//!   level: [[round, shop level] …] the level aimed at from that round, taken only with `pairs` operators one copy short of a merge;
//!   and `units` operators owned; deadline: [[round, level] …] the level taken from that round on in any case
//!   hold: [[round, level] …]: no merge below that level (freeze instead)
//!   raiseFor: coins short of a merge / an operator worth `raiseAt` that spare pieces (worth less than `junk`) are sold for; itemFrom: round
//!   buyMin, room, pair, trio, again, elite, cap, capMin, refreshFrom, freezeAt, cashOut (round), flip: {operator: from round}, sellFor
//!   items: {item: [operators in order, "*" = the best fielded]}, iv: {item: worth in the shop / a reward}
use std::sync::OnceLock;
use serde_json::Value;
use crate::econ::cands::{Act, Cand};
use crate::game::{Game, Kind, Piece};

fn cfg() -> &'static Option<Value> {
    static C: OnceLock<Option<Value>> = OnceLock::new();
    C.get_or_init(|| std::env::var("LAB_BOT").ok().filter(|s| !s.is_empty()).map(|f| serde_json::from_str(&std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("LAB_BOT {}: {}", f, e))).unwrap_or_else(|e| panic!("LAB_BOT {}: {}", f, e))))
}
struct P<'a> { top: &'a Value, plan: &'a Value }
impl<'a> P<'a> {
    fn get(&self, k: &str) -> &'a Value { static N: Value = Value::Null; self.plan.get(k).or_else(|| self.top.get(k)).unwrap_or(&N) }
    fn num(&self, k: &str, d: f32) -> f32 { self.get(k).as_f64().map(|x| x as f32).unwrap_or(d) }
    /// the last [round, x] entry that has begun
    fn at(&self, k: &str, r: i64) -> Option<f32> { self.get(k).as_array()?.iter().filter(|e| e[0].as_i64().map(|x| x <= r).unwrap_or(false)).last()?[1].as_f64().map(|x| x as f32) }
    fn worth(&self, table: &str, r: i64, key: &str, tier: i64) -> f32 {
        let t = match self.get(table).as_array() { Some(t) => t, None => return self.worth("v", r, key, tier) };
        let e = t.iter().find(|e| e[0].as_i64().map(|x| r <= x).unwrap_or(false)).or(t.last());
        e.and_then(|e| e[1].get(key)).or_else(|| self.get("def").get(tier.to_string())).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32
    }
    /// a number, or [[round, x] …]
    /// a shop copy's worth by the copies owned; None without the table
    fn shop(&self, r: i64, key: &str, n: i64, e: bool) -> Option<f32> {
        let t = self.get("b").as_array()?; let x = &t.iter().find(|x| x[0].as_i64().map(|x| r <= x).unwrap_or(false)).or(t.last())?[1][key];
        Some(x[if e { 3 } else { n.clamp(0, 2) as usize }].as_f64().unwrap_or(0.0) as f32)
    }
    fn step(&self, k: &str, r: i64, d: f32) -> f32 { if self.get(k).is_array() { self.at(k, r).unwrap_or(d) } else { self.num(k, d) } }
    fn of(&self, k: &str, key: &str, d: f32) -> f32 { self.get(k).get(key).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d) }
}
fn key(id: &str) -> &str { let s = id.strip_prefix("chess_char_").or_else(|| id.strip_prefix("chess_item_")).unwrap_or(id); s.get(0..4).unwrap_or(s) }

/// the rules' scores for the candidates (the highest is played); false = no rule player, the scores are the net's
pub fn score(g: &Game, phase: &str, cands: &[Cand], out: &mut [f32], merged: i64) -> bool {
    let top = match cfg() { Some(c) => c, None => return false };
    if phase != "econ" && phase != "offer" { return false; }
    // LAB_BOT_R=a-b: the rules play rounds a … b, the net the others
    static W: OnceLock<(i64, i64)> = OnceLock::new();
    let w = W.get_or_init(|| std::env::var("LAB_BOT_R").ok().and_then(|s| s.split_once('-').map(|(a, b)| (a.parse().unwrap_or(1), b.parse().unwrap_or(99)))).unwrap_or((1, 99)));
    if g.round < w.0 || g.round > w.1 { return false; }
    let banned = |n: &Value| g.disabled_bonds.iter().any(|b| g.d.bonds[*b as usize].name.as_str() == n.as_str().unwrap_or(""));
    let fits = |p: &&Value| p["need"].as_array().map(|a| !a.iter().any(|n| banned(n))).unwrap_or(true) && p["without"].as_array().map(|a| a.iter().all(|n| banned(n))).unwrap_or(true);
    let p = P { top, plan: top["plans"].as_array().and_then(|a| a.iter().find(fits)).unwrap_or(&Value::Null) };
    let r = g.round; let d = g.d;
    let ck = |id: u16| key(&d.ch(id).id);
    let chess: Vec<(&Piece, bool)> = g.board.v.iter().map(|x| (&x.1, true)).chain(g.hand.iter().flatten().map(|x| (x, false))).chain(g.temp.iter().flatten().map(|x| (x, false))).filter(|x| x.0.kind == Kind::Chess).collect();
    let count = |k: &str, gold: bool| chess.iter().filter(|x| d.ch(x.0.id).is_golden == gold && ck(x.0.id) == k).count() as i64;
    let tier = |id: u16| d.ch(id).tier.unwrap_or(1);
    let need = |id: u16| d.ch(id).upgrade_num.filter(|n| *n > 0).unwrap_or(3);
    let (pair, trio, again) = (p.step("pair", r, 15.0), p.step("trio", r, 30.0), p.num("again", 0.3));
    // what one more copy of an operator is worth
    let more = |id: u16| -> f32 {
        let k = ck(id); let (n, e) = (count(k, false), count(k, true));
        let mut x = p.worth("v", r, k, tier(id));
        if e as f32 >= p.of("dup", k, 1.0) { x *= again; }
        x + if n + 1 >= need(id) { trio } else if n >= 1 { pair } else { 0.0 }
    };
    let finishes = |id: u16| !d.ch(id).is_golden && count(ck(id), false) + 1 >= need(id);
    let lack = |id: u16| -> f32 {
        if count(ck(id), false) + count(ck(id), true) > 0 { return 0.0; }
        let x = p.num("lack", 0.0); if x == 0.0 || (r as f32) < p.num("lackFrom", 5.0) { return 0.0; }
        let core = match p.get("core").as_object() { Some(c) => c, None => return 0.0 };
        if core.iter().any(|(b, n)| d.ch(id).bond_names.iter().any(|y| y == b) && !banned(&Value::String(b.clone())) && {
            let mut v: Vec<u16> = chess.iter().filter(|c| d.ch(c.0.id).bond_names.iter().any(|y| y == b)).map(|c| d.base_chess(c.0.id)).collect(); v.sort(); v.dedup(); (v.len() as f64) < n.as_f64().unwrap_or(0.0) }) { x } else { 0.0 }
    };
    let copy = |id: u16| -> f32 { let k = ck(id); p.shop(r, k, count(k, false), count(k, true) > 0).unwrap_or_else(|| more(id)) + lack(id) };
    let reward = |id: u16| -> f32 {
        let t = match p.get("take").as_array() { Some(t) => t, None => return more(id) };
        let a = &t.iter().find(|x| x[0].as_i64().map(|x| r <= x).unwrap_or(false)).or(t.last()).unwrap_or(&Value::Null)[1]; let x = |i: usize| a[i].as_f64().unwrap_or(0.0) as f32;
        let k = ck(id); let n = count(k, false); p.worth("v", r, k, tier(id)) + if n >= 2 { x(1) } else if n == 1 { x(0) } else { 0.0 } + if count(k, true) as f32 >= p.of("dup", k, 1.0) { x(2) } else { 0.0 }
    };
    let iv = |id: u16| p.of("iv", key(&d.it(id).id), 0.0);
    if phase == "offer" {
        for (k, c) in cands.iter().enumerate() {
            out[k] = match &c.act { Act::Offer(i) => { let s = &g.offers[0].slots[*i]; if s.kind == Kind::Chess { reward(s.id) + lack(s.id) } else { iv(s.id) } } _ => -1.0 };
        }
        return true;
    }
    let flips = |k: &str| p.of("flip", k, 99.0) <= r as f32;
    // the best eight: the copies of an operator past `dup` count little
    let fval = |x: &(&Piece, bool)| -> f32 {
        let c = d.ch(x.0.id); let k = ck(x.0.id);
        let ahead = chess.iter().filter(|y| y.0.uid != x.0.uid && ck(y.0.id) == k && (d.ch(y.0.id).is_golden, y.1, y.0.uid) > (c.is_golden, x.1, x.0.uid)).count() as f32;
        let v = if c.is_golden && p.get("fe").is_array() { p.worth("fe", r, k, tier(x.0.id)) + 1.0 } else { (p.worth(if p.get("f").is_array() { "f" } else { "v" }, r, k, tier(x.0.id)) + 1.0) * if c.is_golden { p.num("elite", 1.5) } else { 1.0 } };
        (if flips(k) && !c.is_golden { 1.0 } else { v }) * if ahead >= p.of("dup", k, 1.0) { 0.1 } else { 1.0 } + if x.1 { 0.5 } else { 0.0 }
    };
    let mut rank: Vec<(f32, u32, bool)> = chess.iter().map(|x| (fval(x), x.0.uid, x.1)).collect();
    rank.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    let cap = g.deploy_cap() as usize;
    // … by their own worth, then swapped while a covenant's step makes the eight worth more
    if let Some(bs) = p.get("bonds").as_object().filter(|_| rank.len() > cap) {
        let total = |set: &[(f32, u32, bool)]| -> f32 {
            let ids: Vec<u16> = set.iter().filter_map(|x| g.piece(x.1).map(|q| q.id)).collect();
            let mut t: f32 = set.iter().map(|x| x.0).sum();
            for (b, steps) in bs {
                if banned(&Value::String(b.clone())) { continue; }
                let n = if b == "绝技" { ids.iter().filter(|i| d.ch(**i).is_golden).count() } else {
                    let mut v: Vec<u16> = ids.iter().filter(|i| d.ch(**i).bond_names.iter().any(|x| x == b)).map(|i| d.base_chess(*i)).collect(); v.sort(); v.dedup(); v.len() } as f64;
                t += steps.as_array().map(|a| a.iter().filter(|s| s[0].as_f64().unwrap_or(99.0) <= n).map(|s| s[1].as_f64().unwrap_or(0.0)).fold(0.0, f64::max)).unwrap_or(0.0) as f32;
            }
            t
        };
        let mut cur = total(&rank[..cap]);
        for _ in 0..12 {
            let mut bst = (cur + 0.01, 0, 0);
            for i in 0..cap { for j in cap..rank.len() { rank.swap(i, j); let t = total(&rank[..cap]); if t > bst.0 { bst = (t, i, j); } rank.swap(i, j); } }
            if bst.2 == 0 { break; }
            cur = bst.0; rank.swap(bst.1, bst.2);
        }
    }
    let best: Vec<u32> = rank.iter().take(cap).map(|x| x.1).collect();
    let waiting = rank.iter().take(cap).any(|x| !x.2);
    // what a piece off the board is worth keeping
    let bases = |b: &str, but: u32| -> usize { let mut v: Vec<u16> = chess.iter().filter(|c| c.0.uid != but && d.ch(c.0.id).bond_names.iter().any(|y| y == b)).map(|c| d.base_chess(c.0.id)).collect(); v.sort(); v.dedup(); v.len() };
    let holds = |q: &Piece| -> f32 { p.get("bench").as_object().map(|m| m.iter().filter(|(b, n)| { let n = n.as_u64().unwrap_or(0) as usize; d.ch(q.id).bond_names.iter().any(|y| y == *b) && bases(b, 0) >= n && bases(b, q.uid) < n }).count()).unwrap_or(0) as f32 * p.num("benchKeep", 40.0) };
    let keep = |q: &Piece| -> f32 { if best.contains(&q.uid) { return 200.0; }
        if p.get("k").is_array() {
            let c = d.ch(q.id); let k = ck(q.id);
            return p.worth(if c.is_golden { "ke" } else { "k" }, r, k, tier(q.id)) + holds(q) + if !c.is_golden && count(k, false) >= 2 { p.num("keepPair", 30.0) } else { 0.0 };
        }
        let c = d.ch(q.id); let k = ck(q.id); let v = p.worth("v", r, k, tier(q.id)); let (n, e) = (count(k, false), count(k, true));
        if best.contains(&q.uid) { return 200.0; }
        if c.is_golden { return if e as f32 > p.of("dup", k, 1.0) { 0.0 } else if p.get("fe").is_array() { p.worth("fe", r, k, tier(q.id)) - p.num("benchElite", 60.0) } else { v }; }
        if let Some(b) = p.shop(r, k, n, e > 0) { return b.max(p.shop(r, k, n - 1, e > 0).unwrap_or(0.0)).max(if e == 0 { v * p.num("keepV", 0.5) } else { 0.0 }) + if n >= 2 { 20.0 } else { 0.0 }; }
        (if e as f32 >= p.of("dup", k, 1.0) { v * again } else { v }) + if n >= 2 { pair + 5.0 } else { 0.0 }
    };
    let free = g.hand.iter().filter(|x| x.is_none()).count() as f32;
    let last = r as f32 >= p.num("cashOut", 99.0);   // the last round: what stays in the hand is worth nothing
    let mut off: Vec<(f32, u32, bool)> = chess.iter().filter(|x| !x.1).map(|x| (keep(x.0), x.0.uid, d.ch(x.0.id).is_golden)).collect();
    off.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
    let mut twos: Vec<&str> = chess.iter().filter(|x| !d.ch(x.0.id).is_golden && count(ck(x.0.id), false) + 1 == need(x.0.id) && count(ck(x.0.id), false) >= 2).map(|x| ck(x.0.id)).collect();
    twos.sort(); twos.dedup();
    let below = |k: &str| p.at(k, r).map(|l| (g.shop.level as f32) < l).unwrap_or(false);
    let want_level = below("deadline") || (below("level") && twos.len() as f32 >= p.step("pairs", r, 0.0) && chess.len() as f32 >= p.step("units", r, 0.0));
    let can_level = cands.iter().any(|c| c.act == Act::Level);
    // short of the level-up by what the weakest spare pieces bring in
    let short = g.shop.upgrade_price - g.funds;
    let raise = want_level && !can_level && short > 0.0 && short <= p.num("sellFor", 3.0) as f64 && off.iter().filter(|x| x.0 < 60.0).count() as f64 >= short;
    let low = p.at("hold", r).map(|l| (g.shop.level as f32) < l).unwrap_or(false);
    let capped = |id: u16| p.at("cap", r).map(|n| merged as f32 >= n).unwrap_or(false) && more(id) < p.num("capMin", 100.0);
    let buyable: Vec<usize> = cands.iter().filter_map(|c| if let Act::Buy(i) = c.act { Some(i) } else { None }).collect();
    let buy_min = p.at("buyMin", r).unwrap_or(30.0);
    // wanted, on the shelf, not to be had this round
    let shelf = g.shop.slots.iter().enumerate().any(|(i, s)| s.as_ref().filter(|s| !s.sold && s.kind == Kind::Chess).map(|s| {
        let fin = finishes(s.id); let wait = fin && (low || capped(s.id));
        (wait || !buyable.contains(&i)) && copy(s.id) >= p.num("freezeAt", 80.0)
    }).unwrap_or(false));
    let frozen = !cands.iter().any(|c| c.act == Act::Freeze);
    // a merge or a wanted operator is short of a coin or two: sell what is worth least for it
    let gap = g.shop.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| !s.sold && s.kind == Kind::Chess && !buyable.contains(&i)).map(|s| s.id))
        .filter(|id| if finishes(*id) { !(low || capped(*id)) } else { copy(*id) >= p.num("raiseAt", 80.0) }).map(|id| d.ch(id).price.unwrap_or(3.0) - g.funds).filter(|x| *x > 0.0).fold(f64::INFINITY, f64::min);
    let spare = off.iter().filter(|x| x.0 < p.num("junk", 50.0)).count() as f64;
    let fund = free >= 1.0 && gap <= p.num("raiseFor", 0.0) as f64 && spare >= gap;
    let hold_shelf = shelf && g.funds <= p.num("freezeFunds", 3.0) as f64;
    for (k, c) in cands.iter().enumerate() {
        out[k] = match &c.act {
            Act::End => if hold_shelf && frozen { 3400.0 } else { 1000.0 },
            Act::Refresh => if (r as f32) >= p.num("refreshFrom", 1.0) && free >= 1.0 { 3000.0 } else { 0.0 },
            Act::Freeze => if hold_shelf { 3500.0 } else { 0.0 },
            Act::Level => if want_level { 8000.0 } else { 0.0 },
            Act::Buy(i) => {
                let s = g.shop.slots[*i].as_ref().unwrap();
                if s.kind != Kind::Chess { let x = iv(s.id); if x >= p.num("itemMin", 50.0) && r as f32 >= p.num("itemFrom", 1.0) { 5000.0 + x } else { 0.0 } }
                else if finishes(s.id) { if low || capped(s.id) { 0.0 } else { 7000.0 + more(s.id) } }
                else if flips(ck(s.id)) { if free >= 2.0 { 5200.0 } else { 0.0 } }
                else { let x = copy(s.id) + if (chess.len() as i64) < g.deploy_cap() { p.num("fill", 40.0) } else { 0.0 }; if x >= buy_min && free > p.num("room", 1.0) { 5000.0 + x } else { 0.0 } }
            }
            Act::Sell(u) => {
                let q = match g.piece(*u) { Some(q) => q, None => { out[k] = 0.0; continue; } };
                let on = chess.iter().any(|x| x.0.uid == *u && x.1);
                if on { 0.0 } else {
                    let kp = keep(q); let weakest = off.first().map(|x| x.1 == *u).unwrap_or(false);
                    if flips(ck(q.id)) && kp < 200.0 && count(ck(q.id), false) < 2 { 7600.0 }
                    else if last && kp < 200.0 && g.funds < 1.0 && weakest { 2000.0 }
                    else if raise && weakest { 7900.0 }
                    else if fund && weakest { 5900.0 }
                    else if d.ch(q.id).is_golden && kp < p.num("sellElite", 40.0) { 6100.0 }
                    else if free <= p.num("room", 1.0) && weakest && kp < 200.0 { 6000.0 }
                    else { 0.0 }
                }
            }
            Act::Field(u) => { let i = rank.iter().position(|x| x.1 == *u).unwrap_or(99); if best.contains(u) { 6500.0 - i as f32 } else { 100.0 } }
            Act::Bench(u) => if waiting && !best.contains(u) { 6400.0 + rank.iter().position(|x| x.1 == *u).unwrap_or(0) as f32 } else { 0.0 },
            Act::Equip(it, t) => {
                let (it, q) = match (g.piece(*it), g.piece(*t)) { (Some(a), Some(b)) => (a, b), _ => { out[k] = 0.0; continue; } };
                let fielded = chess.iter().any(|x| x.0.uid == *t && x.1); let gold = d.ch(q.id).is_golden;
                let any = |b: f32| if fielded { b + (fval(&(q, true)) / 10.0).min(40.0) } else { 0.0 };
                match p.get("items").get(key(&d.it(it.id).id)).and_then(|x| x.as_array()) {
                    Some(l) => match l.iter().position(|x| x.as_str() == Some(ck(q.id))) {
                        Some(i) if fielded || best.contains(t) => 9000.0 - 20.0 * i as f32 + if gold { 5.0 } else { 0.0 },
                        _ => if l.iter().any(|x| x.as_str() == Some("*")) { any(8500.0) } else if r >= 12 { any(1500.0) } else { 0.0 },
                    },
                    None => any(8400.0),
                }
            }
            _ => -1e6,
        };
    }
    true
}
