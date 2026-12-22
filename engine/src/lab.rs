//! The 复奏 study (training/coop_ttk): what the 复奏 seat of a co-op match does, in words, and what happens when a rule bends its
//! decisions. Off unless one of these is set; without them a match is the same as before.
//!   LAB_OUT=<file>   one JSON line per match for the 复奏 seat: the opening, every round's actions / line-up / positions / items /
//!                    covenants, and each operator's damage to the Final Assault's and the Hidden Core's leader pool
//!   LAB=<json>       rules, as additions to the decision's logits (±100 = always / never):
//!     fav      {"4_02": x}: x on buying / taking / fielding that operator (chess_char_4_02 normal or elite), −x on selling / benching it
//!     kind     {"refresh": x, "level": x, "end": x, "freeze": x, "sell": x …}: x on every action of that kind
//!     levelMin [[round, level], …]: from that round on, level up first until the shop has that level
//!     levelMax [[round, level], …]: from that round on, never past that level (the last entry that applies counts)
//!     mergeCap n: a purchase that would finish an operator merge is refused once n were made this round
//!     mergeLvl [[round, level], …]: from that round on, no purchase finishes a merge below that shop level
//!     pairUp   [last round, hold]: at shop level 1, with two copies owned and the third on the shelf, level up first and buy it then, when
//!              the funds are enough for both; hold 1: when they are not, leave it, spend the rest and freeze the shop for the next round
//!     link     {"3_16": {"4_27": x, "*": x}}: x on pointing that operator's front / behind trait at the other
//!     when     [covenant …]: the rules hold only in matches where none of these is banned
//!     from     round: … and only from that round on; to, then: after that round these rules in their place
//!     elites   {"4_02": n}: no more copies of that operator once n elites of it are owned
//!     mergeUp  1: a merge waits while a level-up is affordable
//!     item     {"item key": {"4_02": x, "*": x}}: x on giving that item to that operator (* = anyone else)
//!     diy      {"name": x}: x on bringing that 自选 operator
//!   LAB_BOT=<json>   the seat is played by the rules of crate::labbot in place of the net (LAB_BOT_R: in some rounds, LAB_BOT_K: some kinds of action)
use std::cell::RefCell;
use std::io::Write;
use std::sync::OnceLock;
use serde_json::{json, Value};
use crate::econ::cands::{Act, Cand};
use crate::game::{Game, Kind};

pub const BAND: &str = "band_bonus";
fn out() -> &'static Option<String> { static C: OnceLock<Option<String>> = OnceLock::new(); C.get_or_init(|| std::env::var("LAB_OUT").ok().filter(|s| !s.is_empty())) }
fn rules() -> &'static Option<Value> {
    static C: OnceLock<Option<Value>> = OnceLock::new();
    C.get_or_init(|| std::env::var("LAB").ok().filter(|s| !s.trim().is_empty()).map(|s| serde_json::from_str(&s).unwrap_or_else(|e| panic!("LAB: {}", e))))
}
/// LAB_BOT_K=field,bench: the rule player only makes these kinds of decisions
fn kinds() -> &'static Option<Vec<String>> { static C: OnceLock<Option<Vec<String>>> = OnceLock::new(); C.get_or_init(|| std::env::var("LAB_BOT_K").ok().filter(|s| !s.is_empty()).map(|s| s.split(',').map(|x| x.to_string()).collect())) }
#[derive(Default)]
struct Rec { rounds: Vec<Value>, acts: Vec<String>, seen: Vec<Value>, off: Vec<Value>, pre: Vec<String>, start: (i64, f64, f64, i64), tally: Vec<Value>, cards: Vec<Value>, merges0: i64 }
thread_local! { static R: RefCell<Rec> = RefCell::new(Rec::default()); }

fn on(g: &Game) -> bool { g.band_id.as_deref() == Some(BAND) }
/// chess_char_4_02_a → 4_02, chess_item_3_07_e_b → 3_07
fn key(id: &str) -> &str { let s = id.strip_prefix("chess_char_").or_else(|| id.strip_prefix("chess_item_")).unwrap_or(id); s.get(0..4).unwrap_or(s) }
fn cname(g: &Game, id: u16) -> String { let c = g.d.ch(id); if c.is_golden { format!("{}★", c.name) } else { c.name.clone() } }
fn iname(g: &Game, id: u16) -> String { let c = g.d.it(id); if c.is_golden { format!("{}＋", c.name) } else { c.name.clone() } }
fn pname(g: &Game, uid: u32) -> String { g.piece(uid).map(|p| match p.kind { Kind::Chess => cname(g, p.id), Kind::Item => iname(g, p.id), _ => "召唤物".into() }).unwrap_or_else(|| "?".into()) }
fn num(v: &Value, k: &str) -> f32 { v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32 }
fn at(v: Option<&Value>, r: i64) -> Option<i64> { v?.as_array()?.iter().filter(|e| e[0].as_i64().map(|x| x <= r).unwrap_or(false)).last()?[1].as_i64() }
/// would this purchase / offer finish a merge (two normal copies of it are owned)?
fn finishes(g: &Game, id: u16) -> bool {
    let c = g.d.ch(id); if c.is_golden { return false; }
    let have = g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).filter(|p| p.kind == Kind::Chess && p.id == id).count() as i64;
    have + 1 >= c.upgrade_num.filter(|n| *n > 0).unwrap_or(3)
}
fn chess_of(g: &Game, a: &Act) -> Option<u16> {
    match a {
        Act::Buy(i) => g.shop.slots.get(*i).and_then(|s| s.as_ref()).filter(|s| s.kind == Kind::Chess).map(|s| s.id),
        Act::Offer(i) => g.offers.first().and_then(|o| o.slots.get(*i)).filter(|s| s.kind == Kind::Chess).map(|s| s.id),
        Act::Field(u) | Act::Sell(u) | Act::Bench(u) => g.piece(*u).filter(|p| p.kind == Kind::Chess).map(|p| p.id),
        _ => None,
    }
}

/// LAB's additions to the logits of the 复奏 seat's decision
pub fn bend(g: &Game, phase: &str, cands: &[Cand], logits: &mut [f32]) {
    if !on(g) { return; }
    let merged = R.with(|x| g.stats.merges - x.borrow().merges0);
    match kinds() {
        None => if crate::labbot::score(g, phase, cands, logits, merged) { return; },
        // the rules take only these kinds of decisions: theirs first, the net's among the others
        Some(ks) => {
            let mut b = logits.to_vec(); let mine = |c: &Cand| ks.iter().any(|k| k == c.act.kind());
            if crate::labbot::score(g, phase, cands, &mut b, merged) {
                let top = (0..cands.len()).filter(|&i| mine(&cands[i]) && (phase == "offer" || b[i] > 1000.0)).max_by(|&i, &j| b[i].partial_cmp(&b[j]).unwrap());
                for (i, c) in cands.iter().enumerate() { if Some(i) == top { logits[i] += 1000.0 } else if mine(c) { logits[i] -= 1000.0 } }
            }
        }
    }
    let ru = match rules() { Some(r) => r, _ => return };
    let mut ru = ru;
    loop {   // `then` may hold its own when / from / to / then
        if ru["when"].as_array().map(|a| a.iter().any(|n| g.disabled_bonds.iter().any(|b| g.d.bonds[*b as usize].name.as_str() == n.as_str().unwrap_or("")))).unwrap_or(false) || g.round < ru["from"].as_i64().unwrap_or(0) { return; }
        if ru["to"].as_i64().map(|t| g.round > t).unwrap_or(false) { ru = &ru["then"]; } else { break; }
    }
    let econ = phase == "econ" || phase == "offer";
    let can_level = cands.iter().any(|c| c.act == Act::Level);
    // pairUp: what is on the shelf that would finish a merge, at the least price
    let third = if econ { g.shop.slots.iter().flatten().filter(|s| !s.sold && s.kind == Kind::Chess && finishes(g, s.id)).map(|s| g.d.ch(s.id).price.unwrap_or(2.0)).fold(f64::INFINITY, f64::min) } else { f64::INFINITY };
    let pu = ru["pairUp"].as_array().filter(|a| phase == "econ" && g.round <= a[0].as_i64().unwrap_or(0) && third.is_finite());
    let (now, hold) = match pu { Some(a) if g.shop.level == 1 => { let y = can_level && g.funds >= g.shop.upgrade_price + third; (y, !y && a[1].as_i64() == Some(1)) } _ => (false, false) };
    let other = cands.iter().any(|c| matches!(c.act, Act::Buy(_)) && chess_of(g, &c.act).map(|id| !finishes(g, id)).unwrap_or(false));
    for (k, c) in cands.iter().enumerate() {
        let mut x = num(&ru["kind"], c.act.kind());
        if let Some(id) = chess_of(g, &c.act) {
            let f = num(&ru["fav"], key(&g.d.ch(id).id));
            x += match c.act { Act::Sell(_) | Act::Bench(_) => -f, _ => f };
            if let (Act::Buy(_) | Act::Offer(_), Some(n)) = (&c.act, ru["elites"][key(&g.d.ch(id).id)].as_i64()) {
                let e = g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).filter(|p| p.kind == Kind::Chess && g.d.ch(p.id).is_golden && key(&g.d.ch(p.id).id) == key(&g.d.ch(id).id)).count() as i64;
                if e >= n { x -= 100.0; }
            }
            if matches!(c.act, Act::Buy(_)) && finishes(g, id) {
                if let Some(n) = ru["mergeCap"].as_i64() { if merged >= n { x -= 100.0; } }
                if at(ru.get("mergeLvl"), g.round).map(|l| g.shop.level < l).unwrap_or(false) { x -= 100.0; }
                if can_level && ru["mergeUp"].as_i64() == Some(1) { x -= 100.0; }
            }
        }
        match &c.act {
            Act::Level if econ => {
                if at(ru.get("levelMin"), g.round).map(|l| g.shop.level < l).unwrap_or(false) { x += 100.0; }
                if at(ru.get("levelMax"), g.round).map(|l| g.shop.level >= l).unwrap_or(false) { x -= 200.0; }
            }
            Act::Equip(i, t) => {
                let ik = g.piece(*i).map(|p| key(&g.d.it(p.id).id).to_string()).unwrap_or_default();
                if let Some(m) = ru["item"].get(&ik) { let ck = g.piece(*t).filter(|p| p.kind == Kind::Chess).map(|p| key(&g.d.ch(p.id).id).to_string()).unwrap_or_default(); x += if m.get(&ck).is_some() { num(m, &ck) } else { num(m, "*") }; }
            }
            Act::Link(s, t) => {
                let ck = |u: u32| g.piece(u).filter(|p| p.kind == Kind::Chess).map(|p| key(&g.d.ch(p.id).id).to_string()).unwrap_or_default();
                if let Some(m) = ru["link"].get(&ck(*s)) { x += if m.get(&ck(*t)).is_some() { num(m, &ck(*t)) } else { num(m, "*") }; }
            }
            Act::Diy(ti, ci) => if let (Some(m), Some(n)) = (ru.get("diy"), diy_name(*ti, *ci)) { x += num(m, &n); },
            _ => {}
        }
        if pu.is_some() {
            let fin = matches!(c.act, Act::Buy(_)) && chess_of(g, &c.act).map(|id| finishes(g, id)).unwrap_or(false);
            x += match &c.act {
                Act::Level if now => 200.0,
                Act::Buy(_) if fin => if hold { -200.0 } else if g.shop.level == 2 { 200.0 } else { 0.0 },
                Act::Refresh | Act::End if hold && cands.iter().any(|c| c.act == Act::Freeze) => -200.0,
                Act::Freeze if hold && !other => 200.0,
                Act::Sell(u) if g.piece(*u).filter(|p| p.kind == Kind::Chess && !g.d.ch(p.id).is_golden).map(|p| g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).filter(|q| q.id == p.id && q.kind == Kind::Chess).count() >= 2).unwrap_or(false) => -200.0,
                _ => 0.0,
            };
        }
        logits[k] += x;
    }
}

thread_local! { static TAB: RefCell<Option<&'static crate::diy::DiyTable>> = const { RefCell::new(None) }; }
pub fn set_tab(t: Option<&'static crate::diy::DiyTable>) { TAB.with(|x| *x.borrow_mut() = t); }
fn diy_name(ti: usize, ci: usize) -> Option<String> { TAB.with(|x| x.borrow().and_then(|t| t.tiers.get(ti).and_then(|t| t.cands.get(ci)).map(|c| c.name.clone()))) }

/// the decision taken, in words
pub fn note(g: &Game, phase: &str, cands: &[Cand], a: usize) {
    if out().is_none() || !on(g) { return; }
    let act = &cands[a].act;
    // the shop's operators: [name, normal copies owned, elites owned, bought, affordable], when bought or left behind
    if matches!(act, Act::Offer(_)) || phase == "econ" && matches!(act, Act::Buy(_) | Act::Refresh | Act::End) {
        let have = |id: u16, gold: bool| { let b = g.d.base_chess(id); g.board.v.iter().map(|x| &x.1).chain(g.hand.iter().flatten()).filter(|p| p.kind == Kind::Chess && g.d.base_chess(p.id) == b && g.d.ch(p.id).is_golden == gold).count() };
        // a reward: [taken, [[name, normal copies owned, elites owned] …]]
        if let Act::Offer(i) = act {
            let o = &g.offers[0]; let v: Vec<Value> = o.slots.iter().map(|s| if s.kind == Kind::Chess { json!([cname(g, s.id), have(s.id, false), have(s.id, true)]) } else { json!([iname(g, s.id), 0, 0]) }).collect();
            R.with(|x| x.borrow_mut().off.push(json!([i, v])));
        }
        let open = |i: usize| cands.iter().any(|c| c.act == Act::Buy(i));
        let row = |i: usize, id: u16, b: i64| json!([cname(g, id), have(id, false), have(id, true), b, open(i) as i64]);
        let v: Vec<Value> = if phase != "econ" { vec![] } else { g.shop.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| !s.sold && s.kind == Kind::Chess).map(|s| (i, s.id)))
            .filter(|(i, _)| if let Act::Buy(j) = act { i == j } else { true }).map(|(i, id)| row(i, id, matches!(act, Act::Buy(_)) as i64)).collect() };
        R.with(|x| x.borrow_mut().seen.extend(v));
    }
    let slot = |kind: Kind, id: u16| if kind == Kind::Chess { cname(g, id) } else { iname(g, id) };
    let s = match act {
        Act::End => "结束".into(), Act::SkipOffer => "放弃奖励".into(), Act::Refresh => if g.shop.free_refreshes > 0 { "刷新(免费)".into() } else { "刷新".into() },
        Act::Level => format!("升{}级({})", g.shop.level + 1, g.shop.upgrade_price), Act::Freeze => "锁店".into(),
        Act::Buy(i) => g.shop.slots[*i].as_ref().map(|s| format!("买 {}{}", slot(s.kind, s.id), if s.kind == Kind::Chess && finishes(g, s.id) { " =合成" } else { "" })).unwrap_or_default(),
        Act::Offer(i) => { let o = &g.offers[0]; format!("奖励[{}] {} ({})", o.source, slot(o.slots[*i].kind, o.slots[*i].id), o.slots.iter().map(|s| slot(s.kind, s.id)).collect::<Vec<_>>().join("/")) }
        Act::Sell(u) => format!("卖 {}", pname(g, *u)), Act::Bench(u) => format!("下场 {}", pname(g, *u)), Act::Field(u) => format!("上场 {}", pname(g, *u)),
        Act::Destroy(u) => format!("销毁 {}", pname(g, *u)), Act::Equip(i, t) => format!("装备 {} → {}", pname(g, *i), pname(g, *t)), Act::Link(s, t) => format!("目标 {} → {}", pname(g, *s), pname(g, *t)),
        Act::Card(i) => format!("机变卡 {}", i), Act::Diy(ti, ci) => format!("自选 {}", diy_name(*ti, *ci).unwrap_or_default()), Act::DiyStop => "自选结束".into(), Act::Command => "指令".into(),
    };
    R.with(|x| { let mut r = x.borrow_mut(); if phase == "diy" { r.pre.push(s) } else if phase != "card" { r.acts.push(s) } });
}
pub fn card(g: &Game, cards: &[Value], avail: &[usize], pick: usize) {
    if out().is_none() || !on(g) { return; }
    let nm = |c: &Value| c.get("name").and_then(|x| x.as_str()).map(|s| s.to_string()).or_else(|| c.get("id").and_then(|x| x.as_str()).map(|s| g.d.iid(s).map(|i| iname(g, i)).unwrap_or_else(|| s.to_string()))).unwrap_or_else(|| c.to_string());
    R.with(|x| x.borrow_mut().cards.push(json!([g.round, nm(&cards[pick]), avail.iter().map(|i| nm(&cards[*i])).collect::<Vec<_>>()])));
}
pub fn begin() { R.with(|x| *x.borrow_mut() = Rec::default()); }
pub fn prep_start(g: &Game) { if on(g) { R.with(|x| { let mut r = x.borrow_mut(); r.start = (g.shop.level, g.funds, g.lp, g.stats.refreshes); r.merges0 = g.stats.merges; r.acts.clear(); r.seen.clear(); r.off.clear(); }); } }
/// a round's record, after the layout
pub fn prep_done(g: &Game) {
    if out().is_none() || !on(g) { return; }
    let board: Vec<Value> = g.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|(k, p)| json!([key(&g.d.ch(p.id).id), cname(g, p.id), format!("{},{}", k.0, k.1), p.dir.map(|d| d.as_str()).unwrap_or(""), p.items.iter().map(|i| iname(g, i.id)).collect::<Vec<_>>()])).collect();
    let hand: Vec<String> = g.hand.iter().flatten().map(|p| pname(g, p.uid)).collect();
    let bonds: serde_json::Map<String, Value> = g.bonds.iter().enumerate().filter_map(|(i, b)| b.as_ref().filter(|s| s.active).map(|s| (g.d.bonds[i].name.clone(), json!([s.count, s.tier, s.layers])))).collect();
    R.with(|x| { let mut r = x.borrow_mut(); let s = r.start; let acts = std::mem::take(&mut r.acts); let (seen, off) = (std::mem::take(&mut r.seen), std::mem::take(&mut r.off));
        let m = g.stats.merges - r.merges0;
        r.rounds.push(json!({ "r": g.round, "lp": s.2, "lv": [s.0, g.shop.level], "f": [s.1, g.funds], "ref": g.stats.refreshes - s.3, "merges": m, "acts": acts, "seen": seen, "off": off, "board": board, "hand": hand, "bonds": bonds })); });
}
/// the leader-pool damage per unit of the 复奏 seat [name, damage ÷ pool, hits]
pub fn tally(b: &crate::sim::Battle, player: &str, pool: f64, hidden: bool) {
    if out().is_none() { return; }
    let mut v: Vec<(String, f64, u32)> = b.leader_tally.iter().filter(|x| b.units[x.0].owner_id.as_deref() == Some(player)).map(|x| (b.units[x.0].name.clone(), x.1 / pool, x.2)).collect();
    v.sort_by(|a, c| c.1.partial_cmp(&a.1).unwrap());
    R.with(|x| x.borrow_mut().tally.push(json!([if hidden { "hc" } else { "fa" }, v.iter().map(|t| json!([t.0, (t.1 * 1e4).round() / 1e4, t.2])).collect::<Vec<_>>()])));
}
pub fn finish(g: &Game, seat: usize, real: &Value) {
    let f = match out() { Some(f) if on(g) => f, _ => return };
    let c = &real["coop"];
    let line = R.with(|x| { let r = std::mem::take(&mut *x.borrow_mut()); json!({ "seed": g.seed, "seat": seat, "stage": g.stage_id, "fab": g.boss_id, "hcb": g.setup.hidden_boss_id,
        "bans": g.disabled_bonds.iter().map(|b| g.d.bonds[*b as usize].name.clone()).collect::<Vec<_>>(), "diy": r.pre, "cards": r.cards, "rounds": r.rounds, "tally": r.tally,
        "win": real["win"], "hid": real["hid"], "hcl": real["hcl"], "dead": real["dead"], "round": real["round"], "hidSum": real["hidSum"],
        "hcDmg": c["hcDmg"], "hcAll": c["hcDmgAll"], "faDmg": c["faDmg"], "faSec": c["faSec"], "hcSec": c["hcSec"], "hcPool": c["hcPool"], "teamLp": c["teamLp"] }) }).to_string() + "\n";
    static M: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _l = M.lock();
    if let Ok(mut h) = std::fs::OpenOptions::new().create(true).append(true).open(f) { let _ = h.write_all(line.as_bytes()); }
}
