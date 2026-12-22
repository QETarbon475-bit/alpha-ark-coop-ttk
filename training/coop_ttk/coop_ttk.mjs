// 联合模拟 终极模拟 on the web remake: one seat plays 复奏 with the attention economy net (demo/upeval_ai.mjs), the other three are the
// remake's own server bots (the 'legacy' strategy with its default 6 rehearsals per prep, as in a room filled with AI teammates).
// For every match it writes one line to <out>/games.jsonl: the Hidden Core's kill time, every seat's share of the damage to its pool, and
// the economy round by round (level, funds, refreshes …). With --sample 1 the net's decisions are drawn from the policy and every
// decision is written to <out>/traj/<seed>.bin (ppo_ttk.py trains on it); without it the net plays greedily (evaluation).
//
// usage: node training/coop_ttk/coop_ttk.mjs <out> <net> <games> <seed0> [jobs=4] [--sample 1] [--guide 1] [--ports 8881,8882]
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { fileURLToPath, pathToFileURL } from 'node:url';
import fs from 'node:fs';
import path from 'node:path';

const SELF = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(SELF), '../..');
const MODE = 'mode_multi_abyss', BAND = 'band_bonus';
// the net's player-side switches (demo/upeval.sh)
const ENV = {
  SP_REPO: process.env.SP_REPO || path.join(ROOT, 'third_party/Stronghold-Protocol-dev'),
  ECON_VERSION: 'act3autochess@V3_1_1', SP_VERSION_DEFAULT: 'act3autochess@V3_1_1', ECON_MODE: MODE, ECON_MORPHFEAT: '1', ECON_DIY: '1',
  ECON_DIY_POOL: path.join(ROOT, 'data/pool/diy_pool.json'), ECON_DIY_TIERS: '5', ECON_POTENTIAL: '1', ECON_CULTIVATE: '6=3,*=0',
  ECON_NO_ITEM_SELL: '1', ECON_OFFER_WAIT: '1', SH_ITEM_ROW: '1', ECON_ITEM_DESTROY: '0', ECON_OFFER_FEAT: '1', ECON_MERGE_FEAT: '1',
  SH_MAP_FEAT: '1', SH_TABLES: path.join(ROOT, 'engine/tables_v3_1_1.json'),
};

if (!isMainThread) {
  const REPO = workerData.repo, cfg = workerData.cfg;
  const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
  await import(R('tools/versions/runtime.mjs'));
  const { Match } = await import(R('server/match/Match.js'));
  const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
  const { runMatch } = await import(R('tools/ai/run-match.mjs'));
  const { defineBotStrategy, LEGACY_BOT } = await import(R('server/match/botStrategyContract.js'));
  const { getData } = await import(R('server/data.js'));
  const data = getData({ log: { warn() {}, error() {}, info() {} } });
  const { makeAI } = await import(pathToFileURL(path.join(ROOT, 'training/demo/upeval_ai.mjs')).href);
  const AI = await makeAI({ REPO, data, cfg });
  // the server bot, unchanged but for the draft: 复奏 is left to our seat (no two seats may hold one strategy)
  const BOT = defineBotStrategy({ id: 'serverbot', base: LEGACY_BOT, pickBand(m, ps) {
    for (let i = 0; i < 64; i++) { const b = LEGACY_BOT.pickBand(m, ps); if (b !== BAND) return b; }
    return m.gd.bandIds().find((b) => b !== BAND && !m.bandTaken(b, ps.playerId));
  } });
  // guide.json as a logit bonus on the behaviour policy: towards the leading main covenant's 叠层 / 输出 / 小盟约 operators, their
  // equipment, and a 变形同构体 pairing that activates or upgrades a covenant. The trainer corrects for it (importance weights).
  // guide.json "strong": in a match whose bans hold the covenant `without` (the net's one main covenant is 莱塔尼亚: with it banned it
  // plays small covenants only), the bonus is × `scale`, the leading covenant is kept from round 5 on once three of its operators are
  // owned (kept earlier, the shop often never brings the rest), and its operators are also pulled onto the field.
  const GJ = JSON.parse(fs.readFileSync(path.join(ROOT, 'training/coop_ttk/guide.json'), 'utf8')), GUIDE = GJ.main, STRONG = GJ.strong || null;
  const strongIn = (m) => !!(STRONG && (m.disabledBonds || []).includes(STRONG.without));
  const short = (id) => /^chess_char_(\d_\d\d)/.exec(id || '')?.[1] || null;
  const MO = 48;   // cands.mjs MORPH_OFF (the 变形同构体 block of an EQUIP candidate: 0 grant, 1 new, 3 live, 5 activates, 6 tierUp, 7 extends)
  function guidePrior(m, ps, phase, cands) {
    const gd = ps.gd || m.gd;
    let lead = null, best = 0;
    for (const b of Object.keys(GUIDE)) { const s = ps.bonds?.[b]; if (!s || (m.disabledBonds || []).includes(b)) continue; const w = (s.count || 0) * 10 + (s.active ? 20 : 0) + (s.layers || 0) / 5; if (w > best) { best = w; lead = b; } }
    const S = AI.stateOf(ps), X = strongIn(m) ? STRONG.scale : 1, own = (b) => new Set(ps.allChess().filter((p) => (gd.chess(p.id)?.bonds || []).includes(b)).map((p) => gd.baseIdOf(p.id))).size;
    if (X > 1) {
      if (!S.guideLead) { const o = Object.keys(GUIDE).filter((b) => !(m.disabledBonds || []).includes(b)).map((b) => [own(b), b]).sort((a, b) => b[0] - a[0])[0]; if (o && o[0]) { lead = o[1]; if (o[0] >= 3 && m.round >= 5) S.guideLead = lead; } }
      else lead = S.guideLead;
    }
    if (!lead) return null;
    const g = GUIDE[lead];
    const val = (id) => { const k = short(id); const v = !k ? 0 : g.carry.includes(k) ? 0.7 : g.stack.includes(k) ? 0.6 : g.small.includes(k) ? 0.3 : 0; return X > 1 ? X * Math.max(v, (gd.chess(id)?.bonds || []).includes(lead) ? 0.5 : 0) : v; };
    const elite = new Set(ps.allChess().filter((p) => gd.isGolden(p.id)).map((p) => gd.baseIdOf(p.id)));
    return cands.map((c) => {
      const a = c.act;
      if (a.kind === 'buy' || a.kind === 'offer') { const s = a.kind === 'buy' ? ps.shop.slots[a.idx] : ps.offers?.[0]?.slots?.[a.idx]; return s?.kind === 'chess' && !elite.has(gd.baseIdOf(s.id)) ? val(s.id) : 0; }
      if (X > 1 && a.kind === 'field') { const p = ps.find(a.uid)?.piece; return p?.kind === 'chess' ? 0.6 * val(p.id) : 0; }
      if (a.kind === 'sell' || a.kind === 'bench') { const p = ps.find(a.uid)?.piece; return p?.kind === 'chess' ? -0.6 * val(p.id) : 0; }
      if (a.kind === 'equip') {
        const p = ps.find(a.target)?.piece, k = short(p?.id), d = c.dyn;
        const morph = d[MO] && d[MO + 1] && d[MO + 3] ? (d[MO + 5] || d[MO + 6] ? 1.0 : d[MO + 7] ? 0.5 : 0) : 0;
        return morph + (k && g.carry.includes(k) ? 0.4 : 0);
      }
      return 0;
    });
  }
  const mulberry = (a) => () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

  async function play(seed) {
    const t0 = Date.now();
    let summary = null;
    const logErrs = [], me = seed % 4;
    const m = new Match({
      roomCode: 'COOPTTK', mode: 'coop', difficulty: data.config.modes[MODE].difficulty, modeId: MODE,
      seats: [0, 1, 2, 3].map((i) => ({ seat: i, playerId: `ai_${i}`, name: i === me ? 'AI' : `BOT${i}`, isBot: true, connected: true })),
      seed, data, log: { info() {}, debug() {}, warn() {}, error: (...a) => logErrs.push(a.map(String).join(' ').slice(0, 300)) },
      scheduler: new VirtualScheduler(), botStrategy: BOT, botStrategySeats: { [me]: AI.strategy }, clientCombat: true,
      send: () => true, broadcast: () => {}, onEnd: (s) => { summary = s; },
    });
    const ps = m.players.get(`ai_${me}`);
    AI.setup(m, ps);
    const S = AI.stateOf(ps);
    const rec_ = { tn: [], ti: [], tf: [], kc: [], c5: [], cd: [], cp: [], a: [], logp: [], logb: [], v: [], rnd: [], ph: [] };
    if (cfg.sample) {
      S.rng = mulberry((seed ^ 0x5bd1e995) >>> 0);
      if (cfg.guide && (seed >> 2) % 2 === 1) S.prior = guidePrior;   // half of the matches, every seat equally often: exploration steered by the guide sheets
      S.record = (mm, phase, tk, cands, a, logp, v, logb) => {
        rec_.tn.push(tk.ti.length / 12); rec_.ti.push(tk.ti); rec_.tf.push(tk.tf); rec_.kc.push(cands.length);
        for (let j = 0; j < cands.length; j++) { const c = cands[j]; rec_.c5.push(c.t, c.A || 0, c.B || 0, c.I || 0, c.Y || 0); rec_.cd.push(Float32Array.from(c.dyn)); rec_.cp.push(tk.ptr[j][0], tk.ptr[j][1]); }
        rec_.a.push(a); rec_.logp.push(logp); rec_.logb.push(logb ?? logp); rec_.v.push(v); rec_.rnd.push(mm.round); rec_.ph.push({ econ: 1, offer: 2, card: 3, diy: 4 }[phase] || 0);
      };
    }
    const fin = {};
    m._finishFinal = function (hidden, resultOf) {
      const k = hidden ? 'hc' : 'fa';
      if (this.bossPool && fin[k] == null && this.phase === (hidden ? 'HIDDEN_CORE' : 'FINAL_ASSAULT')) {
        const p = this.bossPool, gt = this.runner ? this.runner.time : null;
        const kill = this._finalEnding ? this._finalEnding === 'cleared' : p.hp <= 0;
        const by = [0, 1, 2, 3].map((i) => +((p.byPlayer.get(`ai_${i}`) || 0) / p.maxHp).toFixed(4));
        fin[k] = { kill, sec: gt == null ? null : +(gt / this.gd.combatTimeScale).toFixed(2), share: +Math.max(0, Math.min(1, 1 - p.hp / p.maxHp)).toFixed(4), by, lp: this.teamLp, pool: p.maxHp, pairs: this.bossPairs };
      }
      return Match.prototype._finishFinal.call(this, hidden, resultOf);
    };
    let err = null;
    try {
      m.start();
      if (!(await runMatch(m, () => summary != null, { maxSteps: 2e7 }))) err = 'match did not end';
    } catch (e) { err = String(e?.stack || e).slice(0, 600); }
    const preps = S.rounds.filter((x) => x.t !== 'card'), last = preps[preps.length - 1] || null;
    const rec = {
      seed, me, map: m.stageId, faBoss: m.bossId, hcBoss: m.hiddenBossId, bands: m.order.map((p) => [p.seat, p.bandId]), bans: [...(m.disabledBonds || [])],
      win: summary ? !!summary.victory : null, hid: !!m.hiddenReached, hcl: summary ? !!summary.hiddenCleared : null, round: m.round, dead: !ps.alive, hidSum: m.hiddenLayerSum ?? null,
      fa: fin.fa || null, hc: fin.hc || null, diy: S.diy,
      // [round, LP, level at the prep's start, funds at its start, funds left, fielded, cap, active layers, level at its end, buys, sells, refreshes]
      eco: preps.map((x) => [x.r, x.lp, x.lvl, x.funds ?? null, x.endFunds ?? null, x.fielded ?? null, x.cap ?? null, x.layers ?? null, x.lvlEnd ?? null, ...(x.cnt || [])]),
      board: last ? { r: last.r, board: last.board, bonds: last.bonds, layers: last.layers } : null,
      cards: S.rounds.filter((x) => x.t === 'card').map((x) => [x.r, x.a]),
      acts: preps.reduce((a, x) => a + x.acts, 0), fails: preps.reduce((a, x) => a + (x.fails || 0), 0),
      err, errors: [...(m.errors || []).map((e) => `${e.label}: ${e.message}`.slice(0, 300)), ...logErrs.slice(0, 5), ...S.errs],
      sec: +((Date.now() - t0) / 1000).toFixed(1),
    };
    if (cfg.sample) {
      const cat = (arrs, C) => { let n = 0; for (const a of arrs) n += a.length; const o = new C(n); let k = 0; for (const a of arrs) { o.set(a, k); k += a.length; } return o; };
      const parts = { tn: Int32Array.from(rec_.tn), ti: cat(rec_.ti, Int16Array), tf: cat(rec_.tf, Float32Array), kc: Int32Array.from(rec_.kc), c5: Int32Array.from(rec_.c5), cd: cat(rec_.cd, Float32Array),
        cp: Int32Array.from(rec_.cp), a: Int32Array.from(rec_.a), logp: Float32Array.from(rec_.logp), logb: Float32Array.from(rec_.logb), v: Float32Array.from(rec_.v), rnd: Int32Array.from(rec_.rnd), ph: Int32Array.from(rec_.ph) };
      const head = Object.entries(parts).map(([k, v]) => [k, v.constructor.name, v.length]);
      const f = path.join(cfg.out, 'traj', `${seed}.bin`), h = Buffer.from(JSON.stringify(head) + '\n');
      fs.writeFileSync(f, Buffer.concat([h, ...Object.values(parts).map((v) => Buffer.from(v.buffer, v.byteOffset, v.byteLength))]));
      rec.steps = parts.a.length; rec.guide = S.prior ? (strongIn(m) ? 'strong' : true) : false; rec.lead = S.guideLead || null;
    }
    try { m.dispose(); } catch { /* done */ }
    return rec;
  }
  parentPort.on('message', async ({ seed }) => {
    if (seed == null) process.exit(0);
    let rec; try { rec = await play(seed); } catch (e) { rec = { seed, err: String(e?.stack || e).slice(0, 600), errors: [] }; }
    parentPort.postMessage({ rec });
  });
  parentPort.postMessage({ ready: true });
} else {
  const args = process.argv.slice(2), opt = {};
  for (let i = args.length - 2; i >= 0; i--) if (args[i].startsWith('--')) { opt[args[i].slice(2)] = args[i + 1]; args.splice(i, 2); }
  const [OUT, NET, G, S0, J = '4'] = args;
  if (!OUT || !NET || !G || !S0) { console.error('usage: node coop_ttk.mjs <out> <net> <games> <seed0> [jobs=4] [--sample 1] [--guide 1] [--ports 8881,…]'); process.exit(2); }
  Object.assign(process.env, ENV);
  const out = path.resolve(OUT);
  fs.mkdirSync(path.join(out, 'traj'), { recursive: true });
  const file = path.join(out, 'games.jsonl'), done = new Set();
  if (fs.existsSync(file)) for (const l of fs.readFileSync(file, 'utf8').split('\n')) { try { const r = JSON.parse(l); if (!r.err) done.add(r.seed); } catch { /* partial */ } }
  const cfg = { net: path.resolve(NET), genPorts: (opt.ports || '8881').split(',').map(Number), genMode: 'b', genK: null, autosell: false, coreChoice: 'model', potential: 1,
    cultivate: { 6: 3, '*': 0 }, keepRehearsal: true, sample: opt.sample === '1', guide: opt.guide === '1', out };
  const seeds = Array.from({ length: +G }, (_, i) => +S0 + i).filter((s) => !done.has(s));
  fs.writeFileSync(path.join(out, 'meta.json'), JSON.stringify({ net: cfg.net, games: +G, seed0: +S0, sample: cfg.sample, mode: MODE, repo: ENV.SP_REPO, start: new Date().toISOString() }, null, 1));
  const fd = fs.openSync(file, 'a'), t0 = Date.now(), n = Math.min(+J, seeds.length);
  let next = 0, fin = 0, live = 0;
  await new Promise((resolve) => {
    if (!n) resolve();
    for (let j = 0; j < n; j++) {
      const w = new Worker(SELF, { workerData: { repo: ENV.SP_REPO, cfg, version: ENV.ECON_VERSION }, resourceLimits: { maxOldGenerationSizeMb: 2560 } });
      live++;
      const feed = () => w.postMessage({ seed: next < seeds.length ? seeds[next++] : null });
      w.on('message', (msg) => {
        if (msg.ready) { feed(); return; }
        const r = msg.rec; fs.writeSync(fd, JSON.stringify(r) + '\n'); fin++;
        const hc = r.hc;
        console.log(`[${fin}/${seeds.length}] ${r.seed} ${r.err ? 'ERR ' + r.err.slice(0, 200) : `r${r.round} FA ${r.win ? 'win' : 'lost'} HC ${hc ? `${hc.kill ? 'kill' : 'fail'} ${hc.sec}s own ${(hc.by[r.me] * 100).toFixed(1)}% of [${hc.by.map((x) => (x * 100).toFixed(0)).join(' ')}]` : '-'}`} ${r.sec}s ${(r.errors || []).slice(0, 1)} | ${((Date.now() - t0) / 1000 / fin * (seeds.length - fin) / 60).toFixed(1)} min left`);
        feed();
      });
      w.on('error', (e) => console.error(`worker ${j}:`, e?.stack || e));
      w.on('exit', () => { if (--live === 0) resolve(); });
    }
  });
  fs.closeSync(fd);
  console.log(`done ${fin} games in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
