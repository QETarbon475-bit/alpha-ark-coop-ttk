"""PPO for the economy net on coop_ttk.mjs matches (联合模拟 终极模拟, our 复奏 seat + three server bots), reward = the Hidden Core's
kill time and our seat's share of its damage.

  python ppo_ttk.py check  <net .pt> <run dir…>             PyTorch vs the logp / value the JS net recorded
  python ppo_ttk.py update <net .pt> <out .pt> <run dir…>   one policy update on every match of the run dirs
  python ppo_ttk.py export <net .pt> <out net>              the deployable <out net> + <out net>.json (attn/export.py's format)

Few matches (tens per iteration, upstream uses thousands), so:
  · every update uses all matches so far. pi0 = the net at the update's start; a step's weight is min(pi0 / behaviour, WMAX): it
    corrects for older nets and for the matches steered by guide.json;
  · the critic is the base net's own value (recorded by JS), standardised within each round and refitted to this reward by
    ridge regression (two weights), each match with the fit of the other folds. The value head is not trained: a small loss holds it at the base net's value, so
    whatever reads the exported net's value (the core choice) keeps working;
  · the reward is taken relative to the mean of its hidden boss (the boss is drawn at random and decides much of the kill time);
  · KL to the base net on top of the clip, and the update stops when the policy has moved KL_STOP from pi0.
"""
import json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'training/econ/full/attn'))
from model import AttnNet  # noqa: E402

E = lambda k, d: type(d)(os.environ.get(k, d))
LR, EPOCHS, MB, CLIP, LAM = E('TTK_LR', 3e-5), E('TTK_EPOCHS', 3), E('TTK_MB', 512), 0.2, E('TTK_LAM', 0.95)
ENT, KLB, VK, WMAX, KL_STOP = E('TTK_ENT', 0.001), E('TTK_KLB', 0.01), E('TTK_VK', 0.5), E('TTK_WMAX', 2.0), E('TTK_KL_STOP', 0.02)
RIDGE = E('TTK_RIDGE', 20.0)
BASE = os.environ.get('TTK_BASE') or os.path.join(ROOT, 'models/econ-v0.3.1.pt')
T_REF = 150.0   # s: the overtime drain starts here
torch.set_num_threads(E('TTK_THREADS', 4))


def reward(g):
    """a match's reward. No hidden core: how far it got (0–6). With it: 8, + the damage dealt to it (0–4, 4 = killed), + time
    (killed only): 15 · log10(150 s / t) (43 s +8.1, 60 s +6.0, 100 s +2.6, 150 s 0), + 10 × our share of the players' damage"""
    hc = g.get('hc')
    if not hc: return 5.0 * min(g['round'], 14) / 14 + (1.0 if g.get('win') else 0.0)
    r = 8.0 + 4.0 * hc['share'] + 10.0 * own(g)
    if hc['kill']: r += 15.0 * min(1.0, max(-0.3, math.log10(T_REF / max(hc['sec'], 1.0))))
    return r


def own(g):
    by = g['hc']['by']; return by[g['me']] / max(sum(by), 1e-9)


def load_net(p):
    s = torch.load(p, map_location='cpu', weights_only=True); s = s.get('net', s.get('model', s))
    m = AttnNet(dyn=s['ldyn.weight'].shape[1]); m.load_state_dict(s); return m


class Data:
    """every step of the run dirs' matches, flat"""
    def __init__(self, dirs):
        P, self.games = {}, []
        n = 0
        for d in dirs:
            for line in open(os.path.join(d, 'games.jsonl'), encoding='utf-8'):
                g = json.loads(line); f = os.path.join(d, 'traj', f"{g['seed']}.bin")
                if g.get('err') or not os.path.exists(f): continue
                b = open(f, 'rb').read(); i = b.index(b'\n'); o = i + 1; z = {}
                for k, ty, cnt in json.loads(b[:i]):
                    dt = {'Int32Array': np.int32, 'Int16Array': np.int16, 'Float32Array': np.float32}[ty]
                    z[k] = np.frombuffer(b, dt, cnt, o); o += cnt * dt().itemsize
                assert o == len(b), f
                z.setdefault('logb', z['logp'])
                for k in ('tf', 'cd'): z[k] = z[k].astype(np.float16)   # the JS net rounds its inputs to f16 too
                for k, v in z.items(): P.setdefault(k, []).append(v)
                g['start'], g['n'] = n, len(z['a']); g['dir'] = d; n += g['n']; self.games.append(g)
        for k, v in P.items(): setattr(self, k, np.concatenate(v))
        self.N = n
        self.ti, self.tf = self.ti.reshape(-1, 12), self.tf.reshape(-1, 32)
        self.c5, self.cd, self.cp = self.c5.reshape(-1, 5), self.cd.reshape(len(self.c5) // 5, -1), self.cp.reshape(-1, 2)
        self.toff = np.concatenate([[0], np.cumsum(self.tn, dtype=np.int64)]); self.koff = np.concatenate([[0], np.cumsum(self.kc, dtype=np.int64)])

    def batch(self, ix):
        tn, kc = self.tn[ix], self.kc[ix]; T, K, B = tn.max(), kc.max(), len(ix)
        tm = np.arange(T)[None] < tn[:, None]; km = np.arange(K)[None] < kc[:, None]
        tix = np.where(tm, self.toff[ix][:, None] + np.arange(T)[None], 0); kix = np.where(km, self.koff[ix][:, None] + np.arange(K)[None], 0)
        t = torch.from_numpy
        c5 = t(self.c5[kix].astype(np.int64))
        return dict(ti=t(self.ti[tix].astype(np.int64) * tm[..., None]), tf=t(self.tf[tix].astype(np.float32)), tmask=t(tm), ct=c5[..., 0], cA=c5[..., 1], cB=c5[..., 2],
                    cI=c5[..., 3], cY=c5[..., 4], cd=t(self.cd[kix].astype(np.float32)), cp=t(np.where(km[..., None], self.cp[kix], -1).astype(np.int64)), cmask=t(km))

    def order(self, mb, rng=None):
        """minibatches; rng: random steps, of similar candidate counts within a chunk of 8 batches (less padding)"""
        if rng is None: o = np.argsort(self.kc, kind='stable'); return [o[i:i + mb] for i in range(0, self.N, mb)]
        p = rng.permutation(self.N); out = []
        for i in range(0, self.N, mb * 8):
            c = p[i:i + mb * 8]; c = c[np.argsort(self.kc[c] + rng.random(len(c)), kind='stable')]; out += [c[j:j + mb] for j in range(0, len(c), mb)]
        return [out[i] for i in rng.permutation(len(out))]


def policy(net, D, mb=1024):
    """→ log-softmax over every candidate (flat), value"""
    la, v = np.zeros(len(D.c5), np.float32), np.zeros(D.N, np.float32)
    net.eval()
    with torch.no_grad():
        for ix in D.order(mb):
            b = D.batch(ix); lg, vv = net(b); l = torch.log_softmax(lg, 1); km = b['cmask'].numpy()
            kix = D.koff[ix][:, None] + np.arange(km.shape[1])[None]
            la[kix[km]] = l.numpy()[km]; v[ix] = vv.numpy()
    return la, v


def targets(D):
    """per step: the advantage (GAE, γ 1) of the match reward minus its hidden boss's mean, by the refitted critic; + a report"""
    R = np.array([reward(g) for g in D.games]); boss = np.array([g['hcBoss'] for g in D.games])
    # shrunk boss means (a boss seen twice should not explain its own two matches away)
    adj = R.copy(); mu = R.mean()
    for b in np.unique(boss): k = boss == b; adj[k] -= mu + (R[k] - mu).sum() / (k.sum() + 4)
    sd = adj.std() + 1e-6; y = adj / sd
    G = len(D.games); gid = np.repeat(np.arange(G), [g['n'] for g in D.games]); fold = np.random.default_rng(0).permutation(G) % 5
    # the critic: the base value standardised within its round, one slope and its trend over the rounds, strong ridge. (On the first
    # 40 matches, 5 folds: explained variance +0.09; an own intercept and slope for every round overfits, −0.2.)
    v = D.v; V = np.zeros(D.N); rnd = np.clip(D.rnd, 1, 16); x = np.zeros(D.N)
    for q in np.unique(rnd): k = rnd == q; x[k] = (v[k] - v[k].mean()) / (v[k].std() + 1e-6)
    F = np.stack([x, x * rnd / 15], 1); w = 1.0 / np.maximum(1, np.array([g['n'] for g in D.games]))[gid]   # every match weighs the same
    for f in range(5):
        tr, te = fold[gid] != f, fold[gid] == f
        A = F[tr]; c = np.linalg.solve(A.T @ (A * w[tr][:, None]) + RIDGE * np.eye(2), A.T @ (w[tr] * y[gid[tr]])); V[te] = F[te] @ c
    adv = np.zeros(D.N, np.float32)
    for i, g in enumerate(D.games):
        s, n, last = g['start'], g['n'], 0.0
        for t in range(n - 1, -1, -1):
            d = (V[s + t + 1] if t + 1 < n else y[i]) - V[s + t]; last = d + LAM * last; adv[s + t] = last
    late = D.rnd >= 12   # explained variance out of fold, every match weighing the same (0 = no better than a constant)
    ev = lambda k: 1 - (w * (y[gid] - V) ** 2)[k].sum() / max((w * y[gid] ** 2)[k].sum(), 1e-9) if k.any() else float('nan')
    rep = dict(matches=G, steps=D.N, R=round(float(R.mean()), 3), R_sd=round(float(R.std()), 3), sd_adj=round(float(sd), 3), ev=round(float(ev(np.ones(D.N, bool))), 3), ev_late=round(float(ev(late)), 3))
    return adv, rep


def summary(gs):
    hc = [g for g in gs if g.get('hc')]; k = [g for g in hc if g['hc']['kill']]; t = [g['hc']['sec'] for g in k]
    f = lambda a, fn: round(float(fn(a)), 3) if len(a) else None
    return dict(n=len(gs), reach=len(hc), kill=len(k), sec_mean=f(t, np.mean), sec_med=f(t, np.median), own=f([own(g) for g in hc], np.mean), R=f([reward(g) for g in gs], np.mean))


def update(src, dst, dirs):
    t0 = time.time(); D = Data(dirs); adv, rep = targets(D)
    net, base = load_net(src), load_net(BASE)
    la0, _ = policy(net, D); same = os.path.abspath(src) == os.path.abspath(BASE)
    laB, vB = (la0, D.v) if same else policy(base, D)
    ai = D.koff[:-1] + D.a; lp0 = la0[ai]; w = np.minimum(np.exp(lp0 - D.logb), WMAX).astype(np.float32)
    m, s = np.average(adv, weights=w), None; s = math.sqrt(np.average((adv - m) ** 2, weights=w)) + 1e-8; A = np.clip((adv - m) / s, -5, 5).astype(np.float32)
    rep.update(w_mean=round(float(w.mean()), 3), ess=round(float(w.sum() ** 2 / (w ** 2).sum() / D.N), 3), prep_s=round(time.time() - t0, 1)); print(json.dumps(rep), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=LR, eps=1e-5); rng = np.random.default_rng(int(os.environ.get('TTK_SEED', 1))); t = torch.from_numpy; stop = False
    net.train()
    for ep in range(EPOCHS):
        L = []; te = time.time()
        for ix in D.order(MB, rng):
            b = D.batch(ix); lg, v = net(b); la = torch.log_softmax(lg, 1); cm = b['cmask']; p = la.exp()
            kix = np.where(cm.numpy(), D.koff[ix][:, None] + np.arange(cm.shape[1])[None], 0)
            l0, lB = t(la0[kix]).masked_fill(~cm, 0), t(laB[kix]).masked_fill(~cm, 0); lm = la.masked_fill(~cm, 0)
            lp = la.gather(1, t(D.a[ix].astype(np.int64))[:, None])[:, 0]; r = torch.exp(lp - t(lp0[ix])); a, ww = t(A[ix]), t(w[ix])
            pl = -(ww * torch.min(r * a, r.clamp(1 - CLIP, 1 + CLIP) * a)).mean()
            klB = (p * (lm - lB)).sum(1).mean(); kl0 = (p.detach() * (lm.detach() - l0)).sum(1).mean(); ent = -(p * lm).sum(1).mean(); vl = ((v - t(vB[ix])) ** 2).mean()
            loss = pl + KLB * klB + VK * vl - ENT * ent
            opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            L.append([pl.item(), klB.item(), kl0.item(), ent.item(), vl.item(), float(gn), ((r - 1).abs() > CLIP).float().mean().item()])
            if np.mean([x[2] for x in L[-8:]]) > KL_STOP: stop = True; break
        q = np.mean(L, 0); print(json.dumps(dict(epoch=ep, steps=len(L), pl=round(q[0], 5), kl_base=round(q[1], 5), kl_pi0=round(L[-1][2], 5), ent=round(q[3], 4), v_drift=round(q[4], 6), gn=round(q[5], 3), clip=round(q[6], 3), stop=stop, s=round(time.time() - te, 1))), flush=True)
        if stop: break
    torch.save({'net': net.state_dict(), 'dirs': dirs, 'from': src}, dst + '.tmp'); os.replace(dst + '.tmp', dst)


def export(src, dst):
    m = load_net(src); T, buf = [], []
    for k, v in m.state_dict().items(): T.append([k, list(v.shape)]); buf.append(v.float().numpy().ravel())
    np.concatenate(buf).astype('<f4').tofile(dst)
    json.dump(dict(kind='attn', d=m.d, heads=m.xattn.num_heads, layers=len(m.enc.layers), ffn=m.enc.layers[0].linear1.out_features, dyn=m.dyn, off=m.off.tolist(),
                   chess_off=m.sec_off['chess'], item_off=m.sec_off['item'], tensors=T), open(dst + '.json', 'w'))


if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'export': export(*a)
    elif cmd == 'update': update(a[0], a[1], a[2:])
    elif cmd == 'check':
        D = Data(a[1:]); t0 = time.time(); la, v = policy(load_net(a[0]), D); lp = la[D.koff[:-1] + D.a]
        print(f'{len(D.games)} matches, {D.N} steps, {time.time() - t0:.1f} s: |Δlogp| max {np.abs(lp - D.logp).max():.2e} mean {np.abs(lp - D.logp).mean():.2e}, |Δv| max {np.abs(v - D.v).max():.2e}; v sd {D.v.std():.3f}')
        print(json.dumps(summary(D.games)))
