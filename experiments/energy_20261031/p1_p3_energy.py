"""Local pre-flight, not evidence (PLAN.md P1, P2, P3). Needs train_base.py's base.pt, features.pt and role.npy.
usage: p1_p3_energy.py SCRATCH THREADS"""
import sys, json, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, importlib.util
from scipy.stats import rankdata
R = str(__import__('pathlib').Path(__file__).resolve().parents[2]); sys.path.insert(0, R)
spec = importlib.util.spec_from_file_location('X', R + '/tools/rssm_size_experiment.py'); X = importlib.util.module_from_spec(spec); sys.modules['X'] = X; spec.loader.exec_module(X)
S = sys.argv[1]; torch.set_num_threads(int(sys.argv[2])); O = S + '/energy'
d = np.load(S + '/rssmfast/data.npz'); ep, act, obs = d['ep'], d['act'], d['obs']; role = np.load(O + '/role.npy'); f = torch.load(O + '/features.pt'); N = len(ep)
m, _, _ = X.build('tiny', 128, torch.device('cpu'), seed=0); m.load_state_dict(torch.load(O + '/base.pt')); m.eval()
for p in m.parameters(): p.requires_grad_(False)
SZ, CL = m.rssm.stochastic_size, m.rssm.stochastic_classes
same = np.r_[ep[1:] == ep[:-1], False]; first = np.r_[True, ep[1:] != ep[:-1]]
fit, fam, unf = role == 0, role == 1, role == 2
# all detectors see the embedding through a PCA fitted on fit rows only
e_raw = f['emb'].numpy(); mu = e_raw[fit].mean(0); U, Sg, Vt = np.linalg.svd(e_raw[fit] - mu, full_matrices=False); PCS = min(64, Vt.shape[0])
scale = Sg[:PCS] / np.sqrt(fit.sum()); e = torch.tensor((e_raw - mu) @ Vt[:PCS].T / (scale + 1e-6), dtype=torch.float32)
hz = torch.cat([f['h'], f['z']], -1); hz_mu, hz_sd = hz[fit].mean(0), hz[fit].std(0) + 1e-6; hzs = (hz - hz_mu) / hz_sd
aone = F.one_hot(torch.as_tensor(act), 16).float()
def auroc(sc, a, b):
    r = rankdata(np.r_[sc[a], sc[b]]); na, nb = a.sum(), b.sum(); return (r[na:].sum() - nb * (nb + 1) / 2) / (na * nb)
def boot(sc, n=300, seed=0):
    """Episode bootstrap: familiar test against unfamiliar, frames in the first position of an episode excluded."""
    g = np.random.default_rng(seed); keep = ~first; A = np.where(fam & keep)[0]; B = np.where(unf & keep)[0]; ea, eb = np.unique(ep[A]), np.unique(ep[B])
    ia = {x: A[ep[A] == x] for x in ea}; ib = {x: B[ep[B] == x] for x in eb}; out = []
    for _ in range(n):
        pa = np.concatenate([ia[x] for x in g.choice(ea, len(ea))]); pb = np.concatenate([ib[x] for x in g.choice(eb, len(eb))]); r = rankdata(np.r_[sc[pa], sc[pb]]); na, nb = len(pa), len(pb)
        out.append((r[na:].sum() - nb * (nb + 1) / 2) / (na * nb))
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
def mlp(i, o=1, w=256, seed=0):
    torch.manual_seed(seed); return nn.Sequential(nn.Linear(i, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, o))
results = {}
kl = (torch.log_softmax(f['post'].reshape(N, SZ, CL), -1).exp() * (torch.log_softmax(f['post'].reshape(N, SZ, CL), -1) - torch.log_softmax(f['prior'].reshape(N, SZ, CL), -1))).sum((-1, -2)).numpy()
print('z-info: fit %.2f familiar %.2f unfamiliar %.2f nats; recon: fit %.4f familiar %.4f unfamiliar %.4f' % (kl[fit & ~first].mean(), kl[fam & ~first].mean(), kl[unf & ~first].mean(), f['err'][fit].mean(), f['err'][fam].mean(), f['err'][unf].mean()), flush=True)
def report(name, sc):
    b = boot(np.asarray(sc)); results.setdefault('P1', {})[name] = b; print(f'P1 {name:34s} AUROC {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]', flush=True); return b
report('existing: KL surprise', kl); report('existing: reconstruction error', f['err'].numpy())
ef = e[fit].numpy(); keep = np.random.default_rng(0).choice(len(ef), min(4000, len(ef)), replace=False); nn_ref = torch.tensor(ef[keep])
def knn(q, k=10):
    out = []
    for i in range(0, len(q), 2000): out.append(torch.cdist(q[i:i + 2000], nn_ref).topk(k, largest=False).values.mean(1))
    return torch.cat(out).numpy()
report('baseline: kNN on embedding', knn(e))
cov = np.cov(ef.T) + 1e-3 * np.eye(ef.shape[1]); icov = np.linalg.inv(cov); c0 = ef.mean(0); dv = e.numpy() - c0; report('baseline: Mahalanobis', (dv @ icov * dv).sum(1))
def rnd(seed):
    tg = mlp(PCS, 64, seed=seed + 50); pr = mlp(PCS, 64, seed=seed); o = torch.optim.Adam(pr.parameters(), 1e-3); ix = np.where(fit)[0]; g = np.random.default_rng(seed)
    for _ in range(3000):
        j = torch.from_numpy(g.choice(ix, 256)); l = F.mse_loss(pr(e[j]), tg(e[j]).detach()); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): return (pr(e) - tg(e)).square().mean(1).numpy()
report('baseline: random net distillation', np.mean([rankdata(rnd(s)) for s in range(3)], 0))
def uebm(seed, steps=3000, K=20, eta=.5, sig=.02):
    """Du & Mordatch style: short-run Langevin from a replay buffer, L2 energy penalty."""
    E = mlp(PCS, 1, seed=seed); o = torch.optim.Adam(E.parameters(), 2e-4, betas=(0., .999)); ix = np.where(fit)[0]; g = np.random.default_rng(seed); buf = torch.randn(4096, PCS); torch.manual_seed(seed)
    for _ in range(steps):
        j = torch.from_numpy(g.choice(ix, 128)); b = torch.from_numpy(g.choice(4096, 128)); x = buf[b].clone(); fresh = torch.rand(128) < .05; x[fresh] = torch.randn(int(fresh.sum()), PCS)
        for p in E.parameters(): p.requires_grad_(False)
        x.requires_grad_(True)
        for _k in range(K):
            gr = torch.autograd.grad(E(x).sum(), x)[0]; x = (x - eta * gr.clamp(-1, 1) + sig * torch.randn_like(x)).clamp(-6, 6).detach().requires_grad_(True)
        for p in E.parameters(): p.requires_grad_(True)
        x = x.detach(); buf[b] = x; ep_, en = E(e[j]), E(x); l = (ep_ - en).mean() + .1 * (ep_.pow(2) + en.pow(2)).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(E.parameters(), 1.); o.step()
    with torch.no_grad(): return E(e).squeeze(-1).numpy()
report('energy: unconditional EBM, Langevin', np.mean([rankdata(uebm(s)) for s in range(3)], 0))
# conditional energy: E(e_next | h, z, a). Rows t with a next frame in the same episode.
HZ = hzs.shape[1]; idx_fit = np.where(fit & same)[0]; n_row = np.where(fit)[0]
def cE_score(E, t, a, nxt): return E(torch.cat([hzs[t], a, nxt], -1)).squeeze(-1)
def cebm(seed, act_neg, shuffled=False, steps=4000, B=128, Kr=32, Ka=8):
    E = mlp(HZ + 16 + PCS, 1, w=512, seed=seed); o = torch.optim.Adam(E.parameters(), 3e-4); g = np.random.default_rng(seed); labels = aone[torch.from_numpy(g.permutation(N))] if shuffled else aone
    by_ep = {x: np.where((ep == x) & fit)[0] for x in np.unique(ep[fit])}
    for s in range(steps):
        t = torch.from_numpy(g.choice(idx_fit, B)); a = labels[t]; pos = cE_score(E, t, a, e[t + 1]).unsqueeze(1); negs = []
        for k in range(Kr):
            pick = np.array([g.choice(by_ep[ep[int(i)]]) if k % 2 == 0 else g.choice(n_row) for i in t]); negs.append(cE_score(E, t, a, e[torch.from_numpy(pick)]))
        neg = torch.stack(negs, 1)
        if act_neg:
            other = torch.from_numpy((np.asarray(act[t]) + g.integers(1, 16, size=(B, Ka)).T).T % 16); negs_a = [cE_score(E, t, F.one_hot(other[:, q], 16).float(), e[t + 1]) for q in range(Ka)]; neg = torch.cat([neg, torch.stack(negs_a, 1)], 1)
        logits = torch.cat([-pos, -neg], 1); l = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long)) + 1e-3 * (pos.pow(2).mean() + neg.pow(2).mean()); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(E.parameters(), 1.); o.step()
    return E
ch = np.r_[False, act[1:] != act[:-1]] & same
def action_acc(E, mask):
    t = torch.from_numpy(np.where(mask)[0]); out = []
    with torch.no_grad():
        for i in range(0, len(t), 512):
            b = t[i:i + 512]; sc = torch.stack([cE_score(E, b, F.one_hot(torch.full((len(b),), q), 16).float(), e[b + 1]) for q in range(16)], 1); out.append(sc.argmin(1))
    return float((torch.cat(out).numpy() == act[t.numpy()]).mean())
def retrieval(E, mask, K=64, seed=9):
    g = np.random.default_rng(seed); rows = np.where(mask)[0]; eb = 0; cp = 0; n = 0
    with torch.no_grad():
        for t in rows[g.permutation(len(rows))[:1500]]:
            pool = np.where((ep == ep[t]) & (np.abs(np.arange(N) - (t + 1)) > 2))[0]
            if len(pool) < K: continue
            c = np.r_[t + 1, g.choice(pool, K, replace=False)]; T = torch.full((len(c),), int(t)); cand = e[torch.from_numpy(c)]; sc = cE_score(E, T, aone[T], cand); eb += int(sc.argmin() == 0); cp += int(torch.cdist(e[int(t)][None], cand)[0].argmin() == 0); n += 1
    return eb / max(n, 1), cp / max(n, 1), n
P2 = {}
famr, unfr = ch & fam, ch & unf
for nm, kw in (('replay negatives', dict(act_neg=False)), ('replay + other-action negatives', dict(act_neg=True)), ('shuffled-action control', dict(act_neg=True, shuffled=True))):
    runs = [cebm(s, **kw) for s in range(3)]; P2[nm] = dict(acc_fam=[action_acc(E, famr) for E in runs], acc_unf=[action_acc(E, unfr) for E in runs], retr=[retrieval(E, same & fam) for E in runs], retr_unf=[retrieval(E, same & unf) for E in runs]); q = P2[nm]
    print(f"P2 {nm:34s} true-action acc familiar {np.mean(q['acc_fam']):.3f} unfamiliar {np.mean(q['acc_unf']):.3f}; next-frame retrieval familiar {np.mean([x[0] for x in q['retr']]):.3f} (copy-last {q['retr'][0][1]:.3f}) unfamiliar {np.mean([x[0] for x in q['retr_unf']]):.3f} (copy-last {q['retr_unf'][0][1]:.3f})", flush=True)
    if nm != 'shuffled-action control': results.setdefault('_runs', {})[nm] = runs
    if nm == 'replay + other-action negatives':
        with torch.no_grad(): sc = np.mean([rankdata(cE_score(E, torch.arange(N - 1), aone[:N - 1], e[1:]).numpy()) for E in runs], 0)
        report('energy: conditional, real next pair', np.r_[sc, sc[-1]])
runs = results.pop('_runs'); results['P2'] = P2
def inverse(mask_eval, seed=0, steps=4000):
    c = mlp(2 * PCS, 16, w=512, seed=seed); o = torch.optim.Adam(c.parameters(), 3e-4); ix = np.where(fit & same)[0]; g = np.random.default_rng(seed); w = torch.tensor(np.bincount(act[ix], minlength=16) ** -.5, dtype=torch.float32)
    for _ in range(steps):
        j = torch.from_numpy(g.choice(ix, 256)); l = F.cross_entropy(c(torch.cat([e[j], e[j + 1]], -1)), torch.as_tensor(act[j]), weight=w); o.zero_grad(); l.backward(); o.step()
    t = np.where(mask_eval)[0]
    with torch.no_grad(): return float((c(torch.cat([e[t], e[t + 1]], -1)).argmax(1).numpy() == act[t]).mean())
def prior_rank(mask, smax=3000):
    t = np.where(mask)[0][:smax]; ok = 0; q_next = torch.log_softmax(f['post'][t + 1].reshape(len(t), SZ, CL), -1).exp()
    with torch.no_grad():
        scores = []
        for a in range(16):
            A = F.one_hot(torch.full((len(t),), a), 48).float(); st = {'h': f['h'][t], 'z': f['z'][t]}; hn = m.rssm.imagine_step(st, A)['h']; lp = torch.log_softmax(m.rssm.prior_net(hn).reshape(len(t), SZ, CL), -1); scores.append((q_next * lp).sum((-1, -2)))
    return float((torch.stack(scores, 1).argmax(1).numpy() == act[t]).mean())
c = {'chance': 1 / 16, 'majority_changed_fam': float(np.bincount(act[famr], minlength=16).max() / famr.sum()), 'inverse_fam': np.mean([inverse(famr, s) for s in range(2)]), 'inverse_unf': np.mean([inverse(unfr, s) for s in range(2)]), 'prior_fam': prior_rank(famr), 'prior_unf': prior_rank(unfr), 'rows_fam': int(famr.sum()), 'rows_unf': int(unfr.sum())}
results['P2_refs'] = {k: float(v) for k, v in c.items()}; print('P2 references', results['P2_refs'], flush=True)
json.dump(results, open(O + '/p1_p2.json', 'w'), indent=1)
# P3: noise-contrastive prior correction
def lgts(k, t): return f[k][t].reshape(len(t), SZ, CL)
def sample(l, n=None):
    p = torch.log_softmax(l, -1).exp().reshape(-1, CL); s = torch.multinomial(p, 1 if n is None else n, True); return s
def onehot_sample(l):
    B = l.shape[0]; return F.one_hot(torch.distributions.Categorical(logits=l).sample(), CL).float().reshape(B, -1)
def train_ncp(seed, shuffle_h=False, steps=3000, B=512):
    D = mlp(f['h'].shape[1] + SZ * CL, 1, w=512, seed=seed); o = torch.optim.Adam(D.parameters(), 3e-4); g = np.random.default_rng(seed); ix = np.where(fit & ~first)[0]
    for _ in range(steps):
        t = torch.from_numpy(g.choice(ix, B)); h = f['h'][t]; hneg = h
        if shuffle_h: h = f['h'][torch.from_numpy(g.choice(ix, B))]; hneg = f['h'][torch.from_numpy(g.choice(ix, B))]
        l = F.binary_cross_entropy_with_logits(D(torch.cat([h, onehot_sample(lgts('post', t))], -1)).squeeze(-1), torch.ones(B)) + F.binary_cross_entropy_with_logits(D(torch.cat([hneg, onehot_sample(lgts('prior', t))], -1)).squeeze(-1), torch.zeros(B)); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(D.parameters(), 1.); o.step()
    return D
def gain(D, mask, K=32, n=3000):
    t = torch.from_numpy(np.where(mask & ~first)[0][:n]); h = f['h'][t]
    with torch.no_grad():
        dq = torch.stack([D(torch.cat([h, onehot_sample(lgts('post', t))], -1)).squeeze(-1) for _ in range(8)]).mean(0)
        dp = torch.stack([D(torch.cat([h, onehot_sample(lgts('prior', t))], -1)).squeeze(-1) for _ in range(K)])
    return float((dq - (torch.logsumexp(dp, 0) - np.log(K))).mean())
def finetune(seed=0, steps=3000, B=512):
    pn = copy.deepcopy(m.rssm.prior_net)
    for p in pn.parameters(): p.requires_grad_(True)
    o = torch.optim.Adam(pn.parameters(), 3e-4); g = np.random.default_rng(seed); ix = np.where(fit & ~first)[0]; torch.manual_seed(seed)
    for _ in range(steps):
        t = torch.from_numpy(g.choice(ix, B)); q = torch.log_softmax(lgts('post', t), -1); l_ = torch.log_softmax(pn(f['h'][t]).reshape(B, SZ, CL), -1); loss = (q.exp() * (q - l_)).sum((-1, -2)).mean(); o.zero_grad(); loss.backward(); o.step()
    for p in pn.parameters(): p.requires_grad_(False)
    return pn
def zinfo(pn, mask):
    t = torch.from_numpy(np.where(mask & ~first)[0])
    with torch.no_grad(): q = torch.log_softmax(lgts('post', t), -1); l_ = torch.log_softmax(pn(f['h'][t]).reshape(len(t), SZ, CL), -1); return float((q.exp() * (q - l_)).sum((-1, -2)).mean())
ncp = [train_ncp(s) for s in range(3)]; sh = train_ncp(0, shuffle_h=True); ft = finetune()
P3 = {}
for lab, mask in (('fit', fit), ('familiar', fam), ('unfamiliar', unf)):
    P3[lab] = dict(zinfo=zinfo(m.rssm.prior_net, mask), gain=[gain(D, mask) for D in ncp], gain_shuffled=gain(sh, mask), zinfo_finetuned=zinfo(ft, mask))
    print('P3', lab, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in P3[lab].items()}, flush=True)
def rollouts(win, arm, D=None, H=12, Kp=16, Nroll=8, ctx=16, pn=None):
    """Imagine from context with the real actions. arm plain = a prior sample; sir = K prior samples resampled by exp(D)."""
    B = len(win); ix = win[:, None] + np.arange(ctx + H)[None]; o = torch.from_numpy(obs[ix].astype(np.float32).reshape(B, ctx + H, -1) / 255); a = F.one_hot(torch.as_tensor(act[ix]), 48).float(); pn = pn or m.rssm.prior_net
    with torch.no_grad():
        s, _ = m.observe_sequence(o[:, :ctx], a[:, :ctx]); s0 = {'h': s['h'][:, -1], 'z': s['z'][:, -1]}; true = o[:, ctx:]; preds = []
        for r in range(Nroll):
            st = {k: v.clone() for k, v in s0.items()}; p = []
            for k in range(H):
                h = m.rssm.imagine_step(st, a[:, ctx - 1 + k])['h']; l = pn(h).reshape(B, SZ, CL)
                if arm == 'sir':
                    Z = torch.stack([onehot_sample(l) for _ in range(Kp)], 1); w = D(torch.cat([h[:, None].expand(-1, Kp, -1), Z], -1)).squeeze(-1); ch_ = torch.distributions.Categorical(logits=w).sample(); z = Z[torch.arange(B), ch_]
                else: z = onehot_sample(l)
                st = {'h': h, 'z': z}; p.append(m.decoder(torch.cat([h, z], -1)).reshape(B, -1).clamp(0, 1))
            preds.append(torch.stack(p, 1))
        P = torch.stack(preds, 0); msek = (P - true[None]).square().mean(-1); disp = []
        for i in range(Nroll):
            for j in range(i + 1, Nroll): disp.append((P[i] - P[j]).square().mean(-1))
        disp = torch.stack(disp).mean(0)
    return msek.mean(0), msek.min(0).values, disp
def windows(mask, n=48, seed=5, T=28):
    g = np.random.default_rng(seed); c = np.array([i for i in np.where(mask)[0] if i + T < N and ep[i] == ep[i + T - 1]]); return c[g.choice(len(c), min(n, len(c)), replace=False)]
P3['rollout'] = {}
for lab, mask in (('familiar', fam), ('unfamiliar', unf)):
    w = windows(mask); out = {}
    for arm, kw in (('plain', dict(arm='plain')), ('sir16', dict(arm='sir', D=ncp[0])), ('finetuned prior', dict(arm='plain', pn=ft))):
        ms = []; bs = []; ds = []
        for i in range(0, len(w), 8):
            a_, b_, c_ = rollouts(w[i:i + 8], **kw); ms.append(a_); bs.append(b_); ds.append(c_)
        M, Be, Di = torch.cat(ms), torch.cat(bs), torch.cat(ds); out[arm] = {f'h{k}': dict(mse=float(M[:, k - 1].mean()), best=float(Be[:, k - 1].mean()), dispersion=float(Di[:, k - 1].mean() / M[:, k - 1].mean())) for k in (1, 4, 12)}; out[arm]['per_window_mse12'] = M[:, 11].tolist()
        print('P3 rollout', lab, arm, {k: {q: round(x, 4) for q, x in v.items()} for k, v in out[arm].items() if k != 'per_window_mse12'}, flush=True)
    P3['rollout'][lab] = out
results['P3'] = P3
json.dump(results, open(O + '/p1_p3.json', 'w'), indent=1); print('done', flush=True)
