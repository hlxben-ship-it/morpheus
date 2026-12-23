"""Offline on captured calls: python nb.py kernels|order [files]"""
import sys, os, time, glob
sys.path.insert(0, "/mnt/c/dev/morpheus/engine/wsl"); import amdspoof  # noqa
sys.path.insert(0, "/root/wangp"); os.chdir("/root/wangp"); sys.path.insert(0, "/mnt/c/dev/morpheus/bench/h3night4")
import torch, shared.sol_attn as sol
prep = sol.prepare_kv
import sol_kernel, kern
from shared.sol_attn.interface import _sink_block_range
mode = sys.argv[1]; files = sys.argv[2:] or sorted(glob.glob("/root/solbench/n4/*.pt"))
def bench(f, reps=3):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): o = f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps * 1e3, o
def share(q, p, tau, sb):
    B, T, H, D = q.shape; NT = (T + 63) // 64; kc, _, m, va = p[:4]; sl = D ** -0.5 * 1.4426950408889634; pad = NT * 64 - T
    qc = torch.nn.functional.pad(q[0].float(), (0, 0, 0, 0, 0, pad)).view(NT, 64, H, D).sum(1) / 64
    s = torch.einsum("qhd,khd->hqk", qc, kc.view(NT, H, D).float()) * sl
    thr = (qc * m.view(1, H, D).float()).sum(-1) * sl + tau * torch.sqrt((qc * qc * va.view(1, H, D).float()).sum(-1) * sl * sl + 1e-6)
    r = s > thr.t()[:, :, None]; i = torch.arange(NT, device=q.device); r |= ((i[:, None] - i[None]).abs() <= 1)[None]; r[:, :, sb[0]:sb[1]] = True
    n = NT // 2 * 2; u = (r[:, 0:n:2] | r[:, 1:n:2]).float().mean().item()
    return r.float().mean().item(), u
def hilbert(cols, bits):
    # Skilling's transform: axes (list of long tensors) -> Hilbert index
    X = [c.clone() for c in cols]; n = len(X); M = 1 << (bits - 1); Q = M
    while Q > 1:
        P = Q - 1
        for i in range(n):
            hit = (X[i] & Q) > 0; t = (X[0] ^ X[i]) & P
            X0 = torch.where(hit, X[0] ^ P, X[0] ^ t); Xi = torch.where(hit, X[i], X[i] ^ t)
            if i == 0: X[0] = torch.where(hit, X[0] ^ P, X[0])
            else: X[0], X[i] = X0, Xi
        Q >>= 1
    for i in range(1, n): X[i] = X[i] ^ X[i - 1]
    t = torch.zeros_like(X[0]); Q = M
    while Q > 1: t = torch.where((X[n - 1] & Q) > 0, t ^ (Q - 1), t); Q >>= 1
    X = [x ^ t for x in X]; k = torch.zeros_like(X[0])
    for b in range(bits - 1, -1, -1):
        for x in X: k = (k << 1) | ((x >> b) & 1)
    return k
def orders(L):
    T = L["T"]; pos = L["pos"]; cond = L["sink"]; vs = cond  # target video starts where the sinks end
    p = pos[vs:]; _, t = torch.unique(p[:, 0], return_inverse=True); _, h = torch.unique(p[:, 1], return_inverse=True); _, w = torch.unique(p[:, 2], return_inverse=True)
    n = len(t); base = torch.arange(n)
    def tile(a, b, c):
        nt, nh, nw = [int(x.max()) + 1 for x in (t, h, w)]
        key = (t // a) * 10**10 + (h // b) * 10**8 + (w // c) * 10**6 + (t % a) * 10**4 + (h % b) * 100 + (w % c); return torch.argsort(key)
    def morton(sh=(0, 0, 0)):
        k = torch.zeros(n, dtype=torch.long)
        for b in range(7):
            k |= ((w >> b) & 1) << (3 * b) | ((h >> b) & 1) << (3 * b + 1) | ((t >> b) & 1) << (3 * b + 2)
        return torch.argsort(k)
    o = {"raster": base, "1x8x8": tile(1, 8, 8), "4x4x4": tile(4, 4, 4), "2x4x8": tile(2, 4, 8), "2x8x4": tile(2, 8, 4), "8x2x4": tile(8, 2, 4), "morton": morton(), "hilbert": torch.argsort(hilbert([t, h, w], 6))}
    return {k: torch.cat((torch.arange(vs), vs + x)) for k, x in o.items()}
for f in files:
    d = torch.load(f, weights_only=False); q, k, v = (d[x].cuda() for x in "qkv"); kw = d["kw"]; T = q.shape[1]; L = d["layout"]
    sb = _sink_block_range(T, kw.get("sink_start"), kw.get("sink_tokens", 0)); print("==", os.path.basename(f), "T", T, "tau %.3f" % kw["tau"], "sink blocks", sb, flush=True)
    p = prep(k, v)
    if mode == "kernels":
        ms, ref = bench(lambda: sol_kernel.attention(q, v, p, tau=kw["tau"], sink_blocks=sb)); s, u = share(q, p, kw["tau"], sb); print(f"production {ms:7.1f} ms  exact {s:.3f}  union of 2 {u:.3f}", flush=True)
        for nh, w in ((1, 4), (2, 8), (2, 4), (4, 16), (4, 8)):
            try: ms, o = bench(lambda: kern.attention(q, v, p, tau=kw["tau"], sink_blocks=sb, NH=nh, warps=w))
            except Exception as e: print(nh, w, "failed", str(e)[:200], flush=True); continue
            print(f"NH {nh} warps {w:2d} {ms:7.1f} ms  identical {torch.equal(o, ref)}  rel {((o.float() - ref.float()).norm() / ref.float().norm()).item():.2e}", flush=True)
    elif mode == "sinks":  # which conditioning rows must be exact? video error only (vs all exact)
        full = sol_kernel.attention(q, v, p, tau=-1e4, sink_blocks=sb).float(); g = slice(L["sink"], None); c = slice(0, L["sink"])
        a0 = L["dense"][-1]; ta = ((0, (L["text"] + 63) // 64), (a0[0] // 64, (a0[1] + 63) // 64)); print("dense spans", L["dense"], "text/audio blocks", ta)
        for name, s1, s2 in (("all cond exact", sb, (0, 0)), ("text+audio", *ta), ("none", (0, 0), (0, 0))):
            ms, o = bench(lambda: kern.attention(q, v, p, tau=kw["tau"], sink_blocks=s1, sink2=s2, NH=1, warps=4), 2); e = o.float() - full
            print(f"{name:15s} {ms:7.1f} ms  err video {(e[:, g].norm() / full[:, g].norm()).item():.4f}  cond {(e[:, c].norm() / full[:, c].norm()).item():.4f}", flush=True)
        del full
    else:
        full = sol_kernel.attention(q, v, p, tau=-1e4, sink_blocks=sb).float(); g = slice(L["sink"], None)
        for name, perm in orders(L).items():
            pc = perm.cuda(); Q, K, V = q[:, pc], k[:, pc], v[:, pc]; P = prep(K, V); F = full[:, pc]
            for dt in ((0.0,) if name == "raster" else (0.0, 0.3, 0.6, 1.0)):
                tau = kw["tau"] + dt; ms, o = bench(lambda: sol_kernel.attention(Q, V, P, tau=tau, sink_blocks=sb), 2); e = o.float() - F
                print(f"{name:7s} tau +{dt:.1f} {ms:7.1f} ms  exact {share(Q, P, tau, sb)[0]:.3f}  err all {(e.norm() / F.norm()).item():.4f}  video {(e[:, g].norm() / F[:, g].norm()).item():.4f}", flush=True)
            del Q, K, V, P, F
        del full
    del q, k, v, p; torch.cuda.empty_cache()
