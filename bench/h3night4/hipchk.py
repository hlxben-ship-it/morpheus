import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp", "/mnt/c/dev/morpheus/bench/h3night4"]; import amdspoof  # noqa
import time, torch, glob, sol_kernel, sol_hip
from shared.sol_attn import prepare_kv
def ms(f, n=4):
    f(); torch.cuda.synchronize(); t = []
    for _ in range(n): t0 = time.time(); f(); torch.cuda.synchronize(); t.append(time.time() - t0)
    return min(t) * 1e3
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
fs = sorted(glob.glob("/root/solbench/n4/*.pt")); fs = fs[:1] if "quick" in sys.argv else fs
for f in fs:
    d = torch.load(f); q, k, v = (d[n].cuda() for n in "qkv"); p = prepare_kv(k, v); tau = d["kw"]["tau"]
    for x in p: 
        if f == fs[0]: print(tuple(x.shape), x.dtype, end=" ")
    sb = (0, 65) if d["kw"]["sink_tokens"] else (0, 0)
    a = sol_kernel.attention(q, v, p, tau=tau, sink_blocks=sb); b = sol_hip.attention(q, k, v, tau=tau, sink_blocks=sb)
    print(f"\n{f[-10:]} triton {ms(lambda: sol_kernel.attention(q, v, p, tau=tau, sink_blocks=sb)):.1f} ms  hip {ms(lambda: sol_hip.attention(q, k, v, tau=tau, sink_blocks=sb)):.1f} ms  rel diff {rel(b, a):.2e} finite {bool(b.isfinite().all())}", flush=True)
    K, V = k.clone(), v.clone(); r = sol_hip.attention(q, K, V, tau=tau, sink_blocks=sb)
    qkv = torch.stack((q, k, v), 3); Q, K, V = qkv.unbind(3); r2 = sol_hip.attention(Q, K, V, tau=tau, sink_blocks=sb); w = sol_hip.attention(Q[:, 3648:], K, V, tau=tau, sink_blocks=sb)
    old = ms(lambda: sol_kernel.attention(Q, V, prepare_kv(K, V), tau=tau, sink_blocks=sb)); new = ms(lambda: sol_hip.attention(Q, K, V, tau=tau, sink_blocks=sb))
    print(f"   whole call from strided qkv: triton {old:.1f} ms  hip {new:.1f} ms  rel diff {rel(r, a):.2e}, strided same {torch.equal(r, r2)}, query window same {torch.equal(w, r2[:, 3648:])}", flush=True)
    if "full" in sys.argv:
        e = sol_kernel.attention(q, v, p, tau=-1e4).float(); print("   error vs all exact: triton", rel(a, e), "hip", rel(b, e), "hip qkv", rel(r, e))
