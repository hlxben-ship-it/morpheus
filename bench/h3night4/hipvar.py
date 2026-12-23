"""Time compile variants of sol_hip.hip on one capture: python hipvar.py "name=flags" ..."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp", "/mnt/c/dev/morpheus/bench/h3night4"]; import amdspoof  # noqa
import os, time, torch, sol_kernel, sol_hip, subprocess
from pathlib import Path
from shared.sol_attn import prepare_kv
d = torch.load("/root/solbench/n4/s4_l25.pt"); q, k, v = (d[n].cuda() for n in "qkv"); p = prepare_kv(k, v); tau = d["kw"]["tau"]
def ms(f, n=5):
    f(); torch.cuda.synchronize(); t = []
    for _ in range(n): t0 = time.time(); f(); torch.cuda.synchronize(); t.append(time.time() - t0)
    return min(t) * 1e3
ref = sol_kernel.attention(q, v, p, tau=tau); qkv = torch.stack((q, k, v), 3); Q, K, V = qkv.unbind(3); del q, k, v
for a in sys.argv[1:]:
    name, _, fl = a.partition("="); src, _, fl = fl.partition("@") if "@" in fl else ("", "", fl)
    if src: sol_hip.LIB.source = Path(f"/mnt/c/dev/morpheus/bench/h3night4/old/{src}")
    os.environ["MORPHEUS_HIP_FLAGS"] = fl; sol_hip.LIB.fns = None
    go = lambda: sol_hip.attention(Q, K, V, tau=tau)
    o = go(); t = ms(go); L = sol_hip.LIB
    sol_hip.LIB = lambda f, *x: None if f == "sol_hip" else L(f, *x); pre = ms(go)
    sol_hip.LIB = lambda f, *x: None; alloc = ms(go); sol_hip.LIB = L
    print(f"{name:22s} total {t:6.1f} ms  (pack {pre - alloc:.1f}, torch part {alloc:.1f}, kernel {t - pre:.1f})  rel {((o.float() - ref.float()).norm() / ref.float().norm()).item():.1e}", flush=True)
