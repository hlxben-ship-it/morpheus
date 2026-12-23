"""Why are the Sol kernel's K/V loads slow: cache misses or the load path itself? Same routing, K / V rows taken from few blocks (nonsense output)."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import time, torch, triton, sol_kernel, types
from shared.sol_attn import prepare_kv
print("torch", torch.__version__, "triton", triton.__version__)
src = open(sol_kernel.__file__).read(); a, b = src.index("_NS = ["), src.index("_upstream_prepared,")
def make(rep):
    s = src[a:b]
    for x, y in rep: assert x in s, x; s = s.replace(x, y)
    m = types.ModuleType("k"); m.__dict__.update({k: v for k, v in sol_kernel.__dict__.items() if not k.startswith("__")}); f = f"/tmp/k{abs(hash(s))}.py"; open(f, "w").write(s)
    exec(compile(s, f, "exec"), m.__dict__); return m.attention
def ms(f, n=3):
    f(); torch.cuda.synchronize(); t = []
    for _ in range(n): t0 = time.time(); f(); torch.cuda.synchronize(); t.append(time.time() - t0)
    return min(t) * 1e3
d = torch.load(sys.argv[1] if len(sys.argv) > 1 else "/root/solbench/n4/s4_l25.pt"); q, k, v = (d[n].cuda() for n in "qkv"); p = prepare_kv(k, v); tau = d["kw"]["tau"]
KV = "kv_start = block * BLOCK_SIZE"
V = {"production": [],
     "same 8 blocks": [(KV, "kv_start = (block % 8) * BLOCK_SIZE")],
     "same 64 blocks": [(KV, "kv_start = (block % 64) * BLOCK_SIZE")],
     "head 0 only": [("((batch * H + head) * T + k_rows[:, None])", "(k_rows[:, None])"), ("k_rows[:, None].to(tl.int64) * sv_t + head * sv_h", "k_rows[:, None].to(tl.int64) * sv_t")],
     "V 8 blocks": [("batch * sv_b + k_rows[:, None]", "batch * sv_b + ((block % 8) * BLOCK_SIZE + token_offsets)[:, None]")],
     "no exact at all": [("range(tl.sum(exact.to(tl.int32)))", "range(tl.sum(exact.to(tl.int32)) * 0)")],
     "group 64": None, "group 16": None}
for n, r in V.items():
    try:
        g = sol_kernel.GROUP
        if r is None: r = [("GROUP_SIZE=GROUP", f"GROUP_SIZE={n.split()[1]}")]
        att = make(r); print(f"{n:18s} {ms(lambda: att(q, v, p, tau=tau)):7.1f} ms   (group {g})", flush=True)
    except Exception as e: print(n, "failed", repr(e)[:200])
s = make([])  # program order: heads in one dispatch vs. head by head
