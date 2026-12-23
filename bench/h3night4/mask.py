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
KM = ("d_offsets[None, :], mask=k_valid[:, None], other=0)", "d_offsets[None, :])")
SM = ("+ k_rows, mask=k_valid, other=1.0)", "+ k_rows)")
VM = ("bv_offsets[None, :], mask=k_valid[:, None], other=0.0)", "bv_offsets[None, :])")
KA = ("((batch * H + head) * T + k_rows[:, None])", "((batch * H + head) * (NT * BLOCK_SIZE) + k_rows[:, None])")
SA = ("(batch * H + head) * T + k_rows", "(batch * H + head) * (NT * BLOCK_SIZE) + k_rows")
PAD = [("v = v.permute(0, 2, 1, 3).contiguous()", "pad = lambda x, val=0: torch.nn.functional.pad(x, (0, 0) * (x.dim() - 3) + (0, blocks * BLOCK - tokens), value=val); v = pad(v.permute(0, 2, 1, 3)).contiguous()"),
       ("k8.permute(0, 2, 1, 3).contiguous(), k_scale.permute(0, 2, 1).contiguous()", "pad(k8.permute(0, 2, 1, 3)).contiguous(), torch.nn.functional.pad(k_scale.permute(0, 2, 1), (0, blocks * BLOCK - tokens), value=1.0).contiguous()")]
NM = PAD + [KM, SM, VM, KA, SA]
AC = [("approx_col = tl.sum(tl.where(group_offsets[None, :] == offset, scores, 0.0), axis=1)", "")]
G16 = [("GROUP_SIZE=GROUP", "GROUP_SIZE=16")]
V = {"production": [], "no masks": NM, "no masks g16": NM + G16, "no masks g8": NM + [("GROUP_SIZE=GROUP", "GROUP_SIZE=8")],
     "no masks, -approx_col (diag)": NM + AC + [(" + approx_col[:, None]", "")],
     "no masks, no max (diag)": NM + [("new_max = tl.maximum(row_max, block_max)", "new_max = row_max")],
     "no masks, no exp (diag)": NM + [("tl.math.exp2(exact_scores - new_max[:, None])", "(exact_scores - new_max[:, None])")],
     "no masks, no PV (diag)": NM + [("+ tl.dot(exact_probability.to(vb.dtype), vb)", "+ vb.to(tl.float32) * exact_probability[:, 0:1]")] if False else None,
     "no masks warps 8": NM + [("num_warps=4", "num_warps=8")], "no masks warps 2": NM + [("num_warps=4", "num_warps=2")]}
base = sol_kernel.attention(q, v, p, tau=tau)
for n, r in V.items():
    if r is None: continue
    try:
        att = make(r); o = att(q, v, p, tau=tau); print(f"{n:30s} {ms(lambda: att(q, v, p, tau=tau)):7.1f} ms   identical {torch.equal(o, base)} rel {((o.float()-base.float()).norm()/base.float().norm()).item():.1e}", flush=True)
    except Exception as e: print(n, "failed", repr(e)[:300])
