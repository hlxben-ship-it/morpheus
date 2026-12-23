"""engine/wsl/sol_hip.py as the worker loads it: normal, switched off, compile error, wrong numbers, tail / short sequences, sinks."""
import sys, os; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import torch, shared.sol_attn as sol, sol_kernel; tri = sol.sol_attn; import sol_hip
from pathlib import Path
d = torch.load("/root/solbench/n4/s1_l10.pt"); q0, k0, v0 = (d[n].cuda() for n in "qkv"); rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
kw = dict(tau=1.2, thresh_type="diag", sink_start=0, int8_qk=True)
def fresh(): sol.sol_attn = tri; sol_hip.LIB.fns = None; return sol_hip.install()
for T in (36829, 36800, 8192, 8193, 20031, 8255):
    qkv = torch.stack((q0[:, :T], k0[:, :T], v0[:, :T]), 3); q, k, v = qkv.unbind(3)
    for s in (0, 4121):
        a, b = tri(q, k, v, sink_tokens=s, **kw), sol.sol_attn(q, k, v, sink_tokens=s, **kw); keep = torch.equal(qkv, torch.stack((q0[:, :T], k0[:, :T], v0[:, :T]), 3))
        print(f"T {T} sinks {s}: rel {rel(b, a):.1e} finite {bool(b.isfinite().all())} on {sol_hip.STATE['on']} inputs untouched {keep}", flush=True)
src = sol_hip.LIB.source; good = src.read_text()
for name, text in (("compile error", good + "\nint x = ;"), ("wrong numbers", good.replace("row_sum = row_sum * alpha + (sum + swapf(sum)); row_max = nm;\n    }\n  }", "row_sum = 2.f; row_max = nm;\n    }\n  }"))):
    assert text != good; p = Path("/tmp/bad.hip"); p.write_text(text); sol_hip.LIB.source = p; st = fresh()
    print(name, "-> on", None if st["on"] is None else st["on"], "same as triton", torch.equal(sol.sol_attn(q, k, v, sink_tokens=0, **kw), tri(q, k, v, sink_tokens=0, **kw)), st, flush=True)
