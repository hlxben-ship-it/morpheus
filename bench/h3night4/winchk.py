"""The query-window kernel against the full kernel: same rows, bit for bit."""
import sys; sys.path.insert(0, "/mnt/c/dev/morpheus/engine/wsl"); import amdspoof  # noqa
sys.path.insert(0, "/mnt/c/dev/morpheus/bench/h3night4")
sys.path.insert(0, "/root/wangp")
import torch, sol_kernel, kwin, glob
from shared.sol_attn import prepare_kv
for f in sorted(glob.glob("/root/solbench/n4/*.pt"))[::2]:
    d = torch.load(f); q, k, v = (d[n].cuda() for n in "qkv"); p = prepare_kv(k, v); c = 3648
    for sb in ((0, 0), (0, 65)):
        a = sol_kernel.attention(q, v, p, tau=1.0, sink_blocks=sb); b = kwin.attention(q[:, c:], v, p, tau=1.0, sink_blocks=sb)
        print(f[-10:], sb, "identical", torch.equal(a[:, c:], b), float((a[:, c:].float() - b.float()).abs().max()), flush=True)
