"""One decoder block of engine/wsl/h3_decoder.py at the real size, piece by piece."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import time, torch, torch.nn.functional as F
from models.minimax_h3.components import video_autoencoder as va
import h3_decoder as hd
torch.set_grad_enabled(False); B, N, W = 24, 1797, 2048; dt = torch.float16
b = va.MiniMaxH3VideoTransformerBlock(W, 32, 64).to("cuda", dt)
rope = va.MiniMaxH3VideoRotaryPosEmbed(48).cuda(); rot = rope(torch.rand(1, N, 3, device="cuda").expand(B, -1, -1))
r = lambda o, i: torch.randn(o, i, device="cuda", dtype=dt) * 0.02
w = {"qkv": r(3 * W, W), "qkv_b": r(1, 3 * W)[0], "out": r(W, W), "out_b": r(1, W)[0], "w1": r(8 * W, W), "w1_b": r(1, 8 * W)[0], "w2": r(W, 4 * W), "w2_b": r(1, W)[0], "norm1": torch.rand(W, device="cuda", dtype=dt), "norm2": torch.rand(W, device="cuda", dtype=dt), "scale1": torch.rand(W, device="cuda", dtype=dt), "scale2": torch.rand(W, device="cuda", dtype=dt)}
b.norm1.weight.copy_(w["norm1"]); b.norm2.weight.copy_(w["norm2"]); b.scale1.copy_(w["scale1"]); b.scale2.copy_(w["scale2"])
with torch.no_grad():
    for l, n in ((b.attn.to_qkv, "qkv"), (b.attn.to_out, "out"), (b.ff.w1, "w1"), (b.ff.w2, "w2")): l.weight.copy_(w[n]); l.bias.copy_(w[n + "_b"])
h = torch.randn(B, N, W, device="cuda", dtype=dt)
b.attn.to_qkv.weight.copy_(w["qkv"].view(3, 32, 64, W).transpose(0, 1).reshape(3 * W, W)); b.attn.to_qkv.bias.copy_(w["qkv_b"].view(3, 32, 64).transpose(0, 1).reshape(-1))
from mmgp import offload; offload.shared_state["_attention"] = "sdpa"
ref = b([h.clone()], rot).float(); got = hd._block(b, w, [h.clone()], rot).float(); print("BLOCK rel diff to WanGP's own block: %.2e" % ((got - ref).norm() / ref.norm()).item(), "of the update: %.2e" % ((got - ref).norm() / (ref - h.float()).norm()).item(), flush=True); del ref, got
def ms(f, n=5):
    f(); f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
a = b.attn; q = torch.randn(B, N, 32, 64, device="cuda", dtype=dt); k = q.clone(); plan = va.vae_ops.rope_plan(h, 64, rot); print("plan", plan[0])
qkv = torch.randn(B, N, 3, 32, 64, device="cuda", dtype=dt); x = h.view(-1, W).chunk(4)[0]; u, g = F.linear(x, w["w1"], w["w1_b"]).chunk(2, -1); s = u * g
P = {"block": lambda: hd._block(b, w, h.clone(), rot), "h.clone": lambda: h.clone(), "rms": lambda: hd._rms(h, w["norm1"], 1e-5), "qkv": lambda: F.linear(h, w["qkv"], w["qkv_b"]), "2 contiguous": lambda: [y.contiguous() for y in qkv.unbind(2)[:2]],
     "norm_rope": lambda: va._norm_rope_(q, k, a, rot, plan), "sdpa": lambda: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), qkv[:, :, 2].transpose(1, 2)),
     "sdpa contiguous": lambda c=[y.transpose(1, 2).contiguous() for y in (q, k, k)]: F.scaled_dot_product_attention(*c), "out": lambda: F.linear(h, w["out"], w["out_b"]), "addcmul": lambda: torch.addcmul(h, h, b.scale1),
     "4x w1": lambda: [F.linear(y, w["w1"], w["w1_b"]) for y in h.view(-1, W).chunk(4)], "4x swiglu": lambda: [F.silu(u) * g for _ in range(4)], "4x w2": lambda: [F.linear(s, w["w2"], w["w2_b"]) for _ in range(4)],
     "4x w2 contiguous?": lambda: s.is_contiguous()}
for n, f in P.items(): print(f"{n:18s} {ms(f):7.1f} ms", flush=True)
