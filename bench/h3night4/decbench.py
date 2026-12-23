"""The video decoder's parts at the real sizes (one clip = 24 tiles x 1797 tokens, 36 layers, 7 clips)."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import time, torch, torch.nn.functional as F
def ms(f, n=6):
    f(); f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
B, N, W = 24, 1797, 2048
for dt in (torch.float16, torch.bfloat16):
    x = torch.randn(B, N, W, device="cuda", dtype=dt); y = torch.randn(B, N, 8192, device="cuda", dtype=dt)
    r = []
    for a, b, inp, bias in ((W, 3 * W, x, 1), (W, W, x, 1), (W, 16384, x, 1), (8192, W, y, 1)):
        w = torch.randn(b, a, device="cuda", dtype=dt); bb = torch.randn(b, device="cuda", dtype=dt)
        r.append((f"{a}->{b}", *(round(z, 1) for z in (ms(lambda: F.linear(inp, w, bb)), ms(lambda: F.linear(inp.reshape(-1, a), w)), ms(lambda: [F.linear(c, w) for c in inp.reshape(-1, a).chunk(8)])))))
    print(dt, "| 3D+bias, 2D, 2D in 8 chunks:", r, "sum 3D %.1f, 2D %.1f" % (sum(z[1] for z in r), sum(z[2] for z in r)), flush=True)
    q = torch.randn(B, 32, N, 64, device="cuda", dtype=dt)
    from torch.nn.attention import sdpa_kernel, SDPBackend as S
    for s in (S.MATH, S.EFFICIENT_ATTENTION, S.FLASH_ATTENTION):
        try:
            with sdpa_kernel(s): print("  sdpa", s, "%.1f ms" % ms(lambda: F.scaled_dot_product_attention(q, q, q)), flush=True)
        except Exception as e: print("  sdpa", s, repr(e)[:80])
    print("  sdpa default %.1f ms" % ms(lambda: F.scaled_dot_product_attention(q, q, q)))
