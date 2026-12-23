"""Cost of unpacking the MLP's Q6_K matrices against the products, at the MLP's slice size."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp"]; import amdspoof  # noqa
import time, torch, gguf_triton as g
from shared.kernels import ops
class Q: name = "Q6_K"
def ms(f, n=8):
    f(); f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e3
print("L2", torch.cuda.get_device_properties(0).L2_cache_size, "rows per slice", ops.mlp_chunk_rows(36829, 28672 * 2, torch.device("cuda", 0)))
for a, b in ((5376, 28672), (14336, 5376), (5376, 21504), (7168, 5376)):
    raw = torch.randint(0, 255, (a * b // 256 * 210,), dtype=torch.uint8, device="cuda"); w = torch.randn(b, a, device="cuda", dtype=torch.bfloat16)
    d = ms(lambda: g._gguf_dequantize_tensor(raw, Q, (b, a), dtype=torch.bfloat16)); r = []
    for rows in (2304, 4608, 9216, 18432, 36829):
        x = torch.randn(rows, a, device="cuda", dtype=torch.bfloat16); r.append((rows, round(ms(lambda: torch.nn.functional.linear(x, w)) * 36829 / rows, 1)))
    print(f"{a}->{b}: unpack {d:.2f} ms, product for all rows by slice size {r}", flush=True)
