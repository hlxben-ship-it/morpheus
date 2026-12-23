import sys; sys.path.insert(0, "/mnt/c/dev/morpheus/engine/wsl"); import amdspoof  # noqa
import time, torch
print("torch", torch.__version__, "hip", torch.version.hip)
def go(rows, a, b, layout):
    w = torch.randn(b, a, device="cuda", dtype=torch.bfloat16); x = torch.randn(rows, a, device="cuda", dtype=torch.bfloat16)
    f = lambda: torch.nn.functional.linear(x, w)
    for _ in range(4): y = f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(12): y = f()
    torch.cuda.synchronize(); d = (time.time() - t) / 12; print(f"{rows:6d} x {a:5d} -> {b:5d}  {d*1e3:7.2f} ms  {2*rows*a*b/d/1e12:5.1f} TFLOPS", flush=True)
for r in (36829, 9216, 6912, 4608):
    go(r, 5376, 28672, 0); go(r, 14336, 5376, 0)
go(36829, 5376, 21504, 0); go(36829, 7168, 5376, 0); go(43128, 2048, 16384, 0); go(43128, 8192, 2048, 0)
