import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp", "/mnt/c/dev/morpheus/bench/h3night4"]; import amdspoof  # noqa
import torch, sol_hip, ctypes, time, os
from pathlib import Path
src = Path("/mnt/c/dev/morpheus/bench/h3night4/sol_hip.hip").read_text(); pre = src[:src.index("#define ROWS")]
P = ctypes.c_void_p
for name, n in (("6 accumulators", 6), ("3", 3), ("1", 1)):
    Path(f"/tmp/peak{n}.hip").write_text(pre + f'''
extern "C" G __attribute__((amdgpu_flat_work_group_size(256, 256))) void sol_hip(const bf16x16* a, float* o, int N) {{
  const int id = __builtin_amdgcn_workitem_id_x(), lane = id & 31; v8f c[{n}]; for (int i = 0; i < {n}; i++) c[i] = 0.f;
  const bf16x16 x = a[lane & 15], y = a[16 + (lane & 15)];
  for (int k = 0; k < N; k++) {{ _Pragma("clang loop unroll(full)") for (int i = 0; i < {n}; i++) c[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x, y, c[i]); }}
  float s = 0; for (int i = 0; i < {n}; i++) for (int j = 0; j < 8; j++) s += c[i][j]; if (s == 12345.f) o[id] = s; }}''')
    sol_hip.SRC = Path(f"/tmp/peak{n}.hip"); sol_hip._fn = None; sol_hip._load()
    a = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16) * 1e-3; o = torch.zeros(256, device="cuda"); N = 4096; WG = 84 * 64
    vals = [P(a.data_ptr()), P(o.data_ptr()), ctypes.c_int(N)]; ptrs = (P * 3)(*[ctypes.cast(ctypes.byref(z), P) for z in vals])
    run = lambda: sol_hip._hip.hipModuleLaunchKernel(sol_hip._fn, WG, 1, 1, 256, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None)
    run(); torch.cuda.synchronize(); t = time.time(); run(); torch.cuda.synchronize(); d = time.time() - t
    print(f"{name}: {WG * 8 * N * n * 8192 / d / 1e12:.1f} TFLOPS ({d*1e3:.0f} ms)", flush=True)
