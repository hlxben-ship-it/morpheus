import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp", "/mnt/c/dev/morpheus/bench/h3night4"]; import amdspoof  # noqa
import torch, sol_hip, ctypes, re
from pathlib import Path
src = Path("/mnt/c/dev/morpheus/bench/h3night4/sol_hip.hip").read_text(); pre = src[:src.index("#define ROWS")]
pre += '''
extern "C" G __attribute__((amdgpu_flat_work_group_size(32, 32)))
void sol_hip(const u16* a, const u16* b, float* o, const signed char* a8, const signed char* b8, int* o8, float* sw, const float* x, u32* bits) {
  const int lane = __builtin_amdgcn_workitem_id_x(), r = lane & 15;
  v8f c = 0.f; c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(*(const bf16x16*)(a + r * 16), *(const bf16x16*)(b + r * 16), c);
  for (int j = 0; j < 8; j++) o[lane * 8 + j] = c[j];
  i32x8 i = {}; i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, *(const v4i*)(a8 + r * 16), true, *(const v4i*)(b8 + r * 16), i, false);
  for (int j = 0; j < 8; j++) o8[lane * 8 + j] = i[j];
  sw[lane] = swapf(x[lane]); bits[lane] = to_bf(x[lane]);
}'''
Path("/tmp/micro.hip").write_text(pre); sol_hip.SRC = Path("/tmp/micro.hip"); sol_hip._load()
a, b = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16); a8, b8 = torch.randint(-127, 127, (2, 16, 16), device="cuda", dtype=torch.int8)
o = torch.zeros(32, 8, device="cuda"); o8 = torch.zeros(32, 8, device="cuda", dtype=torch.int32); sw = torch.zeros(32, device="cuda"); x = torch.randn(32, device="cuda"); bits = torch.zeros(32, device="cuda", dtype=torch.int32)
P = ctypes.c_void_p; vals = [P(t.data_ptr()) for t in (a, b, o, a8, b8, o8, sw, x, bits)]; ptrs = (P * 9)(*[ctypes.cast(ctypes.byref(z), P) for z in vals])
print("launch", sol_hip._hip.hipModuleLaunchKernel(sol_hip._fn, 1, 1, 1, 32, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None)); torch.cuda.synchronize()
w = a.float() @ b.float().T; w8 = a8.int().cpu() @ b8.int().cpu().T; got = torch.cat((o[:16], o[16:]), 1); g8 = torch.cat((o8[:16], o8[16:]), 1).cpu()
print("bf16 err", (got - w).abs().max().item(), "transposed", (got.T - w).abs().max().item(), "| i8 equal", torch.equal(g8, w8), "T", torch.equal(g8.T, w8))
print("swap ok", torch.equal(sw, x.roll(16)), "bf ok", torch.equal(bits & 0xffff, x.bfloat16().view(torch.int16).int() & 0xffff))
O = o8.cpu()
for nm, W in (("A row x B row", a8.int().cpu() @ b8.int().cpu().T), ("A col x B col", a8.int().cpu().T @ b8.int().cpu()), ("A row x B col", a8.int().cpu() @ b8.int().cpu()), ("A col x B row", a8.int().cpu().T @ b8.int().cpu().T)):
    hit = {}
    for l in range(32):
        for j in range(8):
            m = (W == O[l, j]).nonzero().tolist()
            if m: hit[l, j] = m[0]
    print(nm, len(hit), {k: hit[k] for k in list(hit)[:12]}, [hit.get((l, 0)) for l in range(32)])
