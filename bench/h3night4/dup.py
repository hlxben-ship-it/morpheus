"""Which of the duplicated lanes / words of a WMMA operand does the hardware read? Zero parts, compare."""
import sys; sys.path[:0] = ["/mnt/c/dev/morpheus/engine/wsl", "/root/wangp", "/mnt/c/dev/morpheus/bench/h3night4"]; import amdspoof  # noqa
import torch, sol_hip, ctypes
from pathlib import Path
src = Path("/mnt/c/dev/morpheus/bench/h3night4/sol_hip.hip").read_text(); pre = src[:src.index("#define ROWS")]
Path("/tmp/dup.hip").write_text(pre + '''
extern "C" G __attribute__((amdgpu_flat_work_group_size(32, 32))) void sol_hip(const u16* a, const u16* b, float* o, const signed char* a8, int* o8, u32 la, u32 lb, u32 wa, u32 wb) {
  const int lane = __builtin_amdgcn_workitem_id_x(), r = lane & 15; v8f c = 0.f;
  i32x8 x = (i32x8)*(const bf16x16*)(a + r * 16), y = (i32x8)*(const bf16x16*)(b + r * 16);
  for (int j = 0; j < 8; j++) { if (!(la >> lane & 1) || !(wa >> (j + 8 * (lane >> 4)) & 1)) x[j] = 0; if (!(lb >> lane & 1) || !(wb >> (j + 8 * (lane >> 4)) & 1)) y[j] = 0; }
  c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32((bf16x16)x, (bf16x16)y, c); for (int j = 0; j < 8; j++) o[lane * 8 + j] = c[j]; 
  v4i p = *(const v4i*)(a8 + r * 16), q = *(const v4i*)(a8 + 256 + r * 16);
  for (int j = 0; j < 4; j++) { if (!(la >> lane & 1) || !(wa >> (j + 8 * (lane >> 4)) & 1)) p[j] = 0; if (!(lb >> lane & 1) || !(wb >> (j + 8 * (lane >> 4)) & 1)) q[j] = 0; }
  i32x8 i = {}; i = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, p, true, q, i, false); for (int j = 0; j < 8; j++) o8[lane * 8 + j] = i[j]; }''')
sol_hip.SRC = Path("/tmp/dup.hip"); sol_hip._load(); P = ctypes.c_void_p
a, b = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16); a8 = torch.randint(-127, 127, (512,), device="cuda", dtype=torch.int8)
def go(la, lb, wa=0xffff, wb=0xffff):
    o = torch.zeros(32, 8, device="cuda"); o8 = torch.zeros(32, 8, device="cuda", dtype=torch.int32)
    vals = [P(t.data_ptr()) for t in (a, b, o, a8, o8)] + [ctypes.c_uint(x) for x in (la, lb, wa, wb)]; ptrs = (P * len(vals))(*[ctypes.cast(ctypes.byref(z), P) for z in vals])
    assert not sol_hip._hip.hipModuleLaunchKernel(sol_hip._fn, 1, 1, 1, 32, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None); torch.cuda.synchronize(); return o, o8
F, LO, HI, EV, OD = 0xffffffff, 0xffff, 0xffff0000, 0x55555555, 0xaaaaaaaa
r, r8 = go(F, F)
for n, m in (("A only lo lanes", (LO, F)), ("A only hi lanes", (HI, F)), ("B only lo lanes", (F, LO)), ("B only hi lanes", (F, HI)), ("A lo words 0-3, hi 4-7", (F, F, 0xf00f, 0xffff)), ("A lo even words, hi odd", (F, F, 0xaa55, 0xffff)),
             ("A lo 4-7, hi 0-3", (F, F, 0x0ff0, 0xffff)), ("B lo words 0-3, hi 4-7", (F, F, 0xffff, 0xf00f)), ("B lo even, hi odd", (F, F, 0xffff, 0xaa55)), ("B lo 4-7 hi 0-3", (F, F, 0xffff, 0x0ff0)),
             ("i8 A lo words 01, hi 23", (F, F, 0x0c03, 0xffff)), ("i8 A lo even, hi odd", (F, F, 0x0a05, 0xffff)),
             ("A even lanes lo, odd hi", (0xaaaa5555, F)), ("A lanes lo 0-7, hi 8-15", (0xff0000ff, F)), ("A lanes lo 8-15, hi 0-7", (0x00ffff00, F)), ("A lanes odd lo, even hi", (0x5555aaaa, F)),
             ("B even lanes lo, odd hi", (F, 0xaaaa5555)), ("B lanes lo 0-7, hi 8-15", (F, 0xff0000ff)), ("B lanes lo 8-15, hi 0-7", (F, 0x00ffff00)), ("B lanes odd lo, even hi", (F, 0x5555aaaa))):
    o, o8 = go(*m); print(f"{n:28s} bf16 same: lo {torch.equal(o[:16], r[:16])} hi {torch.equal(o[16:], r[16:])}   i8 same: lo {torch.equal(o8[:16], r8[:16])} hi {torch.equal(o8[16:], r8[16:])}")
