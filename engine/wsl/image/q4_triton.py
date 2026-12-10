"""GGUF Q4_0 -> dense weight in ONE Triton kernel (Krea 2's DiT, Glia research 2026-12-09).

diffusers' GGUFLinear dequantises Q4_0 with ~6 full-size PyTorch passes (split, shift, mask, int8, subtract, multiply,
then .to(bf16)): 0.48 s per step for Krea 2's 258 linears (12.5 B values) at any picture size, about 10 % of a step at
1152x1536 and a quarter at 1 MP. Same arithmetic as dequantize_blocks_Q4_0 (the product in fp16, then the target dtype), so
the weights come out bit-identical. Block: f16 d | 16 bytes, low nibbles = values 0-15, high = 16-31; value = (q - 8) * d.
"""
import torch
import triton
import triton.language as tl

Q4_0, Q4_K, Q6_K = 2, 12, 14  # gguf.GGMLQuantizationType
# Q4_K / Q6_K (RedCraft's Q4_K_M, 2026-12-09): the kernels of ../gguf_triton.py, copied because that module patches WanGP on import.


@triton.jit
def _deq_q4_0(RAW, OUT, n_blocks, BLK: tl.constexpr):
    b = tl.program_id(0) * BLK + tl.arange(0, BLK)
    ok = b < n_blocks
    base = RAW + b.to(tl.int64) * 18
    d = tl.load(base.to(tl.pointer_type(tl.float16)), mask=ok, other=0.0)
    i = tl.arange(0, 16)
    q = tl.load(base[:, None] + 2 + i[None, :], mask=ok[:, None], other=0).to(tl.int32)
    lo = ((q & 0x0F) - 8).to(tl.float16) * d[:, None]
    hi = ((q >> 4) - 8).to(tl.float16) * d[:, None]
    row = OUT + b.to(tl.int64)[:, None] * 32
    tl.store(row + i[None, :], lo.to(OUT.dtype.element_ty), mask=ok[:, None])
    tl.store(row + 16 + i[None, :], hi.to(OUT.dtype.element_ty), mask=ok[:, None])


@triton.jit
def _deq_q4_k(RAW, OUT, n_blocks, BLK: tl.constexpr):
    b = tl.program_id(0) * BLK + tl.arange(0, BLK)
    ok = b < n_blocks
    base = RAW + b.to(tl.int64) * 144                                   # d f16 | dmin f16 | 12 scale bytes | 128 nibble bytes
    d = tl.load(base.to(tl.pointer_type(tl.float16)), mask=ok, other=0.0).to(tl.float32)
    dmin = tl.load((base + 2).to(tl.pointer_type(tl.float16)), mask=ok, other=0.0).to(tl.float32)
    j = tl.arange(0, 8)                                                 # 8 sub-blocks of 32 values
    lo = (j % 4)[None, :]
    ok2 = ok[:, None]
    s_d = tl.load(base[:, None] + 4 + lo, mask=ok2, other=0).to(tl.int32)
    s_m = tl.load(base[:, None] + 8 + lo, mask=ok2, other=0).to(tl.int32)
    s_md = tl.load(base[:, None] + 12 + lo, mask=ok2, other=0).to(tl.int32)
    hi = (j >= 4)[None, :]
    sc = tl.where(hi, (s_md & 0x0F) | ((s_d >> 2) & 0x30), s_d & 0x3F)
    mn = tl.where(hi, (s_md >> 4) | ((s_m >> 2) & 0x30), s_m & 0x3F)
    scale = d[:, None] * sc.to(tl.float32)
    off = dmin[:, None] * mn.to(tl.float32)
    i = tl.arange(0, 32)
    ok3 = ok[:, None, None]
    q = tl.load(base[:, None, None] + 16 + (j // 2)[None, :, None] * 32 + i[None, None, :], mask=ok3, other=0).to(tl.int32)
    q = (q >> (4 * (j % 2))[None, :, None]) & 0x0F
    val = scale[:, :, None] * q.to(tl.float32) - off[:, :, None]
    tl.store(OUT + b.to(tl.int64)[:, None, None] * 256 + j[None, :, None] * 32 + i[None, None, :], val.to(OUT.dtype.element_ty), mask=ok3)


@triton.jit
def _deq_q6_k(RAW, OUT, n_blocks, BLK: tl.constexpr):
    b = tl.program_id(0) * BLK + tl.arange(0, BLK)
    ok = b < n_blocks
    base = RAW + b.to(tl.int64) * 210                                   # 128 ql | 64 qh | 16 int8 scales | d f16
    d = tl.load((base + 208).to(tl.pointer_type(tl.float16)), mask=ok, other=0.0).to(tl.float32)
    r = tl.arange(0, 8)                                                 # 8 rows of 32 values (2 sub-blocks of 16 each)
    i = tl.arange(0, 32)
    c, s = r // 4, r % 4
    ok3 = ok[:, None, None]
    ql = tl.load(base[:, None, None] + (c * 64 + (s % 2) * 32)[None, :, None] + i[None, None, :], mask=ok3, other=0).to(tl.int32)
    ql = (ql >> (4 * (s // 2))[None, :, None]) & 0x0F
    qh = tl.load(base[:, None, None] + 128 + (c * 32)[None, :, None] + i[None, None, :], mask=ok3, other=0).to(tl.int32)
    qh = (qh >> (2 * s)[None, :, None]) & 0x03
    q = (ql | (qh << 4)) - 32
    sc = tl.load((base[:, None, None] + 192 + (r * 2)[None, :, None] + (i // 16)[None, None, :]).to(tl.pointer_type(tl.int8)), mask=ok3, other=0).to(tl.float32)
    val = (d[:, None, None] * sc) * q.to(tl.float32)
    tl.store(OUT + b.to(tl.int64)[:, None, None] * 256 + r[None, :, None] * 32 + i[None, None, :], val.to(OUT.dtype.element_ty), mask=ok3)


_K = {Q4_K: (_deq_q4_k, 144), Q6_K: (_deq_q6_k, 210)}


def dequant_k(raw, dtype):
    kernel, ts = _K[int(raw.quant_type)]
    u8 = (raw.as_tensor() if hasattr(raw, "as_tensor") else raw).view(torch.uint8).contiguous()
    rows = u8.shape[0]
    n = u8.numel() // ts
    out = torch.empty((rows, n * 256 // rows), device=u8.device, dtype=dtype)
    kernel[(triton.cdiv(n, 8),)](u8, out, n, BLK=8, num_warps=4)
    return out


def dequant(raw, dtype):
    """raw: a Q4_0 GGUFParameter (uint8 [rows, blocks*18]) on the GPU -> dense [rows, blocks*32] in dtype."""
    u8 = raw.as_tensor().view(torch.uint8) if hasattr(raw, "as_tensor") else raw.view(torch.uint8)
    rows = u8.shape[0]
    n = u8.numel() // 18
    out = torch.empty((rows, n * 32 // rows), device=u8.device, dtype=dtype)
    BLK = 64
    _deq_q4_0[(triton.cdiv(n, BLK),)](u8.contiguous(), out, n, BLK=BLK)
    return out


def install():
    """GGUFLinear.forward_native: Q4_0 weights on the GPU go through the kernel; everything else as before."""
    from diffusers.quantizers.gguf import utils as U
    if getattr(U.GGUFLinear, "_q4_triton", False):
        return
    native = U.GGUFLinear.forward_native

    def forward_native(self, inputs):
        w = self.weight
        qt = getattr(w, "quant_type", None)
        if qt in (Q4_0, Q4_K, Q6_K) and w.is_cuda:
            dt = self.compute_dtype or inputs.dtype
            bias = self.bias.to(dt) if self.bias is not None else None
            return torch.nn.functional.linear(inputs, (dequant if qt == Q4_0 else dequant_k)(w, dt), bias)
        return native(self, inputs)

    U.GGUFLinear.forward_native = forward_native
    U.GGUFLinear._q4_triton = True
