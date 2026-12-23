"""Sol attention for MiniMax H3 on RDNA3, written in HIP: sol_hip.hip in place of sol_kernel.py's Triton kernel (Glia seed h3_speed_night_4).

Same maths (routing from the column sums of the block scores, INT8 Q.K, BF16 P.V), measured on five captured calls of a 5 s clip at 832x1088
(36 829 tokens): 281-333 -> 159-186 ms per whole attention call, the error against all-exact attention unchanged to six digits. Rounding order
differs, so the same seed gives a very slightly different clip (SSIM 0.91 against the Triton kernel, same motion, face, clothes).
Why it is faster: Triton's code was the limit, not memory (loads from 8 cached blocks cost the same). By hand: K and V packed into WMMA tiles, half of
operand A's lanes left out (the hardware does not read them), no register spills, preparation of K / V / Q fused into one pass.

Compiled and launched by hip_kernels.py. The first real call is checked against the Triton kernel; anything
unexpected (other GPU, no compiler, HIP error, wrong numbers) prints one line and leaves sol_kernel.py in charge.
MORPHEUS_SOL_HIP=0 switches it off.
"""
import ctypes, os, sys
import torch
from hip_kernels import Kernels

LIB = Kernels("sol_hip.hip", "sol_hip", "sol_pack")
BLOCK, GROUP = 64, 32
CHECK_ROWS, CHECK_REL = 8192, 2e-3   # first call: that many rows, largest relative difference to the Triton kernel (measured: ~1e-4)


def attention(q, k, v, *, scale=None, tau=1.0, sink_blocks=(0, 0)):
    """Sol attention of the raw projections (after norm and RoPE), any row / head strides, BF16: q [1, Tq, H, 128] = the last Tq rows of the sequence
    (all of them, or whole 64-row blocks cut off in front), k and v [1, T, H, 128]. Returns [1, Tq, H, 128]."""
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale); sl2 = scale * 1.4426950408889634; L = ctypes.c_longlong
    _, Tq, H, D = q.shape; T = v.shape[1]; NT = -(-T // BLOCK); NTP = -(-NT // GROUP) * GROUP; first = (T - Tq) // BLOCK; NQ = NT - first
    if first * BLOCK != T - Tq or D != 128 or not (q.stride(-1) == k.stride(-1) == v.stride(-1) == 1): raise ValueError("sol_hip: shape or strides not covered")
    new = lambda *s, t=torch.bfloat16: torch.empty(s, dtype=t, device=q.device)
    k8, ks, vt = new(H, NTP * BLOCK, D, t=torch.int8), new(H, NTP * BLOCK, t=torch.float32), new(H, NTP * BLOCK, D)  # K, its scales, V in WMMA tiles
    kc, vct, qc = new(H, NTP, D), new(H, NTP, D), new(NQ, H, D, t=torch.float32)                                     # block means of K, sums of V, means of Q
    st = [L(x.stride(i)) for x in (q, k, v) for i in (1, 2)]
    LIB("sol_pack", (NTP, H), 128, q, k, v, k8, ks, vt, kc, vct, qc, *st, T, NT, NTP, H, first)
    # routing threshold per query block and head: mean + tau * sigma of the block scores, times the rows of the block (the kernel compares column sums)
    kv = kc[:, :NT].float(); mean = kv.mean(1); var = (kv - mean.unsqueeze(1)).pow(2).mean(1)
    n = torch.full((NQ, 1), float(BLOCK), device=q.device); n[-1] = T - (NT - 1) * BLOCK
    thr = (((qc * mean).sum(-1) * sl2 + tau * ((qc * qc * var).sum(-1) * sl2 * sl2).clamp_min(0).add(1e-6).sqrt()) * n).contiguous()
    out = new(1, Tq, H, D)
    LIB("sol_hip", (NQ, H), 128, q, out, k8, ks, vt, kc, vct, thr, float(sl2), float(tau), T, NT, NTP, H, first, *sink_blocks, *st[:2])
    return out


def install():
    """Take over the unstaged Sol path (10Eros' fused qkv projection); everything else, and every failure, stays with sol_kernel.py."""
    import shared.sol_attn as sol  # needs the WanGP root on sys.path and sol_kernel loaded before (warm_worker.py)
    from shared.sol_attn import interface as itf
    import sol_kernel
    before = sol.sol_attn; state = {"on": None}

    def off(why):
        state["on"] = False; print(f"[Morpheus] Sol attention: HIP kernel off ({why}), Triton kernel used.", file=sys.stderr, flush=True)

    def check(q, k, v, kw):
        a = tuple(x[:, :CHECK_ROWS] for x in (q, k, v)); mine = attention(*a, scale=kw["scale"], tau=kw["tau"]).float()
        ref = sol_kernel.attention(a[0], a[2], sol.prepare_kv(a[1], a[2]), scale=kw["scale"], tau=kw["tau"]).float()
        rel = ((mine - ref).norm() / ref.norm()).item()
        if not rel < CHECK_REL: return off(f"self check: relative difference {rel:.2e}")   # also catches NaN
        state["on"] = True; print(f"[Morpheus] Sol attention: HIP kernel (self check {rel:.1e}).", flush=True)

    def sol_attn(q, k, v, *, scale=None, tau=1.0, thresh_type="diag", sink_tokens=0, sink_start=None, query_start=0, recycle_q=False, int8_qk=False, int8_pv=False):
        kw = dict(scale=scale, tau=tau, thresh_type=thresh_type, sink_tokens=sink_tokens, sink_start=sink_start, query_start=query_start, recycle_q=recycle_q, int8_qk=int8_qk, int8_pv=int8_pv)
        if (state["on"] is False or not int8_qk or int8_pv or query_start or thresh_type != "diag" or q.shape[0] != 1
                or not sol_kernel._usable(q, v) or k.dtype != torch.bfloat16 or k.stride(-1) != 1 or q.shape[1] != v.shape[1]):
            return before(q, k, v, **kw)
        try:
            if state["on"] is None: check(q, k, v, kw)
            if state["on"]: return attention(q, k, v, scale=scale, tau=tau, sink_blocks=itf._sink_block_range(q.shape[1], sink_start, sink_tokens))
        except torch.cuda.OutOfMemoryError: raise
        except Exception as e: off(f"{type(e).__name__}: {e}")  # noqa: BLE001
        return before(q, k, v, **kw)

    sol.sol_attn = sol_attn
    return state


STATE = install() if os.environ.get("MORPHEUS_SOL_HIP", "1") != "0" else {"on": False}
print("## sol_hip loaded", flush=True)
