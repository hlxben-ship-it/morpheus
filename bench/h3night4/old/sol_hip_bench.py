"""Sol attention kernel written in HIP for RDNA3 (sol_hip.hip): compiled once with the clang of the ROCm wheels, launched on torch's stream."""
import ctypes, hashlib, os, subprocess, torch
from pathlib import Path
SRC = Path(os.environ.get("SOL_HIP_SRC", str(Path(__file__).with_name("sol_hip.hip"))))
BLOCK, GROUP = 64, 32
_fn = _pack = _hip = None


def _load():
    global _fn, _pack, _hip
    if _fn is not None: return
    core = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_core"
    clang = next(p for p in sorted((core / "lib/llvm/bin").glob("clang*")) if p.name in ("clang", "clang++") or p.name[6:].isdigit())
    flags = ["-x", "hip", "--cuda-device-only", "-nogpuinc", "-nogpulib", "--offload-arch=gfx1100", "-O3", "-fgpu-flush-denormals-to-zero", "-ffp-contract=fast", "-mno-cumode"] + os.environ.get("SOL_HIP_FLAGS", "").split()
    key = hashlib.sha1(SRC.read_bytes() + str((clang, flags)).encode()).hexdigest()[:16]
    out = Path.home() / ".cache/morpheus" / f"sol_hip_{key}.co"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run([str(clang), *flags, str(SRC), "--no-gpu-bundle-output", "-o", str(tmp)], check=True); tmp.replace(out)
    lib = next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l)
    _hip = ctypes.CDLL(lib); mod, fn, pack = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    for r in (_hip.hipModuleLoad(ctypes.byref(mod), str(out).encode()), _hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"sol_hip"), _hip.hipModuleGetFunction(ctypes.byref(pack), mod, b"sol_pack") if b"sol_pack" in SRC.read_bytes() else 0):
        if r: raise RuntimeError(f"sol_hip: HIP error {r} while loading {out}")
    _fn, _pack = fn, pack


def _launch(fn, grid, *args):
    P = ctypes.c_void_p
    vals = [P(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_float(a) if isinstance(a, float) else a if isinstance(a, ctypes.c_longlong) else ctypes.c_int(int(a)) for a in args]
    ptrs = (P * len(vals))(*[ctypes.cast(ctypes.byref(x), P) for x in vals])
    r = _hip.hipModuleLaunchKernel(fn, grid[0], grid[1], 1, 128, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None)
    if r: raise RuntimeError(f"sol_hip: HIP error {r} at launch")


def attention_qkv(q, k, v, *, scale=None, tau=1.0, sink_blocks=(0, 0), out=None):
    """Sol attention from the raw projections (after norm and RoPE), any strides: q [1, Tq, H, 128] = the last Tq rows (whole blocks cut off in front), k, v [1, T, H, 128] BF16."""
    _load()
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale); sl2 = scale * 1.4426950408889634; L = ctypes.c_longlong
    _, Tq, H, D = q.shape; T = v.shape[1]; NT = -(-T // BLOCK); NTP = -(-NT // GROUP) * GROUP; first = (T - Tq) // BLOCK; NQ = NT - first
    assert first * BLOCK == T - Tq and D == 128 and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    new = lambda *s, t=torch.bfloat16: torch.empty(s, dtype=t, device=q.device)
    k8, ks, vt = new(H, NTP * BLOCK, D, t=torch.int8), new(H, NTP * BLOCK, t=torch.float32), new(H, NTP * BLOCK, D)
    kc, vct, qc = new(H, NTP, D), new(H, NTP, D), new(NQ, H, D, t=torch.float32)
    st = [L(x.stride(i)) for x in (q, k, v) for i in (1, 2)]
    _launch(_pack, (NTP, H), q, k, v, k8, ks, vt, kc, vct, qc, *st, T, NT, NTP, H, first)
    kv = kc[:, :NT].float(); mean = kv.mean(1); var = (kv - mean.unsqueeze(1)).pow(2).mean(1)
    n = torch.full((NQ, 1), float(BLOCK), device=q.device); n[-1] = T - (NT - 1) * BLOCK
    thr = (((qc * mean).sum(-1) * sl2 + tau * ((qc * qc * var).sum(-1) * sl2 * sl2).clamp_min(0).add(1e-6).sqrt()) * n).contiguous()
    out = new(1, Tq, H, D) if out is None else out
    _launch(_fn, (NQ, H), q, out, k8, ks, vt, kc, vct, thr, float(sl2), float(tau), T, NT, NTP, H, first, *sink_blocks, *st[:2])
    return out


def attention(q, v, prepared, *, scale=None, tau=1.0, sink_blocks=(0, 0), out=None):
    """q [1, Tq, H, 128] BF16 (the last Tq rows of the sequence, whole blocks cut off in front), v [1, T, H, 128], prepared = prepare_kv(k, v); out may be q."""
    _load()
    kc, vc, mean, var, k8, ks = prepared
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    _, Tq, H, D = q.shape; T = v.shape[1]; NT = -(-T // BLOCK); NTP = -(-NT // GROUP) * GROUP; first = (T - Tq) // BLOCK
    assert first * BLOCK == T - Tq and D == 128
    out = torch.empty_like(q) if out is None else out
    rows = lambda x, n: torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, n - x.shape[1]))
    tile = lambda x: x.unflatten(1, (-1, 16)).transpose(2, 3).contiguous()      # [H, n/16, 128, 16]
    k8 = rows(k8[0].transpose(0, 1), NTP * BLOCK).contiguous(); ks = rows(ks[0].T.unsqueeze(-1), NTP * BLOCK).float().view(H, -1, 8, 2).transpose(2, 3).contiguous()  # per 16 rows: the even ones, then the odd ones
    vt = tile(rows(v[0].transpose(0, 1), NTP * BLOCK))
    kc = rows(kc.view(NT, H, D).transpose(0, 1).to(torch.bfloat16), NTP).contiguous(); vct = tile(rows(vc.view(NT, H, D).transpose(0, 1).to(torch.bfloat16), NTP))
    # routing threshold per query block and head: its centroid against the K statistics (mean + tau * sigma of the block scores)
    sl2 = scale * 1.4426950408889634; NQ = NT - first; full = Tq // BLOCK; c = q[0, :full * BLOCK].view(full, BLOCK, H * D).mean(1, dtype=torch.float32).view(full, H, D)
    n = torch.full((NQ, 1), float(BLOCK), device=q.device)
    if NQ > full: c = torch.cat((c, q[0, full * BLOCK:].float().mean(0, keepdim=True))); n[-1] = Tq - full * BLOCK
    thr = (((c * mean.view(1, H, D)).sum(-1) * sl2 + tau * ((c * c * var.view(1, H, D)).sum(-1) * sl2 * sl2).clamp_min(0).add(1e-6).sqrt()) * n).contiguous()
    _launch(_fn, (NT - first, H), q, out, k8, ks, vt, kc, vct, thr, float(sl2), float(tau), T, NT, NTP, H, first, *sink_blocks, ctypes.c_longlong(q.stride(1)), ctypes.c_longlong(q.stride(2)))
    return out
