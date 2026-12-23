"""Sol attention kernel written in HIP for RDNA3 (sol_hip.hip): compiled once with the clang of the ROCm wheels, launched on torch's stream."""
import ctypes, hashlib, os, subprocess, torch
from pathlib import Path
SRC = Path(os.environ.get("SOL_HIP_SRC", str(Path(__file__).with_name("sol_hip.hip"))))
BLOCK, GROUP = 64, 32
_fn = _hip = None


def _load():
    global _fn, _hip
    if _fn is not None: return
    core = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_core"
    clang = next(p for p in sorted((core / "lib/llvm/bin").glob("clang*")) if p.name in ("clang", "clang++") or p.name[6:].isdigit())
    flags = ["-x", "hip", "--cuda-device-only", "-nogpuinc", "-nogpulib", "--offload-arch=gfx1100", "-O3", "-fgpu-flush-denormals-to-zero", "-ffp-contract=fast"] + os.environ.get("SOL_HIP_FLAGS", "").split()
    key = hashlib.sha1(SRC.read_bytes() + str((clang, flags)).encode()).hexdigest()[:16]
    out = Path.home() / ".cache/morpheus" / f"sol_hip_{key}.co"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f".{os.getpid()}")
        subprocess.run([str(clang), *flags, str(SRC), "--no-gpu-bundle-output", "-o", str(tmp)], check=True); tmp.replace(out)
    lib = next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l)
    _hip = ctypes.CDLL(lib); mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    for r in (_hip.hipModuleLoad(ctypes.byref(mod), str(out).encode()), _hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"sol_hip")):
        if r: raise RuntimeError(f"sol_hip: HIP error {r} while loading {out}")
    _fn = fn


def attention(q, v, prepared, *, scale=None, tau=1.0, sink_blocks=(0, 0), out=None):
    """q [1, Tq, H, 128] BF16 (the last Tq rows of the sequence, whole blocks cut off in front), v [1, T, H, 128], prepared = prepare_kv(k, v); out may be q."""
    _load()
    kc, vc, mean, var, k8, ks = prepared
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    _, Tq, H, D = q.shape; T = v.shape[1]; NT = -(-T // BLOCK); NTP = -(-NT // GROUP) * GROUP; first = (T - Tq) // BLOCK
    assert first * BLOCK == T - Tq and D == 128 and q.is_contiguous()
    out = torch.empty_like(q) if out is None else out
    rows = lambda x, n: torch.nn.functional.pad(x, (0, 0) * (x.dim() - 2) + (0, n - x.shape[1]))
    tile = lambda x: x.unflatten(1, (-1, 16)).transpose(2, 3).contiguous()      # [H, n/16, 128, 16]
    k8 = rows(k8[0].transpose(0, 1), NTP * BLOCK).contiguous(); ks = rows(ks[0].T.unsqueeze(-1), NTP * BLOCK).float().view(H, -1, 8, 2).transpose(2, 3).contiguous()  # per 16 rows: the even ones, then the odd ones
    vt = tile(rows(v[0].transpose(0, 1), NTP * BLOCK))
    kc = rows(kc.view(NT, H, D).transpose(0, 1).to(torch.bfloat16), NTP).contiguous(); vct = tile(rows(vc.view(NT, H, D).transpose(0, 1).to(torch.bfloat16), NTP))
    # routing threshold per query block and head: its centroid against the K statistics (mean + tau * sigma of the block scores)
    sl2 = scale * 1.4426950408889634; NQ = NT - first; full = Tq // BLOCK; c = q[0, :full * BLOCK].view(full, BLOCK, H * D).mean(1, dtype=torch.float32).view(full, H, D)
    if NQ > full: c = torch.cat((c, q[0, full * BLOCK:].float().mean(0, keepdim=True)))
    sigma = ((c * c * var.view(1, H, D)).sum(-1) * sl2 * sl2).clamp_min(0).add(1e-6).sqrt()
    thr = (c * mean.view(1, H, D)).sum(-1) * sl2 + tau * sigma                                         # [NQ, H]
    score = torch.bmm(c.transpose(0, 1), kc[:, :NT].float().transpose(1, 2)) * sl2                       # [H, NQ, NT]: the block's mean score
    exact = score > thr.T.unsqueeze(-1); iq = torch.arange(first, NT, device=q.device).view(-1, 1); ik = torch.arange(NT, device=q.device)
    exact |= ((iq - ik).abs() <= 1) | ((ik >= sink_blocks[0]) & (ik < sink_blocks[1]))
    bits = torch.nn.functional.pad(exact, (0, NTP - NT)).view(H, NQ, -1, GROUP).transpose(0, 1)
    mask = (bits.long() << torch.arange(GROUP, device=q.device)).sum(-1); mask = torch.where(mask >= 2**31, mask - 2**32, mask).int().contiguous()
    P, F, I = ctypes.c_void_p, ctypes.c_float, ctypes.c_int
    vals = [P(t.data_ptr()) for t in (q, out, k8, ks, vt, kc, vct, mask)] + [F(sl2), F(tau)] + [I(int(x)) for x in (T, NT, NTP, H, first)]
    ptrs = (P * len(vals))(*[ctypes.cast(ctypes.byref(x), P) for x in vals])
    r = _hip.hipModuleLaunchKernel(_fn, (NT - first) * 4, H, 1, 32, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None)
    if r: raise RuntimeError(f"sol_hip: HIP error {r} at launch")
    return out
