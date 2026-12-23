"""Hand-written HIP kernels next to torch: a .hip file compiled once with the clang of the ROCm wheels (cached in ~/.cache/morpheus), launched on torch's stream.

    lib = Kernels("sol_hip.hip", "sol_hip", "sol_pack"); lib("sol_hip", (groups_x, groups_y), 128, tensor, 3, 0.5, ctypes.c_longlong(7))

Tensors go in as pointers, ints as int, floats as float. Raises RuntimeError on anything unexpected; the callers fall back to what they replace.
"""
import ctypes, hashlib, os, subprocess
from pathlib import Path
import torch

ARCHS = ("gfx1100", "gfx1101", "gfx1102")   # RDNA3 desktop: the WMMA lane layout these kernels rely on was measured on gfx1100
CACHE = Path.home() / ".cache/morpheus"


class Kernels:
    def __init__(self, source, *names):
        self.source, self.names, self.fns, self.hip = Path(__file__).with_name(source), names, None, None

    def load(self):
        if self.fns is not None: return self
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        if arch not in ARCHS: raise RuntimeError(f"no kernel for {arch}")
        core = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_core/lib/llvm/bin"
        clang = next((p for p in sorted(core.glob("clang*")) if p.name in ("clang", "clang++") or p.name[6:].isdigit()), None)
        if clang is None: raise RuntimeError(f"no clang in {core}")
        flags = ["-x", "hip", "--cuda-device-only", "-nogpuinc", "-nogpulib", f"--offload-arch={arch}", "-O3", "-fgpu-flush-denormals-to-zero", "-ffp-contract=fast",
                 "-mno-cumode", "-Wno-ignored-attributes", *os.environ.get("MORPHEUS_HIP_FLAGS", "").split()]
        version = subprocess.run([str(clang), "--version"], capture_output=True, text=True, check=True).stdout
        key = hashlib.sha1(self.source.read_bytes() + version.encode() + repr(flags).encode()).hexdigest()[:16]
        out = CACHE / f"{self.source.stem}_{key}.co"
        if not out.exists():
            CACHE.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f".{os.getpid()}")
            r = subprocess.run([str(clang), *flags, str(self.source), "--no-gpu-bundle-output", "-o", str(tmp)], capture_output=True, text=True)
            if r.returncode: raise RuntimeError("compile failed: " + r.stderr.strip()[-400:])
            tmp.replace(out)
        lib = next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l)  # the runtime torch itself uses
        hip = ctypes.CDLL(lib); mod, fns = ctypes.c_void_p(), {n: ctypes.c_void_p() for n in self.names}
        codes = [hip.hipModuleLoad(ctypes.byref(mod), str(out).encode())]
        if not codes[0]: codes += [hip.hipModuleGetFunction(ctypes.byref(f), mod, n.encode()) for n, f in fns.items()]
        if any(codes): raise RuntimeError(f"HIP error {codes} while loading {out}")
        self.hip, self.fns = hip, fns
        return self

    def __call__(self, name, grid, group, *args):
        """Run kernel ``name`` over grid (x, y) work-groups of ``group`` work-items; asynchronous like any torch operation."""
        P = ctypes.c_void_p
        vals = [P(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_float(a) if isinstance(a, float) else a if isinstance(a, ctypes.c_longlong) else ctypes.c_int(int(a)) for a in args]
        ptrs = (P * len(vals))(*[ctypes.cast(ctypes.byref(x), P) for x in vals])
        r = self.load().hip.hipModuleLaunchKernel(self.fns[name], grid[0], grid[1], 1, group, 1, 1, 0, P(torch.cuda.current_stream().cuda_stream), ptrs, None)
        if r: raise RuntimeError(f"HIP error {r} launching {name}")
