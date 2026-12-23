# Speed night 4: the pieces between the big matrix products (cuda.synchronize around each).
import time as _tm, collections as _cl, torch as _to
from models.minimax_h3 import transformer as _t2, sol_attention as _s2
import shared.sol_attn as _so2
_A = _cl.defaultdict(lambda: [0.0, 0]); _depth = []
def _w2(owner, attr, key):
    f = getattr(owner, attr)
    def g(*a, **k):
        _to.cuda.synchronize(); t = _tm.perf_counter(); _depth.append(0.0)
        try: return f(*a, **k)
        finally:
            _to.cuda.synchronize(); d = _tm.perf_counter() - t; inner = _depth.pop(); _A[key][0] += d - inner; _A[key][1] += 1   # own time, without nested parts
            if _depth: _depth[-1] += d
    setattr(owner, attr, g)
_w2(_so2, "sol_attn", "sol attention")
for _n in [n for n in dir(_t2.kernels) if callable(getattr(_t2.kernels, n)) and getattr(getattr(_t2.kernels, n), "__module__", "") == _t2.kernels.__name__ and not n.startswith("_") and n not in ("can_linear", "take", "cuda_inference", "choose")]: _w2(_t2.kernels, _n, "kernels." + _n)
_w2(_to.nn.functional, "linear", "F.linear")
import gguf_triton as _gt
for _n in ("dequantize", "dequant", "materialize", "_dequant", "dequantize_rows"):
    if hasattr(_gt, _n): _w2(_gt, _n, "gguf." + _n)
print("## timing2 gguf names", [n for n in dir(_gt) if not n.startswith("__")][:40])
_w2(_t2.DiTBlock, "forward", "block rest"); _w2(_t2.MLP, "forward", "mlp rest"); _w2(_t2.Attention, "forward", "attention rest"); _w2(_t2.MiniMaxH3Model, "forward", "model rest (streaming, hooks)")
after.append(lambda: print("\n".join("## T2 %-34s %7.1f s  n=%6d  %7.2f ms" % (k, v[0], v[1], 1e3 * v[0] / v[1]) for k, v in sorted(_A.items(), key=lambda x: -x[1][0])), flush=True))
