# Triton 3.9 refuses autotune keys that are not kernel arguments (flash_attn's fwd kernel names ACTUAL_HEAD_DIM): drop such names, as 3.8 did.
import inspect as _i
import triton.runtime.autotuner as _at
_ai = _at.Autotuner.__init__
def _init(self, fn, arg_names, configs, key, *a, **k): return _ai(self, fn, arg_names, configs, [n for n in key if n in arg_names], *a, **k)
_at.Autotuner.__init__ = _init
print("## triton39 key filter", list(_i.signature(_ai).parameters)[:6], flush=True)
