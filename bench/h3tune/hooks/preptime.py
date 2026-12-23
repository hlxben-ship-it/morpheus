# Speed night 4: where h3_decoder.weights() spends its time.
import time as _tm, torch as _to, h3_decoder as _hd
_A = {}
def _T(k, f):
    _to.cuda.synchronize(); t = _tm.perf_counter(); r = f(); _to.cuda.synchronize(); _A[k] = _A.get(k, 0) + _tm.perf_counter() - t; return r
def _plain(l):
    q = l.weight; d0 = q._data; _A["src"] = (str(d0.device), type(d0).__name__, tuple(d0.shape), d0.is_contiguous(), d0.is_pinned() if d0.device.type == "cpu" else None)
    d = _T("copy", lambda: d0.to("cuda")); s = _T("scale", lambda: q._scale.to("cuda").float()); x = _T("float", lambda: d.float()); x = _T("mul", lambda: x * s)
    x = _T("rotate", lambda: _hd._rotate_activation(x, l._convrot_group_size)); return _T("fp16", lambda: x.to(_to.float16).contiguous())
_hd.plain = _plain
_w = _hd.weights
def _weights(v):
    _A.clear(); t = _tm.perf_counter(); r = _w(v); _to.cuda.synchronize(); print("\n## PT total %.2f" % (_tm.perf_counter() - t), {k: round(v, 2) if isinstance(v, float) else v for k, v in _A.items()}, flush=True); return r
_hd.weights = _weights
