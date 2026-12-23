# Speed night 4: what happens between "encoding_text" and the first denoise step, and after the last one (cProfile of the generating thread).
import cProfile as _cp, pstats as _ps, io as _io, time as _time
from models.minimax_h3 import pipeline as _pl, transformer as _tr
_cls = next(c for c in vars(_pl).values() if isinstance(c, type) and "generate" in vars(c) and c.__module__ == _pl.__name__)
_g0, _m0 = _cls.generate, _tr.MiniMaxH3Model.forward; _S1 = {"p": None, "t": 0}
def _show(what):
    p = _S1["p"]; _S1["p"] = None
    if p is None: return
    p.disable(); s = _io.StringIO(); _ps.Stats(p, stream=s).sort_stats("cumulative").print_stats(45)
    print(f"## PHASE {what} {_time.time() - _S1['t']:.1f} s\n" + "\n".join(l[:190] for l in s.getvalue().splitlines()[4:]), flush=True)
def _start(): _S1["p"] = _cp.Profile(); _S1["t"] = _time.time(); _S1["p"].enable()
def _gen(self, *a, **k):
    _start()
    try: return _g0(self, *a, **k)
    finally: _show("after denoise")
def _fw(self, *a, **k):
    _show("before denoise"); r = _m0(self, *a, **k); _start(); return r
_cls.generate, _tr.MiniMaxH3Model.forward = _gen, _fw
