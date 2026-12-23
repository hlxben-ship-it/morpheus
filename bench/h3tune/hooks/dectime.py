# Speed night 4: what the decode phase consists of (wall clock with synchronize; nested parts are listed inside their parent too).
import time as _tm, torch as _to, h3_decoder as _hd
import shared.utils.audio_video as _av, models.minimax_h3.pipeline as _pl
from models.minimax_h3.video_vae import MiniMaxH3VideoVAE as _VV
_t0 = [None]
def _w(owner, attr, key):
    f = getattr(owner, attr, None)
    if f is None: print("## DT missing", key); return
    def g(*a, **k):
        _to.cuda.synchronize(); t = _tm.perf_counter(); _t0[0] = _t0[0] or t
        try: return f(*a, **k)
        finally: _to.cuda.synchronize(); e = _tm.perf_counter(); print("\n## DT %-22s from %6.2f  %6.2f s" % (key, t - _t0[0], e - t), flush=True)
    setattr(owner, attr, g)
_w(_hd, "_decode", "decoder, tiles"); _w(_hd, "weights", "fp16 weights"); _w(_VV, "decode", "video decode"); _w(_av, "save_video", "save_video")
from models.minimax_h3 import audio_vae as _aud
for _n in dir(_aud):
    _c = getattr(_aud, _n)
    if isinstance(_c, type) and "decode" in vars(_c): _w(_c, "decode", "audio decode " + _n)
import sys as _s
for _m in list(_s.modules.values()):
    if getattr(_m, "save_video", None) is not None and _m is not _av and getattr(_m, "__name__", "").split(".")[0] in ("wgp", "shared", "__main__", "models"): _m.save_video = _av.save_video; print("## DT save_video also in", _m.__name__)
