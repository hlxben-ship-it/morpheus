# Speed night 4: decode a saved latent (var "latent") through the job's own decoder: plain, then profiled; also time what follows the decode.
import torch as _torch, time as _time, torch.profiler as _tp
from models.minimax_h3.video_vae import MiniMaxH3VideoVAE as _V
_d1 = _V.decode
def _dec(self, latents, *a, **k):
    z = _torch.load(var["latent"]); z = z["z"].to(latents.device, latents.dtype) if True else None
    dec = self.decoder; b = dec.transformer_blocks[0]
    print("## DEC latent", tuple(z.shape), z.dtype, "args", a, k, "| proj", [n for n, _ in b.attn.named_children()], b.ff.w1.weight.dtype, type(b.ff.w1.weight).__name__, flush=True)
    def run():
        _torch.cuda.synchronize(); t = _time.time(); o = _d1(self, z.clone(), *a, **k); _torch.cuda.synchronize(); return _time.time() - t, o
    t1, o1 = run(); t2, o2 = run(); print(f"## DEC first {t1:.1f} s, second {t2:.1f} s, same {_torch.equal(o1, o2)}", flush=True)
    for name, f in (globals().get("_dec_variants") or {}).items():
        undo = f(self); run(); t, o = run(); undo()
        d = (o.float() - o2.float()).abs(); print(f"## DEC {name}: {t:.1f} s, same {_torch.equal(o, o2)}, mean diff {d.mean().item():.4f} max {d.max().item():.1f} ({o.dtype})", flush=True)
    from shared import attention as _at
    from models.minimax_h3.components import video_autoencoder as _va
    T = {}
    def timed(name, fn):
        def g(*x, **y):
            _torch.cuda.synchronize(); t = _time.time(); r = fn(*x, **y); _torch.cuda.synchronize(); T[name] = T.get(name, 0) + _time.time() - t; return r
        return g
    blk, pa, tr = _va.MiniMaxH3VideoTransformerBlock.forward, _va.pay_attention, _va.MiniMaxH3VideoFeedForward.forward
    _va.MiniMaxH3VideoTransformerBlock.forward, _va.pay_attention, _va.MiniMaxH3VideoFeedForward.forward = timed("block", blk), timed("sdpa", pa), timed("ff", tr)
    kl = _va.kernels.linear; ak = _va.attention_kit.qkv_attention
    _va.kernels.linear = timed("kernels.linear", kl); _va.attention_kit.qkv_attention = timed("qkv_attention", ak)
    t, _ = run(); print("## DEC split total %.1f s" % t, {k: round(v, 1) for k, v in T.items()}, flush=True)
    _va.MiniMaxH3VideoTransformerBlock.forward, _va.pay_attention, _va.MiniMaxH3VideoFeedForward.forward, _va.kernels.linear, _va.attention_kit.qkv_attention = blk, pa, tr, kl, ak
    global _t_after; _t_after = _time.time()
    return o2
_V.decode = _dec
import os as _os; _os.environ["MORPHEUS_H3_DECODER"] = "0"
import h3_decoder as _hd; _hd._decode = _d1   # the original, not this hook
def _fp16(vae):
    global _d1
    o = _d1; _d1 = _hd.decode
    def undo():
        global _d1
        _d1 = o
    return undo
_dec_variants = {"h3_decoder fp16": _fp16}
