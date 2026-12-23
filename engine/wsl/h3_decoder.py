"""MiniMax H3's video decoder on plain FP16 weights (Glia seed h3_speed_night_4).

WanGP keeps the decoder (36 transformer blocks) in INT8 ConvRot: every linear rotates and quantizes its input, in 8 slices per MLP, and gfx1100's INT8
GEMM is slower than its FP16 one. Here the weights are turned back into FP16 once per clip (dequantized and rotated back: x H Wq^T = x (Wq H)^T, H
symmetric), ~4.8 GB of the VRAM that lies idle while decoding, and the blocks run on Tensile's FP16 GEMM. Without the INT8 rounding of the activations
the picture is, if anything, nearer to the original decoder. Falls back to WanGP's blocks when anything is unexpected. MORPHEUS_H3_DECODER=0: off.
"""
import os, sys
import torch
import torch.nn.functional as F
from models.minimax_h3 import video_vae as _vv  # needs the WanGP root on sys.path (warm_worker.py imports this after init)
from models.minimax_h3.components import video_autoencoder as _va
from shared.qtypes.int8_convrot import _rotate_activation
from hip_kernels import Kernels

LIB = Kernels("h3_ops.hip", "rms_norm", "norm_rope", "swiglu")
DIM, HEADS, HEAD_DIM, ROPE_DIM = 2048, 32, 64, 48   # what h3_ops.hip is written for

RESERVE_GB = 5.0   # VRAM that has to stay free next to the FP16 weights (activations of a clip: ~3 GB)
MLP_CHUNKS = 4
_said = set()


def _say(text, err=False):
    if text not in _said: _said.add(text); print(f"[Morpheus] {text}", file=sys.stderr if err else sys.stdout, flush=True)


class _Upload:
    """RAM -> VRAM through two pinned buffers: the checkpoint's memory-mapped pages go straight to the GPU at only 0.9 GB/s."""

    def __init__(self, size): self.buffers, self.events, self.n = [torch.empty(size, dtype=torch.int8, pin_memory=True) for _ in "ab"], [None, None], 0

    def __call__(self, t):
        if t.is_cuda or not t.is_contiguous() or t.dtype != torch.int8 or t.numel() > self.buffers[0].numel(): return t.to("cuda")
        i = self.n = 1 - self.n
        if self.events[i] is not None: self.events[i].synchronize()   # the copy out of this buffer has to be over
        stage = self.buffers[i][:t.numel()].copy_(t.view(-1)); out = stage.to("cuda", non_blocking=True).view(t.shape)
        self.events[i] = torch.cuda.Event(); self.events[i].record()
        return out

    def finish(self): [e.synchronize() for e in self.events if e is not None]


def plain(layer, upload):
    """The FP16 weight of an INT8 ConvRot linear, for un-rotated inputs."""
    q = layer.weight
    w = upload(q._data).float() * q._scale.to("cuda").float()
    return _rotate_activation(w, layer._convrot_group_size).to(torch.float16).contiguous()


def _rms(x, weight, eps):
    o = torch.empty_like(x); LIB("rms_norm", (x.numel() // DIM, 1), 32, x, weight, o, float(eps)); return o


def _bias(layers):
    b = [l.bias for l in layers]
    return None if b[0] is None else torch.cat([x.to("cuda", torch.float16) for x in b])


def _block(block, w, h, rotary):
    """MiniMaxH3VideoTransformerBlock.forward on FP16 weights; h: list handing the tokens [B, N, 2048] over."""
    h = h.pop() if isinstance(h, list) else h
    a = block.attn; B, N, _ = h.shape
    qkv = F.linear(_rms(h, w["norm1"], block.norm1.eps), w["qkv"], w["qkv_b"])
    q, k = h.new_empty(B, HEADS, N, HEAD_DIM), h.new_empty(B, HEADS, N, HEAD_DIM)
    LIB("norm_rope", (B * N, 2), 32, qkv, q, k, rotary[0][0].contiguous(), rotary[1][0].contiguous(), N, float(a.norm_q.eps))  # every tile has the same positions
    v = qkv.view(B, N, 3, HEADS, HEAD_DIM)[:, :, 2].transpose(1, 2).contiguous(); qkv = None
    o = F.scaled_dot_product_attention(q, k, v); q = k = v = None
    h = torch.addcmul(h, F.linear(o.transpose(1, 2).reshape(B, N, DIM), w["out"], w["out_b"]), w["scale1"]); o = None
    rows = h.view(-1, DIM)
    for x in rows.split(-(-rows.shape[0] // MLP_CHUNKS)):
        u = F.linear(_rms(x, w["norm2"], block.norm2.eps), w["w1"], w["w1_b"]); g = u.new_empty(x.shape[0], 4 * DIM)
        LIB("swiglu", (x.shape[0], 1), 32, u, g); u = None
        x.addcmul_(F.linear(g, w["w2"], w["w2_b"]), w["scale2"]); g = None
    return h


def supported(vae):
    d = vae.decoder; b = d.transformer_blocks[0]; a = b.attn
    if not (hasattr(a, "to_q") and d.patch_size_t > 1 and (a.heads, a.dim_head, b.norm1.weight.numel(), d.rope.inv_freq.numel() * 6 if hasattr(d.rope, "inv_freq") else ROPE_DIM) == (HEADS, HEAD_DIM, DIM, ROPE_DIM)): return False
    return all(type(l.weight).__name__ == "Int8ConvRotWeightTensor" for l in (a.to_q, a.to_k, a.to_v, a.to_out, b.ff.w1, b.ff.w2))


def weights(vae):
    out = []; upload = _Upload(max(l.weight._data.numel() for l in (vae.decoder.transformer_blocks[0].ff.w1, vae.decoder.transformer_blocks[0].ff.w2)))
    for b in vae.decoder.transformer_blocks:
        a = b.attn; qkv = (a.to_q, a.to_k, a.to_v)
        out.append({"qkv": torch.cat([plain(l, upload) for l in qkv]), "qkv_b": _bias(qkv), "out": plain(a.to_out, upload), "out_b": _bias([a.to_out]),
                    "w1": plain(b.ff.w1, upload), "w1_b": _bias([b.ff.w1]), "w2": plain(b.ff.w2, upload), "w2_b": _bias([b.ff.w2]),
                    **{n: getattr(m, "weight", m).to("cuda", torch.float16).contiguous() for n, m in (("norm1", b.norm1), ("norm2", b.norm2), ("scale1", b.scale1), ("scale2", b.scale2))}})
    upload.finish()   # before the buffers go
    return out


_decode = _vv.MiniMaxH3VideoVAE.decode


@torch.no_grad()
def decode(self, latents, *args, **kwargs):
    blocks = None
    try:
        if latents.is_cuda and latents.shape[2] > 1 and supported(self):
            need = sum(p.numel() for b in self.decoder.transformer_blocks for p in b.parameters() if p.dim() == 2) * 2 / 2**30 + RESERVE_GB
            torch.cuda.empty_cache(); free = torch.cuda.mem_get_info()[0] / 2**30
            if free < need: _say(f"H3 decoder: {free:.1f} GB VRAM free, {need:.1f} needed for FP16 weights, INT8 kept.")
            else:
                LIB.load(); w = weights(self); blocks = list(self.decoder.transformer_blocks); old = [b.__dict__.get("forward") for b in blocks]
                _say("H3 decoder: FP16 weights.")
    except Exception as e:  # noqa: BLE001
        blocks = None; w = None; _say(f"H3 decoder: INT8 kept ({type(e).__name__}: {e})", err=True)
    if blocks is None: return _decode(self, latents, *args, **kwargs)
    try:
        for b, x in zip(blocks, w): b.forward = (lambda h, rotary=None, b=b, x=x: _block(b, x, h, rotary))
        return _decode(self, latents, *args, **kwargs)
    finally:
        for b, f in zip(blocks, old):
            if f is None: b.__dict__.pop("forward", None)
            else: b.forward = f
        w = x = None; torch.cuda.empty_cache()


if os.environ.get("MORPHEUS_H3_DECODER", "1") != "0": _vv.MiniMaxH3VideoVAE.decode = decode
print("## h3_decoder loaded", flush=True)
